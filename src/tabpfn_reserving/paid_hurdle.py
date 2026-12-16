"""P2 (#44): per-cell paid-increment hurdle for reserve distributions.

Target: development-to-development increments of `CumPaidLoss` for a valuation anchor,
`increment[a,d] = P[a,d] - P[a,d-1]`. For each evaluation unit the model splits into:

* binary classification of `increment > 0` vs `increment <= 0` (one TabPFNClassifier);
* positive severity regression of `log1p(increment)` on the positive rows (one TabPFNRegressor).

Forecast cells are summed by independent sampling to give a reserve sample. Every feature row uses
`direct_features` at a training or evaluation anchor, so only anchor-observable cells enter the
features. The module is model-agnostic through the classifier/regressor factories so the arithmetic
and edge cases can be tested without a token or a model fit.
"""
from __future__ import annotations

import gc
import numpy as np

from . import arm, ladder
from .triangle import DIRECT_FEATURES, Triangle, direct_features


class PaidHurdleError(RuntimeError):
    """The paid-increment hurdle cannot be fitted or sampled without inventing values."""


def make_classifier(device: str = "cpu"):
    from tabpfn import TabPFNClassifier

    return TabPFNClassifier(device=device)


def make_regressor(device: str = "cpu"):
    return arm.make_model("local", device=device)


def training_rows(tri: Triangle, anchor: int):
    """Per-cell training rows for one evaluation anchor.

    Training anchors are `k' in range(2, max(3, anchor))`; for each origin `a <= k'` and each cell age
    `d` with `k'-a < d <= anchor-a`, emit a row when both cumulative paid cells are finite. Features are
    `direct_features(tri, a, k', gf_k', d)` so they use only cells observable at `k'`; the label is the
    increment at `(a, d)`, observed at the evaluation anchor (the `known_until=anchor` clamp).
    """
    X: list[list[float]] = []
    y_binary: list[int] = []
    y_positive: list[float] = []
    for kp in range(2, max(3, int(anchor))):
        gf = tri.global_factors(tri.known(kp))
        for a in range(kp + 1):
            age = kp - a
            top = int(anchor) - a
            for d in range(age + 1, top + 1):
                prev, cur = tri.values[a, d - 1], tri.values[a, d]
                if not (np.isfinite(prev) and np.isfinite(cur)):
                    continue
                inc = float(cur - prev)
                row = direct_features(tri, a, kp, gf, d)
                X.append([float(v) for v in row])
                if inc > 0:
                    y_binary.append(1)
                    y_positive.append(inc)
                else:
                    y_binary.append(0)
    return (np.asarray(X, dtype=float) if X else np.empty((0, len(DIRECT_FEATURES)), dtype=float),
            np.asarray(y_binary, dtype=int),
            np.asarray(y_positive, dtype=float))


def query_rows(tri: Triangle, anchor: int):
    """Prediction rows for every future cell of one evaluation anchor.

    Origins `a <= anchor`, target cell ages `d = anchor-a+1 ... n-1-a`. Returns `(X, cells)` where
    `cells` is the list of `(origin, dev_age)` pairs in the same order.
    """
    n = tri.n
    anchor = int(anchor)
    gf = tri.global_factors(tri.known(anchor))
    X: list[list[float]] = []
    cells: list[tuple[int, int]] = []
    for a in range(anchor + 1):
        age = anchor - a
        for d in range(age + 1, n - a):
            X.append([float(v) for v in direct_features(tri, a, anchor, gf, d)])
            cells.append((int(a), int(d)))
    return (np.asarray(X, dtype=float) if X else np.empty((0, len(DIRECT_FEATURES)), dtype=float), cells)


def _positive_proba(classifier, X: np.ndarray) -> np.ndarray:
    proba = np.asarray(classifier.predict_proba(X), dtype=float)
    if proba.ndim != 2 or proba.shape[0] != X.shape[0]:
        raise PaidHurdleError(f"unexpected classifier probability shape {proba.shape}")
    classes = getattr(classifier, "classes_", None)
    if classes is not None:
        classes = np.asarray(classes)
        match = np.flatnonzero(classes == 1)
        if match.size == 1:
            col = proba[:, int(match[0])]
        elif proba.shape[1] == 2:
            col = proba[:, 1]
        else:
            raise PaidHurdleError(f"classifier classes {classes.tolist()} have no positive class 1")
    elif proba.shape[1] == 2:
        col = proba[:, 1]
    else:
        raise PaidHurdleError(f"cannot read positive probability from shape {proba.shape}")
    if not np.isfinite(col).all():
        raise PaidHurdleError("classifier returned non-finite positive probabilities")
    return np.clip(col, 0.0, 1.0)


def sample_hurdle_reserve(tri: Triangle, anchor: int, n_draws: int = 300,
                          draw_seed: int = 0, device: str = "cpu",
                          classifier_factory=None, regressor_factory=None) -> dict:
    """Fit the hurdle for one unit and return reserve samples + diagnostics.

    The positive-severity model is fitted on `log1p(positive increment)` and its bar-bins draws are
    inverted with `expm1`, clipped at 0 as a positive severity must be. Bernoulli positive/non-positive
    draws use the classifier's positive probability (or the smoothed one-class fallback
    `(n_pos + 0.5)/(n + 1)`). Cells are sampled independently and summed. The RNG is seeded once per
    unit (`default_rng(draw_seed)`); the order is fixed: severity draws first, then Bernoulli masks.
    """
    anchor = int(anchor)
    X_train, y_bin, y_pos = training_rows(tri, anchor)
    X_query, cells = query_rows(tri, anchor)
    if len(y_bin) == 0 or X_query.shape[0] == 0:
        raise PaidHurdleError(
            f"{tri.name!r} at anchor {anchor}: no training rows or no query cells "
            f"(train={len(y_bin)}, query={X_query.shape[0]})"
        )
    n_pos = int(y_bin.sum())
    n_train = int(len(y_bin))

    classifier_factory = classifier_factory or (lambda: make_classifier(device))
    regressor_factory = regressor_factory or (lambda: make_regressor(device))
    if n_pos == n_train or n_pos == 0:
        p_pos = np.full(X_query.shape[0], (n_pos + 0.5) / (n_train + 1.0))
        classifier_fit = False
    else:
        clf = classifier_factory()
        clf.fit(X_train, y_bin)
        p_pos = _positive_proba(clf, X_query)
        classifier_fit = True
        del clf
        gc.collect()

    rng = np.random.default_rng(int(draw_seed))
    if n_pos == 0:
        # No positive training increment under the anchor clamp: there are no positive severity
        # labels to fit. Reconstruct positive amounts as zero rather than inventing a severity model.
        severity_fitted = False
        severity_info = {
            "method": "degenerate-zero",
            "quantile_route": "none",
            "why": "no positive training increments under the anchor clamp",
        }
        cell_draws = np.zeros((int(n_draws), X_query.shape[0]), dtype=float)
    else:
        pos_mask = y_bin == 1
        reg = regressor_factory()
        reg.fit(X_train[pos_mask], np.log1p(y_pos))
        severity_log, severity_info = arm.draws(reg, X_query, int(n_draws), rng)
        if severity_log is None or not np.isfinite(severity_log).all():
            raise PaidHurdleError(f"{tri.name!r} at anchor {anchor}: no usable severity draws")
        if severity_info.get("method") != "bar-bins":
            raise PaidHurdleError(
                f"{tri.name!r} at anchor {anchor}: severity draws fell back to "
                f"{severity_info.get('method')!r}, not the required bar-bins route"
            )
        del reg
        gc.collect()
        severity_fitted = True
        positive_amounts = np.maximum(np.expm1(severity_log), 0.0)
        mask = rng.random((int(n_draws), X_query.shape[0])) < p_pos[None, :]
        cell_draws = np.where(mask, positive_amounts, 0.0)
    samples = np.sum(cell_draws, axis=1)

    return {
        "samples": samples,
        "cells": cells,
        "n_train_rows": n_train,
        "n_positive_rows": n_pos,
        "n_nonpositive_rows": int((y_bin == 0).sum()),
        "classifier_fitted": bool(classifier_fit),
        "fallback_probability": (float((n_pos + 0.5) / (n_train + 1.0))
                                 if not classifier_fit else None),
        "positive_probability_min": float(np.min(p_pos)),
        "positive_probability_max": float(np.max(p_pos)),
        "positive_probability_mean": float(np.mean(p_pos)),
        "severity_fitted": bool(severity_fitted),
        "severity_info": severity_info,
        "n_query_cells": int(X_query.shape[0]),
    }


# ---------------------------------------------------------------------------------------------
# Paired analysis and pre-registered verdict
# ---------------------------------------------------------------------------------------------

EXPECTED_UNITS = 455
BAR_MARGIN_PP = 2.2
FALSIFIER_95_CEILING = 86.0
COVERAGE_LEVELS = ladder.COVERAGE_LEVELS
TAIL_LEVELS = ladder.TAIL_LEVELS


def _rate_summary(result: dict, nominal: float | None = None) -> dict:
    def pct(value: float) -> float:
        return 100.0 * float(value)

    out = {
        "estimate_pct": pct(result["estimate"]),
        "n_units": int(result["n_units"]),
        "n_clusters": int(result["n_clusters"]),
        "n_resamples": int(result["n_resamples"]),
        "binomial_se_pct": pct(result["binomial_se"]),
        "binomial_ci95_pct": [pct(result["binomial_ci_low"]), pct(result["binomial_ci_high"])],
        "bootstrap_se_pct": pct(result["bootstrap_se"]),
        "cluster_ci95_pct": [pct(result["cluster_ci_low"]), pct(result["cluster_ci_high"])],
        "design_effect": float(result["design_effect"]),
        "icc": float(result["icc"]),
        "design_effect_anova": float(result["design_effect_anova"]),
        "m0": float(result["m0"]),
        "mean_cluster_size": float(result["mean_cluster_size"]),
    }
    if nominal is not None:
        out["nominal_pct"] = 100.0 * float(nominal)
        out["z_binomial"] = float(result["z_binomial"])
        out["z_cluster"] = float(result["z_cluster"])
    return out


def _arm_record(row: dict, arm_name: str) -> dict | None:
    arm = row.get(arm_name)
    if not isinstance(arm, dict):
        return None
    required = ["pinball", "crps"]
    required += [f"{bound}_{lv}" for lv in COVERAGE_LEVELS for bound in ("lo", "hi")]
    if any(field not in arm for field in required):
        return None
    if not all(np.isfinite(float(arm[field])) for field in required):
        return None
    return arm


def analyze_units(rows: list[dict], *, resamples: int = 10000,
                  seed: int = 20261214, expected_n: int | None = EXPECTED_UNITS,
                  margin_pp: float = BAR_MARGIN_PP,
                  falsifier_95_ceiling: float = FALSIFIER_95_CEILING) -> dict:
    """Paired coverage, proper-score and verdict analysis for the paid hurdle vs paid baseline."""
    usable = []
    for row in rows:
        if not np.isfinite(float(row.get("actual", np.nan))):
            continue
        if _arm_record(row, "baseline") is None or _arm_record(row, "hurdle") is None:
            continue
        usable.append(row)
    if expected_n is not None and len(usable) != expected_n:
        raise ValueError(
            f"expected {expected_n} paired units, got {len(usable)} -- refusing a partial verdict"
        )
    if not usable:
        raise ValueError("no paired units to analyse")

    actual = np.array([float(r["actual"]) for r in usable])
    clusters = np.array([str(r["triangle"]) for r in usable], dtype=object)
    keys = sorted(set(clusters.tolist()))
    indices = ladder.bootstrap_indices(len(keys), resamples, seed)

    arm_data = {"baseline": [], "hurdle": []}
    coverage = {"baseline": {}, "hurdle": {}}
    tails = {"baseline": {}, "hurdle": {}}
    scoring = {}
    for arm_name in ("baseline", "hurdle"):
        arms = [_arm_record(r, arm_name) for r in usable]
        arm_data[arm_name] = arms
        for lv in COVERAGE_LEVELS:
            cover = np.array(
                [1.0 if float(a[f"lo_{lv}"]) <= float(y) <= float(a[f"hi_{lv}"]) else 0.0
                 for a, y in zip(arms, actual)],
                dtype=float,
            )
            result = ladder.cluster_bootstrap(
                cover, clusters, n_resamples=resamples, seed=seed,
                nominal=lv / 100.0, indices=indices,
            )
            coverage[arm_name][str(lv)] = _rate_summary(result, nominal=lv / 100.0)
        for lv in TAIL_LEVELS:
            upper = np.array(
                [1.0 if float(y) > float(a[f"hi_{lv}"]) else 0.0
                 for a, y in zip(arms, actual)], dtype=float)
            lower = np.array(
                [1.0 if float(y) < float(a[f"lo_{lv}"]) else 0.0
                 for a, y in zip(arms, actual)], dtype=float)
            upper_res = ladder.cluster_bootstrap(
                upper, clusters, n_resamples=resamples, seed=seed, indices=indices)
            lower_res = ladder.cluster_bootstrap(
                lower, clusters, n_resamples=resamples, seed=seed, indices=indices)
            tails[arm_name][str(lv)] = {
                "nominal_each_tail_pct": 100.0 * (1.0 - lv / 100.0) / 2.0,
                "upper_miss": _rate_summary(upper_res),
                "lower_miss": _rate_summary(lower_res),
            }

    for metric in ("pinball", "crps"):
        base_vals = np.array([float(a[metric]) for a in arm_data["baseline"]])
        hurdle_vals = np.array([float(a[metric]) for a in arm_data["hurdle"]])
        diff = hurdle_vals - base_vals
        boot = ladder.paired_cluster_bootstrap(
            diff, clusters, n_resamples=resamples, seed=seed, indices=indices)
        # Approved protocol: better requires both the mean paired difference below zero
        # AND the cluster 95% CI entirely below zero.
        better = bool(boot["estimate"] < 0.0 and boot["cluster_ci_high"] < 0.0)
        scoring[metric] = {
            "baseline_mean": float(np.mean(base_vals)),
            "baseline_median": float(np.median(base_vals)),
            "hurdle_mean": float(np.mean(hurdle_vals)),
            "hurdle_median": float(np.median(hurdle_vals)),
            "difference_mean_hurdle_minus_baseline": boot["estimate"],
            "difference_median_hurdle_minus_baseline": boot["median"],
            "difference_bootstrap_se": boot["bootstrap_se"],
            "difference_cluster_ci95": [boot["cluster_ci_low"], boot["cluster_ci_high"]],
            "hurdle_better": better,
        }

    cov90 = coverage["hurdle"]["90"]["estimate_pct"]
    cov95 = coverage["hurdle"]["95"]["estimate_pct"]
    low90, high90 = 90.0 - margin_pp, 90.0 + margin_pp
    low95, high95 = 95.0 - margin_pp, 95.0 + margin_pp
    within_band_90 = bool(low90 <= cov90 <= high90)
    within_band_95 = bool(low95 <= cov95 <= high95)
    pinball_better = bool(scoring["pinball"]["hurdle_better"])
    crps_better = bool(scoring["crps"]["hurdle_better"])
    coverage_falsifier = bool(cov95 <= falsifier_95_ceiling)
    scoring_falsifier = bool(not pinball_better or not crps_better)
    falsifier_hit = bool(coverage_falsifier or scoring_falsifier)

    if falsifier_hit:
        verdict, decision = "REFUTED", "No-go"
    elif within_band_90 and within_band_95 and pinball_better and crps_better:
        verdict, decision = "CONFIRMED", "Go"
    else:
        verdict, decision = "UNRESOLVED", "Inconclusive"

    return {
        "n_units": len(usable),
        "n_clusters": len(keys),
        "coverage": coverage,
        "tail_diagnostics": tails,
        "scoring": scoring,
        "bar": {
            "nominal_90_pct": 90.0,
            "nominal_95_pct": 95.0,
            "margin_pp": margin_pp,
            "band_90_pct": [low90, high90],
            "band_95_pct": [low95, high95],
            "within_band_90": within_band_90,
            "within_band_95": within_band_95,
            "falsifier_95_ceiling_pct": falsifier_95_ceiling,
        },
        "falsifier": {
            "coverage_95_at_or_below_ceiling": coverage_falsifier,
            "pinball_better": pinball_better,
            "crps_better": crps_better,
            "scoring_no_better": scoring_falsifier,
            "falsifier_hit": falsifier_hit,
        },
        "verdict": verdict,
        "decision": decision,
    }
