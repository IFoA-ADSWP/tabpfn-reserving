"""H2 / R3 (#38): a threshold-ladder predictive distribution rebuilt from the survival curve.

The direct arm's regression distribution is a fixed bar grid rescaled to the training target's mean and sd.
This arm instead places nine thresholds on that same standardised scale, fits a binary `TabPFNClassifier`
for `I(y_train > t_k)` at each rung, reads the survival curve `S_k(x) = P(y > t_k | x)`, and rebuilds the
per-row CDF from the ladder with linear interpolation between rungs. Sampling is inverse-CDF on that rebuilt
curve; origins are combined with the direct delta arm's arithmetic, `sum(delta * cl * base) - sum(base)`.

Everything that needs a model is behind `make_classifier` so the arithmetic, edge cases, scoring rules and
inference can be tested without a token or a model fit.
"""
from __future__ import annotations

import gc
from statistics import NormalDist

import numpy as np

from .cluster import (
    DEFAULT_RESAMPLES,
    DEFAULT_SEED,
    ReproductionError,
    bootstrap_indices,
    cluster_bootstrap,
)
from .triangle import (
    Triangle,
    direct_predict_rows,
    direct_training_rows,
    target_ages,
)

LADDER_LEVELS = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
COVERAGE_LEVELS = (50, 75, 90, 95, 99)
PRIMARY_LEVELS = (90, 95)
TAIL_LEVELS = (95, 99)
PINBALL_LEVELS = LADDER_LEVELS
EXPECTED_BASELINE_COVERAGE = {50: 39.2, 75: 59.9, 90: 78.0, 95: 84.7}
BAR_NOMINAL_90 = 90.0
BAR_NOMINAL_95 = 95.0
BAR_MARGIN_PP = 2.2
FALSIFIER_95_CEILING = 86.0
MIN_TRAIN_ROWS = 5
EXPECTED_UNITS = 464


class LadderError(ValueError):
    """The ladder cannot be built from these labels without inventing something."""


def make_classifier(device: str = "cpu"):
    """The single construction point for the ladder's binary rungs."""
    from tabpfn import TabPFNClassifier

    return TabPFNClassifier(device=device)


def standard_normal_quantiles(levels=LADDER_LEVELS) -> np.ndarray:
    """z_k = Phi^{-1}(p_k), using the standard library rather than adding a scipy dependency."""
    out = []
    for p in levels:
        p = float(p)
        if not (0.0 < p < 1.0):
            raise LadderError(f"ladder CDF level must lie strictly in (0, 1), got {p!r}")
        out.append(float(NormalDist().inv_cdf(p)))
    return np.asarray(out, dtype=float)


def build_thresholds(y_train, levels=LADDER_LEVELS) -> dict:
    """Place the ladder at `mean(y_train) + z_k * sd(y_train)`.

    The target scale is the training labels' own mean and sample standard deviation (ddof=0). A constant
    label vector has no scale and is refused rather than collapsed to nine identical thresholds.
    """
    y = np.asarray(y_train, dtype=float)
    if y.ndim != 1:
        raise LadderError(f"training labels must be one-dimensional, got shape {y.shape}")
    if y.size == 0:
        raise LadderError("no training labels to place the threshold ladder")
    if not np.isfinite(y).all():
        raise LadderError("training labels contain non-finite values; refusing to invent a scale from them")
    mean = float(np.mean(y))
    sd = float(np.std(y, ddof=0))
    if not np.isfinite(sd) or sd <= 0.0:
        raise LadderError(
            f"training labels have non-positive standard deviation ({sd!r}); the threshold ladder has no scale"
        )
    z = standard_normal_quantiles(levels)
    thresholds = mean + z * sd
    if not np.isfinite(thresholds).all() or np.any(np.diff(thresholds) <= 0.0):
        raise LadderError(f"threshold ladder is not finite and strictly increasing: {thresholds!r}")
    return {
        "thresholds": thresholds,
        "z": z,
        "levels": list(levels),
        "mean": mean,
        "sd": sd,
        "n_train": int(y.size),
    }


def _positive_proba(classifier, X: np.ndarray, positive=1) -> np.ndarray:
    proba = np.asarray(classifier.predict_proba(X), dtype=float)
    if proba.ndim == 1:
        proba = proba[:, None]
    classes = getattr(classifier, "classes_", None)
    if classes is not None:
        classes = np.asarray(classes)
        match = np.flatnonzero(classes == positive)
        if match.size == 0:
            raise LadderError(f"classifier classes_ {classes.tolist()} do not contain positive class {positive!r}")
        col = proba[:, int(match[0])]
    elif proba.shape[1] == 2:
        col = proba[:, 1]
    elif proba.shape[1] == 1:
        col = proba[:, 0]
    else:
        raise LadderError(f"cannot identify the positive-class column in probabilities of shape {proba.shape}")
    if not np.isfinite(col).all():
        raise LadderError("classifier returned non-finite survival probabilities")
    return np.clip(col, 0.0, 1.0)


def enforce_monotone_survival(survival: np.ndarray) -> np.ndarray:
    """Make survival non-increasing as the threshold rung rises, by a running minimum from the left.

    Survival probabilities must satisfy S(t_1) >= S(t_2) >= ... for ascending thresholds. A classifier can
    violate that at one rung; the running minimum is the deterministic, order-preserving repair and never
    raises a later survival above an earlier one.
    """
    arr = np.asarray(survival, dtype=float)
    if arr.ndim != 2:
        raise LadderError(f"survival must have shape (n_rows, n_rungs), got {arr.shape}")
    if not np.isfinite(arr).all():
        raise LadderError("survival contains non-finite probabilities")
    return np.minimum.accumulate(np.clip(arr, 0.0, 1.0), axis=1)


def fit_survival_ladder(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_query: np.ndarray,
    levels=LADDER_LEVELS,
    classifier_factory=None,
) -> dict:
    """Fit one binary rung per threshold and return the query rows' monotone survival matrix.

    A rung with only one observed class is not a model failure: it is a constant survival, `1.0` when every
    training label is above the threshold and `0.0` otherwise. Only mixed-label rungs construct a classifier.
    """
    X_train = np.asarray(X_train, dtype=float)
    X_query = np.asarray(X_query, dtype=float)
    y_train = np.asarray(y_train, dtype=float)
    if X_train.ndim != 2 or X_query.ndim != 2:
        raise LadderError(f"X_train/X_query must be 2-d, got {X_train.shape} and {X_query.shape}")
    if X_train.shape[1] != X_query.shape[1]:
        raise LadderError(
            f"X_train has {X_train.shape[1]} features but X_query has {X_query.shape[1]}"
        )
    if len(y_train) != len(X_train):
        raise LadderError(f"X_train has {len(X_train)} rows but y_train has {len(y_train)}")
    scale = build_thresholds(y_train, levels=levels)
    thresholds = scale["thresholds"]
    factory = classifier_factory or make_classifier

    raw = np.empty((X_query.shape[0], len(thresholds)), dtype=float)
    status: list[str] = []
    for k, threshold in enumerate(thresholds):
        labels = y_train > threshold
        if labels.all():
            raw[:, k] = 1.0
            status.append("constant_1")
        elif not labels.any():
            raw[:, k] = 0.0
            status.append("constant_0")
        else:
            model = factory()
            model.fit(X_train, labels.astype(int))
            raw[:, k] = _positive_proba(model, X_query, positive=1)
            del model
            gc.collect()
            status.append("model")
    survival = enforce_monotone_survival(raw)
    adjustment = raw - survival
    return {
        **scale,
        "raw_survival": raw,
        "survival": survival,
        "rung_status": status,
        "n_constant_rungs": int(sum(s != "model" for s in status)),
        "monotone_adjustments": int(np.count_nonzero(adjustment > 1e-15)),
        "max_monotone_adjustment": float(np.max(adjustment)) if adjustment.size else 0.0,
    }


def cdf_from_survival(survival: np.ndarray) -> np.ndarray:
    """CDF at each rung: `F(t_k) = P(y <= t_k) = 1 - S(t_k)`, non-decreasing and clipped to [0, 1]."""
    cdf = 1.0 - enforce_monotone_survival(survival)
    return np.maximum.accumulate(np.clip(cdf, 0.0, 1.0), axis=-1)


def inverse_cdf_row(thresholds: np.ndarray, cdf: np.ndarray, u) -> np.ndarray:
    """Invert the piecewise-linear CDF defined over the rung thresholds for uniform draws `u`.

    Inside each rung interval `[t_k, t_{k+1}]` the CDF is linear between `F_k` and `F_{k+1}`. Draws below
    the lowest rung's CDF or above the highest rung's CDF are clamped to the outermost thresholds because
    the ladder has no information beyond its endpoints.
    """
    t = np.asarray(thresholds, dtype=float)
    f = np.asarray(cdf, dtype=float)
    if t.ndim != 1 or f.ndim != 1 or len(t) != len(f):
        raise LadderError(f"thresholds/cdf must be 1-d with equal length, got {t.shape} and {f.shape}")
    if len(t) < 2:
        raise LadderError("inverse CDF needs at least two rungs")
    if not (np.isfinite(t).all() and np.isfinite(f).all()):
        raise LadderError("thresholds/cdf must be finite")
    if np.any(np.diff(t) <= 0.0) or np.any(np.diff(f) < 0.0):
        raise LadderError("thresholds must increase and CDF must be non-decreasing")
    u = np.asarray(u, dtype=float)
    if not np.isfinite(u).all() or np.any((u < 0.0) | (u > 1.0)):
        raise LadderError("uniform draws must be finite and inside [0, 1]")
    shape = u.shape
    flat = u.ravel()
    idx = np.searchsorted(f, flat, side="right") - 1
    k = np.clip(idx, 0, len(t) - 2)
    f0 = f[k]
    f1 = f[k + 1]
    denom = f1 - f0
    frac = np.where(denom > 0.0, (flat - f0) / np.where(denom > 0.0, denom, 1.0), 0.0)
    values = t[k] + frac * (t[k + 1] - t[k])
    values = np.where(flat <= f[0], t[0], values)
    values = np.where(flat >= f[-1], t[-1], values)
    return values.reshape(shape)


def sample_from_survival(
    thresholds: np.ndarray,
    survival: np.ndarray,
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw `n` samples per query row by inverse CDF. Returns shape `(n, n_rows)`."""
    surv = enforce_monotone_survival(survival)
    if thresholds.shape[0] != surv.shape[1]:
        raise LadderError(
            f"threshold count {thresholds.shape[0]} does not match survival rungs {surv.shape[1]}"
        )
    if n <= 0:
        return np.empty((0, surv.shape[0]), dtype=float)
    cdf = cdf_from_survival(surv)
    out = np.empty((int(n), surv.shape[0]), dtype=float)
    for row in range(surv.shape[0]):
        out[:, row] = inverse_cdf_row(thresholds, cdf[row], rng.random(int(n)))
    return out


def combine_delta_samples(d_draws: np.ndarray, cl: np.ndarray, base: np.ndarray) -> np.ndarray:
    """The direct delta arm's origin combination: `sum(delta * cl * base) - sum(base)`."""
    d = np.asarray(d_draws, dtype=float)
    cl_arr = np.asarray(cl, dtype=float)
    base_arr = np.asarray(base, dtype=float)
    if d.ndim != 2 or d.shape[1] != len(cl_arr) or d.shape[1] != len(base_arr):
        raise LadderError(
            f"draws {d.shape}, cl {cl_arr.shape} and base {base_arr.shape} do not describe the same origins"
        )
    if not (np.isfinite(d).all() and np.isfinite(cl_arr).all() and np.isfinite(base_arr).all()):
        raise LadderError("delta draws, Chain Ladder factors and base cells must all be finite")
    return np.sum(d * cl_arr[None, :] * base_arr[None, :], axis=1) - float(np.sum(base_arr))


def ladder_reserve_direct(
    tri: Triangle,
    anchor: int,
    n_draws: int,
    rng: np.random.Generator,
    *,
    train_anchors=None,
    targets: list[int] | None = None,
    levels=LADDER_LEVELS,
    classifier_factory=None,
) -> dict:
    """One direct-arm query per origin, with a distribution rebuilt from the threshold ladder."""
    n = tri.n
    tgt = targets if targets is not None else target_ages(n, "backtest")
    train = list(train_anchors) if train_anchors is not None else list(range(2, max(3, anchor)))
    gf = tri.global_factors(tri.known(anchor))
    X_query, origins = direct_predict_rows(tri, anchor, gf, tgt)
    empty = {
        "triangle": tri.name, "anchor": int(anchor), "target": "delta", "features": "direct",
        "reserve": 0.0, "reserve_mean": 0.0, "reserve_median": 0.0, "samples": None,
        "distribution_route": "ladder-survival", "draws_method": "inverse-cdf",
        "targets": [int(t) for t in tgt[: anchor + 1]], "origins": [],
    }
    if len(origins) == 0:
        return empty

    X_train, y_train = direct_training_rows(tri, train, target="delta", known_until=anchor)
    if len(y_train) < MIN_TRAIN_ROWS:
        raise LadderError(f"{tri.name!r} at anchor {anchor}: only {len(y_train)} training rows")
    cl = np.where(np.isfinite(X_query[:, -1]), np.exp(X_query[:, -1]), 1.0)
    base = np.asarray([tri.values[a, anchor - a] for a in origins], dtype=float)
    if not (np.isfinite(cl).all() and np.isfinite(base).all()):
        raise LadderError(f"{tri.name!r} at anchor {anchor}: non-finite Chain Ladder factor or base cell")

    fitted = fit_survival_ladder(
        X_train, y_train, X_query, levels=levels, classifier_factory=classifier_factory
    )
    thresholds = fitted["thresholds"]
    survival = fitted["survival"]
    cdf = cdf_from_survival(survival)
    point_delta = np.asarray(
        [inverse_cdf_row(thresholds, cdf[i], np.array([0.5]))[0] for i in range(len(origins))],
        dtype=float,
    )
    reserve = float(np.sum(point_delta * cl * base) - np.sum(base))

    samples = None
    if n_draws:
        d_draws = sample_from_survival(thresholds, survival, n_draws, rng)
        samples = combine_delta_samples(d_draws, cl, base)

    return {
        "triangle": tri.name,
        "anchor": int(anchor),
        "target": "delta",
        "features": "direct",
        "reserve": reserve,
        "reserve_mean": float(np.mean(samples)) if samples is not None else None,
        "reserve_median": float(np.median(samples)) if samples is not None else None,
        "samples": samples,
        "distribution_route": "ladder-survival",
        "draws_method": "inverse-cdf",
        "targets": [int(t) for t in tgt[: anchor + 1]],
        "origins": [int(a) for a in origins],
        "horizons": [int(tgt[a] - (anchor - a)) for a in origins],
        "thresholds": [float(v) for v in thresholds],
        "ladder_levels": list(fitted["levels"]),
        "ladder_mean": float(fitted["mean"]),
        "ladder_sd": float(fitted["sd"]),
        "rung_status": list(fitted["rung_status"]),
        "n_constant_rungs": int(fitted["n_constant_rungs"]),
        "monotone_adjustments": int(fitted["monotone_adjustments"]),
        "max_monotone_adjustment": float(fitted["max_monotone_adjustment"]),
        "n_train_rows": int(len(y_train)),
    }


# ---------------------------------------------------------------------------------------------
# Coverage, proper scoring rules and paired cluster inference
# ---------------------------------------------------------------------------------------------

def pinball_loss(samples, actual: float, level: float) -> float:
    """Pinball loss of one empirical quantile `level` against `actual`."""
    s = np.asarray(samples, dtype=float)
    if s.ndim != 1 or s.size == 0 or not np.isfinite(s).all():
        raise LadderError("samples must be a non-empty finite vector")
    actual = float(actual)
    if not np.isfinite(actual):
        raise LadderError("actual must be finite")
    tau = float(level)
    if not (0.0 < tau < 1.0):
        raise LadderError(f"pinball level must lie in (0, 1), got {tau!r}")
    q = float(np.quantile(s, tau))
    diff = actual - q
    return float(max(tau * diff, (tau - 1.0) * diff))


def mean_pinball_loss(samples, actual: float, levels=PINBALL_LEVELS) -> float:
    """Average pinball loss over the pre-registered ladder levels."""
    return float(np.mean([pinball_loss(samples, actual, lv) for lv in levels]))


def crps_empirical(samples, actual: float) -> float:
    """Empirical CRPS (Gneiting & Raftery) of a finite sample vector against `actual`."""
    s = np.asarray(samples, dtype=float)
    if s.ndim != 1 or s.size == 0 or not np.isfinite(s).all():
        raise LadderError("samples must be a non-empty finite vector")
    actual = float(actual)
    if not np.isfinite(actual):
        raise LadderError("actual must be finite")
    ordered = np.sort(s)
    n = ordered.size
    term1 = float(np.mean(np.abs(ordered - actual)))
    k = np.arange(1, n + 1, dtype=float)
    term2 = float(np.sum((2.0 * k - n - 1.0) * ordered) / (n * n))
    return float(term1 - term2)


def coverage_bounds(samples, actual: float, levels=COVERAGE_LEVELS) -> dict:
    """Quantile bounds, central coverage and tail flags at each requested nominal level (in per cent)."""
    s = np.asarray(samples, dtype=float)
    if s.ndim != 1 or s.size == 0 or not np.isfinite(s).all():
        raise LadderError("samples must be a non-empty finite vector")
    actual = float(actual)
    if not np.isfinite(actual):
        raise LadderError("actual must be finite")
    out: dict = {}
    for lv in levels:
        alpha = 1.0 - float(lv) / 100.0
        lo, hi = np.quantile(s, [alpha / 2.0, 1.0 - alpha / 2.0])
        out[f"lo_{int(lv)}"] = float(lo)
        out[f"hi_{int(lv)}"] = float(hi)
        out[f"covered_{int(lv)}"] = bool(lo <= actual <= hi)
        out[f"upper_miss_{int(lv)}"] = bool(actual > hi)
        out[f"lower_miss_{int(lv)}"] = bool(actual < lo)
    return out


def score_reserve_samples(samples, actual: float, levels=COVERAGE_LEVELS) -> dict:
    """One arm's per-unit record: coverage bounds, pinball and CRPS."""
    out = coverage_bounds(samples, actual, levels=levels)
    out["pinball"] = mean_pinball_loss(samples, actual)
    out["crps"] = crps_empirical(samples, actual)
    out["median"] = float(np.median(samples))
    out["mean"] = float(np.mean(samples))
    return out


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


def paired_cluster_bootstrap(
    differences,
    clusters,
    *,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    alpha: float = 0.05,
    indices: np.ndarray | None = None,
) -> dict:
    """Triangle-cluster percentile bootstrap for the mean of per-unit paired differences."""
    diff = np.asarray(differences, dtype=float)
    labels = np.asarray(clusters, dtype=object)
    if len(diff) != len(labels):
        raise ValueError("differences and clusters must have the same length")
    if len(diff) == 0 or not np.isfinite(diff).all():
        raise ValueError("differences must be non-empty and finite")
    keys = sorted(set(labels.tolist()))
    k = len(keys)
    codes = {key: i for i, key in enumerate(keys)}
    code_arr = np.array([codes[label] for label in labels], dtype=int)
    sums = np.bincount(code_arr, weights=diff, minlength=k).astype(float)
    counts = np.bincount(code_arr, minlength=k).astype(float)
    if indices is None:
        indices = bootstrap_indices(k, n_resamples, seed)
    else:
        indices = np.asarray(indices)
        if indices.ndim != 2 or indices.shape[1] != k:
            raise ValueError(f"indices must have shape (B, {k}), got {indices.shape}")
    replicate_sums = sums[indices].sum(axis=1)
    replicate_counts = counts[indices].sum(axis=1)
    replicates = replicate_sums / replicate_counts
    lo, hi = np.percentile(replicates, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "estimate": float(np.mean(diff)),
        "median": float(np.median(diff)),
        "n_units": int(len(diff)),
        "n_clusters": int(k),
        "n_resamples": int(indices.shape[0]),
        "bootstrap_se": float(replicates.std(ddof=1)),
        "cluster_ci_low": float(lo),
        "cluster_ci_high": float(hi),
    }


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


def verify_baseline_reproduction(
    coverage_pct: dict,
    expected: dict | None = None,
    decimals: int = 1,
) -> dict:
    """Check the refitted bar-bins baseline reproduces the recorded coverage, or refuse loudly."""
    expected = EXPECTED_BASELINE_COVERAGE if expected is None else expected
    mismatches = []
    rounded = {}
    for lv, want in expected.items():
        got = round(float(coverage_pct[lv]), decimals)
        rounded[int(lv)] = got
        if got != round(float(want), decimals):
            mismatches.append(f"baseline coverage {lv}%: observed {got} != recorded {want}")
    if mismatches:
        raise ReproductionError(
            "bar-bins baseline did not reproduce the recorded coverage -- refusing before a comparison: "
            + "; ".join(mismatches)
        )
    return {"matched": True, "rounded": rounded, "expected": dict(expected)}


def analyze_units(
    rows: list[dict],
    *,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    expected_n: int | None = EXPECTED_UNITS,
    baseline_expected: dict | None = EXPECTED_BASELINE_COVERAGE,
    margin_pp: float = BAR_MARGIN_PP,
    falsifier_95_ceiling: float = FALSIFIER_95_CEILING,
) -> dict:
    """Paired coverage, proper-score and verdict analysis from per-unit primitives only."""
    usable = []
    for row in rows:
        if not np.isfinite(float(row.get("actual", np.nan))):
            continue
        if _arm_record(row, "baseline") is None or _arm_record(row, "ladder") is None:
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
    indices = bootstrap_indices(len(keys), resamples, seed)

    arm_data = {"baseline": [], "ladder": []}
    coverage = {"baseline": {}, "ladder": {}}
    tails = {"baseline": {}, "ladder": {}}
    scoring = {}
    for arm_name in ("baseline", "ladder"):
        arms = [_arm_record(r, arm_name) for r in usable]
        arm_data[arm_name] = arms
        for lv in COVERAGE_LEVELS:
            cover = np.array(
                [1.0 if float(a[f"lo_{lv}"]) <= float(y) <= float(a[f"hi_{lv}"]) else 0.0
                 for a, y in zip(arms, actual)],
                dtype=float,
            )
            result = cluster_bootstrap(
                cover, clusters, n_resamples=resamples, seed=seed,
                nominal=lv / 100.0, indices=indices,
            )
            coverage[arm_name][str(lv)] = _rate_summary(result, nominal=lv / 100.0)
        for lv in TAIL_LEVELS:
            upper = np.array(
                [1.0 if float(y) > float(a[f"hi_{lv}"]) else 0.0
                 for a, y in zip(arms, actual)],
                dtype=float,
            )
            lower = np.array(
                [1.0 if float(y) < float(a[f"lo_{lv}"]) else 0.0
                 for a, y in zip(arms, actual)],
                dtype=float,
            )
            upper_res = cluster_bootstrap(
                upper, clusters, n_resamples=resamples, seed=seed, indices=indices
            )
            lower_res = cluster_bootstrap(
                lower, clusters, n_resamples=resamples, seed=seed, indices=indices
            )
            tails[arm_name][str(lv)] = {
                "nominal_each_tail_pct": 100.0 * (1.0 - lv / 100.0) / 2.0,
                "upper_miss": _rate_summary(upper_res),
                "lower_miss": _rate_summary(lower_res),
            }

    baseline_cov = {int(lv): coverage["baseline"][str(lv)]["estimate_pct"] for lv in (50, 75, 90, 95)}
    reproduction = None
    if baseline_expected is not None:
        reproduction = verify_baseline_reproduction(baseline_cov, baseline_expected)

    for metric in ("pinball", "crps"):
        base_vals = np.array([float(a[metric]) for a in arm_data["baseline"]])
        ladd_vals = np.array([float(a[metric]) for a in arm_data["ladder"]])
        diff = ladd_vals - base_vals
        boot = paired_cluster_bootstrap(
            diff, clusters, n_resamples=resamples, seed=seed, indices=indices
        )
        scoring[metric] = {
            "baseline_mean": float(np.mean(base_vals)),
            "baseline_median": float(np.median(base_vals)),
            "ladder_mean": float(np.mean(ladd_vals)),
            "ladder_median": float(np.median(ladd_vals)),
            "difference_mean_ladder_minus_baseline": boot["estimate"],
            "difference_median_ladder_minus_baseline": boot["median"],
            "difference_bootstrap_se": boot["bootstrap_se"],
            "difference_cluster_ci95": [boot["cluster_ci_low"], boot["cluster_ci_high"]],
            "ladder_better": bool(boot["estimate"] < 0.0),
        }

    cov90 = coverage["ladder"]["90"]["estimate_pct"]
    cov95 = coverage["ladder"]["95"]["estimate_pct"]
    low90, high90 = 90.0 - margin_pp, 90.0 + margin_pp
    low95, high95 = 95.0 - margin_pp, 95.0 + margin_pp
    within_band_90 = bool(low90 <= cov90 <= high90)
    within_band_95 = bool(low95 <= cov95 <= high95)
    at_least_lower_90 = bool(cov90 >= low90)
    at_least_lower_95 = bool(cov95 >= low95)
    pinball_better = bool(scoring["pinball"]["ladder_better"])
    crps_better = bool(scoring["crps"]["ladder_better"])
    scoring_mixed = bool(pinball_better != crps_better)
    scoring_no_better = bool(not pinball_better and not crps_better)
    coverage_falsifier = bool(cov95 <= falsifier_95_ceiling)
    falsifier_hit = bool(coverage_falsifier or scoring_no_better)

    if falsifier_hit:
        verdict, decision = "REFUTED", "No-go"
    elif within_band_90 and within_band_95 and pinball_better and crps_better:
        verdict, decision = "CONFIRMED", "Go"
    else:
        verdict, decision = "UNRESOLVED", "Inconclusive"

    return {
        "n_units": len(usable),
        "n_clusters": len(keys),
        "baseline_reproduction": reproduction,
        "coverage": coverage,
        "tail_diagnostics": tails,
        "scoring": scoring,
        "bar": {
            "nominal_90_pct": BAR_NOMINAL_90,
            "nominal_95_pct": BAR_NOMINAL_95,
            "margin_pp": margin_pp,
            "band_90_pct": [low90, high90],
            "band_95_pct": [low95, high95],
            "at_least_lower_90": at_least_lower_90,
            "at_least_lower_95": at_least_lower_95,
            "within_band_90": within_band_90,
            "within_band_95": within_band_95,
            "falsifier_95_ceiling_pct": falsifier_95_ceiling,
        },
        "falsifier": {
            "coverage_95_at_or_below_ceiling": coverage_falsifier,
            "pinball_better": pinball_better,
            "crps_better": crps_better,
            "scoring_mixed": scoring_mixed,
            "scoring_no_better": scoring_no_better,
            "falsifier_hit": falsifier_hit,
        },
        "verdict": verdict,
        "decision": decision,
    }
