"""E2b / #10: the fleet as context — guarded cross-triangle context rows for the direct delta arm.

Point-estimate experiment on the frozen 464-unit fleet. A fit for triangle T receives its own direct-arm
training rows plus up to 256 context transitions from other `clrd` triangles, with the R1–R5 leakage rules
from `docs/preregistration-fleet-context.md`:

* R1 excludes T's own `clrd` container from the context pool;
* R2 clamps every context transition's target cell to the target valuation year (T's anchor valuation year);
* R3 is a context-only null arm (T's own rows removed);
* R4 shuffles context targets within the fit;
* R5 audits context anchor <= context target <= T anchor and feature observability.

Model fitting is behind plain factories so all arithmetic, sampling, scoring and verdict rules are testable
without a model or a GPU. No hosted API calls are used.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np

from . import arm
from .cluster import bootstrap_indices, cluster_bootstrap
from .ladder import paired_cluster_bootstrap
from .triangle import Triangle, direct_features, direct_training_rows, target_ages

LEVELS = (50, 75, 90, 95)  # kept only for compatibility with shared reporting helpers
CONTEXT_CAP = 256
ARMS = (
    "none",
    "same_lob",
    "random",
    "same_lob_null",
    "random_null",
    "same_lob_shuffled",
    "random_shuffled",
)
MANDATORY_ABC_RESERVE = 5211802.45771684
MANDATORY_ABC_ROUNDED = 5211802
ABC_REL_TOLERANCE = 0.001  # 0.1% relative; maintainer-approved pre-outcome gate amendment 2026-12-16
FIDELITY_TOLERANCE_PP = 0.2  # absolute pp tolerance; maintainer-approved pre-outcome gate amendment 2026-12-17
RECORDED_CLOSER_RATE_PCT = 38.8
RECORDED_MEDIAN_ABS_ERROR_PCT = 162.6
BAR_CLOSER_GAIN_PP = 2.3
PAIRED_NOISE_FLOOR_PP = 2.3
DRAW_NOISE_FLOOR_PCT = 1.6
BOOTSTRAP_SEED = 20261214
BOOTSTRAP_RESAMPLES = 10_000
EXPECTED_UNITS = 464
EXPECTED_TRIANGLES = 257


class FleetContextError(ValueError):
    """The context arm cannot be constructed or scored without inventing or leaking data."""


def evaluation_year(tri: Triangle, anchor: int) -> int:
    """Calendar valuation year of cell (0, anchor) in a triangle whose origins are annual."""
    if not (0 <= int(anchor) < tri.n):
        raise FleetContextError(f"anchor {anchor} outside triangle n={tri.n}")
    return int(str(tri.origin[0])[:4]) + int(tri.ages[int(anchor)]) // 12


def _cell_year(tri: Triangle, origin: int, age: int) -> int:
    return int(str(tri.origin[int(origin)])[:4]) + int(tri.ages[int(age)]) // 12


def _context_rows_for_triangle(tri: Triangle, ceiling: int):
    """Context transitions for one triangle C clamped to target diagonal ceiling (calendar year deadline).

    Mirrors `direct_training_rows(C, range(2, max(3, ceiling)), target='delta', known_until=ceiling)` but
    also returns each row's target valuation year for the R5 audit.
    """
    ceiling = int(ceiling)
    anchors = list(range(2, max(3, ceiling)))
    X_rows, y_rows, target_years = [], [], []
    for k in anchors:
        gf = tri.global_factors(tri.known(k))
        for a in range(k + 1):
            age = k - a
            top = min(tri.n - 1 - a, ceiling - a)
            if top <= age:
                continue
            base = tri.values[a, age]
            if not (np.isfinite(base) and base > 0):
                continue
            end = tri.values[a, top]
            if not np.isfinite(end):
                continue
            row = direct_features(tri, a, k, gf, top)
            cl = float(np.exp(row[-1])) if np.isfinite(row[-1]) else 1.0
            if not (cl > 0):
                continue
            X_rows.append([float(v) for v in row])
            y_rows.append(float((end / base) / cl))
            target_years.append(_cell_year(tri, a, top))
    if not X_rows:
        width = len(direct_features(tri, 0, min(2, tri.n - 1), tri.global_factors(tri.known(min(2, tri.n - 1))), 1))
        return (np.empty((0, width), dtype=float),
                np.empty(0, dtype=float), np.empty(0, dtype=int))
    return np.asarray(X_rows, dtype=float), np.asarray(y_rows, dtype=float), np.asarray(target_years, dtype=int)


class ContextPool:
    """The usable `clrd` triangles, with per-anchor-year context pools cached on demand."""

    def __init__(self, sample, column: str = "IncurLoss"):
        self.entries = []
        meta = sample.index
        for i in range(len(meta)):
            try:
                tri = Triangle.load(sample.iloc[i], column=column).trim()
            except Exception:  # noqa: BLE001 -- non-proper containers are not context triangles
                continue
            lob = str(meta.iloc[i]["LOB"])
            self.entries.append({"index": int(i), "lob": lob, "triangle": tri})
        self._lob_by_index = {entry["index"]: entry["lob"] for entry in self.entries}
        self._cache: dict[int, dict] = {}

    @property
    def n_triangles(self) -> int:
        return len(self.entries)

    def rows_for_year(self, anchor_year: int) -> dict:
        anchor_year = int(anchor_year)
        if anchor_year in self._cache:
            return self._cache[anchor_year]
        Xs, ys, idxs, lobs, tyears = [], [], [], [], []
        for entry in self.entries:
            tri = entry["triangle"]
            oy = int(str(tri.origin[0])[:4])
            ceilings = [k for k in range(tri.n) if oy + int(tri.ages[k]) // 12 <= anchor_year]
            if not ceilings:
                continue
            ceiling = max(ceilings)
            if ceiling < 3:
                continue
            X, y, target_year = _context_rows_for_triangle(tri, ceiling)
            if len(y) == 0:
                continue
            if np.any(target_year > anchor_year):
                raise FleetContextError(
                    f"R2/R5 violation: context triangle #{entry['index']} target year "
                    f"{int(target_year.max())} > anchor year {anchor_year}"
                )
            Xs.append(X)
            ys.append(y)
            idxs.append(np.full(len(y), entry["index"], dtype=int))
            lobs.append(np.full(len(y), entry["lob"], dtype=object))
            tyears.append(target_year)
        if Xs:
            data = {
                "X": np.vstack(Xs),
                "y": np.concatenate(ys),
                "container_index": np.concatenate(idxs),
                "lob": np.concatenate(lobs),
                "target_year": np.concatenate(tyears),
                "pool_triangles": len({
                    int(x) for x in np.concatenate(idxs)
                }),
            }
        else:
            data = {
                "X": np.empty((0, 10), dtype=float), "y": np.empty(0, dtype=float),
                "container_index": np.empty(0, dtype=int), "lob": np.empty(0, dtype=object),
                "target_year": np.empty(0, dtype=int), "pool_triangles": 0,
            }
        self._cache[anchor_year] = data
        return data


def _unit_seed(unit: str) -> int:
    return int(hashlib.sha256(str(unit).encode()).hexdigest()[:8], 16)


def sample_context(pool: ContextPool, *, unit: str, t_index: int, t_lob: str,
                   anchor_year: int, cap: int = CONTEXT_CAP) -> dict:
    """Draw deterministic same-LOB and random context samples for one unit under R1/R2/R5."""
    pool_data = pool.rows_for_year(anchor_year)
    idx = pool_data["container_index"]
    keep = idx != int(t_index)  # R1
    same_mask = keep & (pool_data["lob"] == str(t_lob))
    random_mask = keep
    rng = np.random.default_rng(_unit_seed(unit))

    def draw(mask):
        eligible = np.flatnonzero(mask)
        if len(eligible) > int(cap):
            chosen = rng.choice(eligible, size=int(cap), replace=False)
        else:
            chosen = eligible
        X = pool_data["X"][chosen] if len(chosen) else np.empty((0, 10), dtype=float)
        y = pool_data["y"][chosen] if len(chosen) else np.empty(0, dtype=float)
        years = pool_data["target_year"][chosen] if len(chosen) else np.empty(0, dtype=int)
        if len(years) and int(years.max()) > int(anchor_year):
            raise FleetContextError(f"R2/R5 violation in sampled context for {unit}")
        return X, y, years, chosen

    X_same, y_same, years_same, chosen_same = draw(same_mask)
    X_rand, y_rand, years_rand, chosen_rand = draw(random_mask)
    # R4: shuffle context targets within each sampled context set (self rows handled by the caller).
    y_same_shuffled = y_same[rng.permutation(len(y_same))] if len(y_same) else y_same.copy()
    y_rand_shuffled = y_rand[rng.permutation(len(y_rand))] if len(y_rand) else y_rand.copy()
    return {
        "same_lob": {"X": X_same, "y": y_same, "y_shuffled": y_same_shuffled,
                     "target_year_max": int(years_same.max()) if len(years_same) else None,
                     "chosen_indices": chosen_same},
        "random": {"X": X_rand, "y": y_rand, "y_shuffled": y_rand_shuffled,
                   "target_year_max": int(years_rand.max()) if len(years_rand) else None,
                   "chosen_indices": chosen_rand},
        "audit": {
            "anchor_year": int(anchor_year),
            "pool_same_lob_rows": int(np.sum(same_mask)),
            "pool_random_rows": int(np.sum(random_mask)),
            "used_same_lob_rows": int(len(y_same)),
            "used_random_rows": int(len(y_rand)),
            "r1_excluded_container": int(t_index),
            "r5_target_year_max": max(
                [int(years_same.max()) if len(years_same) else -1,
                 int(years_rand.max()) if len(years_rand) else -1]
            ),
            "r5_ok": bool(
                (not len(years_same) or int(years_same.max()) <= int(anchor_year))
                and (not len(years_rand) or int(years_rand.max()) <= int(anchor_year))
            ),
        },
    }


def build_training_sets(X_self: np.ndarray, y_self: np.ndarray, ctx: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Assemble the seven arm training matrices for one unit."""
    Xs, ys, ys_sh = ctx["same_lob"]["X"], ctx["same_lob"]["y"], ctx["same_lob"]["y_shuffled"]
    Xr, yr, yr_sh = ctx["random"]["X"], ctx["random"]["y"], ctx["random"]["y_shuffled"]

    def concat(X_ctx, y_ctx):
        if len(y_ctx) == 0:
            return X_self.copy(), y_self.copy()
        return np.vstack([X_self, X_ctx]), np.concatenate([y_self, y_ctx])

    X_lob, y_lob = concat(Xs, ys)
    X_rnd, y_rnd = concat(Xr, yr)
    X_lob_sh, y_lob_sh = concat(Xs, ys_sh)
    X_rnd_sh, y_rnd_sh = concat(Xr, yr_sh)
    return {
        "none": (X_self.copy(), y_self.copy()),
        "same_lob": (X_lob, y_lob),
        "random": (X_rnd, y_rnd),
        "same_lob_null": (Xs.copy(), ys.copy()),
        "random_null": (Xr.copy(), yr.copy()),
        "same_lob_shuffled": (X_lob_sh, y_lob_sh),
        "random_shuffled": (X_rnd_sh, y_rnd_sh),
    }


def fit_arm_reserve(tri: Triangle, anchor: int, X: np.ndarray, y: np.ndarray,
                    model_factory) -> float:
    """Fit one arm and return its direct point reserve on the same cells."""
    if len(y) == 0:
        raise FleetContextError("no training rows for arm")
    model = model_factory()
    model.fit(X, y)
    out = arm.reserve_direct(model, tri, anchor, 0, np.random.default_rng(0),
                             target="delta", targets=target_ages(tri.n, "backtest"))
    return float(out["reserve"])


def unit_record(tri: Triangle, *, row: dict, pool: ContextPool, model_factory,
                device: str = "cpu") -> dict:
    """Build and fit all seven arms for one frozen unit; returns its record."""
    unit = str(row["unit"])
    anchor = int(row["anchor"])
    t_index = int(str(row["triangle"]).rsplit("#", 1)[1])
    # The frozen triangle name embeds the container index; map its LOB from clrd through the pool entries.
    lob_lookup = pool._lob_by_index
    if t_index not in lob_lookup:
        raise FleetContextError(f"{unit}: container #{t_index} is not a usable context triangle")
    t_lob = lob_lookup[t_index]
    anchor_year = evaluation_year(tri, anchor)
    self_X, self_y = direct_training_rows(tri, list(range(2, max(3, anchor))),
                                          target="delta", known_until=anchor)
    if len(self_y) == 0:
        raise FleetContextError(f"{unit}: no self training rows")
    ctx = sample_context(pool, unit=unit, t_index=t_index, t_lob=t_lob, anchor_year=anchor_year)
    sets = build_training_sets(self_X, self_y, ctx)
    arms = {}
    for arm_name, (X, y) in sets.items():
        try:
            reserve = fit_arm_reserve(tri, anchor, X, y, model_factory)
            arms[arm_name] = {"reserve": float(reserve), "n_train_rows": int(len(y))}
        except Exception as exc:  # noqa: BLE001
            arms[arm_name] = {"error": f"{type(exc).__name__}: {str(exc)[:240]}",
                              "n_train_rows": int(len(y))}
    actual = float(row["actual"])
    chainladder = float(row["chainladder"])
    return {
        "unit": unit, "triangle": str(row["triangle"]), "n": int(row["n"]),
        "anchor": anchor, "horizon": int(row["horizon"]), "actual": actual,
        "chainladder": chainladder, "self_rows": int(len(self_y)),
        "context": ctx["audit"], "arms": arms,
    }


def closer_than_cl(reserve, actual, chainladder) -> np.ndarray:
    reserve = np.asarray(reserve, dtype=float)
    actual = np.asarray(actual, dtype=float)
    chainladder = np.asarray(chainladder, dtype=float)
    return (np.abs(reserve - actual) < np.abs(chainladder - actual)).astype(float)


def abs_pct_error(reserve, actual) -> np.ndarray:
    reserve = np.asarray(reserve, dtype=float)
    actual = np.asarray(actual, dtype=float)
    return 100.0 * np.abs(reserve - actual) / np.maximum(np.abs(actual), 0.01)


def paired_cluster_median_bootstrap(differences, clusters, *, n_resamples: int = BOOTSTRAP_RESAMPLES,
                                    seed: int = BOOTSTRAP_SEED, alpha: float = 0.05) -> dict:
    """Triangle-cluster percentile bootstrap for the median of per-unit paired differences."""
    diff = np.asarray(differences, dtype=float)
    labels = np.asarray(clusters, dtype=object)
    if len(diff) != len(labels) or len(diff) == 0 or not np.isfinite(diff).all():
        raise FleetContextError("bad paired differences for median bootstrap")
    keys = sorted(set(labels.tolist()))
    k = len(keys)
    by_cluster = [diff[labels == key] for key in keys]
    indices = bootstrap_indices(k, int(n_resamples), int(seed))
    reps = np.empty(int(n_resamples), dtype=float)
    for b in range(int(n_resamples)):
        chunks = [by_cluster[int(i)] for i in indices[b]]
        reps[b] = float(np.median(np.concatenate(chunks)))
    lo, hi = np.percentile(reps, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return {
        "estimate_median": float(np.median(diff)),
        "n_units": int(len(diff)),
        "n_clusters": int(k),
        "n_resamples": int(n_resamples),
        "bootstrap_se": float(reps.std(ddof=1)),
        "cluster_ci_low": float(lo),
        "cluster_ci_high": float(hi),
    }


def _rate_summary(rate_result: dict) -> dict:
    return {
        "estimate_pct": 100.0 * float(rate_result["estimate"]),
        "binomial_ci95_pct": [100.0 * float(rate_result["binomial_ci_low"]),
                              100.0 * float(rate_result["binomial_ci_high"])],
        "cluster_ci95_pct": [100.0 * float(rate_result["cluster_ci_low"]),
                             100.0 * float(rate_result["cluster_ci_high"])],
        "design_effect": float(rate_result["design_effect"]),
        "icc": float(rate_result["icc"]),
    }


def metrics_from_records(rows: list[dict], *, resamples: int = BOOTSTRAP_RESAMPLES,
                         seed: int = BOOTSTRAP_SEED) -> dict:
    """Compute paired arm metrics, contrast intervals, guards and harness gate from unit records."""
    usable = []
    errors = []
    for row in rows:
        if not isinstance(row.get("arms"), dict):
            errors.append(row.get("unit", "?"))
            continue
        bad = [a for a in ARMS if "reserve" not in (row["arms"].get(a) or {})]
        if bad:
            errors.append(f"{row.get('unit','?')}: {bad}")
            continue
        usable.append(row)
    if errors:
        raise FleetContextError(f"{len(errors)} unit(s) missing arm reserves: {errors[:3]}")
    actual = np.asarray([float(r["actual"]) for r in usable], dtype=float)
    cl = np.asarray([float(r["chainladder"]) for r in usable], dtype=float)
    clusters = np.asarray([str(r["triangle"]) for r in usable], dtype=object)
    horizons = np.asarray([int(r["horizon"]) for r in usable], dtype=int)
    keys = sorted(set(clusters.tolist()))
    indices = bootstrap_indices(len(keys), int(resamples), int(seed))
    reserves = {a: np.asarray([float(r["arms"][a]["reserve"]) for r in usable], dtype=float)
                for a in ARMS}
    closer = {a: closer_than_cl(reserves[a], actual, cl) for a in ARMS}
    err = {a: abs_pct_error(reserves[a], actual) for a in ARMS}
    arm_stats = {}
    for a in ARMS:
        rate = cluster_bootstrap(closer[a], clusters, n_resamples=int(resamples),
                                 seed=int(seed), nominal=0.5, indices=indices)
        arm_stats[a] = {
            "closer_rate": _rate_summary(rate),
            "median_abs_error_pct": float(np.median(err[a])),
            "mean_abs_error_pct": float(np.mean(err[a])),
        }
    cl_err = abs_pct_error(cl, actual)

    def contrast(metrics_name: str, a: str, b: str) -> dict:
        vals_a = closer[a] if metrics_name == "closer" else err[a]
        vals_b = closer[b] if metrics_name == "closer" else err[b]
        d = vals_a - vals_b
        if metrics_name == "closer":
            boot = paired_cluster_bootstrap(d, clusters, n_resamples=int(resamples),
                                            seed=int(seed), indices=indices)
            return {
                "estimate_pp": 100.0 * float(boot["estimate"]),
                "bootstrap_se_pp": 100.0 * float(boot["bootstrap_se"]),
                "cluster_ci95_pp": [100.0 * float(boot["cluster_ci_low"]),
                                    100.0 * float(boot["cluster_ci_high"])],
                "n_units": int(len(d)), "n_clusters": len(keys),
            }
        med_boot = paired_cluster_median_bootstrap(d, clusters, n_resamples=int(resamples), seed=int(seed))
        return {
            "estimate_median_pp": med_boot["estimate_median"],
            "cluster_ci95_pp": [med_boot["cluster_ci_low"], med_boot["cluster_ci_high"]],
            "bootstrap_se_pp": med_boot["bootstrap_se"],
            "n_units": int(len(d)), "n_clusters": len(keys),
        }

    contrasts = {
        "closer_same_lob_minus_none": contrast("closer", "same_lob", "none"),
        "closer_random_minus_none": contrast("closer", "random", "none"),
        "closer_same_lob_minus_shuffled": contrast("closer", "same_lob", "same_lob_shuffled"),
        "closer_random_minus_shuffled": contrast("closer", "random", "random_shuffled"),
        "closer_same_lob_null_minus_none": contrast("closer", "same_lob_null", "none"),
        "closer_random_null_minus_none": contrast("closer", "random_null", "none"),
        "median_error_same_lob_minus_none": contrast("error", "same_lob", "none"),
        "median_error_random_minus_none": contrast("error", "random", "none"),
    }
    # Harness fidelity: in-run none arm must reproduce recorded direct arm to recorded 1-dp precision.
    observed_closer = round(arm_stats["none"]["closer_rate"]["estimate_pct"], 1)
    observed_median_err = round(arm_stats["none"]["median_abs_error_pct"], 1)
    observed_closer_raw = float(arm_stats["none"]["closer_rate"]["estimate_pct"])
    observed_median_raw = float(arm_stats["none"]["median_abs_error_pct"])
    fidelity = {
        "recorded_closer_rate_pct": RECORDED_CLOSER_RATE_PCT,
        "observed_closer_rate_pct": observed_closer_raw,
        "recorded_median_abs_error_pct": RECORDED_MEDIAN_ABS_ERROR_PCT,
        "observed_median_abs_error_pct": observed_median_raw,
        "observed_closer_rate_rounded_1dp": observed_closer,
        "observed_median_abs_error_rounded_1dp": observed_median_err,
        "tolerance_pp": FIDELITY_TOLERANCE_PP,
        "closer_difference_pp": float(abs(observed_closer_raw - RECORDED_CLOSER_RATE_PCT)),
        "median_error_difference_pp": float(abs(observed_median_raw - RECORDED_MEDIAN_ABS_ERROR_PCT)),
        "passed": bool(
            abs(observed_closer_raw - RECORDED_CLOSER_RATE_PCT) <= FIDELITY_TOLERANCE_PP
            and abs(observed_median_raw - RECORDED_MEDIAN_ABS_ERROR_PCT) <= FIDELITY_TOLERANCE_PP
        ),
    }
    horizon_breakdown = {}
    for h in sorted(set(horizons.tolist())):
        mask = horizons == h
        horizon_breakdown[str(int(h))] = {
            "n_units": int(mask.sum()),
            "arms": {
                a: {
                    "closer_rate_pct": 100.0 * float(np.mean(closer[a][mask])),
                    "median_abs_error_pct": float(np.median(err[a][mask])),
                    "mean_abs_error_pct": float(np.mean(err[a][mask])),
                }
                for a in ARMS
            },
        }
    guard = {
        "null_same_lob_beats_self": bool(arm_stats["same_lob_null"]["closer_rate"]["estimate_pct"]
                                         > arm_stats["none"]["closer_rate"]["estimate_pct"]),
        "null_random_beats_self": bool(arm_stats["random_null"]["closer_rate"]["estimate_pct"]
                                       > arm_stats["none"]["closer_rate"]["estimate_pct"]),
    }
    guard["guard_broken"] = bool(guard["null_same_lob_beats_self"] or guard["null_random_beats_self"])
    return {
        "n_units": len(usable),
        "n_clusters": len(keys),
        "chainladder_mean_abs_error_pct": float(np.mean(cl_err)),
        "arms": arm_stats,
        "contrasts": contrasts,
        "harness_fidelity": fidelity,
        "horizon_breakdown": horizon_breakdown,
        "guard": guard,
    }


def decide_verdict(metrics: dict) -> dict:
    """Apply the approved #10 bar/falsifier; no threshold is chosen here."""
    arm_stats = metrics["arms"]
    contrasts = metrics["contrasts"]
    c = contrasts["closer_same_lob_minus_none"]
    cl_gain = float(c["estimate_pp"])
    cl_ci_low = float(c["cluster_ci95_pp"][0])
    med = contrasts["median_error_same_lob_minus_none"]
    med_ci_high = float(med["cluster_ci95_pp"][1])
    placebos = contrasts["closer_same_lob_minus_shuffled"]
    placebo_ci_low = float(placebos["cluster_ci95_pp"][0])
    random_placebo = contrasts["closer_random_minus_shuffled"]
    same_lob_mean_err = float(arm_stats["same_lob"]["mean_abs_error_pct"])
    cl_mean_err = float(metrics["chainladder_mean_abs_error_pct"])
    guard = metrics["guard"]
    fidelity = metrics["harness_fidelity"]
    bar_checks = {
        "closer_gain_gt_2_3pp": bool(cl_gain > BAR_CLOSER_GAIN_PP),
        "closer_gain_ci_above_zero": bool(cl_ci_low > 0.0),
        "median_error_ci_below_zero": bool(med_ci_high < 0.0),
        "mean_error_no_worse_than_cl": bool(same_lob_mean_err <= cl_mean_err),
        "real_gain_beats_shuffled_placebo": bool(placebo_ci_low > 0.0),
        "guard_and_placebo_audit_ok": bool(not guard["guard_broken"]),
        "harness_fidelity": bool(fidelity["passed"]),
    }
    bar_met = bool(all(bar_checks.values()))
    falsifier_checks = {
        "closer_gain_le_2_3pp": bool(cl_gain <= BAR_CLOSER_GAIN_PP),
        "closer_gain_ci_includes_zero": bool(cl_ci_low <= 0.0),
        "mean_error_worse_than_cl": bool(same_lob_mean_err > cl_mean_err),
        "r3_guard_broken": bool(guard["guard_broken"]),
        "same_lob_placebo_matches_or_exceeds": bool(placebo_ci_low <= 0.0),
    }
    falsifier_hit = bool(any(falsifier_checks.values()))
    if falsifier_hit:
        verdict, decision = "REFUTED", "No-go"
    elif bar_met:
        verdict, decision = "CONFIRMED", "Go"
    else:
        verdict, decision = "UNRESOLVED", "Inconclusive"
    return {
        "bar_checks": bar_checks,
        "bar_met": bar_met,
        "falsifier_checks": falsifier_checks,
        "falsifier_hit": falsifier_hit,
        "primary_closer_gain_pp": cl_gain,
        "primary_closer_gain_ci95_pp": c["cluster_ci95_pp"],
        "random_closer_gain_pp": contrasts["closer_random_minus_none"]["estimate_pp"],
        "random_closer_gain_ci95_pp": contrasts["closer_random_minus_none"]["cluster_ci95_pp"],
        "random_placebo_ci95_pp": random_placebo["cluster_ci95_pp"],
        "verdict": verdict,
        "decision": decision,
    }
