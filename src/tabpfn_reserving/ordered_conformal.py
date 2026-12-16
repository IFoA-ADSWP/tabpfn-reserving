"""P3 (#45): ordered / cluster-blocked conformal recalibration of recorded reserve intervals.

Arithmetic only: no model fit, API call, or GPU. The frozen 464-unit / 257-triangle fleet already carries
the recorded 300-draw empirical intervals at 50/75/90/95. This module:

1. validates the frozen interval records;
2. makes a deterministic triangle-cluster-blocked calibration/evaluation split (seed 20261216);
3. fits signed normalised exceedance-score conformal quantiles separately by horizon (1/2/3) and level,
   and applies the finite-sample split-conformal adjustment to the held-out evaluation triangles;
4. runs a within-horizon permutation placebo with identical quantiles (seed 20261217);
5. computes held-out coverage/gap, tail misses, width caps and triangle-cluster bootstrap intervals;
6. applies the pre-registered bar/falsifier from ``docs/preregistration-ordered-conformal.md``.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np

from .cluster import bootstrap_indices, cluster_bootstrap

LEVELS = (50, 75, 90, 95)
HORIZONS = (1, 2, 3)
SPLIT_SEED = 20261216
CALIBRATION_TRIANGLES = 128
PLACEBO_SEED = 20261217
PLACEBO_RESAMPLES = 1000
BOOTSTRAP_SEED = 20261214
BOOTSTRAP_RESAMPLES = 10_000

# Recorded coverage-matched widening scales from results/fleet/CALIBRATION.md (#21), used unchanged as
# the pre-stated evaluation width cap: (s_lo, s_hi) per nominal level.
WIDENING_SCALES = {
    50: (0.52, 2.32),
    75: (0.71, 1.97),
    90: (0.92, 2.38),
    95: (0.94, 2.68),
}
RECORDED_WIDENING_GAP_PCT = 4.3
RECORDED_PLACEBO_GAP_PCT = 5.5
BAR_GAP_PCT = 4.3
PERM_ALPHA = 0.05
PAIRED_NOISE_FLOOR_PP = 2.3

EXPECTED_UNITS = 464
EXPECTED_TRIANGLES = 257
EXPECTED_HORIZONS = {1: 177, 2: 148, 3: 139}
EXPECTED_CLUSTER_SIZES = {1: 115, 2: 77, 3: 65}
EXPECTED_CAL_UNITS = 228
EXPECTED_EVAL_UNITS = 236
EXPECTED_CAL_HORIZONS = {1: 88, 2: 76, 3: 64}
EXPECTED_EVAL_HORIZONS = {1: 89, 2: 72, 3: 75}
EXPECTED_CAL_HASH = "a8988dbf6f8bd437"
EXPECTED_EVAL_HASH = "1deff22dda07bb2a"


class ConformalError(ValueError):
    """The recorded intervals or the calibration split cannot support the pre-registered analysis."""


def _cluster_sizes(triangles) -> dict[int, int]:
    counts: dict[str, int] = {}
    for tri in triangles:
        counts[str(tri)] = counts.get(str(tri), 0) + 1
    sizes: dict[int, int] = {}
    for n in counts.values():
        sizes[n] = sizes.get(n, 0) + 1
    return dict(sorted(sizes.items()))


def unit_set_hash(rows) -> str:
    ids = sorted(str(r["unit"]) for r in rows)
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()[:16]


def validate_intervals(rows) -> dict:
    """Validate the frozen coverage rows before any score or bound is computed."""
    if len(rows) != EXPECTED_UNITS:
        raise ConformalError(f"expected {EXPECTED_UNITS} units, got {len(rows)}")
    units = [str(r["unit"]) for r in rows]
    if len(set(units)) != len(units):
        raise ConformalError("duplicate unit ids in coverage rows")
    horizons = {h: 0 for h in HORIZONS}
    triangles = []
    for row in rows:
        unit = str(row.get("unit", "?"))
        try:
            h = int(row["horizon"])
            actual = float(row["actual"])
        except Exception as exc:  # noqa: BLE001
            raise ConformalError(f"unit {unit!r}: malformed horizon/actual: {exc}") from exc
        if h not in horizons:
            raise ConformalError(f"unit {unit!r}: horizon {h} outside {HORIZONS}")
        if not np.isfinite(actual):
            raise ConformalError(f"unit {unit!r}: non-finite actual")
        horizons[h] += 1
        triangles.append(str(row["triangle"]))
        for p in LEVELS:
            try:
                lo = float(row[f"lo_{p}"])
                hi = float(row[f"hi_{p}"])
            except Exception as exc:  # noqa: BLE001
                raise ConformalError(f"unit {unit!r}: missing/invalid bounds at {p}%: {exc}") from exc
            if not (np.isfinite(lo) and np.isfinite(hi)):
                raise ConformalError(f"unit {unit!r}: non-finite bounds at {p}%")
            if lo > hi:
                raise ConformalError(f"unit {unit!r}: lo_{p} > hi_{p}")
            if not (hi - lo > 0):
                raise ConformalError(f"unit {unit!r}: non-positive interval width at {p}%")
            if bool(row[f"covered_{p}"]) != bool(lo <= actual <= hi):
                raise ConformalError(f"unit {unit!r}: stored covered_{p} contradicts bounds")
    if horizons != EXPECTED_HORIZONS:
        raise ConformalError(f"horizon counts {horizons} != expected {EXPECTED_HORIZONS}")
    n_triangles = len(set(triangles))
    if n_triangles != EXPECTED_TRIANGLES:
        raise ConformalError(f"triangle count {n_triangles} != expected {EXPECTED_TRIANGLES}")
    sizes = _cluster_sizes(triangles)
    if sizes != EXPECTED_CLUSTER_SIZES:
        raise ConformalError(f"cluster sizes {sizes} != expected {EXPECTED_CLUSTER_SIZES}")
    return {
        "n_units": len(rows),
        "n_triangles": n_triangles,
        "cluster_sizes": sizes,
        "horizons": horizons,
    }


def split_triangles(rows, seed: int = SPLIT_SEED, n_cal_triangles: int = CALIBRATION_TRIANGLES) -> dict:
    """Deterministic whole-triangle calibration/evaluation split."""
    triangles = sorted({str(r["triangle"]) for r in rows})
    if n_cal_triangles <= 0 or n_cal_triangles >= len(triangles):
        raise ConformalError("calibration split must leave triangles on both sides")
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(len(triangles))
    calibration = {triangles[int(i)] for i in perm[:n_cal_triangles]}
    evaluation = set(triangles) - calibration
    cal_rows = [r for r in rows if str(r["triangle"]) in calibration]
    eval_rows = [r for r in rows if str(r["triangle"]) in evaluation]
    return {
        "calibration_rows": cal_rows,
        "evaluation_rows": eval_rows,
        "calibration_triangles": sorted(calibration),
        "evaluation_triangles": sorted(evaluation),
        "info": {
            "seed": int(seed),
            "calibration_triangles": len(calibration),
            "evaluation_triangles": len(evaluation),
            "calibration_units": len(cal_rows),
            "evaluation_units": len(eval_rows),
            "calibration_horizons": {h: sum(1 for r in cal_rows if int(r["horizon"]) == h) for h in HORIZONS},
            "evaluation_horizons": {h: sum(1 for r in eval_rows if int(r["horizon"]) == h) for h in HORIZONS},
            "calibration_unit_hash": unit_set_hash(cal_rows),
            "evaluation_unit_hash": unit_set_hash(eval_rows),
        },
    }


def _arrays_for_rows(rows, levels=LEVELS) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for h in HORIZONS:
        sub = [r for r in rows if int(r["horizon"]) == h]
        if not sub:
            continue
        out[h] = {
            "units": [str(r["unit"]) for r in sub],
            "triangles": [str(r["triangle"]) for r in sub],
            "actual": np.asarray([float(r["actual"]) for r in sub], dtype=float),
            "levels": {
                int(p): {
                    "lo": np.asarray([float(r[f"lo_{p}"]) for r in sub], dtype=float),
                    "hi": np.asarray([float(r[f"hi_{p}"]) for r in sub], dtype=float),
                    "width": np.asarray([float(r[f"hi_{p}"]) - float(r[f"lo_{p}"]) for r in sub], dtype=float),
                }
                for p in levels
            },
        }
    return out


def fit_quantiles(rows, levels=LEVELS, actual_override: dict[int, np.ndarray] | None = None) -> dict:
    """Fit split-conformal signed-score quantiles by horizon and nominal level."""
    arrays = _arrays_for_rows(rows, levels)
    out: dict[tuple[int, int], dict] = {}
    for h, data in arrays.items():
        y = data["actual"] if actual_override is None else np.asarray(actual_override[h], dtype=float)
        if y.shape != data["actual"].shape:
            raise ConformalError(f"horizon {h}: override actual shape {y.shape} != {data['actual'].shape}")
        n = int(len(y))
        for p in levels:
            lv = data["levels"][p]
            lo, hi, width = lv["lo"], lv["hi"], lv["width"]
            tau = (1.0 - float(p) / 100.0) / 2.0
            k = int(math.ceil((n + 1) * (1.0 - tau)))
            if k > n:
                raise ConformalError(
                    f"horizon {h}, level {p}%: conformal index k={k} exceeds calibration n={n}"
                )
            upper_scores = (y - hi) / width
            lower_scores = (lo - y) / width
            q_upper = float(np.sort(upper_scores)[k - 1])
            q_lower = float(np.sort(lower_scores)[k - 1])
            if not (np.isfinite(q_upper) and np.isfinite(q_lower)):
                raise ConformalError(f"horizon {h}, level {p}%: non-finite conformal quantile")
            out[(int(h), int(p))] = {
                "horizon": int(h),
                "level": int(p),
                "n_calibration": n,
                "tail_target": float(tau),
                "k": k,
                "q_upper": q_upper,
                "q_lower": q_lower,
            }
    return out


def apply_quantiles(eval_arrays: dict[int, dict], quantiles: dict, levels=LEVELS) -> dict[int, dict]:
    """Apply fitted quantiles to evaluation arrays; return calibrated bounds/coverage arrays."""
    out: dict[int, dict] = {}
    for h, data in eval_arrays.items():
        rec: dict[int, dict] = {}
        y = data["actual"]
        for p in levels:
            lv = data["levels"][p]
            q = quantiles[(int(h), int(p))]
            width = lv["width"]
            cal_hi = lv["hi"] + q["q_upper"] * width
            cal_lo = lv["lo"] - q["q_lower"] * width
            finite = np.isfinite(cal_lo) & np.isfinite(cal_hi)
            ordered = cal_lo < cal_hi
            invalid = ~(finite & ordered)
            covered = finite & ordered & (cal_lo <= y) & (y <= cal_hi)
            rec[p] = {
                "lo": cal_lo,
                "hi": cal_hi,
                "covered": covered,
                "invalid": invalid,
                "upper_miss": finite & ordered & (y > cal_hi),
                "lower_miss": finite & ordered & (y < cal_lo),
                "width": cal_hi - cal_lo,
            }
        out[int(h)] = rec
    return out


def _pre_bounds(eval_arrays: dict[int, dict], levels=LEVELS) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for h, data in eval_arrays.items():
        rec: dict[int, dict] = {}
        y = data["actual"]
        for p in levels:
            lv = data["levels"][p]
            rec[p] = {
                "lo": lv["lo"],
                "hi": lv["hi"],
                "covered": (lv["lo"] <= y) & (y <= lv["hi"]),
                "invalid": np.zeros(len(y), dtype=bool),
                "upper_miss": y > lv["hi"],
                "lower_miss": y < lv["lo"],
                "width": lv["width"],
            }
        out[int(h)] = rec
    return out


def summarize_bounds(eval_arrays: dict[int, dict], bounds: dict[int, dict], levels=LEVELS) -> dict:
    """Overall and horizon-stratified coverage, absolute gaps and 95% tail misses."""
    all_y = np.concatenate([eval_arrays[h]["actual"] for h in sorted(eval_arrays)])
    all_parts = {p: [] for p in levels}
    for h in sorted(eval_arrays):
        for p in levels:
            all_parts[p].append(bounds[h][p]["covered"])
    per_level = {}
    for p in levels:
        covered = np.concatenate(all_parts[p])
        cov_pct = 100.0 * float(np.mean(covered))
        hi95 = np.concatenate([bounds[h][95]["hi"] for h in sorted(bounds)])
        lo95 = np.concatenate([bounds[h][95]["lo"] for h in sorted(bounds)])
        per_level[str(p)] = {
            "coverage_pct": cov_pct,
            "abs_gap_pct": abs(cov_pct - float(p)),
        }
    gap_pct = float(np.mean([per_level[str(p)]["abs_gap_pct"] for p in levels]))
    by_horizon = {}
    for h in sorted(eval_arrays):
        h_cov = {}
        for p in levels:
            c = 100.0 * float(np.mean(bounds[h][p]["covered"]))
            h_cov[str(p)] = {"coverage_pct": c, "abs_gap_pct": abs(c - float(p))}
        by_horizon[str(h)] = {
            "n_units": int(len(eval_arrays[h]["actual"])),
            "coverage": h_cov,
            "gap_pct": float(np.mean([h_cov[str(p)]["abs_gap_pct"] for p in levels])),
        }
    # 95% central-interval tail misses over all evaluation units
    y95 = all_y
    b95 = bounds
    hi95 = np.concatenate([b95[h][95]["hi"] for h in sorted(b95)])
    lo95 = np.concatenate([b95[h][95]["lo"] for h in sorted(b95)])
    tail95 = {
        "upper_miss_pct": 100.0 * float(np.mean(y95 > hi95)),
        "lower_miss_pct": 100.0 * float(np.mean(y95 < lo95)),
        "nominal_each_tail_pct": 2.5,
    }
    invalid_count = int(sum(int(np.sum(bounds[h][p]["invalid"])) for h in bounds for p in levels))
    return {
        "n_units": int(len(all_y)),
        "coverage": per_level,
        "gap_pct": gap_pct,
        "horizons": by_horizon,
        "tail_miss_95": tail95,
        "invalid_interval_count": invalid_count,
    }


def widening_width_cap(eval_arrays: dict[int, dict], levels=LEVELS) -> dict[str, dict]:
    """Median width of the recorded coverage-matched widening on the same evaluation units."""
    out = {}
    for p in levels:
        s_lo, s_hi = WIDENING_SCALES[p]
        vals = []
        pre_vals = []
        for h in sorted(eval_arrays):
            lv = eval_arrays[h]["levels"][p]
            vals.append(s_hi * lv["hi"] - s_lo * lv["lo"])
            pre_vals.append(lv["width"])
        cap = float(np.median(np.concatenate(vals)))
        pre = float(np.median(np.concatenate(pre_vals)))
        out[str(p)] = {"widening_median_width": cap, "pre_median_width": pre,
                       "widening_scales": {"s_lo": s_lo, "s_hi": s_hi}}
    return out


def placebo_distribution(
    cal_rows,
    eval_arrays: dict[int, dict],
    *,
    n_permutations: int = PLACEBO_RESAMPLES,
    seed: int = PLACEBO_SEED,
    levels=LEVELS,
) -> dict:
    """Within-horizon permutation placebo: same conformal procedure on shuffled calibration outcomes."""
    cal_arrays = _arrays_for_rows(cal_rows, levels)
    rng = np.random.default_rng(int(seed))
    gaps = np.empty(int(n_permutations), dtype=float)
    for b in range(int(n_permutations)):
        override = {}
        for h in sorted(cal_arrays):
            override[h] = rng.permutation(cal_arrays[h]["actual"])
        q = fit_quantiles(cal_rows, levels=levels, actual_override=override)
        bounds = apply_quantiles(eval_arrays, q, levels)
        summary = summarize_bounds(eval_arrays, bounds, levels)
        gaps[b] = summary["gap_pct"]
    return {
        "seed": int(seed),
        "n_permutations": int(n_permutations),
        "gaps_pct": gaps,
        "mean_gap_pct": float(np.mean(gaps)),
        "median_gap_pct": float(np.median(gaps)),
        "p05_gap_pct": float(np.percentile(gaps, 5)),
        "min_gap_pct": float(np.min(gaps)),
        "max_gap_pct": float(np.max(gaps)),
    }


def _flatten_eval(eval_arrays: dict[int, dict], bounds: dict[int, dict], levels=LEVELS):
    units, triangles, horizons, actual = [], [], [], []
    covered = {p: [] for p in levels}
    for h in sorted(eval_arrays):
        data = eval_arrays[h]
        n = len(data["actual"])
        units.extend(data["units"])
        triangles.extend(data["triangles"])
        horizons.extend([h] * n)
        actual.append(data["actual"])
        for p in levels:
            covered[p].append(np.asarray(bounds[h][p]["covered"], dtype=float))
    return {
        "units": units,
        "triangles": np.asarray(triangles, dtype=object),
        "horizons": np.asarray(horizons, dtype=int),
        "actual": np.concatenate(actual),
        "covered": {p: np.concatenate(covered[p]) for p in levels},
    }


def bootstrap_analysis(eval_arrays, pre_bounds, post_bounds, *,
                       resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED,
                       levels=LEVELS) -> dict:
    """Triangle-cluster bootstrap CIs for coverage, and paired gap difference."""
    pre_flat = _flatten_eval(eval_arrays, pre_bounds, levels)
    post_flat = _flatten_eval(eval_arrays, post_bounds, levels)
    clusters = pre_flat["triangles"]
    keys = sorted(set(clusters.tolist()))
    k = len(keys)
    indices = bootstrap_indices(k, int(resamples), int(seed))
    codes_map = {key: i for i, key in enumerate(keys)}
    codes = np.array([codes_map[str(x)] for x in clusters], dtype=int)
    counts = np.bincount(codes, minlength=k).astype(float)
    rep_counts = counts[indices].sum(axis=1)

    coverage = {"pre": {}, "post": {}}
    delta = {}
    for arm, flat in (("pre", pre_flat), ("post", post_flat)):
        for p in levels:
            res = cluster_bootstrap(
                flat["covered"][p], clusters, n_resamples=int(resamples), seed=int(seed),
                nominal=float(p) / 100.0, indices=indices,
            )
            coverage[arm][str(p)] = {
                "estimate_pct": 100.0 * float(res["estimate"]),
                "binomial_ci95_pct": [100.0 * float(res["binomial_ci_low"]),
                                       100.0 * float(res["binomial_ci_high"])],
                "cluster_ci95_pct": [100.0 * float(res["cluster_ci_low"]),
                                     100.0 * float(res["cluster_ci_high"])],
                "design_effect": float(res["design_effect"]),
                "icc": float(res["icc"]),
            }
    # Paired coverage delta and gap-difference cluster bootstrap using the same triangle draws.
    for p in levels:
        diff = post_flat["covered"][p] - pre_flat["covered"][p]
        sums = np.bincount(codes, weights=diff, minlength=k).astype(float)
        reps = sums[indices].sum(axis=1) / rep_counts
        lo, hi = np.percentile(100.0 * reps, [2.5, 97.5])
        delta[str(p)] = {
            "estimate_pp": 100.0 * float(np.mean(diff)),
            "cluster_ci95_pp": [float(lo), float(hi)],
        }
    # Gap replicates from the per-level coverage replicates, sharing the triangle draws.
    def gap_replicates(flat):
        out = []
        for p in levels:
            sums = np.bincount(codes, weights=flat["covered"][p], minlength=k).astype(float)
            reps = 100.0 * sums[indices].sum(axis=1) / rep_counts
            out.append(np.abs(reps - float(p)))
        return np.mean(out, axis=0)
    gap_pre_reps = gap_replicates(pre_flat)
    gap_post_reps = gap_replicates(post_flat)
    diff_reps = gap_post_reps - gap_pre_reps
    point_pre = float(np.mean([abs(100.0 * float(np.mean(pre_flat["covered"][p])) - p) for p in levels]))
    point_post = float(np.mean([abs(100.0 * float(np.mean(post_flat["covered"][p])) - p) for p in levels]))
    lo, hi = np.percentile(diff_reps, [2.5, 97.5])
    gap_diff = {
        "pre_gap_pct": point_pre,
        "post_gap_pct": point_post,
        "difference_post_minus_pre_pct": point_post - point_pre,
        "bootstrap_se_pct": float(diff_reps.std(ddof=1)),
        "cluster_ci95_pct": [float(lo), float(hi)],
        "paired_noise_floor_pp": PAIRED_NOISE_FLOOR_PP,
    }
    return {
        "n_clusters": k,
        "n_resamples": int(resamples),
        "seed": int(seed),
        "coverage": coverage,
        "coverage_delta_post_minus_pre": delta,
        "gap_difference_post_minus_pre": gap_diff,
    }


def verdict_from_result(pre_summary: dict, post_summary: dict, placebo: dict,
                        width_cap: dict, post_width_medians: dict) -> dict:
    """Apply the pre-registered P3 bar/falsifier; no ad-hoc threshold is introduced here."""
    observed_gap = float(post_summary["gap_pct"])
    permutation_p = float((1 + np.sum(placebo["gaps_pct"] <= observed_gap)) /
                          (len(placebo["gaps_pct"]) + 1))
    pre_cov = pre_summary["coverage"]
    post_cov = post_summary["coverage"]
    level_90_95_improve = bool(
        post_cov["90"]["abs_gap_pct"] < pre_cov["90"]["abs_gap_pct"]
        and post_cov["95"]["abs_gap_pct"] < pre_cov["95"]["abs_gap_pct"]
    )
    no_horizon_worsened = bool(all(
        post_summary["horizons"][str(h)]["gap_pct"] <= pre_summary["horizons"][str(h)]["gap_pct"]
        for h in HORIZONS
    ))
    horizon3_improves = bool(
        post_summary["horizons"]["3"]["coverage"]["90"]["abs_gap_pct"]
        < pre_summary["horizons"]["3"]["coverage"]["90"]["abs_gap_pct"]
        and post_summary["horizons"]["3"]["coverage"]["95"]["abs_gap_pct"]
        < pre_summary["horizons"]["3"]["coverage"]["95"]["abs_gap_pct"]
    )
    width_cap_ok = bool(all(
        float(post_width_medians[str(p)]) <= float(width_cap[str(p)]["widening_median_width"])
        for p in LEVELS
    ))
    all_bounds_valid = bool(int(post_summary["invalid_interval_count"]) == 0)
    bar_checks = {
        "gap_lt_recorded_widening_4_3": bool(observed_gap < BAR_GAP_PCT),
        "permutation_p_lt_0_05": bool(permutation_p < PERM_ALPHA),
        "levels_90_95_both_improve": level_90_95_improve,
        "no_horizon_mean_gap_worsened": no_horizon_worsened,
        "horizon3_90_95_both_improve": horizon3_improves,
        "width_cap_all_levels": width_cap_ok,
        "all_bounds_valid": all_bounds_valid,
    }
    bar_met = bool(all(bar_checks.values()))
    falsifier_checks = {
        "gap_ge_recorded_placebo_5_5": bool(observed_gap >= RECORDED_PLACEBO_GAP_PCT),
        "permutation_p_ge_0_05": bool(permutation_p >= PERM_ALPHA),
        "width_cap_or_validity_failed": bool((not width_cap_ok) or (not all_bounds_valid)),
    }
    falsifier_hit = bool(any(falsifier_checks.values()))
    if falsifier_hit:
        verdict, decision = "REFUTED", "No-go"
    elif bar_met:
        verdict, decision = "CONFIRMED", "Go"
    else:
        verdict, decision = "UNRESOLVED", "Inconclusive"
    return {
        "observed_gap_pct": observed_gap,
        "permutation_p": permutation_p,
        "bar_checks": bar_checks,
        "bar_met": bar_met,
        "falsifier_checks": falsifier_checks,
        "falsifier_hit": falsifier_hit,
        "verdict": verdict,
        "decision": decision,
    }
