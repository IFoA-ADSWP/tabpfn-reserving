"""Triangle-cluster inference for the fleet units (#32).

The 464 fleet evaluations are not independent: up to three anchor/horizon units come from the same loss
triangle, so the 464 units cluster into 257 triangles. This module treats the triangle as the resampling
unit -- draw triangles with replacement, keep all units belonging to a sampled triangle, and recompute a
rate -- and provides the primitives for reproducing the recorded point estimates from the per-unit fields
instead of from derived aggregates.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
from typing import Iterable, Sequence

import numpy as np

LEVELS = (50, 75, 90, 95)
DEFAULT_SEED = 20261214
DEFAULT_RESAMPLES = 10_000
Z95 = 1.96

COHORT_BAR = {
    "n_units": 464,
    "n_triangles": 257,
    "cluster_sizes": {1: 115, 2: 77, 3: 65},
}

EXPECTED_POINT_ESTIMATES = {
    "coverage_pct": {50: 39.2, 75: 59.9, 90: 78.0, 95: 84.7},
    "closer_than_chainladder_pct": 38.8,
    "median_abs_error_direct_pct": 162.6,
    "median_abs_error_chainladder_pct": 121.3,
}


class CohortError(ValueError):
    """The frozen cohort is not the one this inference is allowed to run on."""


class ReproductionError(RuntimeError):
    """The recorded point estimates did not reproduce from the primitives."""


def sha256_16(path: pathlib.Path) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()[:16]


def load_jsonl(path: pathlib.Path) -> list[dict]:
    return [json.loads(line) for line in pathlib.Path(path).read_text().splitlines() if line.strip()]


def canonical_cohort_sha256_16(rows: Sequence[dict]) -> str:
    """Order-independent hash of the per-unit primitives that define the frozen cohort."""
    fields = ["unit", "triangle", "n", "anchor", "horizon", "actual", "point", "chainladder", "draws"]
    fields += [f"{bound}_{lv}" for lv in LEVELS for bound in ("lo", "hi")]
    records = sorted(
        ([row[field] for field in fields] for row in rows),
        key=lambda record: str(record[0]),
    )
    payload = json.dumps(records, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def cluster_sizes(clusters: Iterable[str]) -> dict[int, int]:
    counts: dict[str, int] = {}
    for cluster in clusters:
        counts[str(cluster)] = counts.get(str(cluster), 0) + 1
    sizes: dict[int, int] = {}
    for count in counts.values():
        sizes[count] = sizes.get(count, 0) + 1
    return dict(sorted(sizes.items()))


def _close(a: float, b: float) -> bool:
    return bool(np.isclose(float(a), float(b), rtol=1e-12, atol=1e-9))


def validate_cohort(
    coverage_rows: Sequence[dict],
    fleet_rows: Sequence[dict],
    expected: dict | None = None,
) -> dict:
    """Enforce the frozen-cohort invariants before any inference runs.

    The two committed files must describe the same 464 units, the per-unit coverage bounds must agree with
    their stored flags, and every unit must carry the primitives the reproduction uses (`actual`, `direct`,
    `chainladder`). A source missing or contradicting those primitives stops the run instead of being
    silently trusted.
    """
    expected = COHORT_BAR if expected is None else expected
    required_cov = ["unit", "triangle", "n", "anchor", "horizon", "actual", "point", "chainladder", "draws"]
    required_cov += [f"{bound}_{lv}" for lv in LEVELS for bound in ("lo", "hi", "covered")]
    required_fleet = ["unit", "triangle", "anchor", "actual", "direct", "chainladder"]

    cov_by_unit: dict[str, dict] = {}
    for row in coverage_rows:
        missing = [field for field in required_cov if field not in row]
        if missing:
            raise CohortError(f"coverage row {row.get('unit', '?')!r} lacks fields {missing}")
        if row["unit"] in cov_by_unit:
            raise CohortError(f"duplicate coverage unit {row['unit']!r}")
        cov_by_unit[row["unit"]] = row

    fleet_by_unit: dict[str, dict] = {}
    for row in fleet_rows:
        missing = [field for field in required_fleet if field not in row]
        if missing:
            raise CohortError(f"fleet row {row.get('unit', '?')!r} lacks primitives {missing}")
        if row["unit"] in fleet_by_unit:
            raise CohortError(f"duplicate fleet unit {row['unit']!r}")
        fleet_by_unit[row["unit"]] = row

    if set(cov_by_unit) != set(fleet_by_unit):
        only_cov = sorted(set(cov_by_unit) - set(fleet_by_unit))[:3]
        only_fleet = sorted(set(fleet_by_unit) - set(cov_by_unit))[:3]
        raise CohortError(
            "coverage and fleet files describe different unit cohorts: "
            f"coverage-only {only_cov}, fleet-only {only_fleet}"
        )

    for unit, row in cov_by_unit.items():
        other = fleet_by_unit[unit]
        if row["triangle"] != other["triangle"]:
            raise CohortError(f"unit {unit!r} has conflicting triangles")
        for field in ("actual", "chainladder"):
            if not _close(row[field], other[field]):
                raise CohortError(f"unit {unit!r} disagrees on {field}: {row[field]} vs {other[field]}")
        if not _close(row["point"], other["direct"]):
            raise CohortError(
                f"coverage point {row['point']} is not the fleet direct primitive {other['direct']} "
                f"for {unit!r}"
            )
        if not all(np.isfinite(float(other[k])) for k in ("actual", "direct", "chainladder")):
            raise CohortError(f"unit {unit!r} has a non-finite primitive")
        if float(other["actual"]) == 0:
            raise CohortError(f"unit {unit!r} has zero actual future")
        for lv in LEVELS:
            lo, hi = float(row[f"lo_{lv}"]), float(row[f"hi_{lv}"])
            if not (np.isfinite(lo) and np.isfinite(hi)) or lo > hi:
                raise CohortError(f"unit {unit!r} has invalid bounds at {lv}%: [{lo}, {hi}]")
            recomputed = lo <= float(row["actual"]) <= hi
            if bool(row[f"covered_{lv}"]) != recomputed:
                raise CohortError(
                    f"unit {unit!r} stored covered_{lv}={row[f'covered_{lv}']} contradicts "
                    f"actual={row['actual']} inside [{lo}, {hi}]"
                )

    triangles = [row["triangle"] for row in coverage_rows]
    n_triangles = len(set(triangles))
    sizes = cluster_sizes(triangles)
    if len(coverage_rows) != expected["n_units"]:
        raise CohortError(f"cohort has {len(coverage_rows)} units, frozen cohort has {expected['n_units']}")
    if n_triangles != expected["n_triangles"]:
        raise CohortError(f"cohort has {n_triangles} triangles, frozen cohort has {expected['n_triangles']}")
    if sizes != expected["cluster_sizes"]:
        raise CohortError(f"cohort cluster sizes {sizes}, frozen cohort has {expected['cluster_sizes']}")
    if max(sizes) > 3:
        raise CohortError(f"a triangle carries {max(sizes)} units; the design allows at most three")

    return {
        "n_units": len(coverage_rows),
        "n_triangles": n_triangles,
        "cluster_sizes": sizes,
        "cohort_sha256_16": canonical_cohort_sha256_16(coverage_rows),
    }


def unit_outcomes(
    coverage_rows: Sequence[dict],
    fleet_rows: Sequence[dict],
) -> tuple[dict, np.ndarray]:
    """Per-unit binary outcomes and triangle labels, computed from primitives only."""
    fleet_by_unit = {row["unit"]: row for row in fleet_rows}
    clusters = np.array([row["triangle"] for row in coverage_rows], dtype=object)
    coverage = {}
    for lv in LEVELS:
        coverage[lv] = np.array(
            [1.0 if float(row[f"lo_{lv}"]) <= float(row["actual"]) <= float(row[f"hi_{lv}"]) else 0.0
             for row in coverage_rows],
            dtype=float,
        )
    closer = np.array(
        [
            1.0
            if abs(float(fleet_by_unit[row["unit"]]["direct"]) - float(row["actual"]))
            < abs(float(fleet_by_unit[row["unit"]]["chainladder"]) - float(row["actual"]))
            else 0.0
            for row in coverage_rows
        ],
        dtype=float,
    )
    return {"coverage": coverage, "closer_than_chainladder": closer}, clusters


def closer_than_baseline_outcomes(
    actual: Sequence[float], arm: Sequence[float], baseline: Sequence[float]
) -> np.ndarray:
    """Per-unit indicator: is the arm strictly closer to the realised future than the baseline?

    Generic version of the fleet's closer-than-Chain-Ladder outcome, so a re-anchored arm (R1: baseline is
    the BF prior's own reserve) is scored in the same direction and with the same strict tie rule.
    """
    a = np.asarray(actual, dtype=float)
    x = np.asarray(arm, dtype=float)
    b = np.asarray(baseline, dtype=float)
    if not (a.shape == x.shape == b.shape):
        raise ValueError(f"actual/arm/baseline shapes differ: {a.shape}, {x.shape}, {b.shape}")
    if not (np.isfinite(a).all() and np.isfinite(x).all() and np.isfinite(b).all()):
        raise ValueError("actual/arm/baseline must all be finite")
    return (np.abs(x - a) < np.abs(b - a)).astype(float)


def median_move_off_reference_pct(reserve: Sequence[float], reference: Sequence[float]) -> float:
    """Median |reserve - reference| / max(|reference|, 1e-9), in per cent (the fleet's 141.8% metric)."""
    r = np.asarray(reserve, dtype=float)
    ref = np.asarray(reference, dtype=float)
    if not (r.shape == ref.shape):
        raise ValueError(f"reserve/reference shapes differ: {r.shape}, {ref.shape}")
    if not (np.isfinite(r).all() and np.isfinite(ref).all()):
        raise ValueError("reserve/reference must both be finite")
    moved = np.abs(r - ref)
    denom = np.maximum(np.abs(ref), 1e-9)
    return float(100.0 * np.median(moved / denom))


def point_estimates_from_primitives(
    coverage_rows: Sequence[dict],
    fleet_rows: Sequence[dict],
) -> dict:
    """Recompute every recorded point estimate from `actual`, `direct`, `chainladder` and the bounds."""
    fleet_by_unit = {row["unit"]: row for row in fleet_rows}
    outcomes, _ = unit_outcomes(coverage_rows, fleet_rows)
    coverage_pct = {lv: 100.0 * float(outcomes["coverage"][lv].mean()) for lv in LEVELS}
    coverage_counts = {lv: int(outcomes["coverage"][lv].sum()) for lv in LEVELS}
    closer_pct = 100.0 * float(outcomes["closer_than_chainladder"].mean())
    closer_count = int(outcomes["closer_than_chainladder"].sum())

    actual = np.array([float(fleet_by_unit[row["unit"]]["actual"]) for row in coverage_rows])
    direct = np.array([float(fleet_by_unit[row["unit"]]["direct"]) for row in coverage_rows])
    chainladder = np.array([float(fleet_by_unit[row["unit"]]["chainladder"]) for row in coverage_rows])
    direct_err = 100.0 * np.abs(direct - actual) / actual
    cl_err = 100.0 * np.abs(chainladder - actual) / actual

    return {
        "coverage_pct": coverage_pct,
        "coverage_counts": coverage_counts,
        "closer_than_chainladder_pct": closer_pct,
        "closer_than_chainladder_count": closer_count,
        "median_abs_error_direct_pct": float(np.median(direct_err)),
        "median_abs_error_chainladder_pct": float(np.median(cl_err)),
        "n_units": len(coverage_rows),
    }


def reproduce_point_estimates(
    coverage_rows: Sequence[dict],
    fleet_rows: Sequence[dict],
    expected: dict | None = None,
    decimals: int = 1,
) -> dict:
    """Verify the recorded point estimates reproduce from the primitives, or refuse loudly."""
    expected = EXPECTED_POINT_ESTIMATES if expected is None else expected
    observed = point_estimates_from_primitives(coverage_rows, fleet_rows)
    rounded = {
        "coverage_pct": {lv: round(observed["coverage_pct"][lv], decimals) for lv in LEVELS},
        "closer_than_chainladder_pct": round(observed["closer_than_chainladder_pct"], decimals),
        "median_abs_error_direct_pct": round(observed["median_abs_error_direct_pct"], decimals),
        "median_abs_error_chainladder_pct": round(
            observed["median_abs_error_chainladder_pct"], decimals
        ),
    }
    mismatches = []
    for lv in LEVELS:
        want = round(float(expected["coverage_pct"][lv]), decimals)
        got = rounded["coverage_pct"][lv]
        if got != want:
            mismatches.append(f"coverage {lv}%: observed {got} != expected {want}")
    for key in (
        "closer_than_chainladder_pct",
        "median_abs_error_direct_pct",
        "median_abs_error_chainladder_pct",
    ):
        want = round(float(expected[key]), decimals)
        got = rounded[key]
        if got != want:
            mismatches.append(f"{key}: observed {got} != expected {want}")
    if mismatches:
        raise ReproductionError(
            "point estimates do not reproduce from primitives -- stopping before inference: "
            + "; ".join(mismatches)
        )
    return {
        "exact": observed,
        "rounded": rounded,
        "expected": expected,
        "matched": True,
    }


def bootstrap_indices(n_clusters: int, n_resamples: int = DEFAULT_RESAMPLES,
                      seed: int = DEFAULT_SEED) -> np.ndarray:
    """Cluster draws shared by every statistic in one run: B x K indices into the sorted cluster list."""
    if n_clusters < 2:
        raise ValueError(f"cluster bootstrap needs at least two clusters, got {n_clusters}")
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_clusters, size=(n_resamples, n_clusters))


def icc_and_design_effect(outcomes: Sequence[float], clusters: Sequence[str]) -> dict:
    """One-way ANOVA ICC for a binary outcome, plus its equal-size design effect.

    Uses the standard unequal-cluster-size correction m0 = (N - sum n_k^2 / N) / (K - 1) and
    ICC = (MSB - MSW) / (MSB + (m0 - 1) * MSW).
    """
    y = np.asarray(outcomes, dtype=float)
    labels = np.asarray(clusters, dtype=object)
    keys = sorted(set(labels.tolist()))
    k = len(keys)
    n = len(y)
    if k < 2 or n <= k:
        raise ValueError("ICC needs at least two clusters and more units than clusters")
    codes = {key: i for i, key in enumerate(keys)}
    grouped: list[list[float]] = [[] for _ in range(k)]
    for value, label in zip(y, labels):
        grouped[codes[label]].append(float(value))
    counts = np.array([len(g) for g in grouped], dtype=float)
    means = np.array([np.mean(g) for g in grouped], dtype=float)
    p = float(y.mean())
    msb = float(np.sum(counts * (means - p) ** 2) / (k - 1))
    ssw = float(sum(sum((value - np.mean(g)) ** 2 for value in g) for g in grouped))
    msw = ssw / (n - k)
    m0 = float((n - np.sum(counts ** 2) / n) / (k - 1))
    denom = msb + (m0 - 1) * msw
    icc = float((msb - msw) / denom) if denom != 0 else float("nan")
    return {
        "icc": icc,
        "m0": m0,
        "mean_cluster_size": float(n / k),
        "msb": msb,
        "msw": msw,
        "design_effect_anova": float(1 + (m0 - 1) * icc) if np.isfinite(icc) else float("nan"),
    }


def cluster_bootstrap(
    outcomes: Sequence[float],
    clusters: Sequence[str],
    *,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    alpha: float = 0.05,
    nominal: float | None = None,
    indices: np.ndarray | None = None,
) -> dict:
    """Triangle-cluster percentile bootstrap for a unit-level rate, with naive binomial beside it.

    Each replicate samples whole clusters with replacement, keeps every unit of each sampled cluster, and
    recomputes the unweighted rate over the resampled units. `design_effect` is the empirical variance
    inflation `(cluster bootstrap SE / binomial SE)^2`; `icc` is the one-way ANOVA estimate.
    """
    y = np.asarray(outcomes, dtype=float)
    labels = np.asarray(clusters, dtype=object)
    if len(y) != len(labels):
        raise ValueError("outcomes and clusters must have the same length")
    if len(y) == 0 or not np.isfinite(y).all():
        raise ValueError("outcomes must be non-empty and finite")

    keys = sorted(set(labels.tolist()))
    k = len(keys)
    codes_map = {key: i for i, key in enumerate(keys)}
    codes = np.array([codes_map[label] for label in labels], dtype=int)
    sums = np.bincount(codes, weights=y, minlength=k).astype(float)
    counts = np.bincount(codes, minlength=k).astype(float)
    n = len(y)
    p = float(y.mean())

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
    boot_se = float(replicates.std(ddof=1))

    binom_se = float(np.sqrt(p * (1 - p) / n))
    binom_lo = p - Z95 * binom_se
    binom_hi = p + Z95 * binom_se
    design_effect = float((boot_se / binom_se) ** 2) if binom_se > 0 else float("nan")
    anova = icc_and_design_effect(y, labels)

    result = {
        "estimate": p,
        "n_units": int(n),
        "n_clusters": int(k),
        "n_resamples": int(indices.shape[0]),
        "bootstrap_se": boot_se,
        "cluster_ci_low": float(lo),
        "cluster_ci_high": float(hi),
        "binomial_se": binom_se,
        "binomial_ci_low": float(binom_lo),
        "binomial_ci_high": float(binom_hi),
        "design_effect": design_effect,
        "cluster_width": float(hi - lo),
        "binomial_width": float(binom_hi - binom_lo),
        "width_ratio": float((hi - lo) / (binom_hi - binom_lo)) if binom_hi > binom_lo else float("nan"),
        **anova,
    }
    if nominal is not None:
        result["nominal"] = float(nominal)
        result["z_binomial"] = float((p - nominal) / binom_se) if binom_se > 0 else float("nan")
        result["z_cluster"] = float((p - nominal) / boot_se) if boot_se > 0 else float("nan")
    result["replicates"] = replicates
    return result
