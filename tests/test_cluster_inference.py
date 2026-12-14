"""Triangle-cluster inference: the statistical controls, determinism, cohort freeze and refusals."""
from __future__ import annotations

import copy
import json
import pathlib

import numpy as np
import pytest

from tabpfn_reserving.cluster import (
    EXPECTED_POINT_ESTIMATES,
    LEVELS,
    CohortError,
    ReproductionError,
    canonical_cohort_sha256_16,
    cluster_bootstrap,
    load_jsonl,
    point_estimates_from_primitives,
    reproduce_point_estimates,
    sha256_16,
    validate_cohort,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
COVERAGE = ROOT / "results" / "fleet" / "coverage.jsonl"
FLEET = ROOT / "results" / "fleet" / "clrd-IncurLoss.jsonl"
ARTIFACT = ROOT / "results" / "runs" / "20261214-223000_cluster-inference" / "cluster_inference.json"
DEPTH_BIAS = ROOT / "results" / "runs" / "20260918-023600_depth-bias" / "depth_bias.json"


def _strongly_clustered() -> tuple[np.ndarray, list[str]]:
    clusters: list[str] = []
    outcomes: list[float] = []
    for k in range(100):
        value = 1.0 if k < 50 else 0.0
        for _ in range(3):
            clusters.append(f"tri-{k:03d}")
            outcomes.append(value)
    return np.asarray(outcomes), clusters


def test_cluster_bootstrap_widens_under_clustered_outcomes() -> None:
    """Whole-triangle resampling sees the between-triangle variance; naive binomial does not."""
    outcomes, clusters = _strongly_clustered()
    result = cluster_bootstrap(outcomes, clusters, n_resamples=2000, seed=7)

    assert result["estimate"] == pytest.approx(0.5)
    assert result["bootstrap_se"] > result["binomial_se"]
    assert result["design_effect"] > 1.5
    assert result["cluster_width"] > result["binomial_width"]
    assert result["icc"] > 0.5


def test_within_cluster_shrink_and_permutation_controls_collapse_design_effect() -> None:
    """Controls that remove the between-triangle association bring cluster SE back to naive SE.

    The shrink control replaces the shared cluster outcomes by independent Bernoulli draws (cluster effect
    shrunk to zero); the permutation control permutes unit outcomes across the cohort, preserving the
    marginal rate and cluster sizes while breaking the within-cluster association. Both must lose the
    design-effect inflation the clustered base has.
    """
    outcomes, clusters = _strongly_clustered()
    base = cluster_bootstrap(outcomes, clusters, n_resamples=2000, seed=7)
    rng = np.random.default_rng(123)

    shrunk = (rng.random(len(outcomes)) < 0.5).astype(float)
    shrunk_result = cluster_bootstrap(shrunk, clusters, n_resamples=2000, seed=7)
    assert 0.7 < shrunk_result["design_effect"] < 1.35
    assert shrunk_result["cluster_width"] < base["cluster_width"]

    permuted = rng.permutation(outcomes)
    permuted_result = cluster_bootstrap(permuted, clusters, n_resamples=2000, seed=7)
    assert 0.7 < permuted_result["design_effect"] < 1.35
    assert abs(permuted_result["icc"]) < 0.1
    assert permuted_result["cluster_width"] < base["cluster_width"]


def test_cluster_bootstrap_is_deterministic_with_the_same_seed() -> None:
    outcomes, clusters = _strongly_clustered()
    a = cluster_bootstrap(outcomes, clusters, n_resamples=500, seed=20261214)
    b = cluster_bootstrap(outcomes, clusters, n_resamples=500, seed=20261214)
    assert np.array_equal(a["replicates"], b["replicates"])
    assert a["cluster_ci_low"] == b["cluster_ci_low"]
    assert a["cluster_ci_high"] == b["cluster_ci_high"]
    c = cluster_bootstrap(outcomes, clusters, n_resamples=500, seed=20261215)
    assert not np.array_equal(a["replicates"], c["replicates"])


def test_frozen_cohort_hash_and_invariants() -> None:
    coverage_rows = load_jsonl(COVERAGE)
    fleet_rows = load_jsonl(FLEET)
    cohort = validate_cohort(coverage_rows, fleet_rows)

    assert cohort["n_units"] == 464
    assert cohort["n_triangles"] == 257
    assert cohort["cluster_sizes"] == {1: 115, 2: 77, 3: 65}
    assert cohort["cohort_sha256_16"] == "caddb03d5f979b9f"
    assert sha256_16(COVERAGE) == "48ced99e64455752"
    assert sha256_16(FLEET) == "1804170a0e968ed0"
    assert canonical_cohort_sha256_16(list(reversed(coverage_rows))) == cohort["cohort_sha256_16"]

    artifact = json.loads(ARTIFACT.read_text())
    assert artifact["cohort"]["cohort_sha256_16"] == cohort["cohort_sha256_16"]
    assert artifact["cohort"]["coverage_file_sha256_16"] == sha256_16(COVERAGE)
    assert artifact["cohort"]["fleet_file_sha256_16"] == sha256_16(FLEET)
    assert artifact["inference"]["n_resamples"] == 10_000
    assert artifact["inference"]["seed"] == 20261214
    assert artifact["depth_bias"]["source_sha256_16"] == sha256_16(DEPTH_BIAS)
    assert artifact["depth_bias"]["cluster_bootstrap_estimable"] is False
    assert artifact["depth_bias"]["recorded_fit"]["slope"] == pytest.approx(0.031684877300037946)
    assert artifact["falsifier"]["falsifier_hit"] is False
    assert artifact["verdict"] == "CONFIRMED"


def test_cohort_validation_refuses_broken_invariants() -> None:
    coverage_rows = load_jsonl(COVERAGE)
    fleet_rows = load_jsonl(FLEET)

    duplicated = copy.deepcopy(coverage_rows) + [copy.deepcopy(coverage_rows[0])]
    with pytest.raises(CohortError, match="duplicate"):
        validate_cohort(duplicated, fleet_rows)

    missing = copy.deepcopy(coverage_rows[:-1])
    with pytest.raises(CohortError, match="different unit cohorts|frozen cohort"):
        validate_cohort(missing, fleet_rows)

    broken_fleet = copy.deepcopy(fleet_rows)
    del broken_fleet[0]["direct"]
    with pytest.raises(CohortError, match="primitives"):
        validate_cohort(coverage_rows, broken_fleet)


def test_point_estimates_reproduce_from_primitives() -> None:
    coverage_rows = load_jsonl(COVERAGE)
    fleet_rows = load_jsonl(FLEET)
    reproduced = reproduce_point_estimates(coverage_rows, fleet_rows)

    assert reproduced["matched"] is True
    assert reproduced["rounded"]["coverage_pct"] == {50: 39.2, 75: 59.9, 90: 78.0, 95: 84.7}
    assert reproduced["rounded"]["closer_than_chainladder_pct"] == 38.8
    assert reproduced["rounded"]["median_abs_error_direct_pct"] == 162.6
    assert reproduced["rounded"]["median_abs_error_chainladder_pct"] == 121.3


def test_point_estimates_ignore_stored_derived_percentage_fields() -> None:
    coverage_rows = load_jsonl(COVERAGE)
    fleet_rows = copy.deepcopy(load_jsonl(FLEET))
    for row in fleet_rows:
        row["error_chainladder_pct"] = 0.0
        row["error_direct_pct"] = 999.0
    observed = point_estimates_from_primitives(coverage_rows, fleet_rows)
    assert observed["closer_than_chainladder_pct"] == pytest.approx(38.793103448275865)
    assert observed["median_abs_error_chainladder_pct"] == pytest.approx(121.26468422815596)


def test_reproduction_refuses_on_expected_mismatch() -> None:
    coverage_rows = load_jsonl(COVERAGE)
    fleet_rows = load_jsonl(FLEET)
    wrong = copy.deepcopy(EXPECTED_POINT_ESTIMATES)
    wrong["coverage_pct"][50] = 40.0
    with pytest.raises(ReproductionError, match="do not reproduce"):
        reproduce_point_estimates(coverage_rows, fleet_rows, expected=wrong)


def test_reproduction_refuses_when_a_primitive_changes() -> None:
    coverage_rows = load_jsonl(COVERAGE)
    fleet_rows = copy.deepcopy(load_jsonl(FLEET))
    for row in fleet_rows:
        row["direct"] = row["actual"]
    with pytest.raises(ReproductionError, match="do not reproduce"):
        reproduce_point_estimates(coverage_rows, fleet_rows)
