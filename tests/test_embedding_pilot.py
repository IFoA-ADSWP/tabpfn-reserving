"""Embedding pilot (#23): synthetic statistics, refusals, vector contract and script bootstrapping.

No TabPFN weights and no model fit are needed here. The statistical controls run on synthetic unit tables;
the vector contract is exercised on the committed three-row pilot archive as well as synthetic embeddings.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import pathlib
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "embedding_pilot.py"


_PILOT_MODULE = None


def pilot_module():
    global _PILOT_MODULE
    if _PILOT_MODULE is None:
        spec = importlib.util.spec_from_file_location("embedding_pilot", SCRIPT)
        assert spec is not None and spec.loader is not None, f"cannot load {SCRIPT}"
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _PILOT_MODULE = module
    return _PILOT_MODULE


def _clustered_arrays(seed: int = 0):
    rng = np.random.default_rng(seed)
    n_clusters, size = 50, 4
    clusters = np.array([f"tri-{k:03d}" for k in range(n_clusters) for _ in range(size)], dtype=object)
    cluster_scores = rng.normal(size=n_clusters)
    cluster_outcomes = (cluster_scores + rng.normal(scale=1.5, size=n_clusters) > 0).astype(int)
    # Constant within triangle, so whole-triangle resampling sees the between-triangle variance.
    scores = np.repeat(cluster_scores, size)
    outcomes = np.repeat(cluster_outcomes, size)
    return scores, outcomes, clusters


def _synthetic_rows(n_units: int = 120, *, wrong_flags: bool = False):
    """A valid synthetic scored table: half miss (three quarters of those above the upper bound)."""
    coverage, scores = [], []
    n_clusters = n_units // 2
    for i in range(n_units):
        cluster = i // 2
        unit = f"IncurLoss|k=8|TRI#{cluster:03d}|{i}"
        triangle = f"TRI#{cluster:03d}"
        # Four-cycle of outcomes: above, covered, below, covered -> both outcomes vary.
        if cluster % 4 == 0:
            actual, lo, hi = 10.0, 0.0, 5.0
        elif cluster % 4 == 2:
            actual, lo, hi = -5.0, 0.0, 5.0
        else:
            actual, lo, hi = 2.0, 0.0, 5.0
        covered = lo <= actual <= hi
        cov = {
            "unit": unit, "triangle": triangle, "n": 10, "anchor": 8, "horizon": 1,
            "actual": actual, "point": 2.0, "median": 2.0, "chainladder": 2.1, "draws": 300,
            "lo_95": lo, "hi_95": hi,
            "covered_95": (not covered) if wrong_flags else covered,
        }
        score = {
            "unit": unit, "triangle": triangle, "anchor": 8, "horizon": 1,
            "knn": float(i % 7) + 0.1 * (i % 3), "centroid": float((i * 3) % 11),
            "member": float((i * 5) % 13),
            "actual": actual, "point": 2.0, "median": 2.0, "chainladder": 2.1,
            "covered_95": (not covered) if wrong_flags else covered,
        }
        coverage.append(cov)
        scores.append(score)
    return coverage, scores


# ---------------------------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------------------------

def test_auc_orientation_ties_and_boundaries() -> None:
    ep = pilot_module()
    assert ep.auc(np.array([3.0, 4.0]), np.array([1, 1])) != ep.auc(np.array([3.0]), np.array([1]))
    assert np.isnan(ep.auc(np.array([1.0, 2.0]), np.array([1, 1])))
    assert ep.auc(np.array([2.0, 1.0]), np.array([1, 0])) == pytest.approx(1.0)
    assert ep.auc(np.array([1.0, 2.0]), np.array([1, 0])) == pytest.approx(0.0)
    assert ep.auc(np.array([1.0, 1.0]), np.array([1, 0])) == pytest.approx(0.5)


def test_cluster_bootstrap_ci_widens_with_clustered_outcomes() -> None:
    ep = pilot_module()
    scores, clustered, clusters = _clustered_arrays(seed=0)
    rng = np.random.default_rng(123)
    independent = rng.permutation(clustered)

    wide = ep.cluster_bootstrap_auc(scores, clustered, clusters, n_resamples=1500, seed=20261214)
    narrow = ep.cluster_bootstrap_auc(scores, independent, clusters, n_resamples=1500, seed=20261214)

    assert wide["estimate"] == pytest.approx(ep.auc(scores, clustered))
    assert wide["cluster_width"] > narrow["cluster_width"]
    assert wide["cluster_ci_low"] <= wide["estimate"] <= wide["cluster_ci_high"]
    assert wide["n_clusters"] == 50


def test_cluster_bootstrap_is_deterministic_with_the_same_seed() -> None:
    ep = pilot_module()
    scores, outcomes, clusters = _clustered_arrays(seed=0)
    a = ep.cluster_bootstrap_auc(scores, outcomes, clusters, n_resamples=400, seed=20261214)
    b = ep.cluster_bootstrap_auc(scores, outcomes, clusters, n_resamples=400, seed=20261214)
    c = ep.cluster_bootstrap_auc(scores, outcomes, clusters, n_resamples=400, seed=20261215)
    assert np.array_equal(a["replicates"], b["replicates"], equal_nan=True)
    assert a["cluster_ci_low"] == b["cluster_ci_low"]
    assert a["cluster_ci_high"] == b["cluster_ci_high"]
    assert not np.array_equal(a["replicates"], c["replicates"], equal_nan=True)


def test_permutation_control_is_flat_under_independence() -> None:
    ep = pilot_module()
    rng = np.random.default_rng(7)
    n = 120
    scores = rng.normal(size=n)
    outcomes = (rng.random(n) < 0.35).astype(int)
    result = ep.permutation_control(scores, outcomes, n_perm=300, seed=20261214)
    again = ep.permutation_control(scores, outcomes, n_perm=300, seed=20261214)

    assert result["null_mean"] == pytest.approx(0.5, abs=0.06)
    assert result["null_ci95"][0] <= 0.5 <= result["null_ci95"][1]
    assert result["p_value"] > 0.05
    assert np.allclose(result["replicates"], again["replicates"])


def test_paired_uniform_baseline_uses_the_same_cluster_draws() -> None:
    ep = pilot_module()
    scores, outcomes, clusters = _clustered_arrays(seed=0)
    boot = ep.cluster_bootstrap_auc(scores, outcomes, clusters, n_resamples=500, seed=20261214)
    baseline = ep.paired_uniform_baseline(boot["estimate"], boot["valid_replicates"])
    assert baseline["baseline_auc"] == 0.5
    assert baseline["paired"] is True
    assert baseline["delta"] == pytest.approx(boot["estimate"] - 0.5)
    assert baseline["delta_cluster_ci95"] == pytest.approx(
        [boot["cluster_ci_low"] - 0.5, boot["cluster_ci_high"] - 0.5]
    )
    assert baseline["excludes_zero"] is True


# ---------------------------------------------------------------------------------------------
# Refusals and input checks
# ---------------------------------------------------------------------------------------------

def test_analysis_refuses_below_minimum_sample() -> None:
    ep = pilot_module()
    coverage, scores = _synthetic_rows(98)
    with pytest.raises(ep.AnalysisRefusal, match="minimum sample|only 98"):
        ep.analyse_rows(scores, coverage, min_units=100)


def test_analysis_refuses_when_outcome_has_no_variation() -> None:
    ep = pilot_module()
    coverage, scores = _synthetic_rows(120)
    for row in coverage:
        row["lo_95"], row["hi_95"], row["covered_95"] = 0.0, 100.0, True
    for row in scores:
        row["covered_95"] = True
    with pytest.raises(ep.AnalysisRefusal, match="no variation"):
        ep.analyse_rows(scores, coverage, n_resamples=100, n_perm=10)


def test_analysis_refuses_duplicate_missing_and_wrong_outcome_units() -> None:
    ep = pilot_module()
    coverage, scores = _synthetic_rows(120)

    duplicated = scores + [copy.deepcopy(scores[0])]
    with pytest.raises(ep.AnalysisRefusal, match="duplicate"):
        ep.analyse_rows(duplicated, coverage, n_resamples=100, n_perm=10)

    missing = copy.deepcopy(scores)
    missing[0]["unit"] = "IncurLoss|k=8|NOT-IN-COHORT"
    with pytest.raises(ep.AnalysisRefusal, match="not in the frozen cohort"):
        ep.analyse_rows(missing, coverage, n_resamples=100, n_perm=10)

    wrong_actual = copy.deepcopy(scores)
    wrong_actual[0]["actual"] = float(coverage[0]["actual"]) + 1.0
    with pytest.raises(ep.AnalysisRefusal, match="wrong outcome"):
        ep.analyse_rows(wrong_actual, coverage, n_resamples=100, n_perm=10)

    wrong_point = copy.deepcopy(scores)
    wrong_point[0]["point"] = 999.0
    with pytest.raises(ep.AnalysisRefusal, match="wrong outcome"):
        ep.analyse_rows(wrong_point, coverage, n_resamples=100, n_perm=10)


def test_outcomes_are_computed_from_bounds_not_stored_covered_flags() -> None:
    ep = pilot_module()
    coverage, scores = _synthetic_rows(120, wrong_flags=True)
    report = ep.analyse_rows(
        scores, coverage, n_resamples=200, n_perm=50, seed=20261214, min_units=100
    )
    # 60 clusters sit on above/below cycles and 60 are covered, while every stored flag is inverted.
    assert report["status"] == "ANALYSED"
    assert report["outcomes"]["miss"]["count"] == 60
    assert report["outcomes"]["above"]["count"] == 30
    assert report["outcomes"]["below_count"] == 30
    assert report["outcomes"]["miss"]["rate"] == pytest.approx(0.5)


def test_analysis_reports_every_score_with_controls() -> None:
    ep = pilot_module()
    coverage, scores = _synthetic_rows(120)
    report = ep.analyse_rows(
        scores, coverage, n_resamples=250, n_perm=40, seed=20261214, min_units=100
    )
    for score in ep.SCORE_NAMES:
        for outcome in ("miss", "above"):
            cell = report["scores"][score][outcome]
            assert np.isfinite(cell["auc"])
            assert cell["cluster_ci95"][0] <= cell["cluster_ci95"][1]
            assert cell["permutation"]["p_value"] > 0.0
            assert "null_ci95" in cell["permutation"]
            assert cell["uniform_baseline"]["baseline_auc"] == 0.5
            assert len(cell["uniform_baseline"]["delta_cluster_ci95"]) == 2


# ---------------------------------------------------------------------------------------------
# Vector contract and script bootstrap
# ---------------------------------------------------------------------------------------------

def test_vector_contract_preserves_rows_and_pools_members(tmp_path) -> None:
    ep = pilot_module()
    rng = np.random.default_rng(0)
    Etr = rng.normal(size=(4, 6, 3)).astype(np.float32)
    Eq = rng.normal(size=(4, 2, 3)).astype(np.float32)
    packed = ep.pack_vectors("unit-a", Etr, Eq)
    train_key, query_key = ep.vector_keys("unit-a")
    assert set(packed) == {train_key, query_key}
    assert packed[train_key].shape == (6, 3)
    assert packed[query_key].shape == (2, 3)
    assert np.allclose(packed[train_key], Etr.mean(axis=0))
    assert np.allclose(packed[query_key], Eq.mean(axis=0))

    path = tmp_path / "vectors.npz"
    ep.save_vectors(packed, path)
    with np.load(path, allow_pickle=False) as archive:
        train, query = ep.unpack_unit_vectors(archive, "unit-a")
    assert train.shape == (6, 3) and query.shape == (2, 3)
    assert np.allclose(train, Etr.mean(axis=0))
    assert np.allclose(query, Eq.mean(axis=0))


def test_legacy_flat_vector_is_readable_with_row_counts() -> None:
    ep = pilot_module()
    train = np.arange(6, dtype=np.float32).reshape(2, 3)
    query = np.arange(9, 12, dtype=np.float32).reshape(1, 3)
    legacy = {"unit-x": np.concatenate([train.ravel(), query.ravel()])}
    recovered_train, recovered_query = ep.unpack_unit_vectors(
        legacy, "unit-x", n_train_rows=2, n_query_rows=1
    )
    assert np.array_equal(recovered_train, train)
    assert np.array_equal(recovered_query, query)


def test_committed_pilot_archive_matches_the_vector_contract() -> None:
    ep = pilot_module()
    scores_path = ROOT / "results" / "runs" / "20260919-embedding-pilot" / "scores.jsonl"
    vectors_path = ROOT / "results" / "runs" / "20260919-embedding-pilot" / "pooled_vectors.npz"
    rows = [json.loads(line) for line in scores_path.read_text().splitlines() if line.strip()]
    assert len(rows) >= 3
    with np.load(vectors_path, allow_pickle=False) as archive:
        for row in rows:
            train_key, query_key = ep.vector_keys(row["unit"])
            assert train_key in archive.files and query_key in archive.files
            train, query = ep.unpack_unit_vectors(archive, row["unit"])
            assert train.shape == (row["n_train_rows"], train.shape[1])
            assert query.shape == (row["n_query_rows"], train.shape[1])
            assert np.isfinite(train).all() and np.isfinite(query).all()
            # The original three pilot rows also keep the legacy bare key, which must decode
            # to the same arrays. Rows collected later only need the split-key contract.
            if row["unit"] in archive.files:
                legacy_train, legacy_query = ep.unpack_unit_vectors(
                    {row["unit"]: archive[row["unit"]]},
                    row["unit"], row["n_train_rows"], row["n_query_rows"],
                )
                assert np.array_equal(train, legacy_train)
                assert np.array_equal(query, legacy_query)


def test_script_help_and_refusal_bootstrap_without_weights(tmp_path) -> None:
    help_run = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True, cwd=ROOT
    )
    assert help_run.returncode == 0, help_run.stderr
    assert "--analyse" in help_run.stdout

    # The committed run now has 100 units, so exercise the refusal gate with an explicit
    # three-row input rather than the live score file.
    scores_path = ROOT / "results" / "runs" / "20260919-embedding-pilot" / "scores.jsonl"
    coverage_path = ROOT / "results" / "fleet" / "coverage.jsonl"
    small_scores = tmp_path / "scores.jsonl"
    small_scores.write_text("\n".join(scores_path.read_text().splitlines()[:3]) + "\n")
    refusal = subprocess.run(
        [sys.executable, str(SCRIPT), "--analyse",
         "--scores", str(small_scores), "--coverage", str(coverage_path)],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert refusal.returncode == 2
    assert "REFUSED" in refusal.stdout
    assert "AUC" not in refusal.stdout


def test_cli_analyses_synthetic_custom_paths(tmp_path) -> None:
    coverage, scores = _synthetic_rows(120)
    cov_path = tmp_path / "coverage.jsonl"
    score_path = tmp_path / "scores.jsonl"
    cov_path.write_text("\n".join(json.dumps(row) for row in coverage) + "\n")
    score_path.write_text("\n".join(json.dumps(row) for row in scores) + "\n")
    out_path = tmp_path / "analysis.json"
    findings_path = tmp_path / "FINDINGS.md"

    run = subprocess.run(
        [
            sys.executable, str(SCRIPT), "--analyse",
            "--scores", str(score_path), "--coverage", str(cov_path),
            "--resamples", "200", "--n-perm", "20", "--min-units", "100",
            "--json", str(out_path), "--findings", str(findings_path),
        ],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert "AUC" in run.stdout
    payload = json.loads(out_path.read_text())
    assert payload["status"] == "ANALYSED"
    assert payload["n_units"] == 120
    assert findings_path.exists()
