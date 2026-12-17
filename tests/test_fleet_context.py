"""E2b / #10: guarded context construction, arm assembly and verdict-gate tests (no model fits)."""
from __future__ import annotations

import numpy as np
import pytest

from tabpfn_reserving import fleet_context as fc
from tabpfn_reserving.cluster import load_jsonl
from tabpfn_reserving.triangle import Triangle, direct_training_rows

import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _clrd_pool_and_sample():
    import chainladder as cl
    sample = cl.load_sample("clrd")
    pool = fc.ContextPool(sample)
    return sample, pool


@pytest.fixture(scope="module")
def real_data():
    sample, pool = _clrd_pool_and_sample()
    rows = load_jsonl(ROOT / "results/fleet/coverage.jsonl")
    return sample, pool, rows


def test_context_row_builder_matches_direct_training_rows(real_data) -> None:
    sample, pool, _ = real_data
    checked = 0
    for entry in pool.entries[:25]:
        tri = entry["triangle"]
        for ceiling in (3, 4, min(tri.n - 1, 6)):
            if ceiling < 3 or ceiling > tri.n - 1:
                continue
            X, y, years = fc._context_rows_for_triangle(tri, ceiling)
            anchors = list(range(2, max(3, ceiling)))
            X2, y2 = direct_training_rows(tri, anchors, target="delta", known_until=ceiling)
            assert X.shape == X2.shape and y.shape == y2.shape
            assert np.array_equal(X, X2, equal_nan=True) and np.allclose(y, y2)
            assert len(years) == len(y)
            assert np.all(years <= int(str(tri.origin[0])[:4]) + int(tri.ages[ceiling]) // 12)
            checked += 1
    assert checked > 0


def test_pool_and_context_sample_enforce_r1_r2_and_cap(real_data) -> None:
    sample, pool, rows = real_data
    assert pool.n_triangles == 639
    row = rows[0]
    t_index = int(str(row["triangle"]).rsplit("#", 1)[1])
    t_lob = pool._lob_by_index[t_index]
    tri = Triangle.load(sample.iloc[t_index], column="IncurLoss").trim()
    anchor = int(row["anchor"])
    year = fc.evaluation_year(tri, anchor)
    assert year > 1900
    ctx = fc.sample_context(pool, unit=str(row["unit"]), t_index=t_index,
                            t_lob=t_lob, anchor_year=year)
    audit = ctx["audit"]
    assert audit["r1_excluded_container"] == t_index
    assert audit["r5_ok"] is True
    assert audit["used_same_lob_rows"] <= fc.CONTEXT_CAP
    assert audit["used_random_rows"] <= fc.CONTEXT_CAP
    pool_data = pool.rows_for_year(year)
    for arm_name, mask_key in (("same_lob", "same_lob"), ("random", "random")):
        chosen = ctx[arm_name]["chosen_indices"]
        containers = pool_data["container_index"][chosen]
        assert np.all(containers != t_index), "R1 violation"
        if arm_name == "same_lob":
            assert np.all(pool_data["lob"][chosen] == t_lob)
        assert ctx[arm_name]["target_year_max"] is None or ctx[arm_name]["target_year_max"] <= year
    # Determinism and same unit seed: repeated call gives identical arrays/chosen indices.
    ctx2 = fc.sample_context(pool, unit=str(row["unit"]), t_index=t_index,
                             t_lob=t_lob, anchor_year=year)
    assert np.array_equal(ctx["same_lob"]["X"], ctx2["same_lob"]["X"], equal_nan=True)
    assert np.array_equal(ctx["same_lob"]["y"], ctx2["same_lob"]["y"])
    assert np.array_equal(ctx["random"]["X"], ctx2["random"]["X"], equal_nan=True)
    assert np.array_equal(ctx["same_lob"]["chosen_indices"], ctx2["same_lob"]["chosen_indices"])


def test_build_training_sets_preserves_self_and_shuffles_only_context() -> None:
    X_self = np.arange(20, dtype=float).reshape(2, 10)
    y_self = np.array([1.0, 2.0])
    rng = np.random.default_rng(0)
    Xs = np.arange(30, 50, dtype=float).reshape(2, 10)
    ys = np.array([3.0, 4.0])
    Xr = np.arange(50, 90, dtype=float).reshape(4, 10)
    yr = np.array([5.0, 6.0, 7.0, 8.0])
    ctx = {
        "same_lob": {"X": Xs, "y": ys, "y_shuffled": ys[::-1]},
        "random": {"X": Xr, "y": yr, "y_shuffled": yr[::-1]},
    }
    sets = fc.build_training_sets(X_self, y_self, ctx)
    assert set(sets) == set(fc.ARMS)
    assert np.array_equal(sets["none"][0], X_self) and np.array_equal(sets["none"][1], y_self)
    assert sets["same_lob"][0].shape == (4, 10)
    assert np.array_equal(sets["same_lob"][1][:2], y_self)
    assert np.array_equal(sets["same_lob_shuffled"][1][2:], ys[::-1])
    assert sets["same_lob_null"][0].shape == (2, 10) and np.array_equal(sets["same_lob_null"][1], ys)
    assert sets["random_null"][0].shape == (4, 10) and np.array_equal(sets["random_null"][1], yr)
    assert sets["random"][0].shape == (6, 10)


class _ConstantOneModel:
    def fit(self, X, y):  # noqa: ANN001, ANN201
        self.n = len(y)
        return self

    def predict(self, X):  # noqa: ANN001, ANN201
        return np.ones(len(X), dtype=float)


def test_unit_record_runs_seven_arms_with_stub_and_audits(real_data) -> None:
    sample, pool, rows = real_data
    row = rows[0]
    t_index = int(str(row["triangle"]).rsplit("#", 1)[1])
    tri = Triangle.load(sample.iloc[t_index], column="IncurLoss").trim()
    rec = fc.unit_record(tri, row=row, pool=pool, model_factory=_ConstantOneModel)
    assert set(rec["arms"]) == set(fc.ARMS)
    assert all("reserve" in rec["arms"][a] for a in fc.ARMS)
    assert rec["context"]["r5_ok"] is True
    assert rec["self_rows"] > 0
    # Constant 1.0 delta reproduces Chain Ladder point reserve exactly.
    assert rec["arms"]["none"]["reserve"] == pytest.approx(rec["chainladder"], rel=1e-9, abs=1e-9)


def test_abc_relative_tolerance_constant_supports_measured_cross_device_drift() -> None:
    # Measured GPU drift 0.043% and local CPU drift 0.00006% must sit inside the approved 0.1% tolerance.
    assert fc.ABC_REL_TOLERANCE == pytest.approx(0.001)
    assert abs(5214040.553352 - fc.MANDATORY_ABC_RESERVE) / fc.MANDATORY_ABC_RESERVE <= fc.ABC_REL_TOLERANCE
    assert abs(5211805.550915925 - fc.MANDATORY_ABC_RESERVE) / fc.MANDATORY_ABC_RESERVE <= fc.ABC_REL_TOLERANCE


def test_fidelity_gate_tolerance_supports_measured_gpu_drift() -> None:
    assert fc.FIDELITY_TOLERANCE_PP == pytest.approx(0.2)
    assert abs(38.793103448275865 - fc.RECORDED_CLOSER_RATE_PCT) <= fc.FIDELITY_TOLERANCE_PP
    # Observed GPU run: median abs error 162.7 (rounded) vs recorded 162.6.
    assert abs(162.7 - fc.RECORDED_MEDIAN_ABS_ERROR_PCT) <= fc.FIDELITY_TOLERANCE_PP


def _base_metrics() -> dict:
    return {
        "arms": {
            "none": {"closer_rate": {"estimate_pct": 38.8}, "mean_abs_error_pct": 400.0},
            "same_lob": {"closer_rate": {"estimate_pct": 50.0}, "mean_abs_error_pct": 100.0},
        },
        "contrasts": {
            "closer_same_lob_minus_none": {"estimate_pp": 11.2, "cluster_ci95_pp": [3.0, 19.0]},
            "median_error_same_lob_minus_none": {"estimate_median_pp": -10.0, "cluster_ci95_pp": [-20.0, -2.0]},
            "closer_same_lob_minus_shuffled": {"estimate_pp": 8.0, "cluster_ci95_pp": [2.0, 14.0]},
            "closer_random_minus_none": {"estimate_pp": 1.0, "cluster_ci95_pp": [-5.0, 7.0]},
            "closer_random_minus_shuffled": {"estimate_pp": 0.5, "cluster_ci95_pp": [-4.0, 5.0]},
        },
        "chainladder_mean_abs_error_pct": 200.0,
        "guard": {"guard_broken": False},
        "harness_fidelity": {"passed": True},
    }


def test_decide_verdict_follows_bar_and_falsifier() -> None:
    go = fc.decide_verdict(_base_metrics())
    assert go["verdict"] == "CONFIRMED" and go["decision"] == "Go"

    m = _base_metrics()
    m["contrasts"]["closer_same_lob_minus_none"] = {"estimate_pp": 1.0, "cluster_ci95_pp": [-2.0, 4.0]}
    ref = fc.decide_verdict(m)
    assert ref["verdict"] == "REFUTED" and ref["decision"] == "No-go"

    m = _base_metrics()
    m["guard"]["guard_broken"] = True
    ref_guard = fc.decide_verdict(m)
    assert ref_guard["verdict"] == "REFUTED"

    m = _base_metrics()
    m["arms"]["same_lob"]["mean_abs_error_pct"] = 250.0
    ref_mean = fc.decide_verdict(m)
    assert ref_mean["verdict"] == "REFUTED"

    m = _base_metrics()
    m["contrasts"]["median_error_same_lob_minus_none"] = {"estimate_median_pp": 1.0,
                                                           "cluster_ci95_pp": [-1.0, 2.0]}
    mid = fc.decide_verdict(m)
    assert mid["falsifier_hit"] is False and mid["bar_met"] is False
    assert mid["verdict"] == "UNRESOLVED" and mid["decision"] == "Inconclusive"


def test_paired_cluster_median_bootstrap_deterministic() -> None:
    rng = np.random.default_rng(0)
    diffs = rng.normal(0, 1, size=40)
    clusters = np.array([f"t{i % 10}" for i in range(40)], dtype=object)
    a = fc.paired_cluster_median_bootstrap(diffs, clusters, n_resamples=100, seed=7)
    b = fc.paired_cluster_median_bootstrap(diffs, clusters, n_resamples=100, seed=7)
    assert a == b
    assert a["cluster_ci_low"] <= a["estimate_median"] <= a["cluster_ci_high"]
