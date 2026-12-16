"""P2 (#44): per-cell paid-increment hurdle arithmetic, fallback, sampling and verdict gates."""
from __future__ import annotations

import numpy as np
import pytest

from tabpfn_reserving import paid_hurdle
from tabpfn_reserving.triangle import Triangle


def _paid_triangle(n: int = 7, seed: int = 1) -> Triangle:
    rng = np.random.default_rng(seed)
    values = np.full((n, n), np.nan)
    for a in range(n):
        level = 100.0 + 10.0 * a
        values[a, 0] = level
        for d in range(1, n - a):
            # Mix positive and zero increments while keeping the cumulative level positive.
            inc = 0.0 if (a + d) % 4 == 0 else float(10 + rng.integers(0, 8))
            values[a, d] = level + inc
            level = values[a, d]
    # One explicit negative increment (still positive cumulative) for the non-positive class.
    if n >= 5:
        values[4, 0] = 100.0
        values[4, 1] = 95.0
    return Triangle(name="synthetic-paid", values=values, columns=["CumPaidLoss"],
                    origin=[str(2000 + a) for a in range(n)], ages=list(range(n)))


class _StubClassifier:
    classes_ = np.array([0, 1])

    def __init__(self, p: float = 0.4):
        self.p = p
        self.fit_called = False

    def fit(self, X, y):  # noqa: ANN001, ANN201
        self.fit_called = True
        return self

    def predict_proba(self, X):  # noqa: ANN001, ANN201
        col = np.full(len(X), self.p, dtype=float)
        return np.column_stack([1.0 - col, col])


class _StubRegressor:
    def __init__(self):
        self.fit_n = None

    def fit(self, X, y):  # noqa: ANN001, ANN201
        self.fit_n = len(X)
        return self

    def predict(self, X, output_type: str = "mean", quantiles=None):  # noqa: ANN001, ANN201
        n = len(X)
        if output_type == "full":
            class Crit:
                borders = np.array([0.0, 1.0, 2.0], dtype=float)
            return {"criterion": Crit(), "logits": np.zeros((n, 2), dtype=float)}
        return np.zeros(n, dtype=float)


def test_training_rows_use_anchor_clamp_and_binary_event() -> None:
    tri = _paid_triangle()
    X, y_bin, y_pos = paid_hurdle.training_rows(tri, anchor=4)
    assert X.ndim == 2 and X.shape[1] == 10
    assert len(X) == len(y_bin) and len(y_bin) > 0
    assert set(np.unique(y_bin)).issubset({0, 1})
    assert (y_bin == 0).any(), "synthetic triangle should contain a non-positive increment label"
    assert (y_bin == 1).any(), "synthetic triangle should contain a positive increment label"
    assert len(y_pos) == int(y_bin.sum())
    # Training rows must never use a label cell beyond the evaluation anchor (a + d <= anchor).
    # Recompute the expected number of observed transition cells from the triangle itself.
    expected = 0
    for kp in range(2, 4):
        for a in range(kp + 1):
            for d in range(kp - a + 1, 4 - a + 1):
                prev, cur = tri.values[a, d - 1], tri.values[a, d]
                if np.isfinite(prev) and np.isfinite(cur):
                    expected += 1
    assert len(y_bin) == expected


def test_query_rows_cover_every_future_cell() -> None:
    tri = _paid_triangle(n=7)
    X, cells = paid_hurdle.query_rows(tri, anchor=4)
    expected = [(a, d) for a in range(5) for d in range(4 - a + 1, 7 - a)]
    assert cells == expected
    assert X.shape == (len(expected), 10)


def test_one_class_unit_uses_smoothed_fallback_not_classifier() -> None:
    tri = _paid_triangle()
    # Make every observed increment strictly positive by reconstructing a monotone triangle.
    n = tri.n
    values = np.full((n, n), np.nan)
    for a in range(n):
        level = 100.0 + a
        values[a, 0] = level
        for d in range(1, n - a):
            level += 5.0
            values[a, d] = level
    tri_pos = Triangle(name="monotone", values=values, columns=["CumPaidLoss"],
                       origin=tri.origin, ages=tri.ages)
    called = {"classifier": False}

    def classifier_factory():
        called["classifier"] = True
        return _StubClassifier(0.5)

    out = paid_hurdle.sample_hurdle_reserve(
        tri_pos, anchor=4, n_draws=50, draw_seed=0,
        classifier_factory=classifier_factory,
        regressor_factory=lambda: _StubRegressor(),
    )
    assert called["classifier"] is False
    assert out["classifier_fitted"] is False
    assert out["fallback_probability"] == pytest.approx(
        (out["n_positive_rows"] + 0.5) / (out["n_train_rows"] + 1.0)
    )
    assert out["samples"].shape == (50,)
    assert np.isfinite(out["samples"]).all()
    assert (out["samples"] >= 0).all()


def test_two_class_unit_fits_classifier_and_returns_bar_bins_draws() -> None:
    tri = _paid_triangle()
    called = {"classifier": False}

    def classifier_factory():
        called["classifier"] = True
        return _StubClassifier(0.4)

    out = paid_hurdle.sample_hurdle_reserve(
        tri, anchor=4, n_draws=40, draw_seed=0,
        classifier_factory=classifier_factory,
        regressor_factory=lambda: _StubRegressor(),
    )
    assert called["classifier"] is True
    assert out["classifier_fitted"] is True
    assert out["fallback_probability"] is None
    assert out["n_query_cells"] == 10
    assert out["severity_info"]["method"] == "bar-bins"
    assert out["samples"].shape == (40,)
    assert (out["samples"] >= 0).all()


def test_zero_positive_unit_uses_degenerate_zero_severity() -> None:
    tri = _paid_triangle()
    n = tri.n
    values = np.full((n, n), np.nan)
    for a in range(n):
        # Strictly non-increasing cumulative paid levels: every increment is non-positive.
        level = 100.0 + a
        values[a, 0] = level
        for d in range(1, n - a):
            values[a, d] = level
    tri_nonpos = Triangle(name="nonpositive", values=values, columns=["CumPaidLoss"],
                          origin=tri.origin, ages=tri.ages)
    called = {"classifier": False, "regressor": False}

    def classifier_factory():
        called["classifier"] = True
        return _StubClassifier(0.5)

    def regressor_factory():
        called["regressor"] = True
        return _StubRegressor()

    out = paid_hurdle.sample_hurdle_reserve(
        tri_nonpos, anchor=4, n_draws=25, draw_seed=0,
        classifier_factory=classifier_factory,
        regressor_factory=regressor_factory,
    )
    assert called == {"classifier": False, "regressor": False}
    assert out["classifier_fitted"] is False
    assert out["severity_fitted"] is False
    assert out["severity_info"]["method"] == "degenerate-zero"
    assert np.all(out["samples"] == 0.0)


def test_sample_is_deterministic_for_same_seed() -> None:
    tri = _paid_triangle()
    kwargs = dict(anchor=4, n_draws=30, draw_seed=7,
                  classifier_factory=lambda: _StubClassifier(0.4),
                  regressor_factory=lambda: _StubRegressor())
    a = paid_hurdle.sample_hurdle_reserve(tri, **kwargs)["samples"]
    b = paid_hurdle.sample_hurdle_reserve(tri, **kwargs)["samples"]
    assert np.array_equal(a, b)


def _arm_record(actual: float, *, covered_90: bool, covered_95: bool,
                pinball: float, crps: float) -> dict:
    out = {"pinball": pinball, "crps": crps, "median": actual, "mean": actual}
    for lv, ok in ((50, covered_90), (75, covered_90), (90, covered_90), (95, covered_95), (99, covered_95)):
        if ok:
            out[f"lo_{lv}"] = actual - 1.0
            out[f"hi_{lv}"] = actual + 1.0
        else:
            out[f"lo_{lv}"] = actual + 100.0
            out[f"hi_{lv}"] = actual + 200.0
    return out


def _analysis_rows(n: int = 20, *, cov90: int | None = None, cov95: int | None = None,
                   hurdle_shift: float = -1.0) -> list[dict]:
    cov90 = int(round(0.9 * n)) if cov90 is None else cov90
    cov95 = int(round(0.95 * n)) if cov95 is None else cov95
    rows = []
    for i in range(n):
        actual = 100.0
        base_cov90 = i < int(round(0.9 * n))
        base_cov95 = i < int(round(0.95 * n))
        rows.append({
            "unit": f"u{i}", "triangle": f"tri-{i % 4}", "actual": actual,
            "baseline": _arm_record(actual, covered_90=base_cov90, covered_95=base_cov95,
                                    pinball=10.0, crps=10.0),
            "hurdle": _arm_record(actual, covered_90=i < cov90, covered_95=i < cov95,
                                  pinball=10.0 + hurdle_shift, crps=10.0 + hurdle_shift),
        })
    return rows


def test_analysis_verdicts_follow_approved_bar_and_falsifier() -> None:
    confirmed = paid_hurdle.analyze_units(
        _analysis_rows(20), expected_n=None, resamples=200, seed=7
    )
    assert confirmed["verdict"] == "CONFIRMED" and confirmed["decision"] == "Go"

    low95 = paid_hurdle.analyze_units(
        _analysis_rows(20, cov95=16), expected_n=None, resamples=200, seed=7
    )
    assert low95["coverage"]["hurdle"]["95"]["estimate_pct"] == pytest.approx(80.0)
    assert low95["falsifier"]["coverage_95_at_or_below_ceiling"] is True
    assert low95["verdict"] == "REFUTED" and low95["decision"] == "No-go"

    no_score = paid_hurdle.analyze_units(
        _analysis_rows(20, hurdle_shift=0.0), expected_n=None, resamples=200, seed=7
    )
    assert no_score["falsifier"]["scoring_no_better"] is True
    assert no_score["verdict"] == "REFUTED"

    # 18/20 = 90% 95-coverage: >86% (no falsifier) but outside the [92.8, 97.2] bar with good scoring.
    boundary = paid_hurdle.analyze_units(
        _analysis_rows(20, cov95=18), expected_n=None, resamples=200, seed=7
    )
    assert boundary["falsifier"]["falsifier_hit"] is False
    assert boundary["verdict"] == "UNRESOLVED"


def test_analysis_refuses_partial_cohort() -> None:
    with pytest.raises(ValueError, match="expected 455"):
        paid_hurdle.analyze_units(_analysis_rows(20), expected_n=455, resamples=100)
