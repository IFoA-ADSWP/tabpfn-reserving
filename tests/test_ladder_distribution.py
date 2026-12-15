"""H2 / R3 (#38): ladder arithmetic, edge cases, scoring rules, verdict gates and runner refusals."""
from __future__ import annotations

import copy
import json
import pathlib
import sys

import numpy as np
import pytest

from tabpfn_reserving import ladder
from tabpfn_reserving.cluster import ReproductionError, load_jsonl
from tabpfn_reserving.triangle import Triangle, target_ages

ROOT = pathlib.Path(__file__).resolve().parents[1]
COVERAGE = ROOT / "results" / "fleet" / "coverage.jsonl"
FLEET = ROOT / "results" / "fleet" / "clrd-IncurLoss.jsonl"


class _StubClassifier:
    """Deterministic classifier: fixed positive-class probability, no model fit."""

    classes_ = np.array([0, 1])

    def __init__(self, p: float = 0.7):
        self.p = p

    def fit(self, X, y):  # noqa: ANN001, ANN201
        self.y = np.asarray(y)
        return self

    def predict_proba(self, X):  # noqa: ANN001, ANN201
        col = np.full(len(X), self.p, dtype=float)
        return np.column_stack([1.0 - col, col])


def _noisy_triangle(n: int = 7, seed: int = 1) -> Triangle:
    rng = np.random.default_rng(seed)
    values = np.full((n, n), np.nan)
    for a in range(n):
        level = 100.0 * (a + 1)
        values[a, 0] = level
        for d in range(1, n - a):
            level *= 1.2 * (1.0 + 0.15 * rng.normal())
            values[a, d] = max(level, 1.0)
    return Triangle(
        name="synthetic", values=values, columns=["loss"],
        origin=[str(2000 + a) for a in range(n)], ages=list(range(n)),
    )


# ---------------------------------------------------------------------------------------------
# Threshold ladder and survival rebuild arithmetic
# ---------------------------------------------------------------------------------------------

def test_thresholds_are_mean_plus_standard_normal_quantile_times_sd() -> None:
    y = np.array([0.0, 1.0, 2.0, 3.0])
    built = ladder.build_thresholds(y)
    assert built["mean"] == pytest.approx(1.5)
    assert built["sd"] == pytest.approx(np.std(y, ddof=0))
    z = ladder.standard_normal_quantiles()
    assert z[0] == pytest.approx(-2.326347874, rel=1e-8)
    assert z[-1] == pytest.approx(2.326347874, rel=1e-8)
    assert np.all(np.diff(built["thresholds"]) > 0)
    assert np.allclose(built["thresholds"], built["mean"] + z * built["sd"])
    assert len(built["thresholds"]) == len(ladder.LADDER_LEVELS) == 9

    # Negative labels are valid finite labels and must not be clipped or invented.
    negative = ladder.build_thresholds(np.array([-3.0, -2.0, -1.0, 0.0]))
    assert np.isfinite(negative["thresholds"]).all()
    assert negative["mean"] == pytest.approx(-1.5)


def test_threshold_ladder_refuses_non_positive_sd_and_non_finite_labels() -> None:
    with pytest.raises(ladder.LadderError, match="non-positive"):
        ladder.build_thresholds(np.ones(5))
    with pytest.raises(ladder.LadderError, match="non-finite"):
        ladder.build_thresholds(np.array([1.0, np.nan, 2.0]))
    with pytest.raises(ladder.LadderError, match="no training labels|non-finite"):
        ladder.build_thresholds(np.array([]))
    with pytest.raises(ladder.LadderError, match="CDF level"):
        ladder.standard_normal_quantiles((0.0, 0.5))


def test_constant_class_rungs_are_constants_not_model_failures() -> None:
    X = np.arange(12.0).reshape(6, 2)
    Xq = np.zeros((3, 2))
    y = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    calls = []

    def factory():
        calls.append(1)
        return _StubClassifier(0.6)

    fitted = ladder.fit_survival_ladder(X, y, Xq, classifier_factory=factory)
    status = fitted["rung_status"]
    assert status[0] == "constant_1" and status[-1] == "constant_0"
    assert np.all(fitted["raw_survival"][:, 0] == 1.0)
    assert np.all(fitted["raw_survival"][:, -1] == 0.0)
    assert calls and len(calls) == sum(s == "model" for s in status)
    assert fitted["n_constant_rungs"] == sum(s != "model" for s in status)
    assert np.allclose(fitted["survival"][:, status.index("model")], 0.6)


def test_non_monotone_predictions_are_enforced_and_counted() -> None:
    raw = np.array([[0.9, 0.95, 0.2], [0.5, 0.5, 0.5]])
    mono = ladder.enforce_monotone_survival(raw)
    assert np.allclose(mono[0], [0.9, 0.9, 0.2])
    assert np.all(np.diff(mono, axis=1) <= 0)
    assert np.all((mono >= 0) & (mono <= 1))

    probs = [0.95, 0.2, 0.8]
    calls = {"k": 0}

    class BadClassifier(_StubClassifier):
        def __init__(self, p: float):
            super().__init__(p)

        def predict_proba(self, X):  # noqa: ANN001, ANN201
            col = np.full(len(X), self.p, dtype=float)
            return np.column_stack([1.0 - col, col])

    def factory():
        p = probs[calls["k"] % len(probs)]
        calls["k"] += 1
        return BadClassifier(p)

    X = np.arange(12.0).reshape(6, 2)
    y = np.linspace(0.0, 1.0, 6)
    fitted = ladder.fit_survival_ladder(X, y, np.zeros((3, 2)), classifier_factory=factory)
    assert fitted["monotone_adjustments"] > 0
    assert np.all(np.diff(fitted["survival"], axis=1) <= 0)


def test_non_finite_classifier_probabilities_are_refused() -> None:
    from tabpfn_reserving import ladder

    class NanClassifier(_StubClassifier):
        def predict_proba(self, X):  # noqa: ANN001, ANN201
            out = np.column_stack([np.full(len(X), np.nan), np.full(len(X), np.nan)])
            return out

    X = np.arange(12.0).reshape(6, 2)
    y = np.linspace(0.0, 1.0, 6)
    with pytest.raises(ladder.LadderError, match="non-finite"):
        ladder.fit_survival_ladder(
            X, y, np.zeros((2, 2)), classifier_factory=lambda: NanClassifier(0.5)
        )


# ---------------------------------------------------------------------------------------------
# Interpolation and inverse-CDF sampling
# ---------------------------------------------------------------------------------------------

def test_inverse_cdf_is_piecewise_linear_between_rungs_and_clamped_at_endpoints() -> None:
    thresholds = np.array([1.0, 2.0, 3.0])
    cdf = np.array([0.25, 0.75, 1.0])
    u = np.array([0.0, 0.10, 0.25, 0.50, 0.75, 1.0])
    got = ladder.inverse_cdf_row(thresholds, cdf, u)
    assert np.allclose(got, [1.0, 1.0, 1.0, 1.5, 2.0, 3.0])

    # Non-decreasing CDF and strictly increasing thresholds are required.
    with pytest.raises(ladder.LadderError, match="non-decreasing"):
        ladder.inverse_cdf_row(thresholds, np.array([0.5, 0.4, 0.8]), np.array([0.5]))
    with pytest.raises(ladder.LadderError, match="increase"):
        ladder.inverse_cdf_row(np.array([1.0, 1.0, 3.0]), cdf, np.array([0.5]))
    with pytest.raises(ladder.LadderError, match="uniform draws"):
        ladder.inverse_cdf_row(thresholds, cdf, np.array([1.1]))


def test_sampling_from_survival_uses_the_rebuilt_cdf_and_respects_rungs() -> None:
    thresholds = np.array([1.0, 2.0, 3.0])
    # Row 0: S = [0.75, 0.25, 0.0] -> CDF [0.25, 0.75, 1.0]
    # Row 1: S = [1.00, 1.00, 0.5] -> CDF [0.00, 0.00, 0.5], i.e. always above the second rung.
    survival = np.array([[0.75, 0.25, 0.0], [1.0, 1.0, 0.5]])
    draws = ladder.sample_from_survival(thresholds, survival, 4000, np.random.default_rng(0))
    assert draws.shape == (4000, 2)
    assert np.all((draws >= 1.0) & (draws <= 3.0))
    # The first row's median should sit near the CDF=0.5 interpolation point 1.5.
    assert np.median(draws[:, 0]) == pytest.approx(1.5, abs=0.1)
    # Row 1 is always above threshold 2; u >= 0.5 clamps at the top rung 3.
    assert np.all((draws[:, 1] >= 2.0) & (draws[:, 1] <= 3.0))
    assert np.any(draws[:, 1] == 3.0)


# ---------------------------------------------------------------------------------------------
# Origin combination, direct ladder reserve and edge cases
# ---------------------------------------------------------------------------------------------

def test_combine_delta_samples_matches_direct_arm_arithmetic() -> None:
    d = np.array([[1.0, 2.0], [0.5, 1.5]])
    cl = np.array([2.0, 3.0])
    base = np.array([10.0, 20.0])
    expected = np.array([
        1.0 * 2.0 * 10.0 + 2.0 * 3.0 * 20.0 - 30.0,
        0.5 * 2.0 * 10.0 + 1.5 * 3.0 * 20.0 - 30.0,
    ])
    assert np.allclose(ladder.combine_delta_samples(d, cl, base), expected)
    with pytest.raises(ladder.LadderError, match="same origins"):
        ladder.combine_delta_samples(d, np.array([1.0]), base)


def test_ladder_reserve_direct_is_finite_and_uses_ladder_metadata() -> None:
    tri = _noisy_triangle()
    out = ladder.ladder_reserve_direct(
        tri, 4, 100, np.random.default_rng(0), train_anchors=[2, 3],
        targets=target_ages(tri.n, "backtest"),
        classifier_factory=lambda: _StubClassifier(0.4),
    )
    assert out["samples"] is not None and out["samples"].shape == (100,)
    assert np.isfinite(out["samples"]).all()
    assert np.isfinite(out["reserve"])
    assert len(out["thresholds"]) == 9
    assert out["distribution_route"] == "ladder-survival"
    assert out["draws_method"] == "inverse-cdf"
    # A point-only call still produces a deterministic inverse-CDF point.
    point_only = ladder.ladder_reserve_direct(
        tri, 4, 0, np.random.default_rng(0), train_anchors=[2, 3],
        targets=target_ages(tri.n, "backtest"),
        classifier_factory=lambda: _StubClassifier(0.4),
    )
    assert point_only["samples"] is None
    assert point_only["reserve"] == pytest.approx(out["reserve"], rel=1e-12)


def test_ladder_reserve_direct_skips_no_rows_and_refuses_when_no_future() -> None:
    tri = _noisy_triangle()
    # Anchor at the last observed diagonal has no backtest future cells: empty result, not a crash.
    out = ladder.ladder_reserve_direct(
        tri, tri.n - 1, 50, np.random.default_rng(0), train_anchors=[2, 3],
        targets=target_ages(tri.n, "backtest"),
        classifier_factory=lambda: _StubClassifier(0.4),
    )
    assert out["origins"] == []
    assert out["samples"] is None


# ---------------------------------------------------------------------------------------------
# Proper scoring rules and coverage arithmetic
# ---------------------------------------------------------------------------------------------

def test_crps_and_pinball_match_hand_arithmetic() -> None:
    assert ladder.crps_empirical([0.0, 2.0], 1.0) == pytest.approx(0.5)
    assert ladder.crps_empirical([5.0, 5.0, 5.0], 5.0) == pytest.approx(0.0)
    assert ladder.crps_empirical([2.0, 0.0], 1.0) == pytest.approx(0.5)
    # Pinball at tau=0.9 for sample [0, 10]: q_0.9=9, actual=5 -> max(0.9*-4, -0.1*-4)=0.4.
    assert ladder.pinball_loss([0.0, 10.0], 5.0, 0.9) == pytest.approx(0.4)
    assert ladder.pinball_loss([0.0, 10.0], 10.0, 0.9) == pytest.approx(0.9)
    with pytest.raises(ladder.LadderError, match="pinball level"):
        ladder.pinball_loss([0.0, 1.0], 0.5, 1.0)
    with pytest.raises(ladder.LadderError, match="finite"):
        ladder.crps_empirical([0.0, np.nan], 0.5)


def test_coverage_bounds_and_tail_flags_are_exact() -> None:
    samples = np.arange(101, dtype=float)
    bounds = ladder.coverage_bounds(samples, 50.0)
    assert bounds["covered_90"] is True
    assert bounds["lo_90"] == pytest.approx(np.quantile(samples, 0.05))
    assert bounds["hi_90"] == pytest.approx(np.quantile(samples, 0.95))
    assert bounds["upper_miss_95"] is False
    assert bounds["lower_miss_95"] is False

    above = ladder.coverage_bounds(samples, 200.0)
    assert above["upper_miss_95"] is True
    assert above["covered_95"] is False
    assert above["lower_miss_95"] is False

    below = ladder.coverage_bounds(samples, -1.0)
    assert below["lower_miss_95"] is True
    assert below["covered_95"] is False
    assert below["upper_miss_95"] is False


# ---------------------------------------------------------------------------------------------
# Analysis: verdict gates, bootstrap and baseline reproduction
# ---------------------------------------------------------------------------------------------

def _arm_dict(actual: float, covered_levels: set[int], pinball: float, crps: float) -> dict:
    out = {"pinball": pinball, "crps": crps, "median": actual, "mean": actual, "point": actual}
    for lv in ladder.COVERAGE_LEVELS:
        if lv in covered_levels:
            lo, hi = actual - 1.0, actual + 1.0
        else:
            lo, hi = actual - 100.0, actual - 10.0
        out[f"lo_{lv}"] = lo
        out[f"hi_{lv}"] = hi
        out[f"covered_{lv}"] = lo <= actual <= hi
        out[f"upper_miss_{lv}"] = actual > hi
        out[f"lower_miss_{lv}"] = actual < lo
    return out


def _rows(n: int = 20, *, ladder_cov95: int | None = None,
          ladder_cov90: int | None = None, ladder_diff: tuple[float, float] = (-1.0, -1.0),
          clusters: int = 4) -> list[dict]:
    cov95 = n if ladder_cov95 is None else ladder_cov95
    cov90 = int(round(0.9 * n)) if ladder_cov90 is None else ladder_cov90
    rows = []
    for i in range(n):
        base_cov = {lv for lv in ladder.COVERAGE_LEVELS if i < int(round(n * lv / 100.0))}
        lad_cov = {lv for lv in ladder.COVERAGE_LEVELS if i < int(round(n * lv / 100.0))}
        if i >= cov95:
            lad_cov.discard(95)
        if i >= cov90:
            lad_cov.discard(90)
        actual = 100.0
        rows.append({
            "unit": f"u{i}", "triangle": f"tri-{i % clusters}", "actual": actual,
            "baseline": _arm_dict(actual, base_cov, 10.0, 10.0),
            "ladder": _arm_dict(actual, lad_cov, 10.0 + ladder_diff[0], 10.0 + ladder_diff[1]),
        })
    return rows


def test_analysis_go_when_coverage_in_band_and_scoring_better() -> None:
    rows = _rows(20)
    result = ladder.analyze_units(
        rows, expected_n=None, baseline_expected=None, resamples=200, seed=7
    )
    assert result["coverage"]["ladder"]["90"]["estimate_pct"] == pytest.approx(90.0)
    assert result["coverage"]["ladder"]["95"]["estimate_pct"] == pytest.approx(95.0)
    assert result["bar"]["within_band_90"] and result["bar"]["within_band_95"]
    assert result["scoring"]["pinball"]["ladder_better"] is True
    assert result["scoring"]["crps"]["ladder_better"] is True
    assert result["falsifier"]["falsifier_hit"] is False
    assert result["verdict"] == "CONFIRMED"
    assert result["decision"] == "Go"


def test_analysis_falsifier_fires_on_low_95_coverage_or_no_scoring_gain() -> None:
    low_cov = ladder.analyze_units(
        _rows(20, ladder_cov95=16), expected_n=None, baseline_expected=None,
        resamples=200, seed=7,
    )
    assert low_cov["coverage"]["ladder"]["95"]["estimate_pct"] == pytest.approx(80.0)
    assert low_cov["falsifier"]["coverage_95_at_or_below_ceiling"] is True
    assert low_cov["falsifier"]["falsifier_hit"] is True
    assert low_cov["verdict"] == "REFUTED"
    assert low_cov["decision"] == "No-go"

    no_score = ladder.analyze_units(
        _rows(20, ladder_diff=(0.0, 0.0)), expected_n=None, baseline_expected=None,
        resamples=200, seed=7,
    )
    assert no_score["falsifier"]["scoring_no_better"] is True
    assert no_score["falsifier"]["falsifier_hit"] is True
    assert no_score["verdict"] == "REFUTED"


def test_analysis_is_unresolved_at_power_boundary_and_when_scores_are_mixed() -> None:
    # 18/20 = 90% 95-coverage: >86% but below 92.8% -> not a falsifier, not confirmed.
    boundary = ladder.analyze_units(
        _rows(20, ladder_cov95=18), expected_n=None, baseline_expected=None,
        resamples=200, seed=7,
    )
    assert boundary["falsifier"]["falsifier_hit"] is False
    assert boundary["verdict"] == "UNRESOLVED"
    assert boundary["decision"] == "Inconclusive"

    mixed = ladder.analyze_units(
        _rows(20, ladder_diff=(-1.0, 1.0)), expected_n=None, baseline_expected=None,
        resamples=200, seed=7,
    )
    assert mixed["falsifier"]["scoring_mixed"] is True
    assert mixed["falsifier"]["falsifier_hit"] is False
    assert mixed["verdict"] == "UNRESOLVED"


def test_analysis_reports_tail_diagnostics_and_paired_cluster_bootstrap() -> None:
    result = ladder.analyze_units(
        _rows(20, ladder_cov95=16), expected_n=None, baseline_expected=None,
        resamples=300, seed=11,
    )
    tails = result["tail_diagnostics"]["ladder"]
    assert tails["95"]["nominal_each_tail_pct"] == pytest.approx(2.5)
    assert tails["99"]["nominal_each_tail_pct"] == pytest.approx(0.5)
    assert tails["95"]["upper_miss"]["estimate_pct"] == pytest.approx(20.0)
    diff = np.array([1.0, -1.0, 2.0, -2.0])
    clusters = ["a", "a", "b", "b"]
    boot = ladder.paired_cluster_bootstrap(diff, clusters, n_resamples=500, seed=3)
    assert boot["estimate"] == pytest.approx(0.0)
    assert boot["cluster_ci_low"] <= 0.0 <= boot["cluster_ci_high"]
    boot_again = ladder.paired_cluster_bootstrap(diff, clusters, n_resamples=500, seed=3)
    assert boot_again["cluster_ci_low"] == boot["cluster_ci_low"]


def test_analysis_refuses_partial_cohort_and_non_reproducing_baseline() -> None:
    with pytest.raises(ValueError, match="expected 464"):
        ladder.analyze_units(_rows(20), expected_n=464, baseline_expected=None, resamples=100)

    rows = _rows(20)
    # Force baseline coverage at 50% to something other than the recorded 39.2%.
    for row in rows:
        arm = row["baseline"]
        arm["lo_50"], arm["hi_50"] = 99.0, 101.0
    wrong = {50: 99.9, 75: 59.9, 90: 78.0, 95: 84.7}
    with pytest.raises(ReproductionError, match="baseline"):
        ladder.analyze_units(rows, expected_n=None, baseline_expected=wrong, resamples=100)


# ---------------------------------------------------------------------------------------------
# Runner: lazy unit path, refusals and UNTESTED registration
# ---------------------------------------------------------------------------------------------

def test_runner_fit_unit_builds_both_arms_without_a_real_model(monkeypatch) -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    import ladder_distribution as runner

    class StubRegressor:
        def fit(self, X, y):  # noqa: ANN001, ANN201
            return self

        def predict(self, X, output_type: str = "mean", quantiles=None):  # noqa: ANN001, ANN201
            n = len(X)
            if output_type == "full":
                raise RuntimeError("no bar borders in stub -> quantile route")
            if output_type == "quantiles":
                levels = np.asarray(quantiles, dtype=float)
                grid = np.linspace(0.8, 1.2, len(levels))
                return np.tile(grid[:, None], (1, n))
            return np.ones(n)

    monkeypatch.setattr(
        runner.arm, "make_model", lambda backend="local", device="cpu": StubRegressor()
    )
    monkeypatch.setattr(
        runner.ladder, "make_classifier", lambda device="cpu": _StubClassifier(0.35)
    )
    tri = _noisy_triangle()
    fitted = runner._fit_unit(tri, 4, draws=50, draw_seed=0)
    for arm_name in ("baseline", "ladder"):
        arm = fitted[arm_name]
        for field in ("point", "median", "mean", "pinball", "crps", "lo_95", "hi_95",
                      "covered_95", "covered_99"):
            assert field in arm
            assert np.isfinite(float(arm[field]))
    assert len(fitted["ladder"]["thresholds"]) == 9
    assert fitted["actual"] == pytest.approx(tri.actual_future(4))


def test_runner_refuses_broken_cohort_before_any_fit(tmp_path, monkeypatch, capsys) -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    import ladder_distribution as runner

    coverage = copy.deepcopy(load_jsonl(COVERAGE))
    bad = tmp_path / "coverage_missing.jsonl"
    bad.write_text("\n".join(json.dumps(r) for r in coverage[:-1]) + "\n")

    def fail(*args, **kwargs):  # noqa: ANN002, ANN003
        raise AssertionError("a model fit was attempted despite a broken cohort")

    monkeypatch.setattr(runner, "_fit_unit", fail)
    monkeypatch.setattr(sys, "argv", [
        "ladder_distribution.py", "--coverage", str(bad), "--fleet", str(FLEET),
        "--validate-only",
    ])
    assert runner.main() == 2
    assert "REFUSED" in capsys.readouterr().out


def test_runner_refuses_non_reproducing_point_estimates(tmp_path, monkeypatch, capsys) -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    import ladder_distribution as runner

    coverage = copy.deepcopy(load_jsonl(COVERAGE))
    coverage[0]["point"] = coverage[0]["point"] + 1.0
    bad = tmp_path / "coverage_bad_point.jsonl"
    bad.write_text("\n".join(json.dumps(r) for r in coverage) + "\n")

    monkeypatch.setattr(sys, "argv", [
        "ladder_distribution.py", "--coverage", str(bad), "--fleet", str(FLEET),
        "--validate-only",
    ])
    assert runner.main() == 2
    assert "REFUSED" in capsys.readouterr().out


def test_runner_validate_only_passes_on_frozen_cohort(monkeypatch, capsys) -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    import ladder_distribution as runner

    monkeypatch.setattr(sys, "argv", ["ladder_distribution.py", "--validate-only"])
    assert runner.main() == 0
    assert "reproduce" in capsys.readouterr().out


def test_runner_merge_part_files_orders_and_deduplicates(tmp_path) -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    import ladder_distribution as runner

    coverage_rows = [{"unit": "u0"}, {"unit": "u1"}, {"unit": "u2"}]
    units = tmp_path / "units.jsonl"
    units.write_text(json.dumps({"unit": "u1", "src": "old"}) + "\n")
    (tmp_path / "units.part-00.jsonl").write_text(
        json.dumps({"unit": "u1", "src": "part"}) + "\n" + json.dumps({"unit": "u0"}) + "\n"
    )
    (tmp_path / "units.part-01.jsonl").write_text(json.dumps({"unit": "u2"}) + "\n")
    merged = runner._merge_part_files(units, coverage_rows)
    assert [r["unit"] for r in merged] == ["u0", "u1", "u2"]
    assert merged[1]["src"] == "old"
    assert json.loads(units.read_text().splitlines()[1])["unit"] == "u1"
    assert not list(tmp_path.glob("units.part-*.jsonl"))


def test_runner_register_only_writes_untested_record(tmp_path, monkeypatch, capsys) -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    import ladder_distribution as runner

    monkeypatch.setattr(runner, "_preflight_triangles", lambda rows, sample=None: None)
    out_dir = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", [
        "ladder_distribution.py", "--register-only", "--out-dir", str(out_dir),
    ])
    assert runner.main() == 0
    assert "UNTESTED" in capsys.readouterr().out
    artifact = json.loads((out_dir / "artifact.json").read_text())
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert artifact["status"] == "UNTESTED"
    assert artifact["verdict"] == "UNTESTED"
    assert artifact["result"] is None
    assert manifest["status"] == "UNTESTED"
    assert manifest["issue"] == 38
    assert (out_dir / "FINDINGS.md").exists()
    assert (out_dir / "run.log").exists()
    assert not (out_dir / "units.jsonl").exists(), "registration must not fabricate unit results"
