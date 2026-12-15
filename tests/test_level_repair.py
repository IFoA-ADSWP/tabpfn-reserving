"""H1 / R1 (#35): the exposure-anchored BF/CapeCod prior, leakage, paired baseline and refusals."""
from __future__ import annotations

import copy
import json
import pathlib
import sys

import numpy as np
import pytest

from tabpfn_reserving import arm
from tabpfn_reserving.cluster import (
    closer_than_baseline_outcomes,
    load_jsonl,
    median_move_off_reference_pct,
)
from tabpfn_reserving.triangle import (
    Triangle,
    assert_anchor_observable,
    bf_prior,
    bf_prior_level,
    bf_prior_reserve,
    cape_cod_apriori_loss_ratio,
    direct_training_rows,
    percent_developed,
    target_ages,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
COVERAGE = ROOT / "results" / "fleet" / "coverage.jsonl"
FLEET = ROOT / "results" / "fleet" / "clrd-IncurLoss.jsonl"


def _synthetic_triangle(n: int = 6, growth: float = 1.25) -> Triangle:
    """A monotone cumulitive triangle with exact constant age-to-age factors and a premium vector."""
    values = np.full((n, n), np.nan)
    for a in range(n):
        for d in range(n - a):
            values[a, d] = 100.0 * (a + 1) * (growth ** d)
    premium = np.array([1000.0 + 100.0 * a for a in range(n)])
    return Triangle(
        name="synthetic",
        values=values,
        columns=["loss"],
        origin=[str(2000 + a) for a in range(n)],
        ages=list(range(n)),
        premium=premium,
    )


class StubOne:
    """Predicts a correction of 1.0 everywhere: should reproduce the BF prior exactly."""

    def fit(self, X, y):  # noqa: ANN001, ANN201
        return self

    def predict(self, X, output_type: str = "mean", quantiles=None):  # noqa: ANN001, ANN201
        n = len(X)
        if output_type == "quantiles":
            levels = np.asarray(quantiles, dtype=float)
            return np.tile(np.ones(n), (len(levels), 1))
        return np.ones(n)


# ---------------------------------------------------------------------------------------------
# Prior arithmetic and the CapeCod pin
# ---------------------------------------------------------------------------------------------

def test_bf_prior_arithmetic_is_hand_checkable() -> None:
    tri = _synthetic_triangle()
    anchor = 4
    terms = bf_prior(tri, anchor)
    # Constant growth 1.25 means every anchor factor is 1.25 and %developed is 1/1.25^(5-age).
    assert terms["mature_origins"] == [0, 1, 2]
    expected_losses = [tri.values[a, anchor - a] for a in (0, 1, 2)]
    expected_exposure = [
        tri.premium[a] / (1.25 ** (5 - (anchor - a))) for a in (0, 1, 2)
    ]
    expected_lr = sum(expected_losses) / sum(expected_exposure)
    assert terms["apriori_loss_ratio"] == pytest.approx(expected_lr, rel=1e-12)
    assert percent_developed(terms["gf"], 4, 5) == pytest.approx(1 / 1.25)
    assert percent_developed(terms["gf"], 5, 5) == 1.0

    targets = target_ages(tri.n, "backtest")
    expected_reserve = 0.0
    for a in range(anchor + 1):
        base = tri.values[a, anchor - a]
        level = tri.premium[a] * expected_lr / (1.25 ** (5 - targets[a]))
        expected_reserve += level - base
    assert bf_prior_reserve(tri, anchor, targets=targets) == pytest.approx(
        expected_reserve, rel=1e-12
    )
    assert bf_prior_reserve(tri, anchor, mature_age=1, targets=targets) != pytest.approx(
        expected_reserve, rel=1e-6
    ), "changing the mature-origin cut must change the prior"


def test_prior_lr_is_pinned_to_chainladder_capecod_on_all_origins() -> None:
    """A re-derived classical baseline must match the reference package before it is used."""
    import chainladder as cl

    X = cl.load_sample("raa")
    vals = np.asarray(X.values, dtype=float)
    while vals.ndim > 2:
        vals = vals[0]
    n = vals.shape[0]
    premium = np.array([1000.0 * (i + 1) for i in range(n)])
    tri = Triangle(
        name="raa", values=vals, columns=["loss"],
        origin=[str(o) for o in X.origin], ages=list(range(n)), premium=premium,
    )
    ours = cape_cod_apriori_loss_ratio(tri, n - 1, mature_age=0)
    sw = X.copy()
    sw.values = np.broadcast_to(
        premium[None, None, :, None], np.asarray(X.values).shape
    ).copy()
    theirs = float(np.asarray(cl.CapeCod().fit(X, sample_weight=sw).apriori_.values).ravel()[0])
    assert ours == pytest.approx(theirs, rel=1e-9)


def test_one_relative_to_the_bf_prior_reproduces_the_bf_reserve() -> None:
    tri = _synthetic_triangle()
    anchor = 4
    targets = target_ages(tri.n, "backtest")
    out = arm.reserve_direct(
        StubOne(), tri, anchor, 0, np.random.default_rng(0), target="bf", targets=targets
    )
    baseline = bf_prior_reserve(tri, anchor, targets=targets)
    assert out["reserve"] == pytest.approx(baseline, rel=1e-12)
    assert out["bf_prior_reserve"] == pytest.approx(baseline, rel=1e-12)
    # Aliases are the same arm.
    alias = arm.reserve_direct(
        StubOne(), tri, anchor, 0, np.random.default_rng(0), target="bf_delta", targets=targets
    )
    assert alias["reserve"] == pytest.approx(baseline, rel=1e-12)
    # And the BF baseline is not silently Chain Ladder's reserve.
    from tabpfn_reserving.triangle import factor_reserve

    cl_reserve = factor_reserve(tri, anchor, tri.global_factors(tri.known(anchor)), targets=targets)
    assert baseline != pytest.approx(cl_reserve, rel=1e-6)
    # The sampled distribution is on the same scale as the point estimate.
    sampled = arm.reserve_direct(
        StubOne(), tri, anchor, 200, np.random.default_rng(0), target="bf", targets=targets
    )
    assert sampled["samples"] is not None
    assert np.mean(sampled["samples"]) == pytest.approx(baseline, rel=1e-9)


def test_bf_training_labels_are_the_target_level_over_the_prior() -> None:
    tri = _synthetic_triangle()
    anchor = 4
    X, y = direct_training_rows(tri, [2, 3], target="bf", known_until=anchor)
    assert len(y) > 0
    for row, label in zip(X, y):
        k = int(row[2]) - 1                      # cal_idx = origin + dev = k + 1
        a = int(row[0])
        horizon = int(row[-2])
        age = k - a
        target_age = age + horizon
        terms = bf_prior(tri, k)
        exp = bf_prior_level(terms, terms["premium"][a], target_age, tri.n)
        assert label == pytest.approx(tri.values[a, target_age] / exp, rel=1e-12)
    _, y_delta = direct_training_rows(tri, [2, 3], target="delta", known_until=anchor)
    assert not np.allclose(y, y_delta), "the BF target did not change the labels"


# ---------------------------------------------------------------------------------------------
# Anchor observability / leakage
# ---------------------------------------------------------------------------------------------

def test_prior_and_bf_labels_are_blind_to_future_cells() -> None:
    tri = _synthetic_triangle()
    anchor = 3
    known = tri.known(anchor)
    terms_clean = bf_prior(tri, anchor)
    reserve_clean = bf_prior_reserve(tri, anchor, targets=target_ages(tri.n, "backtest"))
    X_clean, y_clean = direct_training_rows(tri, [2, 3], target="bf", known_until=anchor)

    corrupted = tri.values.copy()
    corrupted[~known] = 9.9e9
    doctored = Triangle(
        name=tri.name, values=corrupted, columns=tri.columns,
        origin=tri.origin, ages=tri.ages, premium=tri.premium.copy(),
    )
    assert bf_prior(doctored, anchor)["apriori_loss_ratio"] == pytest.approx(
        terms_clean["apriori_loss_ratio"], rel=0, abs=0
    )
    assert bf_prior_reserve(doctored, anchor, targets=target_ages(tri.n, "backtest")) == pytest.approx(
        reserve_clean, rel=0, abs=0
    )
    X_dirty, y_dirty = direct_training_rows(
        doctored, [2, 3], target="bf", known_until=anchor
    )
    assert np.array_equal(X_clean, X_dirty, equal_nan=True)
    assert np.array_equal(y_clean, y_dirty), "BF labels read past the evaluation anchor"

    # Non-vacuous: without the clamp the same corruption must reach the label.
    _, y_open_clean = direct_training_rows(tri, [2, 3], target="bf")
    _, y_open_dirty = direct_training_rows(doctored, [2, 3], target="bf")
    assert not np.allclose(y_open_clean, y_open_dirty)


def test_anchor_time_assertion_and_factor_provenance_are_explicit() -> None:
    tri = _synthetic_triangle()
    known = tri.known(3)
    assert_anchor_observable(known, 3, 1, 2, "ok")
    with pytest.raises(ValueError, match="anchor-time"):
        assert_anchor_observable(known, 3, 1, 3, "future")
    # Passing factors that are not the anchor's own must be refused rather than trusted.
    bad_gf = tri.global_factors(known).copy()
    bad_gf[0] *= 1.1
    with pytest.raises(ValueError, match="anchor-time"):
        bf_prior(tri, 3, gf=bad_gf)


def test_prior_refuses_missing_or_impossible_exposure() -> None:
    tri = Triangle(
        name="no-premium", values=_synthetic_triangle().values, columns=["loss"],
        origin=[str(i) for i in range(6)], ages=list(range(6)), premium=None,
    )
    with pytest.raises(ValueError, match="premium"):
        bf_prior(tri, 4)
    bad = _synthetic_triangle()
    bad.premium = np.full(6, np.nan)
    with pytest.raises(ValueError, match="mature origin|reported exposure"):
        bf_prior(bad, 4)


# ---------------------------------------------------------------------------------------------
# Paired-baseline direction and verdict gates
# ---------------------------------------------------------------------------------------------

def _rows(rate_count: int, n: int = 20) -> list[dict]:
    """Synthetic rows where outcome 1 means arm beats BF; CL is always perfect so a CL baseline differs."""
    rows = []
    for i in range(n):
        good = i < rate_count
        actual = 100.0
        rows.append({
            "unit": str(i), "triangle": f"tri-{i % 4}", "n": 10, "anchor": 6, "horizon": 1,
            "actual": actual,
            "point": 101.0 if good else 200.0,
            "bf": 200.0,
            "chainladder": actual,       # perfect CL: arm is never closer than CL
        })
    return rows


def test_paired_baseline_direction_compares_arm_to_bf_not_chainladder() -> None:
    actual = [100.0]
    arm_val = [101.0]
    bf = [200.0]
    cl = [100.0]
    assert closer_than_baseline_outcomes(actual, arm_val, bf)[0] == 1.0
    assert closer_than_baseline_outcomes(actual, arm_val, cl)[0] == 0.0
    # Strict tie rule: a tie is not closer.
    assert closer_than_baseline_outcomes([100.0], [100.0], [100.0])[0] == 0.0
    assert median_move_off_reference_pct([110.0, 90.0], [100.0, 100.0]) == pytest.approx(10.0)

    sys.path.insert(0, str(ROOT / "scripts"))
    import level_repair

    rows = _rows(rate_count=20)
    result = level_repair.analyze_units(rows, expected_n=None, resamples=200, seed=1)
    assert result["primary_closer_than_bf"]["estimate_pct"] == pytest.approx(100.0)
    assert result["secondary"]["median_move_falls"] is True
    assert result["verdict"] == "CONFIRMED"

    # If the baseline were Chain Ladder (which is perfect here) the rate would be zero.
    cl_outcomes = closer_than_baseline_outcomes(
        [r["actual"] for r in rows], [r["point"] for r in rows],
        [r["chainladder"] for r in rows],
    )
    assert cl_outcomes.mean() == 0.0


def test_falsifier_fires_inside_the_noise_floor_band() -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    import level_repair

    rows = _rows(rate_count=8, n=20)   # 40%: inside 38.8% +/- 2.3pp
    result = level_repair.analyze_units(rows, expected_n=None, resamples=200, seed=1)
    assert result["falsifier"]["falsifier_hit"] is True
    assert result["verdict"] == "REFUTED"


# ---------------------------------------------------------------------------------------------
# Runner refusal gates
# ---------------------------------------------------------------------------------------------

def test_runner_refuses_broken_cohort_before_any_fit(tmp_path, monkeypatch, capsys) -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    import level_repair

    coverage = copy.deepcopy(load_jsonl(COVERAGE))
    bad_coverage = tmp_path / "coverage_missing.jsonl"
    bad_coverage.write_text("\n".join(json.dumps(r) for r in coverage[:-1]) + "\n")

    def fail(*args, **kwargs):  # noqa: ANN002, ANN003
        raise AssertionError("a model fit was attempted despite a broken cohort")

    monkeypatch.setattr(level_repair, "_fit_unit", fail)
    monkeypatch.setattr(sys, "argv", [
        "level_repair.py", "--coverage", str(bad_coverage), "--fleet", str(FLEET),
        "--validate-only",
    ])
    assert level_repair.main() == 2
    out = capsys.readouterr().out
    assert "REFUSED" in out


def test_runner_refuses_non_reproducing_point_estimates(tmp_path, monkeypatch, capsys) -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    import level_repair

    coverage = copy.deepcopy(load_jsonl(COVERAGE))
    coverage[0]["point"] = coverage[0]["point"] + 1.0
    bad = tmp_path / "coverage_bad_point.jsonl"
    bad.write_text("\n".join(json.dumps(r) for r in coverage) + "\n")

    monkeypatch.setattr(sys, "argv", [
        "level_repair.py", "--coverage", str(bad), "--fleet", str(FLEET),
        "--validate-only",
    ])
    assert level_repair.main() == 2
    assert "REFUSED" in capsys.readouterr().out


def test_runner_validate_only_passes_on_the_frozen_cohort(monkeypatch, capsys) -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    import level_repair

    monkeypatch.setattr(sys, "argv", ["level_repair.py", "--validate-only"])
    assert level_repair.main() == 0
    assert "reproduce" in capsys.readouterr().out


def test_analyze_units_refuses_a_partial_cohort() -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    import level_repair

    with pytest.raises(ValueError, match="expected 464"):
        level_repair.analyze_units(_rows(10, 20), expected_n=464, resamples=50, seed=1)


def test_fit_unit_checks_prior_not_model_reserve(monkeypatch) -> None:
    """Regression (#35): a real model's reserve is not the BF prior reserve."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import level_repair

    class StubTwo(StubOne):
        def predict(self, X, output_type: str = "mean", quantiles=None):  # noqa: ANN001, ANN201
            return 2.0 * np.asarray(super().predict(X, output_type, quantiles), dtype=float)

    monkeypatch.setattr(level_repair.arm, "make_model", lambda backend="local": StubTwo())
    tri = _synthetic_triangle()
    fitted = level_repair._fit_unit(tri, 4, draws=0, draw_seed=0)
    assert fitted["out"]["bf_prior_reserve"] == pytest.approx(fitted["bf_reserve"], rel=1e-12)
    assert fitted["out"]["reserve"] != pytest.approx(fitted["bf_reserve"], rel=1e-6)
