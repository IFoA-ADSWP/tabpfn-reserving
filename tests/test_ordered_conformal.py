"""P3 (#45): ordered/cluster-blocked conformal arithmetic, split, placebo and verdict gates."""
from __future__ import annotations

import pathlib
import numpy as np
import pytest

from tabpfn_reserving import ordered_conformal as oc
from tabpfn_reserving.cluster import load_jsonl

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _frozen_rows():
    return load_jsonl(ROOT / "results/fleet/coverage.jsonl")


def test_frozen_intervals_validate_and_split_matches_pre_registration() -> None:
    rows = _frozen_rows()
    info = oc.validate_intervals(rows)
    assert info["n_units"] == 464 and info["n_triangles"] == 257
    assert info["horizons"] == {1: 177, 2: 148, 3: 139}
    split = oc.split_triangles(rows)
    assert split["info"]["calibration_triangles"] == 128
    assert split["info"]["evaluation_triangles"] == 129
    assert split["info"]["calibration_units"] == 228
    assert split["info"]["evaluation_units"] == 236
    assert split["info"]["calibration_horizons"] == {1: 88, 2: 76, 3: 64}
    assert split["info"]["evaluation_horizons"] == {1: 89, 2: 72, 3: 75}
    assert split["info"]["calibration_unit_hash"] == "a8988dbf6f8bd437"
    assert split["info"]["evaluation_unit_hash"] == "1deff22dda07bb2a"
    assert not ({r["triangle"] for r in split["calibration_rows"]}
                & {r["triangle"] for r in split["evaluation_rows"]})
    # Deterministic: calling again gives identical split.
    assert oc.split_triangles(rows)["info"] == split["info"]


def test_fit_quantiles_uses_finite_sample_index_and_refuses_insufficient_mass() -> None:
    # n=40 satisfies the 95% finite-sample index; all bounds [0,10] and actuals inside.
    rows = []
    for i in range(40):
        r = {"unit": f"u{i}", "triangle": f"t{i}", "horizon": 1, "actual": float(i % 8)}
        for p in oc.LEVELS:
            r[f"lo_{p}"] = 0.0
            r[f"hi_{p}"] = 10.0
            r[f"covered_{p}"] = True
        rows.append(r)
    q = oc.fit_quantiles(rows)
    # level 50: tau=.25, k=ceil(41*.75)=ceil(30.75)=31
    assert q[(1, 50)]["k"] == 31
    # level 95: tau=.025, k=ceil(41*.975)=ceil(39.975)=40
    assert q[(1, 95)]["k"] == 40
    # upper score at actual=7 is (7-10)/10=-0.3; sorted 40 values are repeated -1..-.2
    expected_upper_50 = float(np.sort((np.arange(40) % 8 - 10) / 10.0)[30])
    assert q[(1, 50)]["q_upper"] == pytest.approx(expected_upper_50)
    # insufficient calibration mass for 95% must refuse, not invent a quantile
    small = rows[:10]
    with pytest.raises(oc.ConformalError, match="k=11 exceeds calibration n=10"):
        oc.fit_quantiles(small)


def test_apply_quantiles_signed_formula_and_invalid_interval_flag() -> None:
    eval_arrays = {
        1: {
            "units": ["u0", "u1"],
            "triangles": ["t0", "t1"],
            "actual": np.array([12.0, 5.0]),
            "levels": {
                p: {"lo": np.array([0.0, 0.0]), "hi": np.array([10.0, 10.0]),
                    "width": np.array([10.0, 10.0])}
                for p in oc.LEVELS
            },
        }
    }
    quantiles = {(1, p): {"q_upper": 0.3, "q_lower": -0.2} for p in oc.LEVELS}
    bounds = oc.apply_quantiles(eval_arrays, quantiles)
    b = bounds[1][90]
    # hi' = 10 + 0.3*10 = 13; lo' = 0 - (-0.2)*10 = 2 -> widths 11
    assert b["hi"].tolist() == pytest.approx([13.0, 13.0])
    assert b["lo"].tolist() == pytest.approx([2.0, 2.0])
    assert b["covered"].tolist() == [True, True]
    assert b["invalid"].tolist() == [False, False]
    assert b["width"].tolist() == pytest.approx([11.0, 11.0])
    # If signed scores collapse the interval (lo' > hi'), it is marked invalid, not repaired.
    bad_q = {(1, p): {"q_upper": -1.2, "q_lower": -0.5} for p in oc.LEVELS}
    bad = oc.apply_quantiles(eval_arrays, bad_q)[1][90]
    assert bad["invalid"].tolist() == [True, True]
    assert bad["covered"].tolist() == [False, False]


def test_placebo_is_deterministic_and_preserves_marginals() -> None:
    # 40 calibration + 20 evaluation units in two horizons; enough mass for 95% levels.
    rows_cal, rows_eval = [], []
    rng = np.random.default_rng(5)
    for h in (1, 2):
        for i in range(40):
            r = {"unit": f"c{h}_{i}", "triangle": f"ct{h}_{i}", "horizon": h,
                 "actual": float(rng.normal(5, 2)),
                 "lo_50": 0.0, "hi_50": 10.0, "lo_75": -1.0, "hi_75": 11.0,
                 "lo_90": -2.0, "hi_90": 12.0, "lo_95": -3.0, "hi_95": 13.0}
            for p in oc.LEVELS:
                r[f"covered_{p}"] = bool(r[f"lo_{p}"] <= r["actual"] <= r[f"hi_{p}"])
            rows_cal.append(r)
        for i in range(20):
            r = {"unit": f"e{h}_{i}", "triangle": f"et{h}_{i}", "horizon": h,
                 "actual": float(rng.normal(5, 2)),
                 "lo_50": 0.0, "hi_50": 10.0, "lo_75": -1.0, "hi_75": 11.0,
                 "lo_90": -2.0, "hi_90": 12.0, "lo_95": -3.0, "hi_95": 13.0}
            for p in oc.LEVELS:
                r[f"covered_{p}"] = bool(r[f"lo_{p}"] <= r["actual"] <= r[f"hi_{p}"])
            rows_eval.append(r)
    eval_arrays = oc._arrays_for_rows(rows_eval)
    a = oc.placebo_distribution(rows_cal, eval_arrays, n_permutations=7, seed=11)
    b = oc.placebo_distribution(rows_cal, eval_arrays, n_permutations=7, seed=11)
    assert np.array_equal(a["gaps_pct"], b["gaps_pct"])
    assert a["n_permutations"] == 7 and np.isfinite(a["gaps_pct"]).all()


def _summary(gap: float, cov90: float, cov95: float, h_gaps=(10.0, 10.0, 10.0),
             h_cov90=(80.0, 80.0, 70.0), h_cov95=(85.0, 85.0, 80.0), invalid=0) -> dict:
    cov = {
        "50": {"coverage_pct": gap and 50 - gap, "abs_gap_pct": abs(gap)},
        "75": {"coverage_pct": 75 - gap, "abs_gap_pct": abs(gap)},
        "90": {"coverage_pct": cov90, "abs_gap_pct": abs(cov90 - 90)},
        "95": {"coverage_pct": cov95, "abs_gap_pct": abs(cov95 - 95)},
    }
    levels = ("50", "75", "90", "95")
    horizons = {}
    for idx, h in enumerate((1, 2, 3)):
        hc = {p: {"coverage_pct": 0.0, "abs_gap_pct": 0.0} for p in levels}
        hc["90"] = {"coverage_pct": h_cov90[idx], "abs_gap_pct": abs(h_cov90[idx] - 90)}
        hc["95"] = {"coverage_pct": h_cov95[idx], "abs_gap_pct": abs(h_cov95[idx] - 95)}
        horizons[str(h)] = {"n_units": 10, "coverage": hc, "gap_pct": h_gaps[idx]}
    return {
        "n_units": 30, "coverage": cov, "gap_pct": gap, "horizons": horizons,
        "tail_miss_95": {"upper_miss_pct": 2.0, "lower_miss_pct": 2.0, "nominal_each_tail_pct": 2.5},
        "invalid_interval_count": invalid,
    }


def test_verdict_gates_follow_pre_registered_bar_and_falsifier() -> None:
    widths_ok = {str(p): {"widening_median_width": 10.0} for p in oc.LEVELS}
    post_widths_ok = {str(p): 9.0 for p in oc.LEVELS}
    placebo_ok = {"gaps_pct": np.arange(5.0, 8.0, 0.1)}
    pre = _summary(10.0, 80.0, 85.0, h_gaps=(10.0, 10.0, 10.0),
                   h_cov90=(80.0, 80.0, 70.0), h_cov95=(85.0, 85.0, 80.0))
    post_confirm = _summary(3.0, 90.0, 95.0, h_gaps=(3.0, 3.0, 3.0),
                            h_cov90=(90.0, 90.0, 90.0), h_cov95=(95.0, 95.0, 95.0))
    confirmed = oc.verdict_from_result(pre, post_confirm, placebo_ok, widths_ok, post_widths_ok)
    assert confirmed["bar_met"] and confirmed["verdict"] == "CONFIRMED"
    assert confirmed["decision"] == "Go"
    assert confirmed["permutation_p"] < 0.05

    # falsifier 1: no better than recorded placebo / permutation p >= 0.05
    placebo_bad = {"gaps_pct": np.array([1.0, 1.5, 2.0, 2.5])}
    ref = oc.verdict_from_result(pre, post_confirm, placebo_bad, widths_ok, post_widths_ok)
    assert ref["falsifier_hit"] and ref["verdict"] == "REFUTED" and ref["decision"] == "No-go"

    # falsifier 2: width cap broken
    widths_bad = {str(p): {"widening_median_width": 5.0} for p in oc.LEVELS}
    ref2 = oc.verdict_from_result(pre, post_confirm, placebo_ok, widths_bad, post_widths_ok)
    assert ref2["falsifier_checks"]["width_cap_or_validity_failed"]
    assert ref2["verdict"] == "REFUTED"

    # neither bar nor falsifier: gap 4.8 < 5.5 but not < 4.3, good permutation p, widths ok -> UNRESOLVED
    post_mid = _summary(4.8, 90.0, 95.0, h_gaps=(4.8, 4.8, 4.8),
                        h_cov90=(90.0, 90.0, 90.0), h_cov95=(95.0, 95.0, 95.0))
    mid = oc.verdict_from_result(pre, post_mid, placebo_ok, widths_ok, post_widths_ok)
    assert mid["falsifier_hit"] is False and mid["bar_met"] is False
    assert mid["verdict"] == "UNRESOLVED" and mid["decision"] == "Inconclusive"
