"""Arithmetic and leakage tests for the individual-claims Q1 harness (no model fit, no token)."""
import numpy as np
import pandas as pd
import pytest

from tabpfn_reserving import individual_claims as ic


def _frame(rows):
    return pd.DataFrame(rows, columns=[
        "Acc_Yr", "Rpt_Yr_Lag", "Exp_Cnt", "claim_num", "open_ind", "Dev_Yr", "Cal_Yr",
        "Accum_Infl_Index_Mid", "Incr_Payment_Infl", "Acc_Incr_Payment_Infl",
        "Acc_Incr_Payment_Defl", "Incr_Payment_Defl",
    ])


def test_snapshot_masks_future_and_computes_target():
    # claim A reported 2015, open through 2019; payments after v=2016 must be target only.
    rows = [
        [2014, 2, 1000, "A", 1, 1, 2015, 1.0, 0, 0, 0, 0],
        [2014, 2, 1000, "A", 1, 2, 2016, 1.0, 10, 10, 10, 10],
        [2014, 2, 1000, "A", 0, 3, 2017, 1.0, 100, 110, 110, 100],
        [2014, 2, 1000, "A", 0, 4, 2018, 1.0, 0, 110, 110, 0],
        # claim B already closed by 2016 -> excluded
        [2013, 1, 1000, "B", 0, 2, 2014, 1.0, 50, 50, 50, 50],
        # claim C reported after 2016 -> not reported at v
        [2015, 3, 1000, "C", 0, 1, 2017, 1.0, 25, 25, 25, 25],
    ]
    df = _frame(rows)
    snap, audit = ic.as_of_snapshot(df, 2016)
    assert list(snap["claim_num"]) == ["A"]
    assert snap.loc[0, "target_defl"] == 100.0
    assert snap.loc[0, "ptd_defl"] == 10.0
    assert snap.loc[0, "prior_pay_years"] == 1
    assert audit["max_kept_cal_yr"] == 2016
    assert audit["target_positive"] == 1
    assert audit["target_zero"] == 0


def test_snapshot_refuses_horizon_past_cutoff():
    df = _frame([[2014, 2, 1000, "A", 1, 1, 2015, 1.0, 0, 0, 0, 0]])
    with pytest.raises(ic.ClaimsDataError):
        ic.as_of_snapshot(df, 2022)


def test_stratified_context_is_deterministic_and_capped():
    df = pd.DataFrame({
        "v": np.repeat([2012, 2013], 50),
        "Acc_Yr": np.tile(np.repeat([2009, 2010], 25), 2),
        "claim_num": [f"c{i}" for i in range(100)],
        "x": np.arange(100, dtype=float),
    })
    a, ma = ic.stratified_context(df, cap=30, seed=7)
    b, mb = ic.stratified_context(df, cap=30, seed=7)
    assert len(a) == 30 and ma["sampled"] == 30 and ma["stratified"]
    assert list(a["claim_num"]) == list(b["claim_num"])
    assert ma["quota"] == mb["quota"]
    assert set(a["claim_num"]).issubset(set(df["claim_num"]))


def test_row_metrics_constant_draws_and_crps():
    draws = np.full((50, 2), 5.0)
    y = np.array([5.0, 10.0])
    rows = ic.row_metrics(draws, y)
    assert rows["cov_95"].tolist() == [1.0, 0.0]
    assert rows["upper_95"].tolist() == [0.0, 1.0]
    assert np.allclose(rows["width_95"], 0.0)
    assert np.allclose(rows["crps"], [0.0, 5.0])
    s = ic.summary_from_rows(ic.concat_row_metrics([rows]))
    assert s["coverage_95"] == 0.5
    assert s["upper_miss_95"] == 0.5
    assert s["mean_actual"] == 7.5


def test_crps_matches_bruteforce_on_small_sample():
    rng = np.random.default_rng(0)
    draws = rng.normal(size=(8, 3))
    y = np.array([0.1, -0.2, 1.0])
    rows = ic.row_metrics(draws, y)
    for j in range(3):
        a = np.mean(np.abs(draws[:, j] - y[j]))
        b = np.mean(np.abs(draws[:, j][:, None] - draws[:, j][None, :])) / 2
        assert np.isclose(rows["crps"][j], a - b, atol=1e-12)


def test_residual_draws_nonnegative_and_deterministic():
    ptr = np.array([1.0, 2.0])
    ytr = np.array([0.0, 4.0])
    pte = np.array([0.5, 1.5, 2.5])
    a = ic.residual_draws(ptr, ytr, pte, 20, np.random.default_rng(3))
    b = ic.residual_draws(ptr, ytr, pte, 20, np.random.default_rng(3))
    assert a.shape == (20, 3)
    assert np.all(a >= 0) and np.array_equal(a, b)


def test_cluster_bootstrap_ratio_brackets_mean():
    ids = np.array(["a", "a", "b", "c", "c"])
    vals = np.array([1.0, 0.0, 1.0, 1.0, 0.0])
    ci = ic.cluster_bootstrap_ratio(ids, vals, n_boot=200, seed=1)
    assert ci[0] <= vals.mean() <= ci[1]
