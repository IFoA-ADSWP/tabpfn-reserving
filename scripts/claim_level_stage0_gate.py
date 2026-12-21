#!/usr/bin/env python3
"""Stage 0 claim-level classical signal gate for SPLICE (primary) and SYNTHETIC (control).

Frozen anchors, folds, features, models, baselines, metrics, cluster bootstrap and gate are
defined in docs/claim-level-stage0-protocol.md (committed before this run).  CPU-only; no
TFM/TSFM/GPU/paid API; raw data read from temporary CSVs extracted from CRAN packages and
never written to the repository.

    python scripts/claim_level_stage0_gate.py \
        --splice-csv /tmp/claim-level-stage0-data/splice_noInf.csv \
        --claims-csv /tmp/claim-level-stage0-data/synthetic_claims.csv \
        --txn-csv    /tmp/claim-level-stage0-data/synthetic_txn.csv \
        --out results/claim-level-stage0/gate_results.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import platform
import subprocess
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import TweedieRegressor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from claim_level_stage0_audit import (  # noqa: E402
    HORIZON_Q,
    QUARTERS_PER_YEAR,
    TEST_ANCHORS,
    TRAIN_WARMUP_ANCHORS,
    load_inputs,
    sha256,
    validate,
)

SEED = 20261221
SCALE = 200000.0
BOOT_TWO_WAY = 5000
BOOT_ONE_WAY_CLAIM = 10000
BOOT_ONE_WAY_ANCHOR = 5000
ODP_SIMS = 500

P_FEATURES = [
    "log_paid", "paid_zero", "n_payments", "log_last_payment", "log_mean_payment",
    "time_since_notification", "time_since_last_payment", "notification_delay",
    "age_at_anchor", "occurrence_period",
]
C_FEATURES = [
    "log_ocl", "log_incurred", "paid_to_incurred", "log_n_major_rev",
    "log_n_minor_rev", "log_last_multiplier", "ocl_relative_change",
    "time_since_last_revision",
]
FORBIDDEN_FEATURE_COLUMNS = {"claim_size", "setldel", "no_payment"}


def _log1p(x):
    return np.log1p(np.maximum(np.asarray(x, dtype=float), 0.0))


def _rscript_version():
    """Record the Rscript version used for temporary CSV extraction, if available."""
    try:
        proc = subprocess.run(["Rscript", "--version"], capture_output=True, text=True, check=False)
        lines = (proc.stdout or proc.stderr).strip().splitlines()
        return lines[0] if lines else None
    except Exception:  # noqa: BLE001
        return None


def build_splice_panel(s, c, txn, anchors):
    """Construct anchor-observable SPLICE rows for every annual anchor in `anchors`."""
    cidx = c.set_index("claim_no")
    s_sorted = s.sort_values(["claim_no", "txn_time"]).reset_index(drop=True)
    first_time = s_sorted.groupby("claim_no").txn_time.first()
    frames = []
    for T in anchors:
        kept = s_sorted[s_sorted.txn_time <= T].copy()
        if len(kept) == 0:
            continue
        # observable open status: latest row <=T has OCL > 0
        latest = kept.groupby("claim_no").tail(1).set_index("claim_no")
        open_ids = latest.index[latest.OCL > 0].to_numpy()
        latest = latest.loc[open_ids].copy()
        # full-history check: settlement transaction after T
        settle_time = s_sorted.groupby("claim_no").txn_time.max()
        assert bool((settle_time.reindex(open_ids) > T).all()), f"open status mismatch at T={T}"
        # payment-only features from the matched SYNTHETIC payment transactions
        pay = txn[txn.payment_time <= T]
        g = pay.groupby("claim_no")
        paid = g.payment_size.sum().reindex(open_ids).fillna(0.0)
        n_pay = g.payment_size.size().reindex(open_ids).fillna(0).astype(int)
        last_amt = g.payment_size.last().reindex(open_ids).fillna(0.0)
        last_ptime = g.payment_time.last().reindex(open_ids)
        notif_time = first_time.reindex(open_ids).astype(float)
        occ_time = cidx.occurrence_time.reindex(open_ids).astype(float)
        occ_period = cidx.occurrence_period.reindex(open_ids).astype(float)
        paid_v = paid.to_numpy(dtype=float)
        n_v = n_pay.to_numpy(dtype=int)
        last_amt_v = last_amt.to_numpy(dtype=float)
        last_pt = last_ptime.to_numpy(dtype=float)
        notif_v = notif_time.to_numpy(dtype=float)
        occ_v = occ_time.to_numpy(dtype=float)
        occp_v = occ_period.to_numpy(dtype=float)
        t_since_notif = T - notif_v
        t_since_last = np.where(np.isfinite(last_pt), T - last_pt, t_since_notif)
        t_since_last = np.maximum(t_since_last, 0.0)
        feat_p = log_payment_features(
            paid_v, n_v, last_amt_v, t_since_notif, t_since_last,
            notif_v - occ_v, T - occ_v, occp_v)
        # case-estimate features from SPLICE transactions <=T
        major = kept.txn_type.isin(["Ma", "PMa"])
        minor = kept.txn_type.isin(["Mi", "PMi"])
        rev = kept.txn_type.isin(["Ma", "Mi", "PMa", "PMi"])
        n_major = major.groupby(kept.claim_no).sum().reindex(open_ids).fillna(0).to_numpy(float)
        n_minor = minor.groupby(kept.claim_no).sum().reindex(open_ids).fillna(0).to_numpy(float)
        # last revision time
        rev_rows = kept[rev]
        last_rev = rev_rows.groupby("claim_no").txn_time.max().reindex(open_ids)
        last_rev_v = last_rev.to_numpy(dtype=float)
        t_since_rev = np.where(np.isfinite(last_rev_v), T - last_rev_v, 0.0)
        # latest non-missing multiplier
        mult_rows = kept.dropna(subset=["multiplier"])
        last_mult = mult_rows.groupby("claim_no").multiplier.last().reindex(open_ids)
        last_mult_v = last_mult.to_numpy(dtype=float)
        last_mult_v = np.where(np.isfinite(last_mult_v), last_mult_v, 1.0)
        # previous OCL in the kept history (for latest row)
        kept = kept.sort_values(["claim_no", "txn_time"]).copy()
        kept["OCL_prev"] = kept.groupby("claim_no").OCL.shift(1)
        prev = kept.groupby("claim_no").tail(1).set_index("claim_no")["OCL_prev"].reindex(open_ids)
        prev_v = prev.to_numpy(dtype=float)
        # Frozen protocol: previous OCL is 0 when there is only one transaction <= T.
        prev_v = np.where(np.isfinite(prev_v), prev_v, 0.0)
        cumpaid = latest.cumpaid.to_numpy(dtype=float)
        ocl = latest.OCL.to_numpy(dtype=float)
        incurred = latest.incurred.to_numpy(dtype=float)
        paid_to_inc = np.clip(cumpaid / np.maximum(incurred, 1.0), 0.0, 2.0)
        ocl_rel = np.clip((ocl - prev_v) / (prev_v + 1.0), -10.0, 10.0)
        feat_c = {
            "log_ocl": _log1p(ocl),
            "log_incurred": _log1p(incurred),
            "paid_to_incurred": paid_to_inc,
            "log_n_major_rev": np.log1p(n_major),
            "log_n_minor_rev": np.log1p(n_minor),
            "log_last_multiplier": np.log(np.clip(last_mult_v, 0.1, 20.0)),
            "ocl_relative_change": ocl_rel,
            "time_since_last_revision": np.maximum(t_since_rev, 0.0),
        }
        # targets: cumulative paid increment in (T, T+4]; ultimate minus paid at T
        low = s_sorted[s_sorted.txn_time <= T].groupby("claim_no").tail(1).set_index("claim_no")
        high = s_sorted[s_sorted.txn_time <= T + HORIZON_Q].groupby("claim_no").tail(1).set_index("claim_no")
        paid_low = low.cumpaid.reindex(open_ids).fillna(0.0).to_numpy(float)
        paid_high = high.cumpaid.reindex(open_ids).fillna(0.0).to_numpy(float)
        target = np.maximum(paid_high - paid_low, 0.0)
        claim_size = cidx.claim_size.reindex(open_ids).to_numpy(float)
        ultimate = claim_size - paid_low
        sub = txn[(txn.payment_time > T) & (txn.payment_time <= T + HORIZON_Q)]
        target_synth = sub.groupby("claim_no").payment_size.sum().reindex(open_ids).fillna(0.0).to_numpy(float)
        max_tgt_diff = float(np.max(np.abs(target - target_synth))) if len(target) else 0.0
        assert max_tgt_diff < 1e-6, f"target SPLICE/SYNTHETIC mismatch at T={T}: {max_tgt_diff}"
        max_evt = kept.groupby("claim_no").txn_time.max().reindex(open_ids).to_numpy(float)
        assert bool(np.all(np.isfinite(max_evt))) and bool(np.all(max_evt <= T)), (
            f"feature event time after anchor at T={T}")
        df = pd.DataFrame({
            "claim_no": open_ids, "anchor_q": int(T),
            "accident_year": np.ceil(occp_v / QUARTERS_PER_YEAR).astype(int),
            "target": target, "target_ultimate": ultimate,
            "paid_anchor": paid_low, "ocl_anchor": ocl, "zero_anchor": 0.0,
            "first_notification_time": notif_v, "occurrence_time": occ_v,
            "max_feature_event_time": max_evt,
        })
        for k, v in feat_p.items():
            df[k] = v
        for k, v in feat_c.items():
            df[k] = v
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def log_payment_features(paid, n_pay, last_amt, t_since_notif, t_since_last,
                         notification_delay, age_at_anchor, occurrence_period):
    mean_pay = np.where(n_pay > 0, paid / np.maximum(n_pay, 1), 0.0)
    return {
        "log_paid": _log1p(paid),
        "paid_zero": (paid <= 0).astype(float),
        "n_payments": n_pay.astype(float),
        "log_last_payment": _log1p(last_amt),
        "log_mean_payment": _log1p(mean_pay),
        "time_since_notification": np.maximum(t_since_notif, 0.0),
        "time_since_last_payment": np.maximum(t_since_last, 0.0),
        "notification_delay": np.maximum(notification_delay, 0.0),
        "age_at_anchor": np.maximum(age_at_anchor, 0.0),
        "occurrence_period": occurrence_period.astype(float),
    }


def build_synthetic_panel(c, txn, anchors):
    """Matched payment-only control panel on the identical open-claim population."""
    cidx = c.set_index("claim_no")
    c = c.copy()
    c["notification_time"] = c.occurrence_time + c.notidel
    c["settlement_time"] = c.notification_time + c.setldel
    txn_sorted = txn.sort_values(["claim_no", "payment_time"]).reset_index(drop=True)
    frames = []
    for T in anchors:
        open_mask = (c.notification_time <= T) & (c.settlement_time > T)
        ids = c.loc[open_mask, "claim_no"].to_numpy()
        pay = txn_sorted[txn_sorted.payment_time <= T]
        g = pay.groupby("claim_no")
        paid = g.payment_size.sum().reindex(ids).fillna(0.0).to_numpy(float)
        n_pay = g.payment_size.size().reindex(ids).fillna(0).astype(int).to_numpy()
        last_amt = g.payment_size.last().reindex(ids).fillna(0.0).to_numpy(float)
        last_pt = g.payment_time.last().reindex(ids).to_numpy(float)
        notif_v = c.set_index("claim_no").notification_time.reindex(ids).to_numpy(float)
        occ_v = c.set_index("claim_no").occurrence_time.reindex(ids).to_numpy(float)
        occp_v = c.set_index("claim_no").occurrence_period.reindex(ids).to_numpy(float)
        t_since_notif = T - notif_v
        t_since_last = np.where(np.isfinite(last_pt), T - last_pt, t_since_notif)
        t_since_last = np.maximum(t_since_last, 0.0)
        feat_p = log_payment_features(
            paid, n_pay, last_amt, t_since_notif, t_since_last,
            notif_v - occ_v, T - occ_v, occp_v)
        sub = txn_sorted[(txn_sorted.payment_time > T) & (txn_sorted.payment_time <= T + HORIZON_Q)]
        target = sub.groupby("claim_no").payment_size.sum().reindex(ids).fillna(0.0).to_numpy(float)
        max_evt = np.maximum(np.where(np.isfinite(last_pt), last_pt, notif_v),
                             np.maximum(notif_v, occ_v))
        assert bool(np.all(np.isfinite(max_evt))) and bool(np.all(max_evt <= T)), (
            f"synthetic feature event time after anchor at T={T}")
        claim_size = cidx.claim_size.reindex(ids).to_numpy(float)
        df = pd.DataFrame({
            "claim_no": ids, "anchor_q": int(T),
            "accident_year": np.ceil(occp_v / QUARTERS_PER_YEAR).astype(int),
            "target": target, "target_ultimate": claim_size - paid,
            "paid_anchor": paid, "zero_anchor": 0.0,
            "max_feature_event_time": max_evt,
        })
        for k, v in feat_p.items():
            df[k] = v
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def standardize_fit_transform(X_train, X_test):
    mu = np.nanmean(X_train, axis=0)
    sd = np.nanstd(X_train, axis=0)
    sd = np.where(sd < 1e-8, 0.0, sd)
    Ztr = np.zeros_like(X_train, dtype=float)
    Zte = np.zeros_like(X_test, dtype=float)
    for j in range(X_train.shape[1]):
        if sd[j] > 0:
            Ztr[:, j] = (X_train[:, j] - mu[j]) / sd[j]
            Zte[:, j] = (X_test[:, j] - mu[j]) / sd[j]
    return Ztr, Zte


def fit_predict_glm(X_train, y_train, X_test, seed=SEED):
    Xtr, Xte = standardize_fit_transform(X_train, X_test)
    model = TweedieRegressor(power=1.5, alpha=1.0, fit_intercept=True, link="log",
                             max_iter=2000, tol=1e-6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(Xtr, y_train / SCALE)
    pred = model.predict(Xte) * SCALE
    return np.maximum(pred, 0.0), {
        "n_iter": int(getattr(model, "n_iter_", -1)),
        "finite_prediction": bool(np.isfinite(pred).all()),
    }


def fit_predict_gbm(X_train, y_train, X_test, seed=SEED):
    model = HistGradientBoostingRegressor(
        loss="poisson", learning_rate=0.05, max_iter=200, max_leaf_nodes=15,
        min_samples_leaf=50, l2_regularization=1.0, early_stopping=False,
        random_state=seed)
    model.fit(X_train, y_train / SCALE)
    pred = model.predict(X_test) * SCALE
    return np.maximum(pred, 0.0), {
        "n_iter": int(getattr(model, "n_iter_", -1)),
        "finite_prediction": bool(np.isfinite(pred).all()),
    }


def weighted_quantile(values, weights, q):
    """Weighted quantile using linear interpolation on cumulative weights."""
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    order = np.argsort(values, kind="mergesort")
    v = values[order]
    w = weights[order]
    c = np.cumsum(w)
    total = c[-1]
    if total <= 0:
        return float("nan")
    target = q * total
    idx = int(np.searchsorted(c, target, side="left"))
    idx = min(max(idx, 0), len(v) - 1)
    prev_c = c[idx - 1] if idx > 0 else 0.0
    w_i = w[idx]
    if w_i <= 0:
        return float(v[idx])
    frac = (target - prev_c) / w_i
    if idx + 1 < len(v):
        # interpolate between current and next when target falls within a weight
        return float(v[idx] + frac * (v[idx + 1] - v[idx]))
    return float(v[idx])


def summarize_arm(pred, target):
    pred = np.asarray(pred, dtype=float)
    target = np.asarray(target, dtype=float)
    ae = np.abs(pred - target)
    return {
        "n": int(len(ae)),
        "median_ae": float(np.median(ae)),
        "mean_ae": float(np.mean(ae)),
        "sum_ae": float(np.sum(ae)),
        "sum_target": float(np.sum(target)),
        "cwae": float(np.sum(ae) / np.sum(target)) if np.sum(target) > 0 else None,
        "cwae_pct": float(100.0 * np.sum(ae) / np.sum(target)) if np.sum(target) > 0 else None,
        "mean_signed_error": float(np.mean(pred - target)),
    }


def bootstrap_stats(df, targets, arms, seed=SEED):
    """Two-way claim x valuation cluster bootstrap for medians/means/CWAE and paired diffs."""
    n = len(df)
    claims = df["claim_no"].to_numpy()
    anchors = df["anchor_q"].to_numpy()
    claim_codes, claim_uniques = pd.factorize(claims, sort=True)
    anchor_codes, anchor_uniques = pd.factorize(anchors, sort=True)
    n_claim = len(claim_uniques)
    n_anchor = len(anchor_uniques)
    ae = {a: np.abs(np.asarray(df[a + "_pred"].values if (a + "_pred") in df.columns else df[a + "_ae"].values, dtype=float))
          for a in arms}
    # actual absolute errors are passed via columns {arm}_ae already
    ae = {a: np.asarray(df[a + "_ae"].values, dtype=float) for a in arms}
    y = np.asarray(targets, dtype=float)
    cols = {}
    for a in arms:
        cols[a + "_median"] = np.empty(BOOT_TWO_WAY)
        cols[a + "_mean"] = np.empty(BOOT_TWO_WAY)
        cols[a + "_cwae"] = np.empty(BOOT_TWO_WAY)
    win_cols = {}
    outcomes = {}
    rng = np.random.default_rng(seed)
    for b in range(BOOT_TWO_WAY):
        cw = np.bincount(rng.integers(0, n_claim, size=n_claim), minlength=n_claim).astype(float)
        aw = np.bincount(rng.integers(0, n_anchor, size=n_anchor), minlength=n_anchor).astype(float)
        w = cw[claim_codes] * aw[anchor_codes]
        idx = np.repeat(np.arange(n), w.astype(np.int64))
        # guard: rare empty resample impossible because both draws nonempty
        yb = y[idx]
        denom_y = float(yb.sum())
        for a in arms:
            aeb = ae[a][idx]
            cols[a + "_median"][b] = float(np.median(aeb))
            cols[a + "_mean"][b] = float(aeb.mean())
            cols[a + "_cwae"][b] = float(aeb.sum() / denom_y) if denom_y > 0 else np.nan
    return {
        "n_resamples": BOOT_TWO_WAY,
        "seed": seed,
        "stats": {k: v.tolist() for k, v in cols.items()},
        "uniques": {"n_claim_clusters": n_claim, "n_anchor_clusters": n_anchor},
    }


def one_way_bootstrap_median_diff(df, arm, base, seed=SEED, mode="claim", B=BOOT_ONE_WAY_CLAIM):
    n = len(df)
    y = df["target"].to_numpy(float)
    ae_arm = df[arm + "_ae"].to_numpy(float)
    ae_base = df[base + "_ae"].to_numpy(float)
    if mode == "claim":
        codes, uniq = pd.factorize(df["claim_no"].to_numpy(), sort=True)
        ncl = len(uniq)
    else:
        codes, uniq = pd.factorize(df["anchor_q"].to_numpy(), sort=True)
        ncl = len(uniq)
    rng = np.random.default_rng(seed)
    diffs = np.empty(B)
    arm_meds = np.empty(B)
    base_meds = np.empty(B)
    for b in range(B):
        cw = np.bincount(rng.integers(0, ncl, size=ncl), minlength=ncl).astype(float)
        w = cw[codes]
        idx = np.repeat(np.arange(n), w.astype(np.int64))
        ma = float(np.median(ae_arm[idx]))
        mb = float(np.median(ae_base[idx]))
        arm_meds[b] = ma
        base_meds[b] = mb
        diffs[b] = ma - mb
    return {
        "mode": mode, "seed": seed, "n_clusters": int(ncl), "n_resamples": int(B),
        "delta_median_ci95": [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))],
        "delta_median_se": float(np.std(diffs, ddof=1)),
        "arm_median_ci95": [float(np.quantile(arm_meds, 0.025)), float(np.quantile(arm_meds, 0.975))],
        "base_median_ci95": [float(np.quantile(base_meds, 0.025)), float(np.quantile(base_meds, 0.975))],
    }


def build_induced_triangles(txn, c, anchors):
    """Cumulative paid annual triangles from claim payments at each anchor."""
    c2 = c.copy()
    c2["accident_year"] = np.ceil(c2.occurrence_period / QUARTERS_PER_YEAR).astype(int)
    tx = txn.merge(c2[["claim_no", "accident_year", "claim_size"]], on="claim_no", how="left")
    triangles = {}
    for T in anchors:
        k = T // QUARTERS_PER_YEAR
        rows = []
        for ay in range(1, 11):
            if ay > k:
                continue
            max_age = k - ay + 1
            sub = tx[(tx.accident_year == ay) & (tx.payment_time <= T)]
            for j in range(1, max_age + 1):
                end = QUARTERS_PER_YEAR * (ay + j - 1)
                val = float(sub.loc[sub.payment_time <= end, "payment_size"].sum())
                rows.append({"origin": 1990 + ay, "development": 12 * j, "value": val,
                             "ay": ay, "age": j})
        triangles[T] = pd.DataFrame(rows)
    return triangles, tx


def fit_induced_aggregate(triangles, txn, c, T, test_rows):
    """Fit chainladder==0.10.1 CL, Mack and ODP on one anchor's induced triangle."""
    import chainladder as cl
    df = triangles[T]
    tri = cl.Triangle(df[["origin", "development", "value"]], origin="origin",
                      development="development", columns=["value"], cumulative=True)
    k = T // QUARTERS_PER_YEAR
    n_orig = len(tri.origin)
    result = {"anchor_q": int(T), "n_triangles_rows": int(len(df)),
              "triangle_origin_count": int(n_orig),
              "mack": None, "odp": None, "failures": []}
    # mapping origin label -> accident year: label 1990+ay
    origin_labels = [int(str(o)) for o in tri.origin]
    ay_to_pos = {}
    for pos, lab in enumerate(origin_labels):
        ay = lab - 1990
        if 1 <= ay <= 10:
            ay_to_pos[ay] = pos
    # paid to date by AY at anchor T = last observed cumulative cell (max age)
    paid_by_ay = {}
    for ay in sorted(ay_to_pos):
        sub = df[df.ay == ay]
        paid_by_ay[ay] = float(sub.sort_values("age").value.iloc[-1]) if len(sub) else 0.0
    actual_ult_by_ay = {}
    tx_ay = txn.copy()
    tx_ay["accident_year"] = np.ceil(tx_ay.occurrence_period / QUARTERS_PER_YEAR).astype(int)
    for ay in sorted(ay_to_pos):
        fut = float(tx_ay[(tx_ay.accident_year == ay) & (tx_ay.payment_time > T)].payment_size.sum())
        actual_ult_by_ay[ay] = fut
    # Chain Ladder point
    try:
        cl_model = cl.Chainladder().fit(tri)
        ult = np.asarray(cl_model.ultimate_.values).ravel()
        cl_by_ay = {ay: float(ult[pos]) for ay, pos in ay_to_pos.items()}
        cl_reserve_by_ay = {ay: cl_by_ay[ay] - paid_by_ay[ay] for ay in ay_to_pos}
        result["chainladder"] = {
            "ultimate_by_ay": cl_by_ay,
            "reserve_by_ay": cl_reserve_by_ay,
            "total_reserve": float(sum(cl_reserve_by_ay.values())),
            "all_finite": bool(all(np.isfinite(list(cl_by_ay.values())))),
        }
    except Exception as exc:  # noqa: BLE001
        result["failures"].append(f"chainladder: {type(exc).__name__}: {exc}")
        result["chainladder"] = None
    # Mack
    try:
        mack_model = cl.MackChainladder().fit(tri)
        se = float(np.asarray(mack_model.total_mack_std_err_.values).ravel()[0])
        result["mack"] = {
            "total_reserve": result["chainladder"]["total_reserve"] if result.get("chainladder") else None,
            "total_se": se,
            "se_finite": bool(np.isfinite(se)),
        }
    except Exception as exc:  # noqa: BLE001
        result["failures"].append(f"mack: {type(exc).__name__}: {exc}")
    # ODP bootstrap
    try:
        boot = cl.BootstrapODPSample(n_sims=ODP_SIMS, random_state=SEED).fit(tri)
        fit = cl.Chainladder().fit(boot.resampled_triangles_)
        bu = np.asarray(fit.ultimate_.values)  # (n_sims, 1, n_orig, 1)
        bu = bu.reshape(bu.shape[0], -1)
        # map each sim/AY finite ultimate minus paid at T
        sim_totals = []
        sim_ult = {}
        for ay, pos in ay_to_pos.items():
            sim_ult[ay] = bu[:, pos]
        for ay in ay_to_pos:
            if np.any(~np.isfinite(sim_ult[ay])):
                # some simulations may fail for a particular AY; keep NaN-aware if enough
                pass
        # totals over available origin positions for each simulation
        finite_count = 0
        all_res = []
        for s_i in range(bu.shape[0]):
            vals = [sim_ult[ay][s_i] for ay in ay_to_pos]
            if not np.all(np.isfinite(vals)):
                continue
            res = sum(float(v) - paid_by_ay[ay] for ay, v in zip(ay_to_pos, vals))
            all_res.append(res)
            finite_count += 1
        all_res = np.asarray(all_res)
        if finite_count > 0:
            result["odp"] = {
                "n_sims": ODP_SIMS, "n_finite_sims": int(finite_count),
                "median_total_reserve": float(np.median(all_res)),
                "mean_total_reserve": float(np.mean(all_res)),
                "ci95": [float(np.quantile(all_res, 0.025)), float(np.quantile(all_res, 0.975))],
                "ci90": [float(np.quantile(all_res, 0.05)), float(np.quantile(all_res, 0.95))],
                "total_reserve_by_ay_median": None,
            }
            # per-AY ODP median reserve
            result["odp"]["total_reserve_by_ay_median"] = {
                str(ay): float(np.nanmedian(sim_ult[ay]) - paid_by_ay[ay]) for ay in ay_to_pos
                if np.isfinite(np.nanmedian(sim_ult[ay]))
            }
        else:
            result["failures"].append("odp: no finite simulation")
    except Exception as exc:  # noqa: BLE001
        result["failures"].append(f"odp: {type(exc).__name__}: {exc}")
    # actuals
    result["paid_at_anchor_by_ay"] = {str(k_): float(v) for k_, v in paid_by_ay.items()}
    result["actual_ultimate_outstanding_by_ay"] = {str(k_): float(v) for k_, v in actual_ult_by_ay.items()}
    result["actual_ultimate_outstanding_total"] = float(sum(actual_ult_by_ay.values()))
    result["actual_12m_open_paid_total"] = float(test_rows["target"].sum())
    # allocate aggregate reserve to open claims in the same AY (proportional paid-to-date, equal fallback)
    alloc = {}
    for method in ["cl", "odp"]:
        if method == "cl":
            if not result.get("chainladder"):
                continue
            res_by_ay = result["chainladder"]["reserve_by_ay"]
        else:
            if not result.get("odp"):
                continue
            res_by_ay = {int(k_): v for k_, v in result["odp"]["total_reserve_by_ay_median"].items()}
        preds = np.full(len(test_rows), np.nan)
        for ay in sorted(ay_to_pos):
            mask = (test_rows["accident_year"] == ay).to_numpy()
            if not mask.any() or ay not in res_by_ay:
                continue
            reserve = res_by_ay[ay]
            weights = test_rows.loc[mask, "paid_anchor"].to_numpy(float)
            if weights.sum() <= 0:
                weights = np.ones(mask.sum())
            preds[mask] = reserve * weights / weights.sum()
        if np.isfinite(preds).all():
            alloc[method] = preds
    result["allocation_available"] = {k_: bool(k_ in alloc) for k_ in ["cl", "odp"]}
    return result, alloc


def git_state():
    def run(*args):
        try:
            return subprocess.run(["git", "-C", str(pathlib.Path(__file__).resolve().parent.parent), *args],
                                  capture_output=True, text=True, check=True).stdout.strip()
        except Exception:  # noqa: BLE001
            return ""
    return {"revision": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(run("status", "--porcelain"))}


def _write_untested(out_path, reason):
    out_path = pathlib.Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out = {"study": "claim-level Stage 0 classical signal gate", "verdict": "UNTESTED",
           "reason": reason, "command": " ".join([sys.executable, *sys.argv])}
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"UNTESTED: {reason}")


def _out_path_from_argv(argv):
    for i, arg in enumerate(argv):
        if arg == "--out" and i + 1 < len(argv):
            return pathlib.Path(argv[i + 1])
        if arg.startswith("--out="):
            return pathlib.Path(arg.split("=", 1)[1])
    return None


def main():
    started = time.time()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splice-csv", type=pathlib.Path, required=True)
    ap.add_argument("--claims-csv", type=pathlib.Path, required=True)
    ap.add_argument("--txn-csv", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--audit-json", type=pathlib.Path,
                    default=pathlib.Path(__file__).resolve().parent.parent
                    / "results/claim-level-stage0/audit.json")
    args = ap.parse_args()
    out_path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        s, c, txn = load_inputs(args)
        checks = validate(s, c, txn)
    except Exception as exc:  # noqa: BLE001
        _write_untested(out_path, f"input validation failed: {type(exc).__name__}: {exc}")
        return 2
    audit = json.loads(args.audit_json.read_text())
    input_hashes = {
        "splice_csv_sha256": sha256(args.splice_csv),
        "claims_csv_sha256": sha256(args.claims_csv),
        "txn_csv_sha256": sha256(args.txn_csv),
    }
    audit_hashes = {k: audit["inputs"][k] for k in input_hashes}
    assert input_hashes == audit_hashes, (
        f"input hashes do not match audit: inputs={input_hashes} audit={audit_hashes}")
    print("assert input hashes match audit: True")

    anchors = sorted(set(TRAIN_WARMUP_ANCHORS + TEST_ANCHORS))  # 4,8,...,48
    print("building SPLICE panel ...")
    sp = build_splice_panel(s, c, txn, anchors)
    print("building SYNTHETIC control panel ...")
    syn = build_synthetic_panel(c, txn, anchors)
    sp_evt_diff = float((sp["max_feature_event_time"] - sp["anchor_q"]).max())
    syn_evt_diff = float((syn["max_feature_event_time"] - syn["anchor_q"]).max())
    feature_event_time_diff = max(sp_evt_diff, syn_evt_diff)
    assert sp_evt_diff <= 0.0 and syn_evt_diff <= 0.0, (
        f"feature event time exceeds anchor: splice={sp_evt_diff} synthetic={syn_evt_diff}")
    print(f"assert max feature event time <= anchor: max diff={feature_event_time_diff:.3g}")
    # parity checks between panels
    key = ["claim_no", "anchor_q"]
    merged = sp[key + ["target", "target_ultimate", "paid_anchor"] + P_FEATURES].merge(
        syn[key + ["target", "target_ultimate", "paid_anchor"] + P_FEATURES],
        on=key, suffixes=("_sp", "_syn"), how="outer", indicator=True)
    assert bool((merged["_merge"] == "both").all()), "SPLICE/SYNTHETIC test panels differ in rows"
    max_tgt_diff = float(np.max(np.abs(merged.target_sp - merged.target_syn)))
    max_paid_diff = float(np.max(np.abs(merged.paid_anchor_sp - merged.paid_anchor_syn)))
    max_feat_diff = 0.0
    for f in P_FEATURES:
        d = float(np.max(np.abs(merged[f + "_sp"] - merged[f + "_syn"])))
        max_feat_diff = max(max_feat_diff, d)
    assert max_tgt_diff < 1e-6 and max_paid_diff < 1e-8 and max_feat_diff < 1e-9, (
        f"panel parity failed tgt={max_tgt_diff} paid={max_paid_diff} feat={max_feat_diff}")
    # forbidden feature check
    used_features = set(P_FEATURES) | set(C_FEATURES)
    assert not (used_features & FORBIDDEN_FEATURE_COLUMNS)
    # omit warm-up anchors 4,8 from the panel only after they are available for training
    sp_train_all = sp.copy()

    # rolling-origin fits
    print("fitting rolling-origin models ...")
    test_frames = []
    fold_info = []
    model_diag = []
    prediction_parity = {"glm_pay": 0.0, "gbm_pay": 0.0}
    for T in TEST_ANCHORS:
        train_mask = sp_train_all["anchor_q"] <= T - HORIZON_Q
        tr = sp_train_all[train_mask]
        te = sp_train_all[sp_train_all.anchor_q == T].copy()
        syn_tr = syn[syn.anchor_q <= T - HORIZON_Q]
        syn_te = syn[syn.anchor_q == T].copy()
        assert len(tr) > 0 and len(te) > 0
        assert int(tr.anchor_q.max()) + HORIZON_Q <= T
        assert set(tr.anchor_q.unique()) == set(u for u in anchors if u <= T - HORIZON_Q)
        assert len(te) == len(syn_te) and set(te.claim_no) == set(syn_te.claim_no)
        # align syn test to SPLICE row order
        syn_te = syn_te.set_index("claim_no").loc[te.claim_no].reset_index()
        assert np.allclose(syn_te.target.to_numpy(), te.target.to_numpy(), atol=1e-6)
        Xtr_pay = tr[P_FEATURES].to_numpy(float)
        Xte_pay = te[P_FEATURES].to_numpy(float)
        Xtr_ce = tr[P_FEATURES + C_FEATURES].to_numpy(float)
        Xte_ce = te[P_FEATURES + C_FEATURES].to_numpy(float)
        ytr = tr["target"].to_numpy(float)
        # SPLICE models
        preds = {}
        info = {}
        preds["glm_pay"], info["glm_pay"] = fit_predict_glm(Xtr_pay, ytr, Xte_pay)
        preds["glm_ce"], info["glm_ce"] = fit_predict_glm(Xtr_ce, ytr, Xte_ce)
        preds["gbm_pay"], info["gbm_pay"] = fit_predict_gbm(Xtr_pay, ytr, Xte_pay)
        preds["gbm_ce"], info["gbm_ce"] = fit_predict_gbm(Xtr_ce, ytr, Xte_ce)
        # SYNTHETIC payment-only models (same claims/features/targets as SPLICE payment-only)
        syn_Xtr = syn_tr[P_FEATURES].to_numpy(float)
        syn_Xte = syn_te[P_FEATURES].to_numpy(float)
        syn_ytr = syn_tr["target"].to_numpy(float)
        syn_pred_glm, syn_info_glm = fit_predict_glm(syn_Xtr, syn_ytr, syn_Xte)
        syn_pred_gbm, syn_info_gbm = fit_predict_gbm(syn_Xtr, syn_ytr, syn_Xte)
        pred_parity_glm = float(np.max(np.abs(preds["glm_pay"] - syn_pred_glm)))
        pred_parity_gbm = float(np.max(np.abs(preds["gbm_pay"] - syn_pred_gbm)))
        prediction_parity["glm_pay"] = max(prediction_parity["glm_pay"], pred_parity_glm)
        prediction_parity["gbm_pay"] = max(prediction_parity["gbm_pay"], pred_parity_gbm)
        assert pred_parity_glm < 1e-6 and pred_parity_gbm < 1e-6, (
            f"prediction parity failed at T={T}: glm={pred_parity_glm} gbm={pred_parity_gbm}")
        te_out = te.copy()
        for a, p in preds.items():
            te_out[a] = p
        te_out["paid_anchor_syn"] = syn_te["paid_anchor"].to_numpy()
        te_out["glm_pay_syn"] = syn_pred_glm
        te_out["gbm_pay_syn"] = syn_pred_gbm
        te_out["anchor_q"] = int(T)
        test_frames.append(te_out)
        fold_info.append({
            "test_anchor_q": int(T),
            "n_train_rows": int(len(tr)),
            "n_test_rows": int(len(te)),
            "train_anchors_q": sorted(int(x) for x in tr.anchor_q.unique()),
            "max_train_target_end_q": int(tr.anchor_q.max() + HORIZON_Q),
            "parity_max_target_diff": float(np.max(np.abs(te.target.to_numpy() - syn_te.target.to_numpy()))),
            "prediction_parity_max_glm_pay_diff": pred_parity_glm,
            "prediction_parity_max_gbm_pay_diff": pred_parity_gbm,
        })
        model_diag.append({"anchor_q": int(T), "splice": info,
                           "synthetic": {"glm_pay": syn_info_glm, "gbm_pay": syn_info_gbm}})
        print(f"  T={T}: train={len(tr)} test={len(te)} "
              f"glm_ce finite={np.isfinite(preds['glm_ce']).all()} "
              f"gbm_ce finite={np.isfinite(preds['gbm_ce']).all()} "
              f"splice/syn glm_pay maxdiff={np.max(np.abs(preds['glm_pay'] - syn_pred_glm)):.2e} "
              f"gbm_pay maxdiff={np.max(np.abs(preds['gbm_pay'] - syn_pred_gbm)):.2e}")

    evaldf = pd.concat(test_frames, ignore_index=True)
    assert len(evaldf) == 7473, f"unexpected evaluation row count {len(evaldf)}"
    assert evaldf.claim_no.nunique() == 2876

    # Induced aggregate triangles and allocations
    print("fitting induced aggregate CL/Mack/ODP ...")
    triangles, tx_all = build_induced_triangles(txn, c, TEST_ANCHORS)
    induced_results = []
    allocations = {m: np.full(len(evaldf), np.nan) for m in ["cl", "odp"]}
    for T in TEST_ANCHORS:
        idx = evaldf.index[evaldf.anchor_q == T]
        test_rows = evaldf.loc[idx].reset_index(drop=True)
        res, alloc = fit_induced_aggregate(triangles, txn, c, T, test_rows)
        induced_results.append(res)
        for m, p in alloc.items():
            allocations[m][idx.to_numpy()] = p
    evaldf["cl_alloc"] = allocations["cl"]
    evaldf["mack_alloc"] = allocations["cl"]  # Mack point = Chain Ladder point
    evaldf["odp_alloc"] = allocations["odp"]
    # any NaNs in allocations are reported, not silently imputed
    alloc_missing = {m: int(np.isnan(evaldf[m]).sum()) for m in ["cl_alloc", "mack_alloc", "odp_alloc"]}

    # Arm summaries on primary target
    arms = ["paid_anchor", "ocl_anchor", "zero_anchor", "cl_alloc", "mack_alloc", "odp_alloc",
            "glm_pay", "glm_ce", "gbm_pay", "gbm_ce"]
    y = evaldf["target"].to_numpy(float)
    for a in arms:
        evaldf[a + "_ae"] = np.abs(evaldf[a].to_numpy(float) - y) if not evaldf[a].isna().any() else np.nan

    arm_summaries = {}
    for a in arms:
        mask = np.isfinite(evaldf[a + "_ae"].to_numpy(float))
        arm_summaries[a] = summarize_arm(evaldf.loc[mask, a].to_numpy(float),
                                         evaldf.loc[mask, "target"].to_numpy(float))
        arm_summaries[a]["n_finite"] = int(mask.sum())
        arm_summaries[a]["n_missing"] = int((~mask).sum())

    # stronger anchor baseline on SPLICE
    anchor_order = ["ocl_anchor", "paid_anchor", "zero_anchor"]
    anchor_candidates = ["paid_anchor", "ocl_anchor", "zero_anchor"]
    finite_anchor = [a for a in anchor_candidates if arm_summaries[a]["n_missing"] == 0]
    min_med = min(arm_summaries[a]["median_ae"] for a in finite_anchor)
    tied = [a for a in finite_anchor if abs(arm_summaries[a]["median_ae"] - min_med) <= 1e-9]
    stronger = next(a for a in anchor_order if a in tied)
    stronger_summary = arm_summaries[stronger]

    primary = "glm_ce"
    baseline = stronger
    delta_median = arm_summaries[primary]["median_ae"] - arm_summaries[baseline]["median_ae"]
    delta_mean = arm_summaries[primary]["mean_ae"] - arm_summaries[baseline]["mean_ae"]
    delta_cwae = arm_summaries[primary]["cwae"] - arm_summaries[baseline]["cwae"]
    win_rate = float(np.mean(evaldf[primary + "_ae"].to_numpy() < evaldf[baseline + "_ae"].to_numpy()))
    ratio_mean = arm_summaries[primary]["mean_ae"] / arm_summaries[baseline]["mean_ae"]
    ratio_cwae = arm_summaries[primary]["cwae"] / arm_summaries[baseline]["cwae"]

    # Bootstrap
    print("running two-way cluster bootstrap ...")
    boot = bootstrap_stats(evaldf, y, arms, seed=SEED)
    bstats = {k: np.asarray(v) for k, v in boot["stats"].items()}
    def ci(arr):
        return [float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))]
    def se(arr):
        return float(np.std(arr, ddof=1))
    delta_median_boot = bstats[primary + "_median"] - bstats[baseline + "_median"]
    delta_mean_boot = bstats[primary + "_mean"] - bstats[baseline + "_mean"]
    delta_cwae_boot = bstats[primary + "_cwae"] - bstats[baseline + "_cwae"]
    win_boot = []
    # win rate bootstrap with same resampling scheme requires recompute weights; we can derive
    # from per-row win indicator separately below using a dedicated loop.
    rng = np.random.default_rng(SEED)
    claim_codes, claim_uniques = pd.factorize(evaldf["claim_no"].to_numpy(), sort=True)
    anchor_codes, anchor_uniques = pd.factorize(evaldf["anchor_q"].to_numpy(), sort=True)
    n_claim, n_anchor = len(claim_uniques), len(anchor_uniques)
    win_ind = (evaldf[primary + "_ae"].to_numpy() < evaldf[baseline + "_ae"].to_numpy()).astype(float)
    win_vals = np.empty(BOOT_TWO_WAY)
    for b in range(BOOT_TWO_WAY):
        cw = np.bincount(rng.integers(0, n_claim, size=n_claim), minlength=n_claim).astype(float)
        aw = np.bincount(rng.integers(0, n_anchor, size=n_anchor), minlength=n_anchor).astype(float)
        w = cw[claim_codes] * aw[anchor_codes]
        win_vals[b] = float(np.sum(w * win_ind) / np.sum(w))
    boot_primary = {
        "delta_median": {"estimate": float(delta_median), "ci95": ci(delta_median_boot),
                         "se": se(delta_median_boot)},
        "delta_mean": {"estimate": float(delta_mean), "ci95": ci(delta_mean_boot),
                       "se": se(delta_mean_boot)},
        "delta_cwae": {"estimate": float(delta_cwae), "ci95": ci(delta_cwae_boot),
                       "se": se(delta_cwae_boot)},
        "win_rate": {"estimate": win_rate, "ci95": ci(win_vals), "se": se(win_vals)},
    }
    # one-way sensitivities
    one_way = {
        "claim": one_way_bootstrap_median_diff(evaldf, primary, baseline, seed=SEED, mode="claim",
                                               B=BOOT_ONE_WAY_CLAIM),
        "anchor": one_way_bootstrap_median_diff(evaldf, primary, baseline, seed=SEED, mode="anchor",
                                                B=BOOT_ONE_WAY_ANCHOR),
    }
    # CIs for each arm median etc from the two-way bootstrap (descriptive)
    arm_boot_ci = {}
    for a in arms:
        arm_boot_ci[a] = {
            "median_ae_ci95": ci(bstats[a + "_median"]),
            "mean_ae_ci95": ci(bstats[a + "_mean"]),
            "cwae_ci95": ci(bstats[a + "_cwae"]),
        }

    gate_conditions = {
        "median_improvement_ci_excludes_zero": bool(delta_median < 0 and ci(delta_median_boot)[1] < 0),
        "mean_guard_no_worse": bool(arm_summaries[primary]["mean_ae"] <= arm_summaries[baseline]["mean_ae"]),
        "currency_weighted_guard_no_worse": bool(arm_summaries[primary]["cwae"] <= arm_summaries[baseline]["cwae"]),
    }
    gate_pass = bool(all(gate_conditions.values()))
    failure_reasons = [k for k, v in gate_conditions.items() if not v]
    verdict = "CONFIRMED" if gate_pass else "REFUTED / No-go"

    # model vs each anchor descriptive comparisons
    vs_anchors = {}
    for a in ["paid_anchor", "ocl_anchor", "zero_anchor"]:
        if arm_summaries[a]["n_missing"] > 0:
            continue
        vs_anchors[a] = {
            "delta_median": float(arm_summaries[primary]["median_ae"] - arm_summaries[a]["median_ae"]),
            "delta_mean": float(arm_summaries[primary]["mean_ae"] - arm_summaries[a]["mean_ae"]),
            "delta_cwae": float(arm_summaries[primary]["cwae"] - arm_summaries[a]["cwae"]),
            "win_rate_primary_vs_anchor": float(np.mean(
                evaldf[primary + "_ae"].to_numpy() < evaldf[a + "_ae"].to_numpy())),
        }

    # Within-SPLICE case-estimate increment (descriptive)
    within = {}
    for pair in [("glm_ce", "glm_pay"), ("gbm_ce", "gbm_pay")]:
        ce, pay = pair
        cm = arm_summaries[ce]["median_ae"]
        pm = arm_summaries[pay]["median_ae"]
        within[f"{ce}_vs_{pay}"] = {
            "delta_median_ae": float(cm - pm),
            "delta_mean_ae": float(arm_summaries[ce]["mean_ae"] - arm_summaries[pay]["mean_ae"]),
            "delta_cwae": float(arm_summaries[ce]["cwae"] - arm_summaries[pay]["cwae"]),
            "ci95_delta_median": ci(bstats[ce + "_median"] - bstats[pay + "_median"]),
            "win_rate_ce_vs_pay": float(np.mean(
                evaldf[ce + "_ae"].to_numpy() < evaldf[pay + "_ae"].to_numpy())),
        }

    # SYNTHETIC control summaries and stronger anchor
    syn_rows = pd.DataFrame({
        "claim_no": evaldf.claim_no, "anchor_q": evaldf.anchor_q, "target": evaldf.target,
        "paid_anchor": evaldf.paid_anchor_syn, "zero_anchor": 0.0,
        "glm_pay": evaldf.glm_pay_syn, "gbm_pay": evaldf.gbm_pay_syn,
    })
    syn_arm_summaries = {}
    for a in ["paid_anchor", "zero_anchor", "glm_pay", "gbm_pay"]:
        syn_arm_summaries[a] = summarize_arm(syn_rows[a].to_numpy(float), syn_rows.target.to_numpy(float))
    syn_anchor_candidates = ["paid_anchor", "zero_anchor"]
    syn_min = min(syn_arm_summaries[a]["median_ae"] for a in syn_anchor_candidates)
    syn_tied = [a for a in syn_anchor_candidates if abs(syn_arm_summaries[a]["median_ae"] - syn_min) <= 1e-9]
    syn_stronger = next(a for a in ["paid_anchor", "zero_anchor"] if a in syn_tied)
    syn_control = {
        "arm_summaries": syn_arm_summaries,
        "stronger_anchor": syn_stronger,
        "glm_pay_vs_stronger_anchor": {
            "delta_median": float(syn_arm_summaries["glm_pay"]["median_ae"] - syn_arm_summaries[syn_stronger]["median_ae"]),
            "delta_mean": float(syn_arm_summaries["glm_pay"]["mean_ae"] - syn_arm_summaries[syn_stronger]["mean_ae"]),
            "delta_cwae": float(syn_arm_summaries["glm_pay"]["cwae"] - syn_arm_summaries[syn_stronger]["cwae"]),
        },
        "data_note": "SYNTHETIC is a payment-only mirror of the same 3,624 claims; no case estimates exist.",
    }

    # Aggregate claim-level arms by anchor
    agg_claim = {}
    for a in arms:
        if arm_summaries[a]["n_missing"] > 0:
            continue
        rows_a = []
        for T in TEST_ANCHORS:
            sub = evaldf[evaldf.anchor_q == T]
            act = float(sub.target.sum())
            pred = float(sub[a].sum())
            rows_a.append({"anchor_q": int(T), "actual_12m_open_paid": act,
                           "predicted_sum": pred,
                           "relative_error": float((pred - act) / act) if act > 0 else None})
        agg_claim[a] = {
            "by_anchor": rows_a,
            "portfolio_relative_error_abs_median": float(np.median([abs(r["relative_error"]) for r in rows_a])),
            "portfolio_relative_error_abs_max": float(np.max([abs(r["relative_error"]) for r in rows_a])),
            "sum_actual": float(evaldf.target.sum()),
            "sum_abs_error": float(evaldf[a + "_ae"].sum()),
            "currency_weighted_pct": float(100.0 * evaldf[a + "_ae"].sum() / evaldf.target.sum()),
        }
    # aggregate by (anchor, accident year)
    agg_cells = {}
    for a in arms:
        if arm_summaries[a]["n_missing"] > 0:
            continue
        cell_rows = []
        for (T, ay), sub in evaldf.groupby(["anchor_q", "accident_year"]):
            act = float(sub.target.sum())
            pred = float(sub[a].sum())
            if act > 0:
                cell_rows.append({"anchor_q": int(T), "accident_year": int(ay),
                                  "actual": act, "predicted": pred,
                                  "relative_error": float((pred - act) / act)})
        rel = np.array([abs(r["relative_error"]) for r in cell_rows])
        agg_cells[a] = {
            "n_cells": int(len(rel)),
            "median_abs_relative_error": float(np.median(rel)) if len(rel) else None,
            "p90_abs_relative_error": float(np.quantile(rel, 0.9)) if len(rel) else None,
            "min_cell_actual": float(min(r["actual"] for r in cell_rows)) if cell_rows else None,
        }

    # Induced aggregate summary
    induced_summary = []
    for res in induced_results:
        T = res["anchor_q"]
        cl = res.get("chainladder")
        odp = res.get("odp")
        actual_ult = res.get("actual_ultimate_outstanding_total")
        actual_12m = res.get("actual_12m_open_paid_total")
        item = {
            "anchor_q": T,
            "failures": res["failures"],
            "actual_ultimate_outstanding_total": actual_ult,
            "actual_12m_open_paid_total": actual_12m,
            "chainladder_total_reserve": cl["total_reserve"] if cl else None,
            "chainladder_relative_error": float((cl["total_reserve"] - actual_ult) / actual_ult)
            if (cl and actual_ult) else None,
            "mack_total_se": res["mack"]["total_se"] if res.get("mack") else None,
            "odp_median_total_reserve": odp["median_total_reserve"] if odp else None,
            "odp_n_finite_sims": odp["n_finite_sims"] if odp else None,
            "odp_ci95": odp["ci95"] if odp else None,
            "odp_relative_error": float((odp["median_total_reserve"] - actual_ult) / actual_ult)
            if (odp and actual_ult) else None,
            "chainladder_reserve_by_ay": cl["reserve_by_ay"] if cl else None,
            "odp_median_reserve_by_ay": odp["total_reserve_by_ay_median"] if odp else None,
            "actual_ultimate_outstanding_by_ay": res["actual_ultimate_outstanding_by_ay"],
        }
        induced_summary.append(item)

    # per-anchor claim summary key arms
    per_anchor = {}
    for T in TEST_ANCHORS:
        sub = evaldf[evaldf.anchor_q == T]
        d = {"n_rows": int(len(sub)),
             "actual_12m_open_paid": float(sub.target.sum()),
             "positive_target_share": float((sub.target > 0).mean())}
        for a in ["paid_anchor", "ocl_anchor", "zero_anchor", "glm_pay", "glm_ce", "gbm_pay", "gbm_ce"]:
            d[a] = summarize_arm(sub[a].to_numpy(float), sub.target.to_numpy(float))
        per_anchor[str(T)] = d

    # secondary ultimate target summary (descriptive)
    y_ult = evaldf["target_ultimate"].to_numpy(float)
    secondary = {}
    for a in ["paid_anchor", "ocl_anchor", "zero_anchor", "glm_pay", "glm_ce", "gbm_pay", "gbm_ce"]:
        secondary[a] = summarize_arm(evaldf[a].to_numpy(float), y_ult)
        if not evaldf[a].isna().any():
            secondary[a]["median_abs_error"] = float(np.median(np.abs(evaldf[a].to_numpy(float) - y_ult)))
            secondary[a]["cwae_ultimate"] = float(np.sum(np.abs(evaldf[a].to_numpy(float) - y_ult)) / np.sum(y_ult))

    # final JSON
    out = {
        "study": "claim-level reserving Stage 0 classical signal gate",
        "date": "2026-12-21",
        "protocol": "docs/claim-level-stage0-protocol.md",
        "audit": "docs/claim-level-stage0-audit.md",
        "verdict": verdict,
        "gate_pass": gate_pass,
        "gate_conditions": gate_conditions,
        "failure_reasons": failure_reasons,
        "stronger_anchor_baseline": stronger,
        "primary_signal_model": primary,
        "primary_evaluation": {
            "n_rows": int(len(evaldf)), "n_unique_claims": int(evaldf.claim_no.nunique()),
            "n_valuation_anchors": int(evaldf.anchor_q.nunique()),
            "n_accident_years": int(evaldf.accident_year.nunique()),
            "delta_median_ae": float(delta_median),
            "delta_mean_ae": float(delta_mean),
            "delta_cwae": float(delta_cwae),
            "ratio_mean_ae_primary_over_stronger": float(ratio_mean),
            "ratio_cwae_primary_over_stronger": float(ratio_cwae),
            "win_rate_primary_vs_stronger": win_rate,
            "bootstrap_two_way": boot_primary,
            "bootstrap_one_way_sensitivity": one_way,
        },
        "arm_summaries": arm_summaries,
        "arm_bootstrap_two_way_ci95": arm_boot_ci,
        "model_vs_each_anchor": vs_anchors,
        "within_splice_case_estimate_increment": within,
        "synthetic_control": syn_control,
        "per_anchor": per_anchor,
        "aggregate_claim_arms": {
            "by_anchor_and_arm": agg_claim,
            "by_anchor_accident_year_cells": agg_cells,
        },
        "induced_aggregate": induced_summary,
        "secondary_ultimate_target": secondary,
        "validation_checks": checks,
        "protocol_checks": {
            "panel_parity_max_target_diff": max_tgt_diff,
            "panel_parity_max_paid_diff": max_paid_diff,
            "panel_parity_max_payment_feature_diff": max_feat_diff,
            "feature_event_time_assertion": {
                "all_rows_le_anchor": True,
                "checked_rows": int(len(sp) + len(syn)),
                "splice_max_event_time_minus_anchor": sp_evt_diff,
                "synthetic_max_event_time_minus_anchor": syn_evt_diff,
                "max_event_time_minus_anchor": feature_event_time_diff,
            },
            "input_hashes_match_audit": True,
            "audit_json": str(args.audit_json),
            "audit_json_sha256": sha256(args.audit_json),
            "input_sha256": input_hashes,
            "prediction_parity_max_glm_pay_diff": float(prediction_parity["glm_pay"]),
            "prediction_parity_max_gbm_pay_diff": float(prediction_parity["gbm_pay"]),
            "prediction_parity_max_payment_only_diff": float(max(prediction_parity.values())),
            "test_row_count": int(len(evaldf)),
            "forbidden_features_used": [],
            "allocation_missing": alloc_missing,
            "fold_info": fold_info,
            "model_diagnostics": model_diag,
            "feature_columns_payment_only": P_FEATURES,
            "feature_columns_case_estimate": C_FEATURES,
            "seeds": {"model": SEED, "bootstrap_two_way": SEED, "bootstrap_one_way": SEED,
                      "bootstrap_win": SEED, "odp": SEED},
            "constants": {"scale": SCALE, "horizon_quarters": HORIZON_Q,
                          "odp_sims": ODP_SIMS, "bootstrap_two_way": BOOT_TWO_WAY,
                          "bootstrap_one_way_claim": BOOT_ONE_WAY_CLAIM,
                          "bootstrap_one_way_anchor": BOOT_ONE_WAY_ANCHOR},
        },
        "provenance": {
            "git": git_state(),
            "command": " ".join([sys.executable, *sys.argv]),
            "python": platform.python_version(),
            "numpy": np.__version__, "pandas": pd.__version__,
            "scikit_learn": __import__("sklearn").__version__,
            "chainladder": __import__("chainladder").__version__,
            "rscript": _rscript_version(),
            "gate_script_sha256": sha256(pathlib.Path(__file__).resolve()),
            "audit_script_sha256": sha256(
                pathlib.Path(__file__).resolve().parent / "claim_level_stage0_audit.py"),
            "inputs": {
                "splice_csv": str(args.splice_csv), "splice_csv_sha256": sha256(args.splice_csv),
                "claims_csv": str(args.claims_csv), "claims_csv_sha256": sha256(args.claims_csv),
                "txn_csv": str(args.txn_csv), "txn_csv_sha256": sha256(args.txn_csv),
            },
            "wall_seconds": float(time.time() - started),
        },
    }
    out_path.write_text(json.dumps(out, indent=2, default=str) + "\n")
    print(f"wrote {out_path}")
    print(json.dumps({
        "verdict": verdict, "gate_pass": gate_pass, "gate_conditions": gate_conditions,
        "stronger_anchor": stronger, "failure_reasons": failure_reasons,
        "primary_model": primary,
        "median_ae": arm_summaries[primary]["median_ae"],
        "stronger_median_ae": arm_summaries[baseline]["median_ae"],
        "delta_median": delta_median,
        "delta_median_ci95": boot_primary["delta_median"]["ci95"],
        "mean_ae": arm_summaries[primary]["mean_ae"],
        "stronger_mean_ae": arm_summaries[baseline]["mean_ae"],
        "cwae_pct": arm_summaries[primary]["cwae_pct"],
        "stronger_cwae_pct": arm_summaries[baseline]["cwae_pct"],
        "anchor_summaries": {a: {"median_ae": arm_summaries[a]["median_ae"],
                                 "mean_ae": arm_summaries[a]["mean_ae"],
                                 "cwae_pct": arm_summaries[a]["cwae_pct"]}
                             for a in ["paid_anchor", "ocl_anchor", "zero_anchor"]},
        "model_summaries": {a: {"median_ae": arm_summaries[a]["median_ae"],
                                "mean_ae": arm_summaries[a]["mean_ae"],
                                "cwae_pct": arm_summaries[a]["cwae_pct"]}
                            for a in ["glm_pay", "glm_ce", "gbm_pay", "gbm_ce",
                                      "cl_alloc", "mack_alloc", "odp_alloc"]},
    }, indent=2))
    return 0 if gate_pass else 0  # completed run returns 0; verdict lives in JSON


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        out_path = _out_path_from_argv(sys.argv)
        reason = f"assertion/invariance check failed: {type(exc).__name__}: {exc}"
        if out_path is not None:
            _write_untested(out_path, reason)
        else:
            print(f"UNTESTED: {reason}", file=sys.stderr)
        sys.exit(2)
