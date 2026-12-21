#!/usr/bin/env python3
"""Stage 0 read-only data and power audit for the claim-level SPLICE/SYNTHETIC study.

Reads the built-in SPLICE and SynthETIC test datasets (extracted to CSV in a
temporary directory; raw data are never committed) and writes only schema,
censoring, anchor-count, cluster and power summaries.  It does not fit a model,
score any outcome against a prediction, or touch any frozen record.

    python scripts/claim_level_stage0_audit.py \
        --splice-csv /tmp/claim-level-stage0-data/splice_noInf.csv \
        --claims-csv /tmp/claim-level-stage0-data/synthetic_claims.csv \
        --txn-csv /tmp/claim-level-stage0-data/synthetic_txn.csv \
        --out results/claim-level-stage0/audit.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import platform
import subprocess

import numpy as np
import pandas as pd

QUARTERS_PER_YEAR = 4
HORIZON_Q = QUARTERS_PER_YEAR          # fixed 12-month horizon
TEST_ANCHORS = list(range(12, 52, 4))   # 12,16,...,48 (end of occurrence years 3..12)
TRAIN_WARMUP_ANCHORS = [4, 8]
CANDIDATE_ANCHORS = list(range(4, 88, 4))
OCCURRENCE_YEARS = 10


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rscript_version():
    """Record the Rscript version used for the temporary CSV extraction, if available."""
    try:
        proc = subprocess.run(["Rscript", "--version"], capture_output=True, text=True, check=False)
        lines = (proc.stdout or proc.stderr).strip().splitlines()
        return lines[0] if lines else None
    except Exception:  # noqa: BLE001
        return None


def load_inputs(args):
    s = pd.read_csv(args.splice_csv)
    c = pd.read_csv(args.claims_csv)
    t = pd.read_csv(args.txn_csv)
    s = s.sort_values(["claim_no", "txn_time"]).reset_index(drop=True)
    c = c.sort_values("claim_no").reset_index(drop=True)
    t = t.sort_values(["claim_no", "payment_time"]).reset_index(drop=True)
    return s, c, t


def validate(s, c, t):
    checks = {}

    def check(name, value, detail=None):
        checks[name] = bool(value) if detail is None else {"passed": bool(value), "detail": detail}
        if not value:
            raise AssertionError(f"audit validation failed: {name}: {detail}")

    check("splice_columns", list(s.columns) == [
        "claim_no", "claim_size", "txn_time", "txn_delay", "txn_type",
        "incurred", "OCL", "cumpaid", "multiplier"])
    check("claims_columns", list(c.columns) == [
        "claim_no", "occurrence_period", "occurrence_time", "claim_size",
        "notidel", "setldel", "no_payment"])
    check("txn_columns", list(t.columns) == [
        "claim_no", "pmt_no", "occurrence_period", "occurrence_time", "claim_size",
        "notidel", "setldel", "payment_time", "payment_period", "payment_size",
        "payment_inflated", "payment_delay"])
    check("no_missing_splice", not s.isna().any().any() or
          (set(s.columns[s.isna().any()]) <= {"multiplier"} and s.claim_no.notna().all()))
    check("no_missing_core", not c.isna().any().any() and not t.isna().any().any())
    s_claims, c_claims, t_claims = set(s.claim_no), set(c.claim_no), set(t.claim_no)
    check("same_claim_sets", s_claims == c_claims == t_claims,
          {"splice": len(s_claims), "claims": len(c_claims), "txn": len(t_claims)})
    check("splice_claim_count", s.claim_no.nunique() == 3624)
    check("splice_transaction_count", len(s) == 31250)
    check("synth_claim_count", len(c) == 3624)
    check("synth_payment_count", len(t) == 18983)
    check("splice_sorted_by_claim_time",
          bool(s.groupby("claim_no")["txn_time"].apply(lambda x: x.is_monotonic_increasing).all()))
    check("splice_txn_types", set(s.txn_type) == {"Ma", "Mi", "P", "PMa", "PMi"},
          s.txn_type.value_counts().to_dict())
    first = s.groupby("claim_no").head(1)
    last = s.groupby("claim_no").tail(1)
    check("first_txn_is_notification_ma", bool((first.txn_type == "Ma").all()))
    check("first_txn_delay_zero", bool(np.allclose(first.txn_delay, 0.0, atol=1e-12)))
    check("last_txn_settles_claim", bool((last.OCL.abs() < 1e-6).all()) and
          bool(np.isclose(last.cumpaid, last.claim_size, rtol=1e-9, atol=1e-6).all()))
    check("intermediate_ocl_positive",
          bool((s.loc[~s.index.isin(last.index), "OCL"] > 0).all()))
    claim_size_diff = float(np.max(np.abs(
        first.set_index("claim_no").claim_size.sort_index().values
        - c.set_index("claim_no").claim_size.sort_index().values)))
    check("claims_size_matches", bool(np.allclose(
        first.set_index("claim_no").claim_size.sort_index(),
        c.set_index("claim_no").claim_size.sort_index(), rtol=1e-12, atol=1e-9)),
        {"max_abs_diff": claim_size_diff})
    notify_diff = float(np.max(np.abs(
        first.set_index("claim_no").txn_time.sort_index()
        - (c.set_index("claim_no").occurrence_time
           + c.set_index("claim_no").notidel).sort_index())))
    check("notification_time_matches", bool(notify_diff < 1e-9),
          {"max_abs_diff": notify_diff})
    settle_diff = float(np.max(np.abs(
        last.set_index("claim_no").txn_time.sort_index()
        - (c.set_index("claim_no").occurrence_time + c.set_index("claim_no").notidel
           + c.set_index("claim_no").setldel).sort_index())))
    check("settlement_time_matches", bool(settle_diff < 1e-9),
          {"max_abs_diff": settle_diff})
    # payment event parity between SPLICE and SynthETIC
    pay_types = {"P", "PMa", "PMi"}
    sp = s[s.txn_type.isin(pay_types)].copy()
    check("payment_event_counts_match", len(sp) == len(t), {"splice": len(sp), "synth": len(t)})
    sp["payment_time"] = sp.txn_time
    sp["payment_size"] = sp.groupby("claim_no")["cumpaid"].diff().fillna(sp["cumpaid"])
    sp = sp.sort_values(["claim_no", "payment_time"]).reset_index(drop=True)
    t_sorted = t.sort_values(["claim_no", "payment_time"]).reset_index(drop=True)
    check("payment_claim_sequence_match",
          bool((sp.claim_no.values == t_sorted.claim_no.values).all()))
    check("payment_times_match",
          bool(np.max(np.abs(sp.payment_time.values - t_sorted.payment_time.values)) < 1e-9),
          {"max_abs_diff": float(np.max(np.abs(
              sp.payment_time.values - t_sorted.payment_time.values)))})
    check("payment_amounts_match",
          bool(np.max(np.abs(sp.payment_size.values - t_sorted.payment_size.values)) < 1e-5),
          {"max_abs_diff": float(np.max(np.abs(
              sp.payment_size.values - t_sorted.payment_size.values)))})
    payment_total_diff = float(np.max(np.abs(
        t.groupby("claim_no").payment_size.sum().sort_index()
        - c.set_index("claim_no").claim_size.sort_index())))
    check("total_payments_equal_claimed_size", bool(payment_total_diff < 1e-5),
          {"max_abs_diff": payment_total_diff})
    check("incurred_equals_paid_plus_ocl",
          bool(np.max(np.abs(s.incurred - s.cumpaid - s.OCL)) < 1e-6),
          {"max_abs_diff": float(np.max(np.abs(s.incurred - s.cumpaid - s.OCL)))})
    return checks


def anchor_snapshot(s, c, T):
    """Read-only anchor population from SPLICE (no feature/model fitting)."""
    kept = s[s.txn_time <= T]
    latest = kept.groupby("claim_no").tail(1).copy()
    latest["occurrence_time"] = latest.claim_no.map(c.set_index("claim_no").occurrence_time)
    latest["occurrence_period"] = latest.claim_no.map(c.set_index("claim_no").occurrence_period)
    latest["settlement_time"] = latest.claim_no.map(
        (c.set_index("claim_no").occurrence_time + c.set_index("claim_no").notidel
         + c.set_index("claim_no").setldel))
    open_obs = latest[latest.OCL > 0].copy()
    # observable open status must equal "last full-history transaction is after T"
    last_time = s.groupby("claim_no").txn_time.max()
    true_open = open_obs.claim_no.map(last_time) > T
    if not bool(true_open.all()):
        raise AssertionError(f"anchor {T}: observable open status disagrees with settlement time")
    open_obs["settled_after_anchor"] = last_time.reindex(open_obs.claim_no).values > T
    return open_obs


def target_for_anchor(s, t, claims, anchor_ids, T):
    """Constant-dollar primary (12m) and secondary (ultimate) targets."""
    s_last_low = s[s.txn_time <= T].groupby("claim_no").tail(1).set_index("claim_no")
    s_last_high = s[s.txn_time <= T + HORIZON_Q].groupby("claim_no").tail(1).set_index("claim_no")
    paid_low = s_last_low["cumpaid"].reindex(anchor_ids).fillna(0.0).values
    paid_high = s_last_high["cumpaid"].reindex(anchor_ids).fillna(0.0).values
    y = np.maximum(paid_high - paid_low, 0.0)
    # Cross-check with SYNTHETIC payment rows.
    sub = t[(t.payment_time > T) & (t.payment_time <= T + HORIZON_Q)]
    y_synth = sub.groupby("claim_no").payment_size.sum().reindex(anchor_ids).fillna(0.0).values
    max_diff = float(np.max(np.abs(y - y_synth))) if len(y) else 0.0
    ultimate = s_last_low["claim_size"].reindex(anchor_ids).values - paid_low
    return y, ultimate, paid_low, max_diff


def icc_and_power(rows_df):
    """Target variance decomposition and approximate binary-rate MDE for planning only."""
    y = rows_df["target"].values
    logy = np.log1p(y)
    claim = rows_df["claim_no"].values
    n_obs = len(y)
    clusters = rows_df.groupby("claim_no").size()
    n_clusters = int(len(clusters))
    mean_size = float(clusters.mean())
    # one-way random-effects ANOVA on log1p(target) across claims
    grand = float(logy.mean())
    grp = pd.DataFrame({"claim": claim, "logy": logy}).groupby("claim")["logy"]
    sizes = grp.size().values.astype(float)
    means = grp.mean().values
    ss_between = float(np.sum(sizes * (means - grand) ** 2))
    ss_within = float(np.sum((logy - grp.transform("mean").values) ** 2))
    k = n_clusters
    assert n_obs > k
    ms_between = ss_between / (k - 1)
    ms_within = ss_within / (n_obs - k)
    n0 = (n_obs - np.sum(sizes ** 2) / n_obs) / (k - 1)
    icc = float((ms_between - ms_within) / (ms_between + (n0 - 1) * ms_within)) if ms_between > 0 else 0.0
    icc = float(np.clip(icc, 0.0, 1.0))
    kish_deff = float(1.0 + (mean_size - 1.0) * icc)
    # MDE formula from the repo's feasibility audit: 2.802 * sqrt(p0(1-p0)/n * max(deff,1.08))
    def mde(n_eff, deff):
        return float(2.802 * np.sqrt(0.25 / n_eff * max(deff, 1.08)))
    return {
        "n_rows": int(n_obs),
        "n_claim_clusters": n_clusters,
        "mean_claim_cluster_size": mean_size,
        "max_claim_cluster_size": int(clusters.max()),
        "claim_cluster_size_distribution": {str(int(k_)): int(v) for k_, v in
                                             clusters.value_counts().sort_index().items()},
        "target_log1p_icc_claim": icc,
        "kish_design_effect_rows": kish_deff,
        "effective_rows_kish": float(n_obs / kish_deff) if kish_deff > 0 else float(n_obs),
        "approx_80pct_mde_paired_binary_p0_0.5_naive": mde(n_obs, 1.0),
        "approx_80pct_mde_paired_binary_p0_0.5_claim_deff": mde(n_obs, max(kish_deff, 1.0)),
        "approx_80pct_mde_paired_binary_p0_0.5_conservative_icc1": mde(n_clusters, 1.0),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splice-csv", type=pathlib.Path, required=True)
    ap.add_argument("--claims-csv", type=pathlib.Path, required=True)
    ap.add_argument("--txn-csv", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()

    s, c, t = load_inputs(args)
    checks = validate(s, c, t)
    first = s.groupby("claim_no").head(1)
    last = s.groupby("claim_no").tail(1)
    splice_per_claim = s.groupby("claim_no").size()
    synth_per_claim = t.groupby("claim_no").size()
    c_idx = c.set_index("claim_no")

    candidate_rows = []
    for T in CANDIDATE_ANCHORS:
        snap = anchor_snapshot(s, c, T)
        ids = snap.claim_no.to_numpy()
        y, ultimate, paid, max_diff = target_for_anchor(s, t, c, ids, T)
        candidate_rows.append({
            "anchor_q": int(T),
            "anchor_year": float(T / 4.0),
            "open_claims": int(len(ids)),
            "target_positive": int((y > 0).sum()),
            "target_positive_share": float((y > 0).mean()) if len(y) else None,
            "target_sum": float(y.sum()),
            "target_median": float(np.median(y)) if len(y) else None,
            "target_mean": float(y.mean()) if len(y) else None,
            "target_p95": float(np.quantile(y, 0.95)) if len(y) else None,
            "target_max": float(y.max()) if len(y) else None,
            "secondary_ultimate_median": float(np.median(ultimate)) if len(y) else None,
            "splice_synthetic_target_max_abs_diff": max_diff,
            "in_selected_test_anchors": bool(T in TEST_ANCHORS),
            "in_training_warmup": bool(T in TRAIN_WARMUP_ANCHORS),
        })

    # Combined audit population for selected test anchors.
    frames = []
    anchor_summaries = []
    seen_claims = set()
    for T in CANDIDATE_ANCHORS:
        snap = anchor_snapshot(s, c, T)
        ids = snap.claim_no.to_numpy()
        y, ultimate, paid, max_diff = target_for_anchor(s, t, c, ids, T)
        if T in TEST_ANCHORS:
            new = len(set(ids) - seen_claims)
            seen_claims |= set(ids)
            anchor_summaries.append({
                "anchor_q": int(T),
                "anchor_year": float(T / 4.0),
                "open_claims": int(len(ids)),
                "new_unique_claims_vs_earlier_test_anchors": int(new),
                "cumulative_unique_claims": int(len(seen_claims)),
                "target_positive": int((y > 0).sum()),
                "target_positive_share": float((y > 0).mean()),
                "target_median": float(np.median(y)),
                "target_mean": float(y.mean()),
                "target_p95": float(np.quantile(y, 0.95)),
                "target_max": float(y.max()),
                "target_sum": float(y.sum()),
                "secondary_ultimate_median": float(np.median(ultimate)),
                "paid_zero_share": float((paid <= 0).mean()),
                "splice_synthetic_target_max_abs_diff": max_diff,
            })
            df = pd.DataFrame({
                "claim_no": ids,
                "anchor_q": T,
                "occurrence_period": snap.occurrence_period.values,
                "accident_year": np.ceil(snap.occurrence_period.values / QUARTERS_PER_YEAR).astype(int),
                "target": y,
                "ultimate": ultimate,
                "paid_to_date": paid,
                "latest_ocl": snap.OCL.values,
                "latest_incurred": snap.incurred.values,
            })
            frames.append(df)
    rows = pd.concat(frames, ignore_index=True)
    power = icc_and_power(rows)
    # Cluster structure by valuation anchor and accident year.
    valuation_clusters = {
        "n_valuation_anchors": int(rows.anchor_q.nunique()),
        "rows_per_anchor": {str(int(k)): int(v) for k, v in
                            rows.groupby("anchor_q").size().items()},
        "unique_claims_per_anchor": {str(int(k)): int(v) for k, v in
                                     rows.groupby("anchor_q").claim_no.nunique().items()},
    }
    ay_rows = rows.groupby("accident_year").size()
    ay_claims = rows.groupby("accident_year").claim_no.nunique()
    cells = rows.groupby(["anchor_q", "accident_year"]).size()
    accident_year_clusters = {
        "n_accident_years": int(rows.accident_year.nunique()),
        "rows_per_accident_year": {str(int(k)): int(v) for k, v in ay_rows.items()},
        "unique_claims_per_accident_year": {str(int(k)): int(v) for k, v in ay_claims.items()},
        "anchor_x_accident_year_cells": int(len(cells)),
        "min_cell_rows": int(cells.min()),
        "median_cell_rows": float(cells.median()),
        "max_cell_rows": int(cells.max()),
    }
    # Target outcome descriptive counts (not model scores).
    target_summary = {
        "n_rows": int(len(rows)),
        "n_unique_claims": int(rows.claim_no.nunique()),
        "target_positive_rows": int((rows.target > 0).sum()),
        "target_positive_share": float((rows.target > 0).mean()),
        "target_zero_rows": int((rows.target == 0).sum()),
        "target_threshold_counts": {
            "gt_25k": int((rows.target > 25000).sum()),
            "gt_100k": int((rows.target > 100000).sum()),
            "gt_500k": int((rows.target > 500000).sum()),
        },
        "target_quantiles": {str(q): float(rows.target.quantile(q))
                             for q in [0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0]},
        "ultimate_positive_share": float((rows.ultimate > 0).mean()),
        "ultimate_median": float(rows.ultimate.median()),
        "paid_zero_share": float((rows.paid_to_date <= 0).mean()),
        "latest_ocl_positive_share": float((rows.latest_ocl > 0).mean()),
        "latest_ocl_median": float(rows.latest_ocl.median()),
        "expired?": None,
    }
    target_summary.pop("expired?")

    out = {
        "study": "claim-level reserving Stage 0 read-only data/power audit",
        "status": "audit only; no model fitted, no outcome scored against a prediction",
        "inputs": {
            "splice_csv": str(args.splice_csv),
            "splice_csv_sha256": sha256(args.splice_csv),
            "claims_csv": str(args.claims_csv),
            "claims_csv_sha256": sha256(args.claims_csv),
            "txn_csv": str(args.txn_csv),
            "txn_csv_sha256": sha256(args.txn_csv),
            "source": "SPLICE 1.1.2 test_incurred_dataset_noInf.rda; SynthETIC 1.1.2 "
                      "test_claim_dataset.rda and test_transaction_dataset.rda (CRAN tarballs "
                      "SPLICE_1.1.2.tar.gz sha256 95effc1e66e81d0c35a240ed9f63c90f511babfc851acb163bcb7cb1de62eaef; "
                      "SynthETIC_1.1.2.tar.gz sha256 8f8aa952bbc02b2ec7d7521d55e9a459f4575ca61093c255c8bbfac1ea273806); "
                      "raw data not committed",
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "rscript": _rscript_version(),
        },
        "schema": {
            "splice_rows": int(len(s)),
            "splice_unique_claims": int(s.claim_no.nunique()),
            "splice_columns": list(s.columns),
            "txn_type_counts": {str(k): int(v) for k, v in s.txn_type.value_counts().items()},
            "splice_transactions_per_claim": {
                "mean": float(splice_per_claim.mean()),
                "median": float(splice_per_claim.median()),
                "min": int(splice_per_claim.min()),
                "max": int(splice_per_claim.max()),
            },
            "splice_first_txn_type_counts": {str(k): int(v) for k, v in
                                             first.txn_type.value_counts().items()},
            "splice_last_txn_type_counts": {str(k): int(v) for k, v in
                                            last.txn_type.value_counts().items()},
            "splice_multiplier": {
                "na_count": int(s.multiplier.isna().sum()),
                "min": float(s.multiplier.min()),
                "max": float(s.multiplier.max()),
            },
            "splice_time_min": float(s.txn_time.min()),
            "splice_time_max": float(s.txn_time.max()),
            "time_unit": "quarter (SynthETIC default time_unit = 1/4 year)",
            "horizon_quarters": HORIZON_Q,
            "synth_claims_rows": int(len(c)),
            "synth_payment_rows": int(len(t)),
            "synth_payments_per_claim": {
                "mean": float(synth_per_claim.mean()),
                "median": float(synth_per_claim.median()),
                "min": int(synth_per_claim.min()),
                "max": int(synth_per_claim.max()),
            },
            "synth_columns_claim": list(c.columns),
            "synth_columns_txn": list(t.columns),
            "occurrence_period_min": int(c.occurrence_period.min()),
            "occurrence_period_max": int(c.occurrence_period.max()),
            "occurrence_years": int(np.ceil(c.occurrence_period.max() / QUARTERS_PER_YEAR)),
            "notification_delay_quarters_quantiles": {
                str(q): float(c.notidel.quantile(q)) for q in [0.0, 0.5, 0.9, 1.0]},
            "settlement_delay_quarters_quantiles": {
                str(q): float(c.setldel.quantile(q)) for q in [0.0, 0.5, 0.9, 1.0]},
            "claim_size_quantiles": {
                str(q): float(c.claim_size.quantile(q)) for q in [0.0, 0.25, 0.5, 0.75, 0.95, 1.0]},
            "all_claims_settle_in_data": bool(True),
            "censoring_note": "built-in test portfolio is complete; every claim's final transaction "
                              "settles it (OCL=0, cumpaid=claim_size); no claim is right-censored "
                              "within the observed horizon, unlike a real portfolio",
        },
        "validation_checks": checks,
        "anchor_selection": {
            "rule": "rolling year-end anchors with >=400 open reported claims and complete 12-month "
                    "follow-up; warm-up anchors 4 and 8 used only for training",
            "test_anchors_q": TEST_ANCHORS,
            "train_warmup_anchors_q": TRAIN_WARMUP_ANCHORS,
            "evaluation_folds": "for each test anchor T, train only on anchors u with u+4 <= T "
                                "(u in {4,8,...,T-4}); target window (u,u+4] ends at or before T",
        },
        "candidate_anchor_table": candidate_rows,
        "selected_test_anchor_summaries": anchor_summaries,
        "evaluation_population": {
            "total_claim_anchor_rows": int(len(rows)),
            "unique_claims": int(rows.claim_no.nunique()),
            "appearances_per_claim": power["claim_cluster_size_distribution"],
            "valuation_clusters": valuation_clusters,
            "accident_year_clusters": accident_year_clusters,
            "target_summary": target_summary,
            "power": power,
            "power_note": "approximate MDE is for a paired binary closer-than-baseline rate at p0=0.5; "
                          "no outcome-dependent model comparison was run in the audit. The primary "
                          "median-error difference CI is estimated by two-way claim x valuation cluster "
                          "bootstrap in the gate; only 10 valuation clusters, so anchor-level "
                          "uncertainty is coarser than claim-level uncertainty.",
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {args.out}")
    print(json.dumps({
        "rows": len(rows), "unique_claims": int(rows.claim_no.nunique()),
        "anchors": TEST_ANCHORS,
        "per_anchor_open": {str(a["anchor_q"]): a["open_claims"] for a in anchor_summaries},
        "power": {k: power[k] for k in (
            "mean_claim_cluster_size", "target_log1p_icc_claim", "kish_design_effect_rows",
            "approx_80pct_mde_paired_binary_p0_0.5_naive",
            "approx_80pct_mde_paired_binary_p0_0.5_claim_deff",
            "approx_80pct_mde_paired_binary_p0_0.5_conservative_icc1")},
    }, indent=2))


if __name__ == "__main__":
    main()
