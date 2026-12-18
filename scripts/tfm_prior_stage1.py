"""Stage 1 CPU/GPU: TabPFN-3.5 factor-prior test on the sign-unfiltered panel.

Model design (pre-declared in docs/discovery-credibility-stage0.md):
- 5-fold cross-fitting by whole triangle (primary) on the 1,742-unit / 627-triangle broad panel.
- Training rows: one row per observed positive estimable age-to-age factor (triangle, anchor, step j),
  with target log(factor) and anchor-observable triangle features only (no target factor value/summary).
- TabPFNRegressor (tabpfn==9.0.0, local) predicts a log-factor prior for held-out triangle steps;
  observed held-out factors are shrunk 50/50 log-scale toward that prior and projected with classical CL.
- Permuted control: TFM predictions are shuffled within development step across held-out records.
No paid API calls. Writes results/discovery/tfm_prior_stage1.json and prints compressed artifact markers.
"""
from __future__ import annotations

import argparse
import base64
import gzip
import json
import os
import pathlib
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import discovery_error_atlas as ea  # noqa: E402
import unfiltered_baseline_gate as ug  # noqa: E402
import credibility_stage0_gate as cs  # noqa: E402
from tabpfn_reserving.triangle import Triangle, target_ages  # noqa: E402

OUT = ROOT / "results/discovery/tfm_prior_stage1.json"
SEED = 20261218
CONTEXT_CAP = 12000


def build_base_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    cols = ["n", "anchor", "horizon", "log_prem", "log_obs", "paid_ratio", "loss_ratio",
            "neg_share", "zero_share", "obs_share_oldest", "obs_share_newest", "anchor_year"]
    base = df[cols].apply(pd.to_numeric, errors="coerce").copy()
    lob = df["lob"].astype(str)
    lobs = sorted(lob.unique())
    for lv in lobs:
        base[f"lob_{lv}"] = (lob == lv).astype(float)
    base = base.replace([np.inf, -np.inf], np.nan)
    return base, lobs


def step_features(base_row: pd.Series, anchor: int, j: int, lobs: list[str]) -> list[float]:
    vals = base_row.tolist()
    vals.extend([float(j), float(j) / max(anchor, 1), float(anchor - j)])
    return vals


def sample_rows(rows: list[tuple[list[float], float]], cap: int, seed: int) -> list[tuple[list[float], float]]:
    if len(rows) <= cap:
        return rows
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(rows), size=cap, replace=False)
    return [rows[i] for i in sorted(idx)]


def tfm_prior_fold(recs_train, recs_test, base: pd.DataFrame, folds: np.ndarray, f: int,
                   device: str, context_cap: int, lobs: list[str]):
    from tabpfn import TabPFNRegressor
    train_rows = []
    for r in recs_train:
        if folds[r["idx"]] == f:
            continue
        anchor = r["anchor"]
        gf = r["gf"]
        br = base.loc[r["idx"]]
        for j in range(max(anchor, 0)):
            if j < len(gf) and np.isfinite(gf[j]) and gf[j] > 0:
                train_rows.append((step_features(br, anchor, j, lobs), float(np.log(gf[j]))))
    train_rows = sample_rows(train_rows, context_cap, SEED + f)
    if not train_rows:
        raise RuntimeError(f"fold {f}: no training factor rows")
    Xtr = np.asarray([r[0] for r in train_rows], dtype=float)
    ytr = np.asarray([r[1] for r in train_rows], dtype=float)
    # median impute from training fold
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xtr = np.where(np.isfinite(Xtr), Xtr, med)
    test_meta = []
    test_X = []
    for r in recs_test:
        if folds[r["idx"]] != f:
            continue
        anchor = r["anchor"]
        br = base.loc[r["idx"]]
        gf = r["gf"]
        for j in range(max(anchor, 0)):
            if j < len(gf) and np.isfinite(gf[j]) and gf[j] > 0:
                test_meta.append((r["idx"], j))
                test_X.append(step_features(br, anchor, j, lobs))
    if not test_X:
        return {}, {"n_train": len(train_rows), "n_test": 0}
    Xte = np.asarray(test_X, dtype=float)
    Xte = np.where(np.isfinite(Xte), Xte, med)
    t0 = time.time()
    model = TabPFNRegressor(device=device)
    model.fit(Xtr, ytr)
    pred = np.asarray(model.predict(Xte), dtype=float)
    prior = {}
    for (idx, j), p in zip(test_meta, pred):
        if np.isfinite(p):
            prior[(int(idx), int(j))] = float(p)
    return prior, {"n_train": len(train_rows), "n_test": len(test_X), "fit_predict_s": time.time() - t0,
                   "context_cap": context_cap, "features": Xtr.shape[1]}


def apply_prior(recs, prior, idx_values):
    out = np.zeros(len(recs), dtype=float)
    for r in recs:
        idx = r["idx"]
        anchor = r["anchor"]
        gf = r["gf"]
        shrunk = np.full(len(gf), np.nan)
        for j in range(max(anchor, 0)):
            if j < len(gf) and np.isfinite(gf[j]) and gf[j] > 0:
                p = prior.get((int(idx), int(j)))
                if p is not None and np.isfinite(p):
                    shrunk[j] = float(np.exp(0.5 * np.log(gf[j]) + 0.5 * p))
                else:
                    shrunk[j] = float(gf[j])
        last = np.nan
        for j in range(len(gf)):
            if np.isfinite(shrunk[j]):
                last = shrunk[j]
            elif np.isfinite(last):
                shrunk[j] = last
            elif np.isfinite(gf[j]):
                shrunk[j] = gf[j]
        out[idx_values[r["idx"]]] = ug.reserve_from_gf(r["values"], anchor, shrunk, r["targets"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    ap.add_argument("--fold-kind", default="triangle", choices=["triangle", "company"])
    ap.add_argument("--context-cap", type=int, default=CONTEXT_CAP)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    sample, cache, meta = ea.load_clrd()
    broad = ea.build_broad_panel(sample)
    broad = broad[np.isfinite(broad["cl"]) & (broad["cl_total"] > 0)].reset_index(drop=True)
    broad = ug.add_point_methods(broad, cache)
    broad["zero"] = 0.0
    recs = cs.collect_records(broad, cache)
    base, lobs = build_base_features(broad)
    folds = cs._fold_assign(broad, args.fold_kind, 5)
    # strict credibility and permuted controls on the same folds
    strict = cs._strict_cred(recs, folds, metadata_permuted=False, seed=SEED)
    strict_perm = cs._strict_cred(recs, folds, metadata_permuted=True, seed=SEED)
    broad["cred_strict"] = strict
    broad["cred_strict_permuted"] = strict_perm
    # reports per-fold (as primary endpoint bar; also all folds pooled if dry-run no TFM)
    if args.dry_run:
        n_train = sum(1 for r in recs if True for j in range(max(r["anchor"], 0))
                      if j < len(r["gf"]) and np.isfinite(r["gf"][j]) and r["gf"][j] > 0)
        print(json.dumps({"dry_run": True, "units": len(broad), "triangles": broad.triangle.nunique(),
                          "factor_rows_total": n_train, "lob_count": len(lobs),
                          "fold_kind": args.fold_kind, "elapsed_s": time.time() - t0}, indent=2))
        return 0

    tfm = np.full(len(recs), np.nan)
    tfm_perm = np.full(len(recs), np.nan)
    fold_meta = {}
    for f in sorted(set(folds.tolist())):
        prior, info = tfm_prior_fold(recs, recs, base, folds, f, args.device, args.context_cap, lobs)
        # test records only in fold f; apply to all recs (prior only contains fold f indices)
        pred_res = apply_prior(recs, prior, {r["idx"]: r["idx"] for r in recs})
        # pred_res includes zeros for other folds; assign only current fold rows
        for r in recs:
            if folds[r["idx"]] == f:
                tfm[r["idx"]] = pred_res[r["idx"]]
        # shuffled-within-step permutation control
        rng = np.random.default_rng(SEED + 1000 + f)
        by_j = {}
        for (idx, j), p in prior.items():
            by_j.setdefault(j, []).append((idx, j, p))
        prior_perm = {}
        for j, items in by_j.items():
            vals = [x[2] for x in items]
            rng.shuffle(vals)
            for (idx, jj, _), val in zip(items, vals):
                prior_perm[(idx, jj)] = val
        pred_perm = apply_prior(recs, prior_perm, {r["idx"]: r["idx"] for r in recs})
        for r in recs:
            if folds[r["idx"]] == f:
                tfm_perm[r["idx"]] = pred_perm[r["idx"]]
        fold_meta[str(f)] = info
        print(f"fold {f} done train={info['n_train']} test={info['n_test']} time={info['fit_predict_s']:.1f}s", flush=True)
    broad["tfm_prior"] = tfm
    broad["tfm_prior_permuted"] = tfm_perm
    methods = ["cl", "zero", "geo_cl", "cred_cl", "cred_strict", "cred_strict_permuted",
               "tfm_prior", "tfm_prior_permuted"]
    metrics = {m: ug.point_metrics(broad, m) for m in methods}
    cis = ug.point_cluster_cis(broad, methods, B=800, seed=SEED)
    # paired bootstrap for tfm vs cred_strict median error and win vs CL
    actual = broad["actual"].to_numpy(float)
    def _err(col):
        return np.abs(broad[col].to_numpy(float) - actual) / np.abs(actual)
    e_t, e_c, e_cl = _err("tfm_prior"), _err("cred_strict"), _err("cl")
    rng = np.random.default_rng(SEED)
    groups = broad.groupby("triangle").indices
    keys = list(groups)
    dm, dw = [], []
    for _ in range(1500):
        pick = rng.choice(keys, size=len(keys), replace=True)
        idx = np.concatenate([np.asarray(groups[k]) for k in pick])
        dm.append(float(np.median(e_t[idx]) - np.median(e_c[idx])) * 100)
        dw.append(float(np.mean(e_t[idx] < e_cl[idx]) - np.mean(e_c[idx] < e_cl[idx])) * 100)
    paired = {
        "median_error_diff_tfm_minus_cred_strict_pp": float(np.median(e_t) * 100 - np.median(e_c) * 100),
        "median_error_diff_ci": [float(x) for x in np.quantile(dm, [0.025, 0.975])],
        "win_vs_cl_diff_tfm_minus_cred_strict_pp": float((np.mean(e_t < e_cl) - np.mean(e_c < e_cl)) * 100),
        "win_vs_cl_diff_ci": [float(x) for x in np.quantile(dw, [0.025, 0.975])],
    }
    out = {
        "status": "COMPLETE",
        "settings": {
            "device": args.device, "fold_kind": args.fold_kind, "folds": 5,
            "seed": SEED, "context_cap": args.context_cap, "credibility_weight": 0.5,
            "features": list(base.columns) + ["step_j", "step_frac", "anchor_minus_j"],
            "model": "TabPFNRegressor(tabpfn==9.0.0) local; no API",
        },
        "panel_counts": {"units": int(len(broad)), "triangles": int(broad.triangle.nunique()),
                         "positive_actual": int((broad.actual > 0).sum()),
                         "negative_actual": int((broad.actual < 0).sum())},
        "points": int(sum(1 for r in recs for j in range(max(r["anchor"], 0))
                          if j < len(r["gf"]) and np.isfinite(r["gf"][j]) and r["gf"][j] > 0)),
        "fold_meta": fold_meta,
        "metrics": metrics,
        "cluster_ci": cis,
        "paired": paired,
        "elapsed_s": time.time() - t0,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {args.out} in {out['elapsed_s']:.1f}s")
    for m in methods:
        mm = metrics[m]; ci = cis.get(m, {})
        print(f"{m:24s} med={mm.get('median_abs_err_pct',float('nan')):.1f}% mean={mm.get('mean_abs_err_pct',float('nan')):.1f}% "
              f"cur={mm.get('currency_weighted_abs_err_pct',float('nan')):.1f}% winCL={mm.get('win_vs_cl_pct',float('nan')):.1f}% "
              f"win0={mm.get('win_vs_zero_pct',float('nan')):.1f}% medCI={[round(x,1) for x in ci.get('median',[float('nan'),float('nan')])]}")
    print("paired", json.dumps(paired))
    # emit compressed artifact for log retrieval
    payload = base64.b64encode(gzip.compress(args.out.read_bytes())).decode()
    print("__ARTIFACT_GZ_B64_START__", flush=True)
    for i in range(0, len(payload), 400):
        print(payload[i:i+400], flush=True)
    print("__ARTIFACT_GZ_B64_END__", flush=True)
    print("__RUN_DONE__", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
