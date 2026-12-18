"""Stage 0 CPU-only validation: strict metadata credibility prior on sign-unfiltered panel.

Whole-triangle and whole-company 5-fold cross-fitting; peer factors from training triangles only and
observable by the target anchor calendar year. Compares CL, zero reserve, geometric CL, the previous
ungated metadata control, strict credibility, and a shuffled-metadata permutation.
No TFM, GPU or paid API is used. Writes results/discovery/credibility_stage0_gate.json.
"""
from __future__ import annotations

import bisect
import json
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
from tabpfn_reserving.triangle import Triangle, target_ages  # noqa: E402

OUT = ROOT / "results/discovery/credibility_stage0_gate.json"
SEED = 20261218
METHODS = ["cl", "zero", "geo_cl", "cred_cl", "cred_strict", "cred_strict_permuted"]


def collect_records(df: pd.DataFrame, cache) -> list[dict]:
    recs = []
    for i, row in df.iterrows():
        tri = Triangle.load(cache[row["triangle"]], column="IncurLoss").trim()
        anchor = int(row["anchor"])
        n = int(row["n"])
        known = tri.known(anchor)
        gf = tri.global_factors(known)
        recs.append({
            "idx": int(i), "triangle": row["triangle"], "company": row["company"],
            "lob": row["lob"], "n": n, "anchor": anchor,
            "anchor_year": int(row["anchor_year"]),
            "gf": np.asarray(gf, dtype=float), "values": tri.values.copy(),
            "targets": target_ages(n, "backtest"),
            "cl": float(row["cl"]),
        })
    return recs


def _build_groups(train: list[dict], metadata_permuted: bool = False, rng=None) -> dict:
    groups = {}
    if metadata_permuted and train:
        lobs = [r["lob"] for r in train]
        perm = list(rng.permutation(len(lobs)))
        lobs_shuf = [lobs[k] for k in perm]
        lobs_by_idx = {r["idx"]: lobs_shuf[k] for k, r in enumerate(train)}
    else:
        lobs_by_idx = {r["idx"]: r["lob"] for r in train}
    for r in train:
        a = r["anchor"]
        lob = lobs_by_idx[r["idx"]]
        y = r["anchor_year"]
        for j in range(max(a, 0)):
            if j < len(r["gf"]) and np.isfinite(r["gf"][j]) and r["gf"][j] > 0:
                logv = float(np.log(r["gf"][j]))
                for key in ((lob, r["n"], a, j), (lob, a, j), (a, j)):
                    d = groups.setdefault(key, {})
                    s, c = d.get(y, (0.0, 0))
                    d[y] = (s + logv, c + 1)
    # convert to sorted arrays and prefix sums for year <= Y queries
    out = {}
    for key, byyear in groups.items():
        years = sorted(byyear)
        sums = []
        cnts = []
        s = c = 0
        for y in years:
            a, b = byyear[y]
            s += a; c += b
            sums.append(s); cnts.append(c)
        out[key] = (years, np.asarray(sums), np.asarray(cnts))
    return out


def _query(groups, key, year, min_count=5):
    entry = groups.get(key)
    if entry is None:
        return None
    years, sums, cnts = entry
    k = bisect.bisect_right(years, year) - 1
    if k < 0:
        return None
    c = int(cnts[k])
    if c < min_count:
        return None
    return float(sums[k] / c), c


def _strict_cred(recs: list[dict], folds: np.ndarray, metadata_permuted: bool = False,
                 seed: int = SEED) -> np.ndarray:
    n = len(recs)
    out = np.zeros(n, dtype=float)
    rng = np.random.default_rng(seed)
    for f in sorted(set(folds.tolist())):
        train = [r for r, ff in zip(recs, folds) if ff != f]
        groups = _build_groups(train, metadata_permuted=metadata_permuted, rng=rng)
        for r, ff in zip(recs, folds):
            if ff != f:
                continue
            a = r["anchor"]
            gf = r["gf"].copy()
            shrunk = np.full(len(gf), np.nan)
            for j in range(max(a, 0)):
                if j < len(gf) and np.isfinite(gf[j]) and gf[j] > 0:
                    logv = float(np.log(gf[j]))
                    peer = None
                    for key in ((r["lob"], r["n"], a, j), (r["lob"], a, j), (a, j)):
                        peer = _query(groups, key, r["anchor_year"], min_count=5)
                        if peer is not None:
                            break
                    if peer is not None:
                        shrunk[j] = float(np.exp(0.5 * logv + 0.5 * peer[0]))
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
            out[r["idx"]] = ug.reserve_from_gf(r["values"], a, shrunk, r["targets"])
    return out


def _fold_assign(df: pd.DataFrame, group_col: str, n_folds: int = 5) -> np.ndarray:
    groups = sorted(df[group_col].dropna().unique())
    mapping = {g: i % n_folds for i, g in enumerate(groups)}
    return df[group_col].map(mapping).to_numpy()


def main() -> int:
    t0 = time.time()
    sample, cache, meta = ea.load_clrd()
    units = ea.load_units(ROOT / "results/runs/20260919-three-method-coverage/per_unit.jsonl")
    frozen = ea.build_frozen_units(sample, cache, meta, units)
    frozen = ug.add_point_methods(frozen, cache)
    broad = ea.build_broad_panel(sample)
    broad = broad[np.isfinite(broad["cl"]) & (broad["cl_total"] > 0)].reset_index(drop=True)
    broad = ug.add_point_methods(broad, cache)
    for df in (frozen, broad):
        df["zero"] = 0.0

    out = {
        "settings": {"seed": SEED, "folds": 5, "peer_min_count": 5,
                     "credibility_weight": 0.5, "as_of_anchor_year": True,
                     "design": "whole-triangle and whole-company 5-fold cross-fitting"},
        "panels": {},
        "elapsed_s": None,
    }
    for label, df in [("frozen_464", frozen), ("broad_sign_unfiltered", broad)]:
        recs = collect_records(df, cache)
        res = {"counts": {"units": int(len(df)), "triangles": int(df.triangle.nunique()),
                          "companies": int(df.company.nunique()),
                          "positive_actual": int((df.actual > 0).sum()),
                          "negative_actual": int((df.actual < 0).sum())}, "folds": {}}
        for fold_kind, group_col in [("triangle", "triangle"), ("company", "company")]:
            folds = _fold_assign(df, group_col, 5)
            d = df.copy()
            d["cred_strict"] = _strict_cred(recs, folds, metadata_permuted=False, seed=SEED)
            d["cred_strict_permuted"] = _strict_cred(recs, folds, metadata_permuted=True, seed=SEED)
            metrics = {m: ug.point_metrics(d, m) for m in METHODS}
            cis = ug.point_cluster_cis(d, METHODS, B=800, seed=SEED)
            res["folds"][fold_kind] = {"metrics": metrics, "cluster_ci": cis}
        out["panels"][label] = res
    out["elapsed_s"] = time.time() - t0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {OUT} in {out['elapsed_s']:.1f}s")
    for label, res in out["panels"].items():
        print(f"=== {label}")
        for fold_kind in ("triangle", "company"):
            print(f"  folds by {fold_kind}")
            for m in METHODS:
                mm = res["folds"][fold_kind]["metrics"][m]
                ci = res["folds"][fold_kind]["cluster_ci"].get(m, {})
                print(f"  {m:22s} med={mm.get('median_abs_err_pct', float('nan')):.1f}% "
                      f"mean={mm.get('mean_abs_err_pct', float('nan')):.1f}% cur={mm.get('currency_weighted_abs_err_pct', float('nan')):.1f}% "
                      f"winCL={mm.get('win_vs_cl_pct', float('nan')):.1f}% win0={mm.get('win_vs_zero_pct', float('nan')):.1f}% "
                      f"medCI={[round(x,1) for x in ci.get('median',[float('nan'),float('nan')])]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
