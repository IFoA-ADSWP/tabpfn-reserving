"""CPU-only baseline and interval-scale gate on the sign-unfiltered broad panel and frozen 464.

Discovery falsifier requested after the three discovery reports:
- evaluate on the sign-unfiltered broad panel (1,742 units / 627 triangles) and report frozen 464 separately;
- compare Chain Ladder, zero reserve, Mack, ODP, geometric/log-error CL, metadata-only credibility
  shrinkage, and deterministic unstable-regime rules;
- test an interval-scale model for Mack/ODP with a pre-stated width cap;
- decide whether a TFM prior/covariate test on the same sign-unfiltered panel is justified.

No TFM is fitted, no GPU or paid API is used, and frozen files are read only. The script writes
`results/discovery/unfiltered_baseline_gate.json`.
"""
from __future__ import annotations

import argparse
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
from tabpfn_reserving import classical  # noqa: E402
from tabpfn_reserving.triangle import Triangle, factor_reserve, target_ages  # noqa: E402

LEVELS = [0.50, 0.75, 0.90, 0.95]
OUT = ROOT / "results/discovery/unfiltered_baseline_gate.json"
SEED = 20261218


def reserve_from_gf(values: np.ndarray, anchor: int, gf: np.ndarray, targets: list[int]) -> float:
    total = 0.0
    for a in range(anchor + 1):
        base = float(values[a, anchor - a])
        proj = base
        for d in range(anchor - a + 1, int(targets[a]) + 1):
            idx = d - 1
            f = float(gf[idx]) if idx < len(gf) and np.isfinite(gf[idx]) else 1.0
            proj *= f
        total += proj - base
    return float(total)


def geometric_gf(values: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Volume-weighted geometric mean of observed link ratios, carried forward."""
    n = values.shape[0]
    gf = np.full(n, np.nan)
    for j in range(n - 1):
        num = den = 0.0
        for a in range(n):
            if known[a, j] and known[a, j + 1] and values[a, j] > 0 and values[a, j + 1] > 0:
                w = float(values[a, j])
                num += w * np.log(float(values[a, j + 1]) / float(values[a, j]))
                den += w
        if den > 0:
            gf[j] = float(np.exp(num / den))
    last = np.nan
    for j in range(n):
        if np.isfinite(gf[j]):
            last = gf[j]
        elif np.isfinite(last):
            gf[j] = last
    return gf


def add_point_methods(df: pd.DataFrame, cache) -> pd.DataFrame:
    """Add geometric/log-error CL, metadata-only credibility shrinkage and deterministic rules."""
    d = df.copy().reset_index(drop=True)
    recs = []
    for i, row in d.iterrows():
        tri = Triangle.load(cache[row["triangle"]], column="IncurLoss").trim()
        anchor = int(row["anchor"])
        n = int(row["n"])
        known = tri.known(anchor)
        gf = tri.global_factors(known)
        targets = target_ages(n, "backtest")
        geo_gf = geometric_gf(tri.values, known)
        geo_cl = reserve_from_gf(tri.values, anchor, geo_gf, targets)
        recs.append({
            "idx": i, "triangle": row["triangle"], "lob": row.get("lob", ""),
            "n": n, "anchor": anchor, "known": known, "values": tri.values.copy(),
            "gf": np.asarray(gf, dtype=float), "targets": targets, "geo_cl": geo_cl,
            "cl": float(row["cl"]), "neg_share": float(row["neg_share"]),
        })
    # Group peer log-factors for metadata-only credibility shrinkage.
    g_sums = {}
    g_counts = {}
    for r in recs:
        a = r["anchor"]
        for j in range(max(a, 0)):
            if j < len(r["gf"]) and np.isfinite(r["gf"][j]) and r["gf"][j] > 0:
                logv = float(np.log(r["gf"][j]))
                keys = [
                    (r["lob"], r["n"], a, j),
                    (r["lob"], a, j),
                    (a, j),
                ]
                for k in keys:
                    g_sums[k] = g_sums.get(k, 0.0) + logv
                    g_counts[k] = g_counts.get(k, 0) + 1
    cred = []
    for r in recs:
        a = r["anchor"]
        gf = r["gf"].copy()
        shrunk = np.full(len(gf), np.nan)
        for j in range(max(a, 0)):
            if j < len(gf) and np.isfinite(gf[j]) and gf[j] > 0:
                logv = float(np.log(gf[j]))
                keys = [(r["lob"], r["n"], a, j), (r["lob"], a, j), (a, j)]
                peer_sum = peer_cnt = 0.0
                for k in keys:
                    s = g_sums.get(k, 0.0) - logv
                    c = g_counts.get(k, 0) - 1
                    if c >= 5:
                        peer_sum, peer_cnt = s, c
                        break
                if peer_cnt >= 5:
                    peer_log = peer_sum / peer_cnt
                    shrunk[j] = float(np.exp(0.5 * logv + 0.5 * peer_log))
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
        cred_cl = reserve_from_gf(r["values"], a, shrunk, r["targets"])
        cred.append(cred_cl)
    d["geo_cl"] = [r["geo_cl"] for r in recs]
    d["cred_cl"] = cred
    d["cl_clamped"] = np.maximum(d["cl"].to_numpy(dtype=float), 0.0)
    d["unstable_negshare_cl"] = np.where(
        (d["cl"].to_numpy(dtype=float) <= 0) | (d["neg_share"].to_numpy(dtype=float) >= 0.5),
        0.0, d["cl"].to_numpy(dtype=float)
    )
    return d


def add_broad_intervals(df: pd.DataFrame, cache, n_sims: int = 500, seed: int = SEED) -> tuple[pd.DataFrame, dict]:
    """Fit Mack and ODP intervals for the broad sign-unfiltered panel."""
    import chainladder as cl
    d = df.copy().reset_index(drop=True)
    tri_cache = {}
    for col in ["mack_point", "mack_se", "odp_median"]:
        d[col] = np.nan
    for lv in LEVELS:
        k = int(lv * 100)
        for meth in ("mack", "odp"):
            d[f"{meth}_lo_{k}"] = np.nan
            d[f"{meth}_hi_{k}"] = np.nan
    d["mack_status"] = "ok"
    d["odp_status"] = "ok"
    t0 = time.time()
    for i, row in d.iterrows():
        name = row["triangle"]
        if name not in tri_cache:
            tri_cache[name] = Triangle.load(cache[name], column="IncurLoss").trim()
        tri = tri_cache[name]
        anchor = int(row["anchor"])
        n = int(row["n"])
        targets = target_ages(n, "backtest")
        try:
            asof = classical.as_of(cl, tri, anchor)
            mack_model = cl.MackChainladder().fit(asof)
            hz = classical.mack_horizon(mack_model, tri, anchor, targets)
            d.at[i, "mack_point"] = float(hz.point)
            d.at[i, "mack_se"] = float(hz.se)
            for lv in LEVELS:
                lo, hi = hz.interval(lv)
                k = int(lv * 100)
                d.at[i, f"mack_lo_{k}"] = float(lo)
                d.at[i, f"mack_hi_{k}"] = float(hi)
        except Exception as exc:  # noqa: BLE001
            d.at[i, "mack_status"] = f"failed:{type(exc).__name__}:{exc}"
        try:
            odp = classical.odp_horizon(cl, asof, tri, anchor, targets, n_sims, seed)
            d.at[i, "odp_median"] = float(odp.point_median)
            for lv in LEVELS:
                lo, hi = odp.interval(lv)
                k = int(lv * 100)
                d.at[i, f"odp_lo_{k}"] = float(lo)
                d.at[i, f"odp_hi_{k}"] = float(hi)
        except Exception as exc:  # noqa: BLE001
            d.at[i, "odp_status"] = f"failed:{type(exc).__name__}:{exc}"
        if (i + 1) % 200 == 0:
            print(f"  intervals {i+1}/{len(d)} elapsed={time.time()-t0:.1f}s", flush=True)
    mack_rel = np.abs(d["mack_point"].to_numpy(dtype=float) - d["cl"].to_numpy(dtype=float)) / np.maximum(
        np.abs(d["cl"].to_numpy(dtype=float)), 1e-12)
    meta = {
        "n_sims": n_sims, "seed": seed, "elapsed_s": time.time() - t0,
        "mack_failed": int((d["mack_status"] != "ok").sum()),
        "odp_failed": int((d["odp_status"] != "ok").sum()),
        "mack_point_mismatch_gt_1e-6": int(np.nansum(mack_rel > 1e-6)),
        "mack_point_max_rel_mismatch": float(np.nanmax(mack_rel)) if len(mack_rel) else None,
        "mack_max_se": float(np.nanmax(d["mack_se"])) if d["mack_se"].notna().any() else None,
    }
    return d, meta


def point_metrics(d: pd.DataFrame, col: str) -> dict:
    if col not in d.columns:
        return {"n": 0}
    pt = d[col].to_numpy(dtype=float)
    actual = d["actual"].to_numpy(dtype=float)
    ok = np.isfinite(pt) & np.isfinite(actual) & (np.abs(actual) > 0)
    if not ok.any():
        return {"n": 0}
    pt = pt[ok]
    act = actual[ok]
    err = np.abs(pt - act) / np.abs(act)
    cl_err = np.abs(d["cl"].to_numpy(dtype=float)[ok] - act) / np.abs(act)
    return {
        "n": int(ok.sum()),
        "median_abs_err_pct": float(np.median(err) * 100),
        "mean_abs_err_pct": float(np.mean(err) * 100),
        "currency_weighted_abs_err_pct": float(np.sum(np.abs(pt - act)) / np.sum(np.abs(act)) * 100),
        "win_vs_cl_pct": float(np.mean(err < cl_err) * 100),
        "win_vs_zero_pct": float(np.mean(err < 1.0) * 100),
        "nonpositive_point_rate_pct": float(np.mean(pt <= 0) * 100),
    }


def cluster_ci(d: pd.DataFrame, fn, B: int = 2000, seed: int = SEED) -> list[float]:
    rng = np.random.default_rng(seed)
    groups = d.groupby("triangle").indices
    keys = list(groups)
    vals = []
    for _ in range(B):
        pick = rng.choice(keys, size=len(keys), replace=True)
        idx = np.concatenate([np.asarray(groups[k]) for k in pick])
        vals.append(fn(d.iloc[idx]))
    return [float(x) for x in np.quantile(vals, [0.025, 0.975])]



def point_cluster_cis(d: pd.DataFrame, cols: list[str], B: int = 800, seed: int = SEED) -> dict:
    """Cluster-bootstrap intervals for point metrics (median/mean/win rates)."""
    rng = np.random.default_rng(seed)
    groups = d.groupby("triangle").indices
    keys = list(groups)
    actual = d["actual"].to_numpy(dtype=float)
    zero = np.zeros_like(actual)
    errs = {
        "zero": np.abs(zero - actual) / np.abs(actual),
    }
    cl_err = np.abs(d["cl"].to_numpy(dtype=float) - actual) / np.abs(actual)
    for c in cols:
        if c in d.columns:
            errs[c] = np.abs(d[c].to_numpy(dtype=float) - actual) / np.abs(actual)
    acc = {c: {"median": [], "mean": [], "win_cl": [], "win_zero": []} for c in errs}
    for _ in range(B):
        pick = rng.choice(keys, size=len(keys), replace=True)
        idx = np.concatenate([np.asarray(groups[k]) for k in pick])
        for c, e in errs.items():
            ee = e[idx]
            ec = cl_err[idx]
            acc[c]["median"].append(float(np.median(ee) * 100))
            acc[c]["mean"].append(float(np.mean(ee) * 100))
            acc[c]["win_cl"].append(float(np.mean(ee < ec) * 100))
            acc[c]["win_zero"].append(float(np.mean(ee < 1.0) * 100))
    return {c: {k: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]
                for k, v in vals.items()} for c, vals in acc.items()}


def interval_metrics(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, level: float) -> dict:
    ok = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
    y, lo, hi = y[ok], lo[ok], hi[ok]
    alpha = 1.0 - level
    width = hi - lo
    miss_lo = np.maximum(lo - y, 0.0)
    miss_hi = np.maximum(y - hi, 0.0)
    iscore = width + (2.0 / alpha) * (miss_lo + miss_hi)
    return {
        "n": int(ok.sum()),
        "coverage": float(np.mean((y >= lo) & (y <= hi))),
        "upper_miss": float(np.mean(y > hi)),
        "lower_miss": float(np.mean(y < lo)),
        "mean_interval_score": float(np.mean(iscore)),
        "median_interval_score": float(np.median(iscore)),
        "median_width": float(np.median(width)),
    }


def _feature_matrix(d: pd.DataFrame) -> pd.DataFrame:
    cols = ["n", "anchor", "horizon", "neg_share", "down_factor_share", "gf_sd_log",
            "paid_ratio", "reserve_to_obs", "loss_ratio", "log_prem", "log_obs",
            "tail_factor", "carried_point_share", "anchor_year"]
    out = pd.DataFrame(index=d.index)
    for c in cols:
        out[c] = pd.to_numeric(d[c], errors="coerce") if c in d.columns else np.nan
    lob = d["lob"].astype(str) if "lob" in d.columns else pd.Series([""] * len(d))
    for val in sorted(lob.unique()):
        out[f"lob_{val}"] = (lob == val).astype(float)
    out["cl_neg"] = (pd.to_numeric(d["cl"], errors="coerce") <= 0).astype(float)
    out = out.replace([np.inf, -np.inf], np.nan)
    return out


def interval_scale_eval(d: pd.DataFrame, method: str, point_col: str, n_folds: int = 5) -> dict:
    """Cross-fitted quantile scale model for classical intervals, by whole triangle."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    d = d.reset_index(drop=True)
    triangles = sorted(d["triangle"].dropna().unique())
    fold_of = {t: i % n_folds for i, t in enumerate(triangles)}
    folds = d["triangle"].map(fold_of).to_numpy()
    X = _feature_matrix(d)
    y = d["actual"].to_numpy(dtype=float)
    point = d[point_col].to_numpy(dtype=float)
    results = {}
    for lv in [0.90, 0.95]:
        k = int(lv * 100)
        lo_base = d[f"{method}_lo_{k}"].to_numpy(dtype=float)
        hi_base = d[f"{method}_hi_{k}"].to_numpy(dtype=float)
        valid = np.isfinite(y) & np.isfinite(point) & np.isfinite(lo_base) & np.isfinite(hi_base)
        half = np.maximum(np.maximum(point - lo_base, hi_base - point), 1e-9)
        target = np.abs(y - point) / half
        s_global = np.ones(len(d))
        s_feat = np.ones(len(d))
        for f in range(n_folds):
            tr = valid & (folds != f)
            te = valid & (folds == f)
            if not tr.any() or not te.any():
                continue
            tvals = np.clip(target[tr], 0, 100)
            sc = float(np.quantile(tvals, lv)) if len(tvals) else 1.0
            s_global[te] = sc
            model = HistGradientBoostingRegressor(
                loss="quantile", quantile=lv, max_iter=100, max_leaf_nodes=15,
                learning_rate=0.05, random_state=SEED,
            )
            model.fit(X.loc[tr], tvals)
            s_feat[te] = np.clip(model.predict(X.loc[te]), 0.25, 5.0)
        def bounds(scale):
            return point - scale * (point - lo_base), point + scale * (hi_base - point)
        base_m = interval_metrics(y, lo_base, hi_base, lv)
        glob_b = bounds(s_global); glob_m = interval_metrics(y, *glob_b, lv)
        feat_b = bounds(s_feat); feat_m = interval_metrics(y, *feat_b, lv)
        width_ratio = feat_m["median_width"] / base_m["median_width"] if base_m["median_width"] else np.nan
        glob_width_ratio = (glob_m["median_width"] / base_m["median_width"]
                            if base_m["median_width"] else np.nan)
        mean_score_improved = feat_m["mean_interval_score"] < base_m["mean_interval_score"]
        median_score_improved = feat_m["median_interval_score"] < base_m["median_interval_score"]
        cov_error_base = abs(base_m["coverage"] - lv)
        cov_error_feat = abs(feat_m["coverage"] - lv)
        cov_improved = cov_error_feat < cov_error_base
        width_ok = bool(width_ratio <= 1.10)
        pass_bar = bool(mean_score_improved and median_score_improved and cov_improved and width_ok)
        results[f"{int(lv*100)}"] = {
            "base": base_m, "global_scale": glob_m, "feature_scale": feat_m,
            "width_ratio_feature_vs_base": float(width_ratio),
            "width_ratio_global_vs_base": float(glob_width_ratio),
            "mean_score_improved": bool(mean_score_improved),
            "median_score_improved": bool(median_score_improved),
            "coverage_error_base_pp": float(cov_error_base * 100),
            "coverage_error_feature_pp": float(cov_error_feat * 100),
            "coverage_improved": bool(cov_improved),
            "width_cap_1_10": width_ok,
            "pass": pass_bar,
            "median_scale_feature": float(np.nanmedian(s_feat[valid])),
            "median_scale_global": float(np.nanmedian(s_global[valid])),
        }
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    ap.add_argument("--n-sims", type=int, default=500)
    ap.add_argument("--skip-broad-intervals", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    sample, cache, meta = ea.load_clrd()
    units = ea.load_units(ROOT / "results/runs/20260919-three-method-coverage/per_unit.jsonl")
    frozen = ea.build_frozen_units(sample, cache, meta, units)
    frozen = add_point_methods(frozen, cache)
    broad = ea.build_broad_panel(sample)
    # Match the error-atlas broad-panel scope exactly: finite CL total > 0 (1,742 units / 627 triangles).
    broad = broad[np.isfinite(broad["cl"]) & (broad["cl_total"] > 0)].reset_index(drop=True)
    broad = add_point_methods(broad, cache)
    interval_meta = {}
    if not args.skip_broad_intervals:
        broad, interval_meta = add_broad_intervals(broad, cache, args.n_sims, SEED)

    methods = ["cl", "zero", "mack_point", "odp_median", "geo_cl", "cred_cl",
               "cl_clamped", "unstable_negshare_cl"]
    point_tables = {}
    for label, d in [("frozen_464", frozen), ("broad_sign_unfiltered", broad)]:
        dd = d.copy()
        dd["zero"] = 0.0
        point_tables[label] = {m: point_metrics(dd, m) for m in methods}
        point_tables[label]["cluster_ci"] = point_cluster_cis(dd, methods, B=800, seed=SEED)

    # Interval-scale tests; frozen uses committed intervals, broad uses newly fitted intervals.
    interval_tables = {}
    for label, d in [("frozen_464", frozen), ("broad_sign_unfiltered", broad)]:
        interval_tables[label] = {}
        for method, point_col in [("mack", "mack_point"), ("odp", "odp_median")]:
            if f"{method}_lo_95" not in d.columns:
                continue
            interval_tables[label][method] = interval_scale_eval(d, method, point_col)

    out = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "settings": {"seed": SEED, "n_sims_broad": args.n_sims,
                     "credibility_weight": 0.5, "width_cap_ratio": 1.10,
                     "cv_folds": 5, "cv_group": "whole triangle"},
        "panel_counts": {
            "frozen_464": {"units": int(len(frozen)), "triangles": int(frozen.triangle.nunique()),
                           "positive_actual": int((frozen.actual > 0).sum()),
                           "negative_actual": int((frozen.actual < 0).sum())},
            "broad_sign_unfiltered": {"units": int(len(broad)), "triangles": int(broad.triangle.nunique()),
                                      "positive_actual": int((broad.actual > 0).sum()),
                                      "negative_actual": int((broad.actual < 0).sum())},
        },
        "broad_interval_fit": interval_meta,
        "point_metrics": point_tables,
        "interval_scale": interval_tables,
        "elapsed_s": time.time() - t0,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {args.out} in {time.time()-t0:.1f}s")
    # compact console summary
    for label in point_tables:
        print("== POINT", label)
        for m in methods:
            mm = point_tables[label][m]
            print(f"{m:20s} n={mm.get('n')} med={mm.get('median_abs_err_pct',float('nan')):.1f}% "
                  f"mean={mm.get('mean_abs_err_pct',float('nan')):.1f}% cur={mm.get('currency_weighted_abs_err_pct',float('nan')):.1f}% "
                  f"winCL={mm.get('win_vs_cl_pct',float('nan')):.1f}% win0={mm.get('win_vs_zero_pct',float('nan')):.1f}%")
    for label in interval_tables:
        print("== INTERVAL", label)
        for method, res in interval_tables[label].items():
            for lv, r in res.items():
                print(f"{method} {lv}: base cov={r['base']['coverage']:.3f} IS={r['base']['mean_interval_score']:.1f} "
                      f"w={r['base']['median_width']:.1f} | feat cov={r['feature_scale']['coverage']:.3f} "
                      f"IS={r['feature_scale']['mean_interval_score']:.1f} wr={r['width_ratio_feature_vs_base']:.2f} pass={r['pass']} "
                      f"| global cov={r['global_scale']['coverage']:.3f} IS={r['global_scale']['mean_interval_score']:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
