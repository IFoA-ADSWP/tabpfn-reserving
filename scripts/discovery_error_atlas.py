"""Bounded CPU-only discovery: error atlas of classical reserving methods and a signal gate.

Reads the frozen 464-unit three-method run record and the CAS `clrd` sample shipped with the pinned
`chainladder` package. Reconstructs anchor-observable triangle features by arithmetic only; fits no TFM,
uses no GPU and makes no API call. Writes `results/discovery/error_atlas.json`.

Run from the repository root with the pinned environment:

    python scripts/discovery_error_atlas.py --out results/discovery/error_atlas.json

The frozen files under `results/fleet/`, `results/runs/` and `docs/` are read, never modified.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from tabpfn_reserving.triangle import Triangle, factor_reserve, target_ages  # noqa: E402

UNITS = ROOT / "results/runs/20260919-three-method-coverage/per_unit.jsonl"
LEVELS = [50, 75, 90, 95]


def load_units(path: pathlib.Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_clrd():
    import chainladder as cl

    sample = cl.load_sample("clrd")
    keys = list(sample.key_labels)
    cache, meta = {}, {}
    for i in range(np.asarray(sample.values).shape[0]):
        name = " / ".join(str(k) for k in keys) + f"#{i}"
        cache[name] = sample.iloc[i]
        meta[name] = {"company": str(sample.index.iloc[i]["GRNAME"]),
                      "lob": str(sample.index.iloc[i]["LOB"]), "idx": i}
    return sample, cache, meta


def _paid_matrix(sub, tri: Triangle) -> np.ndarray:
    """CumPaidLoss values aligned to the IncurLoss trimmed regular block, or NaNs."""
    try:
        tp = Triangle.load(sub, column="CumPaidLoss")
        start, size = tri.regular_block()
        paid = tp.values[start:start + size, :size].copy()
        if paid.shape != (tri.n, tri.n):
            return np.full((tri.n, tri.n), np.nan)
        return paid
    except Exception:  # noqa: BLE001
        return np.full((tri.n, tri.n), np.nan)


def features(sub, tri: Triangle, paid: np.ndarray, anchor: int, horizon: int,
             actual: float, cl_point: float) -> dict:
    """Anchor-observable features only (known cells, origins 0..anchor, age-0 premium)."""
    n = tri.n
    known = tri.known(anchor)
    gf = tri.global_factors(known)
    vals = tri.values
    prem = tri.premium_per_origin()
    targets = target_ages(n, "backtest")

    latest = np.array([vals[a, anchor - a] for a in range(anchor + 1)], dtype=float)
    latest_paid = (np.array([paid[a, anchor - a] for a in range(anchor + 1)], dtype=float)
                   if paid.shape == (n, n) else np.full(anchor + 1, np.nan))
    obs_total = float(latest.sum())
    paid_sum = float(np.nansum(latest_paid))
    prem_obs = float(np.nansum(prem[:anchor + 1]))
    prem_total = float(np.nansum(prem))
    loss_ratio = obs_total / prem_obs if prem_obs > 0 else np.nan
    ult_loss_ratio = (obs_total + cl_point) / prem_obs if prem_obs > 0 else np.nan
    paid_ratio = paid_sum / obs_total if obs_total != 0 else np.nan

    contrib = []
    for a in range(anchor + 1):
        last = anchor - a
        v = vals[a, last]
        f = 1.0
        for k in range(last, int(targets[a])):
            f *= gf[k] if k < len(gf) and np.isfinite(gf[k]) else 1.0
        contrib.append(v * (f - 1.0))
    contrib = np.array(contrib, dtype=float)
    cl_sum = float(contrib.sum())

    est_gf = gf[:anchor] if anchor > 0 else np.array([])
    gf_pos = est_gf[np.isfinite(est_gf) & (est_gf > 0)]
    max_target = int(max(targets[:anchor + 1]))
    tail_factor = 1.0
    for k in range(anchor, max_target):
        tail_factor *= gf[k] if k < len(gf) and np.isfinite(gf[k]) else 1.0

    carried = [a for a in range(anchor + 1) if int(targets[a]) > anchor]
    carried_share = (float(sum(contrib[a] for a in carried) / cl_sum)
                     if carried and abs(cl_sum) > 0 else np.nan)
    inc = np.array([vals[a, d] - vals[a, d - 1] for a in range(n) for d in range(1, n)
                    if known[a, d] and known[a, d - 1]], dtype=float)
    return {
        "n": n, "anchor": anchor, "horizon": horizon, "actual": float(actual), "cl": float(cl_point),
        "obs_total": obs_total, "paid_sum": paid_sum, "prem_obs": prem_obs, "prem_total": prem_total,
        "cl_reserve_sum": cl_sum, "reserve_to_obs": cl_sum / obs_total if obs_total != 0 else np.nan,
        "loss_ratio": loss_ratio, "ult_loss_ratio": ult_loss_ratio, "paid_ratio": paid_ratio,
        "gf_first": float(gf_pos[0]) if len(gf_pos) else np.nan,
        "gf_last": float(gf_pos[-1]) if len(gf_pos) else np.nan,
        "gf_sd_log": float(np.std(np.log(gf_pos))) if len(gf_pos) > 1 else np.nan,
        "down_factor_share": float(np.mean(gf_pos < 1)) if len(gf_pos) else np.nan,
        "tail_factor": tail_factor, "neg_share": float(np.mean(inc < 0)) if len(inc) else np.nan,
        "zero_share": float(np.mean(inc == 0)) if len(inc) else np.nan,
        "carried_point_share": carried_share,
        "newest_share": float(contrib[-1] / cl_sum) if len(contrib) and abs(cl_sum) > 0 else np.nan,
        "oldest_share": float(contrib[0] / cl_sum) if len(contrib) and abs(cl_sum) > 0 else np.nan,
        "obs_share_oldest": float(latest[0] / obs_total) if obs_total != 0 else np.nan,
        "obs_share_newest": float(latest[-1] / obs_total) if obs_total != 0 else np.nan,
        "log_obs": np.log(max(obs_total, 1e-9)), "log_prem": np.log(max(prem_obs, 1e-9)),
        "anchor_year": int(str(tri.origin[0])[:4]) + anchor,
    }


def build_frozen_units(sample, cache, meta, units: list[dict]) -> pd.DataFrame:
    rows = []
    for r in units:
        name = r["triangle"]
        sub = cache[name]
        tri = Triangle.load(sub, column="IncurLoss").trim()
        paid = _paid_matrix(sub, tri)
        anchor, n = int(r["anchor"]), int(r["n"])
        if tri.n != n:
            raise ValueError(f"rebuilt size {tri.n} != recorded {n} for {r['unit']}")
        actual = tri.actual_future(anchor)
        if not np.isclose(actual, r["actual"], rtol=1e-12, atol=0):
            raise ValueError(f"rebuilt actual != recorded actual for {r['unit']}")
        cl_point = float(r["chainladder_recorded"])
        f = features(sub, tri, paid, anchor, int(r["horizon"]), float(actual), cl_point)
        row = {**meta[name], **f, "unit": r["unit"], "triangle": name,
               "model_point": r["model_point"], "model_median": r["model_median"],
               "mack_point": r["mack_point"], "mack_se": r["mack_se"],
               "mack_parameter": r["mack_parameter"], "mack_process": r["mack_process"],
               "odp_mean": r["odp_mean"], "odp_median": r["odp_median"],
               "odp_runoff_ratio": r["odp_runoff_ratio"], "odp_nonfinite": r["odp_nonfinite"],
               "mack_point_equals_cl": bool(np.isclose(r["mack_point"], cl_point, rtol=1e-12, atol=0)),
               "cl_point_relative_error": r["cl_point_relative_error"],
               "carried_steps": r["carried_steps"],
               "carried_point_share_recorded": r["carried_point_share"]}
        for lv in LEVELS:
            for meth in ("model", "mack", "odp"):
                lo, hi = r[f"{meth}_lo_{lv}"], r[f"{meth}_hi_{lv}"]
                row[f"{meth}_lo_{lv}"] = lo
                row[f"{meth}_hi_{lv}"] = hi
                row[f"{meth}_covered_{lv}"] = bool(lo <= actual <= hi)
                row[f"{meth}_upper_miss_{lv}"] = bool(actual > hi)
                row[f"{meth}_lower_miss_{lv}"] = bool(actual < lo)
        rows.append(row)
    df = pd.DataFrame(rows)
    df["abs_err_pct"] = np.abs(df.cl - df.actual) / df.actual * 100
    df["signed_err_pct"] = (df.cl - df.actual) / df.actual * 100
    df["cl_neg"] = df.cl <= 0
    df["under"] = df.cl < df.actual
    df["cl_total"] = df.obs_total + df.cl
    df["actual_total"] = df.obs_total + df.actual
    df["g"] = np.log(df.actual_total / df.obs_total)
    df["y"] = np.log(df.actual_total / df.cl_total)
    df["y_zero"] = np.log(df.obs_total / df.cl_total)
    df["log_tail_factor"] = np.log(df.tail_factor.clip(lower=1e-9))
    df["err_cl"] = df.abs_err_pct / 100.0
    df["upper_miss95"] = df.mack_upper_miss_95.astype(bool)
    df["high_err"] = df.abs_err_pct > 100.0
    return df


def build_broad_panel(sample) -> pd.DataFrame:
    """All usable clrd triangles/anchors with a finite realised future, including negative futures."""
    keys = list(sample.key_labels)
    rows = []
    for i in range(np.asarray(sample.values).shape[0]):
        name = " / ".join(str(k) for k in keys) + f"#{i}"
        sub = sample.iloc[i]
        try:
            tri = Triangle.load(sub, column="IncurLoss").trim()
        except Exception:  # noqa: BLE001
            continue
        paid = _paid_matrix(sub, tri)
        n = tri.n
        for anchor in range(n - 2, n - 5, -1):
            if anchor < 0 or anchor >= n:
                continue
            actual = tri.actual_future(anchor)
            if not np.isfinite(actual) or actual == 0:
                continue
            known = tri.known(anchor)
            gf = tri.global_factors(known)
            cl_point = factor_reserve(tri, anchor, gf, targets=target_ages(n, "backtest"))
            if not np.isfinite(cl_point):
                continue
            f = features(sub, tri, paid, anchor, n - 1 - anchor, float(actual), float(cl_point))
            rows.append({**f, "triangle": name,
                         "company": str(sample.index.iloc[i]["GRNAME"]),
                         "lob": str(sample.index.iloc[i]["LOB"]),
                         "cl_total": f["obs_total"] + f["cl"],
                         "actual_total": f["obs_total"] + float(actual)})
    d = pd.DataFrame(rows)
    d["g"] = np.log(d.actual_total / d.obs_total)
    d["y"] = np.log(d.actual_total / d.cl_total)
    d["y_zero"] = np.log(d.obs_total / d.cl_total)
    d["err_cl"] = np.abs(d.cl - d.actual) / np.abs(d.actual)
    d["high_err"] = d.err_cl > 1.0
    d["cl_neg"] = d.cl <= 0
    d["under"] = d.cl < d.actual
    d["log_tail_factor"] = np.log(d.tail_factor.clip(lower=1e-9))
    return d


# ---------------------------------------------------------------------------------------------
# Descriptive atlas
# ---------------------------------------------------------------------------------------------

def method_stats(d: pd.DataFrame, point: str, prefix: str | None) -> dict:
    pt = d[point].values
    actual = d.actual.values
    err = np.abs(pt - actual) / actual
    out = {
        "n": int(len(d)),
        "median_abs_err_pct": float(np.median(err) * 100),
        "mean_abs_err_pct": float(np.mean(err) * 100),
        "currency_weighted_abs_err_pct": float(np.sum(np.abs(pt - actual)) / np.sum(actual) * 100),
        "median_signed_err_pct": float(np.median((pt - actual) / actual) * 100),
        "under_rate_pct": float(np.mean(pt < actual) * 100),
        "nonpositive_point_rate_pct": float(np.mean(pt <= 0) * 100),
    }
    if prefix:
        for lv in LEVELS:
            out[f"coverage_{lv}_pct"] = float(d[f"{prefix}_covered_{lv}"].mean() * 100)
            out[f"upper_miss_{lv}_pct"] = float(d[f"{prefix}_upper_miss_{lv}"].mean() * 100)
            out[f"lower_miss_{lv}_pct"] = float(d[f"{prefix}_lower_miss_{lv}"].mean() * 100)
        out["median_width_95_over_own_point"] = float(np.median(
            (d[f"{prefix}_hi_95"] - d[f"{prefix}_lo_95"]) / np.maximum(np.abs(pt), 1e-9)))
    return out


def group_stats(d: pd.DataFrame, col: str) -> list[dict]:
    out = []
    for key, x in d.groupby(col, observed=True):
        out.append({
            "group": str(key), "n": int(len(x)),
            "median_abs_err_pct": float(x.abs_err_pct.median()),
            "mean_abs_err_pct": float(x.abs_err_pct.mean()),
            "under_pct": float(x.under.mean() * 100),
            "cl_nonpositive_pct": float(x.cl_neg.mean() * 100),
            "mack_cov90_pct": float(x.mack_covered_90.mean() * 100),
            "mack_cov95_pct": float(x.mack_covered_95.mean() * 100),
            "mack_upper95_pct": float(x.mack_upper_miss_95.mean() * 100),
            "odp_cov90_pct": float(x.odp_covered_90.mean() * 100),
            "odp_cov95_pct": float(x.odp_covered_95.mean() * 100),
            "odp_upper95_pct": float(x.odp_upper_miss_95.mean() * 100),
            "median_actual": float(x.actual.median()),
        })
    return out


def cluster_bootstrap_ci(df: pd.DataFrame, fn, B: int = 2000, seed: int = 20261214) -> list[float]:
    rng = np.random.default_rng(seed)
    groups = df.groupby("triangle").indices
    keys = list(groups)
    vals = []
    for _ in range(B):
        pick = rng.choice(keys, size=len(keys), replace=True)
        idx = np.concatenate([np.asarray(groups[k]) for k in pick])
        vals.append(fn(df.iloc[idx]))
    return [float(x) for x in np.quantile(vals, [0.025, 0.975])]


def build_atlas(df: pd.DataFrame) -> dict:
    out: dict = {}
    out["overall"] = {
        "cl_chainladder_recorded": method_stats(df, "cl", None),
        "mack": method_stats(df, "mack_point", "mack"),
        "odp_median": method_stats(df, "odp_median", "odp"),
        "model_point_reference": method_stats(df, "model_point", "model"),
        "zero_reserve": {"median_abs_err_pct": 100.0, "mean_abs_err_pct": 100.0,
                         "currency_weighted_abs_err_pct": 100.0,
                         "win_vs_cl_pct": float(np.mean(df.abs_err_pct > 100.0) * 100),
                         "win_vs_cl_count": int(np.sum(df.abs_err_pct > 100.0))},
    }
    out["by_cl_sign"] = {
        "cl_le_0": {"n": int(df.cl_neg.sum()), **method_stats(df[df.cl_neg], "cl", None),
                    "mack_coverage_90_pct": float(df.loc[df.cl_neg, "mack_covered_90"].mean() * 100),
                    "mack_coverage_95_pct": float(df.loc[df.cl_neg, "mack_covered_95"].mean() * 100),
                    "mack_upper_miss_95_pct": float(df.loc[df.cl_neg, "mack_upper_miss_95"].mean() * 100),
                    "odp_coverage_90_pct": float(df.loc[df.cl_neg, "odp_covered_90"].mean() * 100),
                    "odp_coverage_95_pct": float(df.loc[df.cl_neg, "odp_covered_95"].mean() * 100),
                    "odp_upper_miss_95_pct": float(df.loc[df.cl_neg, "odp_upper_miss_95"].mean() * 100)},
        "cl_gt_0": {"n": int((~df.cl_neg).sum()), **method_stats(df[~df.cl_neg], "cl", None),
                    "mack_coverage_90_pct": float(df.loc[~df.cl_neg, "mack_covered_90"].mean() * 100),
                    "mack_coverage_95_pct": float(df.loc[~df.cl_neg, "mack_covered_95"].mean() * 100),
                    "mack_upper_miss_95_pct": float(df.loc[~df.cl_neg, "mack_upper_miss_95"].mean() * 100),
                    "odp_coverage_90_pct": float(df.loc[~df.cl_neg, "odp_covered_90"].mean() * 100),
                    "odp_coverage_95_pct": float(df.loc[~df.cl_neg, "odp_covered_95"].mean() * 100),
                    "odp_upper_miss_95_pct": float(df.loc[~df.cl_neg, "odp_upper_miss_95"].mean() * 100)},
    }
    df = df.copy()
    for c in ["neg_share", "down_factor_share", "gf_sd_log", "tail_factor", "paid_ratio",
              "loss_ratio", "prem_obs", "reserve_to_obs", "carried_point_share"]:
        df[f"{c}_q"] = pd.qcut(df[c], 4, duplicates="drop").astype(str)
    out["by_group"] = {
        "horizon": group_stats(df, "horizon"),
        "lob": group_stats(df, "lob"),
        "n": group_stats(df, "n"),
        "anchor_year": group_stats(df, "anchor_year"),
        "neg_share_q": group_stats(df, "neg_share_q"),
        "down_factor_share_q": group_stats(df, "down_factor_share_q"),
        "gf_sd_log_q": group_stats(df, "gf_sd_log_q"),
        "tail_factor_q": group_stats(df, "tail_factor_q"),
        "paid_ratio_q": group_stats(df, "paid_ratio_q"),
        "loss_ratio_q": group_stats(df, "loss_ratio_q"),
        "prem_obs_q": group_stats(df, "prem_obs_q"),
        "reserve_to_obs_q": group_stats(df, "reserve_to_obs_q"),
        "carried_point_share_q": group_stats(df, "carried_point_share_q"),
    }
    err = df.abs_err_pct.values
    out["error_concentration"] = {
        "top_10pct_units_share_of_summed_relative_error_pct": float(err[err >= np.quantile(err, .9)].sum() / err.sum() * 100),
        "top_25pct_units_share_of_summed_relative_error_pct": float(err[err >= np.quantile(err, .75)].sum() / err.sum() * 100),
        "top_50pct_units_share_of_summed_relative_error_pct": float(err[err >= np.quantile(err, .5)].sum() / err.sum() * 100),
        "cl_le_0_share_of_summed_relative_error_pct": float(err[df.cl_neg.values].sum() / err.sum() * 100),
        "cl_le_0_share_of_currency_weighted_abs_error_pct": float(np.abs(df.cl - df.actual)[df.cl_neg].sum() / np.abs(df.cl - df.actual).sum() * 100),
    }
    oracle = []
    for label, mask in [
        ("cl_le_0", df.cl_neg.values),
        ("cl_le_0_or_positive_under_half_actual", df.cl_neg.values | ((df.cl > 0) & (df.cl < 0.5 * df.actual)).values),
        ("top_25pct_abs_error", err >= np.quantile(err, .75)),
        ("horizon_3", (df.horizon == 3).values),
        ("n_lt_10", (df.n < 10).values),
        ("neg_share_top_quartile", (df.neg_share >= df.neg_share.quantile(.75)).values),
    ]:
        y = err.copy()
        y[mask] = 0.0
        oracle.append({"subset": label, "fraction_pct": float(mask.mean() * 100),
                       "median_abs_err_after_pct": float(np.median(y)),
                       "mean_abs_err_after_pct": float(np.mean(y)),
                       "share_summed_error_removed_pct": float(err[mask].sum() / err.sum() * 100)})
    out["oracle_exact_correction"] = oracle
    out["cluster_bootstrap_95ci"] = {
        "cl_nonpositive_rate_pct": cluster_bootstrap_ci(df, lambda x: float(x.cl_neg.mean() * 100)),
        "median_abs_err_pct": cluster_bootstrap_ci(df, lambda x: float(x.abs_err_pct.median())),
        "zero_reserve_win_vs_cl_pct": cluster_bootstrap_ci(df, lambda x: float(np.mean(x.abs_err_pct > 100.0) * 100)),
    }
    keep = df.cl_point_relative_error <= 1e-6
    out["sensitivity_excluding_7_point_mismatch_units"] = {
        "n_excluded": int((~keep).sum()),
        "cl_median_abs_err_pct": float(df.loc[keep, "abs_err_pct"].median()),
        "zero_win_vs_cl_pct": float((df.loc[keep, "abs_err_pct"] > 100).mean() * 100),
        "mack_coverage_90_pct": float(df.loc[keep, "mack_covered_90"].mean() * 100),
        "mack_coverage_95_pct": float(df.loc[keep, "mack_covered_95"].mean() * 100),
        "odp_coverage_90_pct": float(df.loc[keep, "odp_covered_90"].mean() * 100),
        "odp_coverage_95_pct": float(df.loc[keep, "odp_covered_95"].mean() * 100),
    }
    return out


# ---------------------------------------------------------------------------------------------
# Signal gate (whole-triangle / whole-company grouped CV; no TFM)
# ---------------------------------------------------------------------------------------------

NUM = ["horizon", "anchor", "n", "log_prem", "log_obs", "loss_ratio", "ult_loss_ratio",
       "paid_ratio", "gf_last", "gf_sd_log", "down_factor_share", "log_tail_factor",
       "neg_share", "zero_share", "carried_point_share", "reserve_to_obs", "oldest_share",
       "newest_share", "obs_share_oldest", "obs_share_newest", "anchor_year"]
CAT = ["lob"]


def make_pipeline(model):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline as mp
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    return mp(ColumnTransformer([
        ("num", mp(SimpleImputer(strategy="median"), StandardScaler()), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
    ]), model)


def grouped_splits(d: pd.DataFrame, group_col: str, n_splits: int = 5, n_repeats: int = 3,
                   seed: int = 20261218):
    groups = d[group_col].astype(str).values
    uniq = np.array(sorted(set(groups)))
    rng = np.random.default_rng(seed)
    out = []
    for r in range(n_repeats):
        perm = rng.permutation(uniq)
        folds = np.array_split(perm, n_splits)
        for k in range(n_splits):
            tg = set(folds[k])
            test = np.array([g in tg for g in groups])
            out.append((r, k, np.where(~test)[0], np.where(test)[0]))
    return out


def oof_regression(d: pd.DataFrame, target: str, model_fn, splits) -> np.ndarray:
    pred = np.zeros(len(d))
    count = np.zeros(len(d))
    for _, _, tr, te in splits:
        pipe = make_pipeline(model_fn())
        pipe.fit(d.iloc[tr][NUM + CAT], d.iloc[tr][target])
        p = pipe.predict(d.iloc[te][NUM + CAT])
        pred[te] += p
        count[te] += 1
    return pred / np.maximum(count, 1)


def oof_classifier(d: pd.DataFrame, target: str, model_fn, splits) -> np.ndarray:
    pred = np.zeros(len(d))
    count = np.zeros(len(d))
    y = d[target].astype(int).values
    for _, _, tr, te in splits:
        if len(np.unique(y[tr])) < 2:
            continue
        pipe = make_pipeline(model_fn())
        pipe.fit(d.iloc[tr][NUM + CAT], y[tr])
        p = pipe.predict_proba(d.iloc[te][NUM + CAT])[:, 1]
        pred[te] += p
        count[te] += 1
    return pred / np.maximum(count, 1)


def regression_metrics(d: pd.DataFrame, target: str, pred: np.ndarray,
                       baseline_zero: np.ndarray, kind: str) -> dict:
    from scipy.stats import spearmanr

    y = d[target].values
    rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
    base_rmse = float(np.sqrt(np.mean((y - baseline_zero) ** 2)))
    mean_rmse = float(np.sqrt(np.mean((y - y.mean()) ** 2)))
    out = {
        "n": int(len(d)), "rmse": rmse,
        "skill_vs_baseline": float(1 - rmse ** 2 / base_rmse ** 2),
        "r2_vs_mean": float(1 - rmse ** 2 / mean_rmse ** 2),
        "spearman": float(spearmanr(pred, y).statistic),
    }
    if kind == "g":
        res = d.obs_total.values * (np.exp(pred) - 1.0)
    else:
        res = d.cl_total.values * np.exp(pred) - d.obs_total.values
    err = np.abs(res - d.actual.values) / np.abs(d.actual.values)
    base_err = d.err_cl.values
    out.update({
        "median_abs_err_pct": float(np.median(err) * 100),
        "mean_abs_err_pct": float(np.mean(err) * 100),
        "currency_weighted_abs_err_pct": float(
            np.sum(err * np.abs(d.actual.values)) / np.sum(np.abs(d.actual.values)) * 100),
        "win_vs_cl_pct": float(np.mean(err < base_err) * 100),
        "win_vs_zero_reserve_pct": float(np.mean(err < 1.0) * 100),
    })
    return out


def build_signal_gate(df: pd.DataFrame, broad: pd.DataFrame) -> dict:
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.linear_model import LogisticRegression, RidgeCV
    from sklearn.metrics import roc_auc_score

    out: dict = {}
    for f in NUM:
        df[f] = df[f].replace([np.inf, -np.inf], np.nan)
        broad[f] = broad[f].replace([np.inf, -np.inf], np.nan)

    out["baselines_frozen_464"] = {
        "cl_median_abs_err_pct": float(df.abs_err_pct.median()),
        "cl_mean_abs_err_pct": float(df.abs_err_pct.mean()),
        "zero_reserve_median_abs_err_pct": 100.0,
        "zero_reserve_mean_abs_err_pct": 100.0,
        "zero_reserve_win_vs_cl_pct": float(np.mean(df.abs_err_pct > 100.0) * 100),
        "y_zero_rmse": float(np.sqrt(np.mean((df.y_zero - df.y) ** 2))),
        "g0_rmse": float(np.sqrt(np.mean(df.g ** 2))),
    }

    frozen: dict = {}
    for group_col in ("triangle", "company"):
        splits = grouped_splits(df, group_col)
        entry = {"target_y_log_total_ratio": {}, "target_g_log_growth": {}, "classification": {}}
        for target, kind in [("y", "y"), ("g", "g")]:
            for mname, mfn in [
                ("ridge", lambda: RidgeCV(alphas=np.logspace(-3, 3, 13))),
                ("random_forest", lambda: RandomForestRegressor(
                    n_estimators=150, max_depth=3, min_samples_leaf=12, random_state=0, n_jobs=1)),
            ]:
                pred = oof_regression(df, target, mfn, splits)
                base = df.y_zero.values if target == "y" else np.zeros(len(df))
                key = "target_y_log_total_ratio" if target == "y" else "target_g_log_growth"
                entry[key][mname] = regression_metrics(df, target, pred, base, kind)
        for cname, mfn in [
            ("logit", lambda: LogisticRegression(C=1.0, max_iter=2000)),
            ("random_forest", lambda: RandomForestClassifier(
                n_estimators=150, max_depth=3, min_samples_leaf=15, random_state=0, n_jobs=1)),
        ]:
            for target in ("upper_miss95", "high_err"):
                pred = oof_classifier(df, target, mfn, splits)
                entry["classification"][f"{target}/{cname}"] = {
                    "auc": float(roc_auc_score(df[target].astype(int), pred)),
                    "n_positive": int(df[target].sum()), "n": int(len(df)),
                }
        frozen[group_col] = entry
    out["frozen_464_grouped_cv"] = frozen

    splits = grouped_splits(df, "triangle")
    clf_ci = {}
    for cname, mfn in [("logit", lambda: LogisticRegression(C=1.0, max_iter=2000)),
                       ("random_forest", lambda: RandomForestClassifier(
                           n_estimators=150, max_depth=3, min_samples_leaf=15, random_state=0, n_jobs=1))]:
        for target in ("upper_miss95", "high_err"):
            pred = oof_classifier(df, target, mfn, splits)
            clf_ci[f"{target}/{cname}"] = cluster_bootstrap_ci(
                df, lambda x, p=pred, t=target: float(roc_auc_score(x[t].astype(int), p[x.index])),
                B=1000, seed=20261214)
    out["frozen_464_auc_cluster_bootstrap_ci"] = clf_ci

    broad_entry: dict = {"counts": {
        "rows_finite_future_and_cl": int(len(broad)),
        "rows_positive_future": int((broad.actual > 0).sum()),
        "rows_negative_future": int((broad.actual < 0).sum()),
        "triangles": int(broad.triangle.nunique()),
    }}
    for label, d in [
        ("all_finite", broad.reset_index(drop=True)),
        ("actual_positive", broad[broad.actual > 0].reset_index(drop=True)),
        ("actual_negative", broad[broad.actual < 0].reset_index(drop=True)),
    ]:
        e = {"n": int(len(d)),
             "cl_median_abs_err_pct": float(d.err_cl.median() * 100),
             "cl_mean_abs_err_pct": float(d.err_cl.mean() * 100),
             "zero_win_vs_cl_pct": float(np.mean(d.err_cl > 1.0) * 100),
             "cl_nonpositive_rate_pct": float(d.cl_neg.mean() * 100),
             "y_zero_rmse": float(np.sqrt(np.mean((d.y_zero - d.y) ** 2))),
             "g0_rmse": float(np.sqrt(np.mean(d.g ** 2)))}
        sp = grouped_splits(d, "triangle", n_repeats=2)
        for target in ("g", "y"):
            for mname, mfn in [
                ("ridge", lambda: RidgeCV(alphas=np.logspace(-3, 3, 13))),
                ("random_forest", lambda: RandomForestRegressor(
                    n_estimators=100, max_depth=3, min_samples_leaf=12, random_state=0, n_jobs=1)),
            ]:
                pred = oof_regression(d, target, mfn, sp)
                base = np.zeros(len(d)) if target == "g" else d.y_zero.values
                e[f"{target}_{mname}"] = regression_metrics(d, target, pred, base, target)
        broad_entry[label] = e
    from scipy.stats import spearmanr
    corr = {}
    for f in ["log_obs", "log_prem", "paid_ratio", "gf_sd_log", "down_factor_share",
              "neg_share", "reserve_to_obs", "loss_ratio", "horizon", "anchor"]:
        corr[f] = {}
        for label, d in [("all_finite", broad), ("actual_positive", broad[broad.actual > 0]),
                         ("actual_negative", broad[broad.actual < 0])]:
            x = d[f].replace([np.inf, -np.inf], np.nan)
            m = x.notna()
            corr[f][label] = float(spearmanr(x[m], d.g[m]).statistic)
    broad_entry["spearman_features_with_g_by_sign"] = corr
    out["broad_panel_sign_unfiltered_sensitivity"] = broad_entry
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "results/discovery/error_atlas.json")
    ap.add_argument("--skip-broad", action="store_true")
    args = ap.parse_args()

    units = load_units(UNITS)
    sample, cache, meta = load_clrd()
    df = build_frozen_units(sample, cache, meta, units)
    broad_all = pd.DataFrame() if args.skip_broad else build_broad_panel(sample)
    # Broad panel for the signal gate: units where both log targets are defined and CL point is finite.
    if len(broad_all):
        broad_all = broad_all[np.isfinite(broad_all.cl) & (broad_all.cl_total > 0)].copy()
    result = {
        "provenance": {
            "unit_source": str(UNITS.relative_to(ROOT)),
            "units": int(len(df)), "triangles": int(df.triangle.nunique()),
            "companies": int(df.company.nunique()),
            "cl_point": "chainladder_recorded (harness factor reserve on the frozen unit)",
            "feature_rule": "anchor-observable cells only (origins 0..anchor, ages origin+age<=anchor, age-0 premium)",
            "frozen_files_modified": False,
        },
        "atlas": build_atlas(df),
        "signal_gate": build_signal_gate(df, broad_all) if len(broad_all) else {},
        "caveats": [
            "The frozen 464-unit cohort conditions on a positive realised future increment; the broad sign-unfiltered panel has many negative futures.",
            "Seven units have Mack point != chainladder_recorded; sensitivity is reported in atlas.sensitivity_excluding_7_point_mismatch_units.",
            "No TFM was fitted; the signal gate uses simple observable features and grouped cross-validation only.",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
