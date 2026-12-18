"""Individual-claims Q1 pilot: data, snapshots, folds, baselines, metrics and bars.

New study; it does not touch or re-tune the frozen macro loss-triangle record. The protocol is
`docs/preregistration-individual-claims-q1.md`. All features are built from rows with
``Cal_Yr <= v`` only; the target is the deflated payment over ``v < Cal_Yr <= v + 3`` for claims
open at the 31 December ``v`` snapshot. The CAS `open_ind` dictionary prose is reversed in the
observed data (1 = open, 0 = closed); `validate_claims` asserts that empirically.
"""
from __future__ import annotations

import csv
import hashlib
import pathlib
import re
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np
import pandas as pd

EXPECTED_XLSX_SHA256 = "13103fa9b6626d7bc9cf454589c0719d6fc153293f8ffd9d47e03b9e494febd0"
EXPECTED_CANONICAL_SHA256 = "de2c66900277d60d1949db7cf8788ace525c3bf6ed7ce2c2b27624fa53a774d3"
EXPECTED_ROWS = 69_279
EXPECTED_CLAIMS = 35_530

COLUMNS = [
    "Acc_Yr", "Rpt_Yr_Lag", "Exp_Cnt", "claim_num", "open_ind", "Dev_Yr", "Cal_Yr",
    "Accum_Infl_Index_Mid", "Incr_Payment_Infl", "Acc_Incr_Payment_Infl",
    "Acc_Incr_Payment_Defl", "Incr_Payment_Defl",
]
INT_COLS = ["Acc_Yr", "Rpt_Yr_Lag", "Exp_Cnt", "open_ind", "Dev_Yr", "Cal_Yr"]
FLOAT_COLS = [
    "Accum_Infl_Index_Mid", "Incr_Payment_Infl", "Acc_Incr_Payment_Infl",
    "Acc_Incr_Payment_Defl", "Incr_Payment_Defl",
]
FEATURE_COLUMNS = [
    "Acc_Yr", "Rpt_Yr_Lag", "Exp_Cnt", "age_at_v", "years_reported",
    "ptd_defl", "ptd_infl", "ptd_zero", "prior_pay_years",
]
CATEGORICAL_INDICES = [0, 1]  # Acc_Yr, Rpt_Yr_Lag declared categorical per protocol

HORIZON = 3
DATA_LAST_CAL_YR = 2024
VALUATION_YEARS = list(range(2012, 2022))
FOLDS = [
    ("V", 2015, [2012]),
    ("T1", 2016, [2012, 2013]),
    ("T2", 2017, [2012, 2013, 2014]),
    ("T3", 2018, [2012, 2013, 2014, 2015]),
    ("T4", 2019, [2012, 2013, 2014, 2015, 2016]),
    ("T5", 2020, [2012, 2013, 2014, 2015, 2016, 2017]),
    ("T6", 2021, [2012, 2013, 2014, 2015, 2016, 2017, 2018]),
]
TEST_FOLD_NAMES = ["T1", "T2", "T3", "T4", "T5", "T6"]
CONTEXT_CAP = 8_000
CONTEXT_SEED = 20261218
N_DRAWS = 500
DRAW_SEED = 20261218
LEVELS = [0.50, 0.75, 0.90, 0.95, 0.99]
QUANTILES = [0.05, 0.25, 0.50, 0.75, 0.95]


class ClaimsDataError(ValueError):
    """Raised when the frozen data, schema or as-of invariant does not match."""


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_xlsx_rows(path: pathlib.Path) -> list[list[str]]:
    """Read a simple single-sheet xlsx without third-party xlsx dependencies."""
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"

    def col_idx(ref: str) -> int:
        m = re.match(r"([A-Z]+)", ref)
        if not m:
            raise ClaimsDataError(f"bad cell reference {ref!r}")
        n = 0
        for ch in m.group(1):
            n = n * 26 + ord(ch) - 64
        return n - 1

    z = zipfile.ZipFile(path)
    shared: list[str] = []
    if "xl/sharedStrings.xml" in z.namelist():
        with z.open("xl/sharedStrings.xml") as fh:
            for _, el in ET.iterparse(fh, events=("end",)):
                if el.tag == ns + "si":
                    shared.append("".join(t.text or "" for t in el.iter(ns + "t")))
                    el.clear()
    rows: list[list[str]] = []
    with z.open("xl/worksheets/sheet1.xml") as fh:
        for _, el in ET.iterparse(fh, events=("end",)):
            if el.tag != ns + "row":
                continue
            vals: dict[int, str] = {}
            for c in el.findall(ns + "c"):
                i = col_idx(c.get("r"))
                t = c.get("t")
                v = c.find(ns + "v")
                if t == "inlineStr":
                    val = "".join(x.text or "" for x in c.iter(ns + "t"))
                elif v is None:
                    val = ""
                elif t == "s":
                    val = shared[int(v.text)]
                else:
                    val = v.text or ""
                vals[i] = val
            if vals:
                rows.append([vals.get(i, "") for i in range(max(vals) + 1)])
            el.clear()
    return rows


def canonical_sha256(df: pd.DataFrame) -> str:
    """Audit-compatible canonical hash: rows sorted by claim_num, Cal_Yr; stringified values."""
    cols = COLUMNS
    ordered = df.sort_values(["claim_num", "Cal_Yr"], kind="mergesort")
    lines = []
    for values in ordered[cols].itertuples(index=False, name=None):
        lines.append(",".join(str(v) for v in values))
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def validate_claims(df: pd.DataFrame, canonical: bool = True) -> dict:
    """Assert shape, schema, transitions and the observed open_ind semantics."""
    if list(df.columns) != COLUMNS:
        raise ClaimsDataError(f"columns differ: {list(df.columns)}")
    if len(df) != EXPECTED_ROWS or df["claim_num"].nunique() != EXPECTED_CLAIMS:
        raise ClaimsDataError(
            f"shape mismatch: rows={len(df)} (want {EXPECTED_ROWS}), "
            f"claims={df['claim_num'].nunique()} (want {EXPECTED_CLAIMS})"
        )
    if df.isna().any().any():
        raise ClaimsDataError("missing values present")
    if df.duplicated(["claim_num", "Cal_Yr"]).any():
        raise ClaimsDataError("duplicate (claim_num, Cal_Yr) rows")
    if (df[FLOAT_COLS] < 0).any().any():
        raise ClaimsDataError("negative payment/amount values present")
    s = df.sort_values(["claim_num", "Cal_Yr"], kind="mergesort")
    prev_open = s.groupby("claim_num")["open_ind"].shift(1)
    trans = s[prev_open.notna()]
    # Allowed transitions are 1->1 and 1->0; the previous value must be 1.
    bad = trans[prev_open.loc[trans.index] != 1]
    if len(bad):
        raise ClaimsDataError("open_ind transitions violate 1->1 / 1->0 rule")
    terminals = s.groupby("claim_num").tail(1)
    open_term = terminals[terminals["open_ind"] == 1]
    if len(open_term) and not (open_term["Cal_Yr"] == DATA_LAST_CAL_YR).all():
        raise ClaimsDataError("terminal open claims exist before 2024 censoring date")
    canon = canonical_sha256(df) if canonical else canonical_sha256(df)
    if canon != EXPECTED_CANONICAL_SHA256:
        raise ClaimsDataError(f"canonical sha256 {canon} != frozen {EXPECTED_CANONICAL_SHA256}")
    return {
        "rows": int(len(df)),
        "claims": int(df["claim_num"].nunique()),
        "open_ind_semantics": {"1": "open", "0": "closed"},
        "terminal_open_claims": int(len(open_term)),
        "canonical_sha256": canon,
    }


def load_claims(path, verify_file_hash: bool = True) -> tuple[pd.DataFrame, dict]:
    path = pathlib.Path(path)
    if path.suffix.lower() == ".xlsx":
        if verify_file_hash:
            got = sha256_file(path)
            if got != EXPECTED_XLSX_SHA256:
                raise ClaimsDataError(f"xlsx sha256 {got} != frozen {EXPECTED_XLSX_SHA256}")
        raw = _read_xlsx_rows(path)
    elif path.suffix.lower() == ".csv":
        with open(path, newline="", encoding="utf-8-sig") as fh:
            raw = [r for r in csv.reader(fh) if r]
    else:
        raise ClaimsDataError(f"unsupported data file: {path}")
    if not raw or raw[0] != COLUMNS:
        raise ClaimsDataError(f"unexpected header: {raw[0] if raw else None}")
    df = pd.DataFrame(raw[1:], columns=raw[0])
    for c in INT_COLS:
        try:
            df[c] = np.array([int(float(v)) for v in df[c]], dtype=np.int64)
        except (TypeError, ValueError) as exc:
            raise ClaimsDataError(f"non-integer value in {c}") from exc
    for c in FLOAT_COLS:
        try:
            df[c] = np.array([float(v) for v in df[c]], dtype=float)
        except (TypeError, ValueError) as exc:
            raise ClaimsDataError(f"non-numeric value in {c}") from exc
    df["claim_num"] = df["claim_num"].astype(str)
    df = df.sort_values(["claim_num", "Cal_Yr"], kind="mergesort").reset_index(drop=True)
    info = validate_claims(df, canonical=True)
    info["file_sha256"] = sha256_file(path)
    return df, info


def as_of_snapshot(df: pd.DataFrame, v: int, horizon: int = HORIZON) -> tuple[pd.DataFrame, dict]:
    """Open claims as-of 31 Dec v, with as-of features and the future H-year deflated target."""
    if v + horizon > DATA_LAST_CAL_YR:
        raise ClaimsDataError(f"v={v} + H={horizon} exceeds data cutoff {DATA_LAST_CAL_YR}")
    kept = df[df["Cal_Yr"] <= v]
    if len(kept) == 0:
        raise ClaimsDataError(f"empty snapshot at v={v}")
    last = kept.groupby("claim_num", sort=False).tail(1).copy()
    claims = set(last.loc[last["open_ind"] == 1, "claim_num"])
    open_claims = last[last["claim_num"].isin(claims)].copy()
    # Future target rows only for claims open at v.
    fut = df[df["claim_num"].isin(claims) & (df["Cal_Yr"] > v) & (df["Cal_Yr"] <= v + horizon)]
    if len(fut) and (fut["Cal_Yr"] > v + horizon).any():
        raise ClaimsDataError("future target window leaked")
    tgt = fut.groupby("claim_num")["Incr_Payment_Defl"].sum()
    tgt_infl = fut.groupby("claim_num")["Incr_Payment_Infl"].sum()
    open_claims["target_defl"] = open_claims["claim_num"].map(tgt).fillna(0.0)
    open_claims["target_infl"] = open_claims["claim_num"].map(tgt_infl).fillna(0.0)
    prior = kept[kept["claim_num"].isin(claims)]
    pos_counts = (prior.assign(_pos=prior["Incr_Payment_Defl"] > 0)
                  .groupby("claim_num")["_pos"].sum())
    open_claims["prior_pay_years"] = open_claims["claim_num"].map(pos_counts).fillna(0).astype(int)
    open_claims["v"] = int(v)
    open_claims["age_at_v"] = v - open_claims["Acc_Yr"] + 1
    open_claims["years_reported"] = v - (open_claims["Acc_Yr"] + open_claims["Rpt_Yr_Lag"] - 1) + 1
    open_claims["ptd_defl"] = open_claims["Acc_Incr_Payment_Defl"]
    open_claims["ptd_infl"] = open_claims["Acc_Incr_Payment_Infl"]
    open_claims["ptd_zero"] = (open_claims["ptd_defl"] <= 0).astype(float)
    open_claims["cell"] = list(zip(open_claims["v"], open_claims["Acc_Yr"]))
    # Leakage assertions: features only from rows <= v; target rows strictly after v.
    if int(kept["Cal_Yr"].max()) > v:
        raise ClaimsDataError("as-of snapshot contains future rows")
    if len(fut) and int(fut["Cal_Yr"].min()) <= v:
        raise ClaimsDataError("target rows overlap the as-of snapshot")
    if open_claims[FEATURE_COLUMNS].isna().any().any():
        raise ClaimsDataError("non-finite feature values")
    audit = {
        "v": int(v),
        "rows_kept": int(len(kept)),
        "open_claims": int(len(open_claims)),
        "cells": int(open_claims["cell"].nunique()),
        "target_positive": int((open_claims["target_defl"] > 0).sum()),
        "target_zero": int((open_claims["target_defl"] == 0).sum()),
        "max_kept_cal_yr": int(kept["Cal_Yr"].max()),
        "max_implied_report_yr": int((open_claims["Acc_Yr"] + open_claims["Rpt_Yr_Lag"] - 1).max()),
        "snapshot_sha256_16": hashlib.sha256(
            open_claims[["claim_num", "v", "target_defl"]].sort_values(["claim_num", "v"])
            .to_csv(index=False).encode()
        ).hexdigest()[:16],
    }
    return open_claims.sort_values("claim_num").reset_index(drop=True), audit


def fold_snapshots(df: pd.DataFrame) -> dict:
    """Build validation/test snapshots and training pools for every pre-registered fold."""
    out = {}
    for name, test_v, train_origins in FOLDS:
        test, test_audit = as_of_snapshot(df, test_v)
        train_parts = []
        for u in train_origins:
            tr, _ = as_of_snapshot(df, u)
            train_parts.append(tr)
        train = pd.concat(train_parts, ignore_index=True) if train_parts else pd.DataFrame(
            columns=list(test.columns))
        if len(train) == 0:
            raise ClaimsDataError(f"fold {name}: empty training pool")
        # Embargo: every training target ends at least H years before the test origin.
        if int(train["v"].max()) + HORIZON > test_v:
            raise ClaimsDataError(f"fold {name}: training target overlaps test origin")
        out[name] = {"test_v": int(test_v), "train_origins": list(train_origins),
                     "test": test, "train": train, "test_audit": test_audit}
    return out


def stratified_context(train: pd.DataFrame, cap: int = CONTEXT_CAP,
                       seed: int = CONTEXT_SEED) -> tuple[pd.DataFrame, dict]:
    """Deterministic proportional stratified sample by (training origin v, Acc_Yr)."""
    if len(train) <= cap:
        return train.reset_index(drop=True), {
            "cap": cap, "pool": int(len(train)), "sampled": int(len(train)),
            "stratified": False, "seed": seed, "quota": {},
        }
    groups = list(train.groupby(["v", "Acc_Yr"], sort=True).groups.items())
    sizes = np.array([len(idx) for _, idx in groups], dtype=np.int64)
    total = int(sizes.sum())
    raw = cap * sizes / total
    quota = np.floor(raw).astype(np.int64)
    rem = raw - quota
    remaining = cap - int(quota.sum())
    # Largest remainder; stable tie-break by group order (v, Acc_Yr).
    order = sorted(range(len(groups)), key=lambda i: (-rem[i], groups[i][0]))
    for i in order[:remaining]:
        quota[i] += 1
    rng = np.random.default_rng(seed)
    chosen = []
    quota_meta = {}
    for (key, idx), q in zip(groups, quota):
        idx = np.asarray(idx)
        if q >= len(idx):
            pick = idx
        elif q > 0:
            pick = rng.choice(idx, size=int(q), replace=False)
        else:
            pick = np.array([], dtype=idx.dtype)
        chosen.extend(pick.tolist())
        quota_meta[f"{key[0]}|{key[1]}"] = int(q)
    sampled = train.loc[sorted(chosen)].reset_index(drop=True)
    return sampled, {
        "cap": cap, "pool": int(len(train)), "sampled": int(len(sampled)),
        "stratified": True, "seed": seed, "quota": quota_meta,
    }


def features_and_target(snap: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    X = snap[FEATURE_COLUMNS].to_numpy(dtype=float)
    y = snap["target_defl"].to_numpy(dtype=float)
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ClaimsDataError("non-finite features or targets")
    return X, y


def residual_draws(pred_train: np.ndarray, y_train: np.ndarray, pred_test: np.ndarray,
                   n_draws: int, rng: np.random.Generator) -> np.ndarray:
    """Empirical residual-bootstrap predictive draws, clipped non-negative."""
    resid = np.asarray(y_train, dtype=float) - np.asarray(pred_train, dtype=float)
    if len(resid) == 0:
        raise ClaimsDataError("empty residual pool")
    idx = rng.integers(0, len(resid), size=(n_draws, len(pred_test)))
    return np.maximum(0.0, np.asarray(pred_test, dtype=float)[None, :] + resid[idx])


def paid_to_date_predict(X: np.ndarray, snap: pd.DataFrame) -> np.ndarray:
    return snap["ptd_defl"].to_numpy(dtype=float)


def per_exposure_predict(train: pd.DataFrame, test: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Per-exposure mean anchor, hierarchical cell fallback to (age, reported age), global."""
    tr = train.copy()
    tr["_exp"] = tr["Exp_Cnt"].astype(float)
    # rate per unit of exposure = target / exposure; hierarchical keys
    def rates(keys):
        g = tr.groupby(keys)
        return g["target_defl"].sum() / g["_exp"].sum()
    g_cell = rates(["Acc_Yr", "age_at_v"])
    g_age = rates(["age_at_v", "years_reported"])
    g_global = float(tr["target_defl"].sum() / tr["_exp"].sum())

    def predict_one(frame):
        out = np.empty(len(frame), dtype=float)
        for i, row in enumerate(frame.itertuples(index=False)):
            k1 = (row.Acc_Yr, row.age_at_v)
            k2 = (row.age_at_v, row.years_reported)
            if k1 in g_cell.index:
                r = float(g_cell.loc[k1])
            elif k2 in g_age.index:
                r = float(g_age.loc[k2])
            else:
                r = g_global
            out[i] = r * float(row.Exp_Cnt)
        return out
    return predict_one(train), predict_one(test)


def fit_glm_predict(train: pd.DataFrame, test: pd.DataFrame, seed: int = DRAW_SEED):
    from sklearn.linear_model import TweedieRegressor
    from sklearn.preprocessing import StandardScaler
    Xtr, ytr = features_and_target(train)
    Xte, _ = features_and_target(test)
    scaler = StandardScaler().fit(Xtr)
    model = TweedieRegressor(power=1.5, alpha=1e-4, link="log", max_iter=1000)
    model.fit(scaler.transform(Xtr), ytr)
    ptr = np.maximum(0.0, np.asarray(model.predict(scaler.transform(Xtr)), dtype=float))
    pte = np.maximum(0.0, np.asarray(model.predict(scaler.transform(Xte)), dtype=float))
    return ptr, pte, {"model": "TweedieRegressor", "power": 1.5, "alpha": 1e-4, "link": "log"}


def fit_tree_predict(train: pd.DataFrame, test: pd.DataFrame, seed: int = DRAW_SEED):
    from sklearn.ensemble import HistGradientBoostingRegressor
    Xtr, ytr = features_and_target(train)
    Xte, _ = features_and_target(test)
    model = HistGradientBoostingRegressor(
        max_iter=100, learning_rate=0.05, max_leaf_nodes=31, random_state=seed,
        early_stopping=False,
    )
    model.fit(Xtr, ytr)
    ptr = np.maximum(0.0, np.asarray(model.predict(Xtr), dtype=float))
    pte = np.maximum(0.0, np.asarray(model.predict(Xte), dtype=float))
    return ptr, pte, {"model": "HistGradientBoostingRegressor", "max_iter": 100,
                      "learning_rate": 0.05, "max_leaf_nodes": 31, "random_state": seed}


def induced_paid_triangle(df: pd.DataFrame, v: int):
    """Induced cumulative deflated paid triangle for accident years 2009..v from rows Cal_Yr<=v."""
    from .triangle import Triangle
    rows = df[df["Cal_Yr"] <= v]
    ay = list(range(int(rows["Acc_Yr"].min()), v + 1))
    n = len(ay)
    mat = np.full((n, n), np.nan)
    # For each accident year collect each claim's report calendar, closing calendar and cumulative path.
    by_ay: dict[int, list] = {}
    for cid, g in rows.groupby("claim_num", sort=False):
        g = g.sort_values("Cal_Yr")
        a = int(g["Acc_Yr"].iloc[0])
        report_cal = a + int(g["Rpt_Yr_Lag"].iloc[0]) - 1
        last_cal = int(g["Cal_Yr"].max())
        cums = dict(zip(g["Cal_Yr"].astype(int), g["Acc_Incr_Payment_Defl"].astype(float)))
        final = float(g["Acc_Incr_Payment_Defl"].iloc[-1])
        by_ay.setdefault(a, []).append((report_cal, last_cal, cums, final))
    for i, a in enumerate(ay):
        for j in range(1, n + 1):
            cy = a + j - 1
            if cy > v:
                continue
            tot = 0.0
            for report_cal, last_cal, cums, final in by_ay.get(a, []):
                if cy < report_cal:
                    continue
                tot += final if cy >= last_cal else cums.get(cy, 0.0)
            mat[i, j - 1] = tot
    return Triangle(name=f"claims_v{v}", values=mat, columns=["paid_defl"],
                    origin=[str(a) for a in ay], ages=[12 * j for j in range(1, n + 1)])


def aggregate_triangle_draws(df: pd.DataFrame, v: int, n_draws: int = N_DRAWS,
                            seed: int = DRAW_SEED) -> dict:
    """Induced-triangle Chain Ladder / Mack / ODP draws per accident year at valuation v."""
    import chainladder as cl
    from . import classical
    from .triangle import Triangle

    tri = induced_paid_triangle(df, v)
    n = tri.n
    anchor = n - 1
    targets = np.array([anchor - a + HORIZON for a in range(n)], dtype=int)
    asof = classical.as_of(cl, tri, anchor)
    cl_fit = cl.Chainladder().fit(asof)
    mack_fit = cl.MackChainladder().fit(asof)
    hz = classical.mack_horizon(mack_fit, tri, anchor, targets)
    point = np.asarray(hz.per_origin_point, dtype=float)
    se = np.asarray([np.sqrt(p ** 2 + r ** 2) for p, r in
                     zip(hz.per_origin_parameter, hz.per_origin_process)], dtype=float)
    nz = np.nan_to_num(se, nan=0.0, posinf=0.0, neginf=0.0)
    rng = np.random.default_rng(seed)
    mack_draws = np.maximum(0.0, rng.normal(point[None, :], nz[None, :], size=(n_draws, n)))
    # ODP bootstrap: resample, refit CL, project each origin H steps using the last estimable factor.
    boot = cl.BootstrapODPSample(n_sims=n_draws, random_state=seed).fit(asof)
    fit = cl.Chainladder().fit(boot.resampled_triangles_)
    ldf = np.asarray(fit.ldf_.values).reshape(n_draws, -1)
    latest = np.asarray(fit.X_.latest_diagonal.values).reshape(n_draws, -1)
    last_factor = ldf[:, anchor - 1]
    odp = np.zeros((n_draws, n), dtype=float)
    for s in range(n_draws):
        for a in range(n):
            base = float(latest[s, a])
            val = base
            for k in range(anchor - a, anchor - a + HORIZON):
                val *= float(ldf[s, k]) if k <= anchor - 1 else float(last_factor[s])
            odp[s, a] = max(0.0, val - base)
    return {
        "origins": list(range(int(df["Acc_Yr"].min()), v + 1)),
        "chainladder": point,
        "mack_draws": mack_draws,
        "odp_draws": odp,
        "mack_point": point,
    }


def summarize_draws(draws: np.ndarray, y: np.ndarray) -> dict:
    """Coverage, tails, width, pinball and CRPS for draws shape (n_draws, n_units)."""
    draws = np.asarray(draws, dtype=float)
    y = np.asarray(y, dtype=float)
    if draws.ndim != 2 or draws.shape[1] != len(y):
        raise ClaimsDataError(f"draws shape {draws.shape} does not match y length {len(y)}")
    if not np.isfinite(draws).all() or not np.isfinite(y).all():
        raise ClaimsDataError("non-finite draws or targets")
    out: dict = {"n": int(len(y))}
    for lv in LEVELS:
        lo = np.quantile(draws, (1 - lv) / 2, axis=0)
        hi = np.quantile(draws, 1 - (1 - lv) / 2, axis=0)
        out[f"coverage_{int(round(lv * 100))}"] = float(np.mean((y >= lo) & (y <= hi)))
        out[f"upper_miss_{int(round(lv * 100))}"] = float(np.mean(y > hi))
        out[f"lower_miss_{int(round(lv * 100))}"] = float(np.mean(y < lo))
        out[f"median_width_{int(round(lv * 100))}"] = float(np.median(hi - lo))
    pinball = {}
    for q in QUANTILES:
        qhat = np.quantile(draws, q, axis=0)
        loss = np.maximum(q * (y - qhat), (q - 1) * (y - qhat))
        pinball[f"q{int(round(q * 100)):02d}"] = float(np.mean(loss))
    out["pinball"] = pinball
    # Empirical CRPS, O(N log N) per unit.
    s = np.sort(draws, axis=0)
    N = s.shape[0]
    term1 = np.mean(np.abs(s - y[None, :]), axis=0)
    coeff = (2 * np.arange(N) - N + 1)[:, None]
    term2 = np.sum(coeff * s, axis=0) / (N * N)
    out["crps"] = float(np.mean(term1 - term2))
    out["mean_pred"] = float(np.mean(np.mean(draws, axis=0)))
    out["mean_actual"] = float(np.mean(y))
    out["sum_pred"] = float(np.sum(np.mean(draws, axis=0)))
    out["sum_actual"] = float(np.sum(y))
    return out


def cell_draws_from_claim_draws(draws: np.ndarray, snap: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list]:
    """Sum independent claim draws to (v, Acc_Yr) cells; returns draws, targets, cell keys."""
    cells = sorted(snap["cell"].unique())
    out = np.zeros((draws.shape[0], len(cells)))
    y = np.zeros(len(cells))
    for j, cell in enumerate(cells):
        mask = (snap["cell"] == cell).to_numpy()
        out[:, j] = draws[:, mask].sum(axis=1)
        y[j] = snap.loc[mask, "target_defl"].sum()
    return out, y, [f"{int(v)}|{int(a)}" for v, a in cells]


def aggregate_triangle_cell_draws(tri_res: dict, v: int, cells_snap: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list]:
    """Map an induced-triangle baseline's origin distributions onto observed test cells."""
    origins = tri_res["origins"]
    cell_list = sorted(cells_snap["cell"].unique())
    keys = [f"{int(v)}|{int(a)}" for _, a in cell_list]
    y = np.array([cells_snap.loc[cells_snap["cell"] == c, "target_defl"].sum() for c in cell_list])
    idx = [origins.index(int(a)) for _, a in cell_list]
    cl = np.asarray(tri_res["chainladder"])[idx]
    mack = np.asarray(tri_res["mack_draws"])[:, idx]
    odp = np.asarray(tri_res["odp_draws"])[:, idx]
    return cl, mack, odp, y, keys


def cluster_bootstrap_ratio(cluster_ids, values, n_boot: int = 10_000,
                            seed: int = 20261218) -> list[float]:
    """Cluster-bootstrap 95% CI for the mean of `values` (one value per row, clustered)."""
    ids, inv = np.unique(np.asarray(cluster_ids), return_inverse=True)
    nc = len(ids)
    sums = np.bincount(inv, weights=np.asarray(values, dtype=float))
    counts = np.bincount(inv)
    rng = np.random.default_rng(seed)
    out = []
    chunk = 500
    done = 0
    while done < n_boot:
        m = min(chunk, n_boot - done)
        idx = rng.integers(0, nc, size=(m, nc))
        for row in idx:
            w = np.bincount(row, minlength=nc)
            denom = float(w @ counts)
            out.append(float((w @ sums) / denom) if denom else np.nan)
        done += m
    arr = np.asarray([x for x in out if np.isfinite(x)])
    return [float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))]


def evaluate_bars(metrics: dict, tabpfn_claim: dict, comparator_claim: dict,
                  tabpfn_cell: dict, comparator_cell: dict,
                  fold_guard: dict) -> dict:
    """Apply the owner-approved bars; return checks and verdict."""
    checks: dict = {}
    c = tabpfn_claim
    checks["claim_cov90_within_3pp"] = abs(c["coverage_90"] - 0.90) <= 0.03
    checks["claim_cov95_within_3pp"] = abs(c["coverage_95"] - 0.95) <= 0.03
    checks["claim_cov50_within_5pp"] = abs(c["coverage_50"] - 0.50) <= 0.05
    checks["claim_cov75_within_5pp"] = abs(c["coverage_75"] - 0.75) <= 0.05
    checks["claim_cov99_within_5pp"] = abs(c["coverage_99"] - 0.99) <= 0.05
    checks["claim_upper95_le_5pct"] = c["upper_miss_95"] <= 0.05
    checks["claim_lower95_le_5pct"] = c["lower_miss_95"] <= 0.05
    checks["claim_upper90_le_7_5pct"] = c["upper_miss_90"] <= 0.075
    checks["claim_lower90_le_7_5pct"] = c["lower_miss_90"] <= 0.075
    checks["claim_upper99_le_2pct"] = c["upper_miss_99"] <= 0.02
    checks["claim_lower99_le_2pct"] = c["lower_miss_99"] <= 0.02
    checks["claim_crps_le_comparator"] = c["crps"] <= comparator_claim["crps"]
    checks["claim_pinball_le_comparator"] = all(
        c["pinball"][k] <= comparator_claim["pinball"][k] for k in c["pinball"]
    )
    checks["claim_width95_le_1_10x"] = (
        c["median_width_95"] <= 1.10 * comparator_claim["median_width_95"]
    )
    checks["claim_width99_le_1_25x"] = (
        c["median_width_99"] <= 1.25 * comparator_claim["median_width_99"]
    )
    # Mean-error guard: per fold |pred_sum - actual_sum| / max(actual_sum, 1) <= 10%,
    # and no worse than stronger comparator's relative error by more than 10pp.
    guard_ok = True
    for f, g in fold_guard.items():
        actual = g["actual_sum"]
        rel = abs(g["pred_sum"] - actual) / max(abs(actual), 1.0)
        rel_cmp = abs(g["comparator_pred_sum"] - actual) / max(abs(actual), 1.0)
        g["relative_error"] = float(rel)
        g["comparator_relative_error"] = float(rel_cmp)
        if rel > 0.10 or rel > rel_cmp + 0.10:
            guard_ok = False
    checks["mean_error_guard"] = bool(guard_ok)
    # Aggregate Option A pilot band.
    a = tabpfn_cell
    checks["agg_cov95_within_8pp"] = abs(a["coverage_95"] - 0.95) <= 0.08
    checks["agg_cov90_within_8pp"] = abs(a["coverage_90"] - 0.90) <= 0.08
    checks["agg_upper95_le_10pct"] = a["upper_miss_95"] <= 0.10
    checks["agg_lower95_le_10pct"] = a["lower_miss_95"] <= 0.10
    checks["agg_crps_le_comparator"] = a["crps"] <= comparator_cell["crps"]
    checks["agg_pinball_le_comparator"] = all(
        a["pinball"][k] <= comparator_cell["pinball"][k] for k in a["pinball"]
    )
    checks["agg_width95_le_1_10x"] = a["median_width_95"] <= 1.10 * comparator_cell["median_width_95"]
    checks["agg_width99_le_1_25x"] = a["median_width_99"] <= 1.25 * comparator_cell["median_width_99"]
    passed = all(checks.values())
    return {
        "checks": {k: bool(v) for k, v in checks.items()},
        "passed": bool(passed),
        "verdict": "CONFIRMED" if passed else "REFUTED",
        "decision": "Go" if passed else "No-go",
        "failed_checks": [k for k, v in checks.items() if not v],
    }


def row_metrics(draws: np.ndarray, y: np.ndarray) -> dict:
    """Per-unit metrics used for pooled estimates and cluster bootstrap."""
    draws = np.asarray(draws, dtype=float)
    y = np.asarray(y, dtype=float)
    if draws.ndim != 2 or draws.shape[1] != len(y):
        raise ClaimsDataError(f"draws shape {draws.shape} does not match y length {len(y)}")
    out: dict = {"y": y.copy(), "pred_mean": np.mean(draws, axis=0)}
    for lv in LEVELS:
        lo = np.quantile(draws, (1 - lv) / 2, axis=0)
        hi = np.quantile(draws, 1 - (1 - lv) / 2, axis=0)
        tag = int(round(lv * 100))
        out[f"cov_{tag}"] = ((y >= lo) & (y <= hi)).astype(float)
        out[f"upper_{tag}"] = (y > hi).astype(float)
        out[f"lower_{tag}"] = (y < lo).astype(float)
        out[f"width_{tag}"] = (hi - lo).astype(float)
    for q in QUANTILES:
        qhat = np.quantile(draws, q, axis=0)
        loss = np.maximum(q * (y - qhat), (q - 1) * (y - qhat))
        out[f"pin_{int(round(q * 100)):02d}"] = loss.astype(float)
    s = np.sort(draws, axis=0)
    N = s.shape[0]
    term1 = np.mean(np.abs(s - y[None, :]), axis=0)
    coeff = (2 * np.arange(N) - N + 1)[:, None]
    term2 = np.sum(coeff * s, axis=0) / (N * N)
    out["crps"] = (term1 - term2).astype(float)
    return out


def summary_from_rows(rows: dict) -> dict:
    """Mean summary from concatenated row_metrics dictionaries."""
    out: dict = {"n": int(len(rows["y"]))}
    for lv in LEVELS:
        tag = int(round(lv * 100))
        out[f"coverage_{tag}"] = float(np.mean(rows[f"cov_{tag}"]))
        out[f"upper_miss_{tag}"] = float(np.mean(rows[f"upper_{tag}"]))
        out[f"lower_miss_{tag}"] = float(np.mean(rows[f"lower_{tag}"]))
        out[f"median_width_{tag}"] = float(np.median(rows[f"width_{tag}"]))
    out["pinball"] = {f"q{q:02d}": float(np.mean(rows[f"pin_{q:02d}"])) for q in
                      [int(round(v * 100)) for v in QUANTILES]}
    out["crps"] = float(np.mean(rows["crps"]))
    out["mean_pred"] = float(np.mean(rows["pred_mean"]))
    out["mean_actual"] = float(np.mean(rows["y"]))
    out["sum_pred"] = float(np.sum(rows["pred_mean"]))
    out["sum_actual"] = float(np.sum(rows["y"]))
    return out


def concat_row_metrics(parts: list[dict]) -> dict:
    keys = parts[0].keys()
    return {k: np.concatenate([np.asarray(p[k]) for p in parts]) for k in keys}
