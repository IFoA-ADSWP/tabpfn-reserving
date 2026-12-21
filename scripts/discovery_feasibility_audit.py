"""Read-only data/feasibility audit for the 17-18 Dec 2026 discovery pass.

Counts only: loads the CAS Loss Reserve Database CSVs bundled inside the pinned
`chainladder==0.10.1` package (no download, no raw data written), rebuilds the
same `regular_block()` windows and fleet anchors used by `scripts/fleet_eval.py`,
and recomputes sample sizes, feature availability, cross-triangle structure and
power/MDE arithmetic for the recorded 464-unit cohort. No model is fitted, no
GPU or API is called, and no frozen result is changed.

    .venv/bin/python scripts/discovery_feasibility_audit.py \
        --out results/discovery-feasibility/audit.json

If chainladder is not importable in the current environment, pass
`--data-dir` pointing at the package's `chainladder/utils/data` directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd


# Exact block finder from src/tabpfn_reserving/triangle.py (trim/regular_block).
def regular_block(values: np.ndarray) -> tuple[int, int] | None:
    obs = np.isfinite(values)
    n = values.shape[0]
    last_age = np.full(n, -1)
    gapless = np.zeros(n, dtype=bool)
    for a in range(n):
        filled = np.flatnonzero(obs[a])
        if len(filled) == 0:
            continue
        last_age[a] = int(filled[-1])
        gapless[a] = len(filled) == last_age[a] + 1 and filled[0] == 0
    best: tuple[int, int] | None = None
    for start in range(n):
        if not gapless[start]:
            continue
        size = 1
        while (start + size < n and gapless[start + size]
               and last_age[start + size] == last_age[start] - size):
            size += 1
        if size < 3:
            continue
        if last_age[start] + 1 < size:
            continue
        if best is None or size > best[1]:
            best = (start, size)
    return best


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def container_matrices(df: pd.DataFrame, columns: list[str]):
    """Return one dict per (GRNAME, LOB) container, mirroring chainladder's load.

    chainladder converts zero cells to NaN (`num_to_nan`) and sums duplicate
    coordinates when constructing the sparse array. Only the trimmed triangular
    block is returned; failed containers are recorded with block=None.
    """
    origins = sorted(df["AccidentYear"].unique())
    lags = sorted(df["DevelopmentLag"].unique())
    out = []
    for idx, ((grname, lob), sub) in enumerate(df.groupby(["GRNAME", "LOB"], sort=True)):
        mats = {}
        for col in columns:
            v = np.zeros((len(origins), len(lags)), dtype=float)
            for ay, lag, val in sub[["AccidentYear", "DevelopmentLag", col]].itertuples(index=False):
                v[origins.index(int(ay)), lags.index(int(lag))] += float(val)
            v[v == 0] = np.nan
            mats[col] = v
        block = regular_block(mats[columns[0]])
        rec = {
            "index": idx,
            "grname": str(grname),
            "lob": str(lob),
            "grcodes": sorted(int(x) for x in sub["GRCODE"].unique()),
            "block": block,
            "rows": int(len(sub)),
        }
        if block is not None:
            start, size = block
            rec["values"] = {c: mats[c][start:start + size, :size].copy() for c in columns}
        out.append(rec)
    return out


def global_factors(values: np.ndarray, anchor: int):
    n = values.shape[0]
    known = np.zeros_like(values, dtype=bool)
    for a in range(n):
        for d in range(n):
            if a <= anchor and a + d <= anchor and np.isfinite(values[a, d]):
                known[a, d] = True
    gf = np.full(n, np.nan)
    for j in range(n - 1):
        num = den = 0.0
        for a in range(n):
            if known[a, j] and known[a, j + 1] and values[a, j] > 0:
                num += values[a, j + 1]
                den += values[a, j]
        if den > 0:
            gf[j] = num / den
    last = np.nan
    for j in range(n):
        if np.isfinite(gf[j]):
            last = gf[j]
        elif np.isfinite(last):
            gf[j] = last
    return gf, known


def actual_future(values: np.ndarray, anchor: int) -> float:
    n = values.shape[0]
    total = 0.0
    for a in range(anchor + 1):
        end = values[a, n - 1 - a]
        base = values[a, anchor - a]
        if not (np.isfinite(end) and np.isfinite(base)):
            return float("nan")
        total += end - base
    return total


def direct_training_count(values: np.ndarray, anchor: int) -> int:
    """Row count of direct_training_rows(..., target='delta', known_until=anchor)."""
    n = values.shape[0]
    ceiling = int(anchor)
    count = 0
    for k in range(2, max(3, anchor)):
        gf, _ = global_factors(values, k)
        for a in range(k + 1):
            age = k - a
            top = min(n - 1 - a, ceiling - a)
            if top <= age:
                continue
            base = values[a, age]
            if not (np.isfinite(base) and base > 0):
                continue
            end = values[a, top]
            if not np.isfinite(end):
                continue
            factor = 1.0
            for j in range(age, top):
                factor *= gf[j] if j < len(gf) and np.isfinite(gf[j]) else 1.0
            if not factor > 0:
                continue
            count += 1
    return count


def score_units(containers, target_col: str):
    """Replicate fleet_eval anchors n-2..n-4, actual>0 and direct n_train>=5."""
    units = []
    skip = Counter()
    for c in containers:
        block = c["block"]
        if block is None:
            skip["refused: not a proper triangle"] += 1
            continue
        values = c["values"][target_col]
        n = values.shape[0]
        for anchor in range(n - 2, n - 5, -1):
            act = actual_future(values, anchor)
            if not np.isfinite(act) or act <= 0:
                skip["no scoreable future"] += 1
                continue
            n_train = direct_training_count(values, anchor)
            if n_train < 5:
                skip["too few training rows (direct)"] += 1
                continue
            units.append({
                "triangle_index": c["index"],
                "grname": c["grname"],
                "lob": c["lob"],
                "grcodes": c["grcodes"],
                "n": int(n),
                "anchor": int(anchor),
                "horizon": int(n - 1 - anchor),
                "actual": float(act),
                "direct_training_rows": int(n_train),
            })
    return units, skip


def dataset_summary(df: pd.DataFrame, containers, target_col: str) -> dict:
    usable = [c for c in containers if c["block"] is not None]
    size_counts = Counter(int(c["block"][1]) for c in usable)
    raw_rows = int(len(df))
    # One standard 10-origin x triangular-lag cell per container has 55 cells; extra rows are
    # duplicate (GRCODE,GRNAME,LOB,AccidentYear,DevelopmentLag) rows in four multi-GRCODE containers.
    unique_cells = int(df.groupby(["GRNAME", "LOB", "AccidentYear", "DevelopmentLag"]).ngroups)
    lob_containers = Counter(c["lob"] for c in containers)
    lob_usable = Counter(c["lob"] for c in usable)
    lob_row_counts = df.groupby("LOB").size().to_dict()
    container_rows = Counter(df.groupby(["GRNAME", "LOB"]).size().tolist())
    return {
        "rows": raw_rows,
        "unique_origin_dev_cells": unique_cells,
        "duplicate_rows": raw_rows - unique_cells,
        "containers": len(containers),
        "usable_triangles": len(usable),
        "refused_containers": len(containers) - len(usable),
        "usable_size_counts": {str(k): int(v) for k, v in sorted(size_counts.items())},
        "unique_grname": int(df["GRNAME"].nunique()),
        "unique_grcode": int(df["GRCODE"].nunique()),
        "unique_lob": int(df["LOB"].nunique()),
        "accident_year_range": [int(df["AccidentYear"].min()), int(df["AccidentYear"].max())],
        "development_lag_range": [int(df["DevelopmentLag"].min()), int(df["DevelopmentLag"].max())],
        "lob_containers": {k: int(v) for k, v in sorted(lob_containers.items())},
        "lob_usable_triangles": {k: int(v) for k, v in sorted(lob_usable.items())},
        "lob_raw_rows": {k: int(v) for k, v in sorted(lob_row_counts.items())},
        "container_row_count_counts": {str(k): int(v) for k, v in sorted(container_rows.items())},
        "grcodes_with_multiple_lobs": int(
            sum(1 for _, s in df.groupby("GRCODE") if s["LOB"].nunique() > 1)),
    }


def feature_availability(containers, units, columns: list[str]) -> dict:
    by_idx = defaultdict(list)
    for u in units:
        by_idx[u["triangle_index"]].append(u)
    conn = {c["index"]: c for c in containers if c["block"] is not None}
    tally = {c: {"known_cells_ge5_units": 0, "future_complete_units": 0,
                 "future_any_units": 0, "any_positive_known_units": 0}
             for c in columns}
    for idx, us in by_idx.items():
        c = conn[idx]
        for u in us:
            n = c["values"][columns[0]].shape[0]
            anchor = u["anchor"]
            for name in columns:
                vals = c["values"][name]
                fin = np.isfinite(vals)
                known_mask = np.zeros_like(vals, dtype=bool)
                for a in range(n):
                    for d in range(n):
                        if a <= anchor and a + d <= anchor:
                            known_mask[a, d] = True
                if int((known_mask & fin).sum()) >= 5:
                    tally[name]["known_cells_ge5_units"] += 1
                need = [(a, d) for a in range(anchor + 1) for d in range(anchor - a + 1, n - a)]
                got = [bool(np.isfinite(vals[a, d])) for a, d in need]
                if need and all(got):
                    tally[name]["future_complete_units"] += 1
                if any(got):
                    tally[name]["future_any_units"] += 1
                if np.any(fin & known_mask & (vals > 0)):
                    tally[name]["any_positive_known_units"] += 1
    return tally


def cluster_bootstrap_power(recorded_jsonl: pathlib.Path, seed: int = 20261218, B: int = 4000) -> dict:
    rows = [json.loads(line) for line in recorded_jsonl.read_text().splitlines() if line.strip()]
    actual = np.array([r["actual"] for r in rows], dtype=float)
    direct = np.array([r["direct"] for r in rows], dtype=float)
    cl = np.array([r["chainladder"] for r in rows], dtype=float)
    err_d = np.abs(direct - actual) / np.abs(actual) * 100.0
    err_c = np.abs(cl - actual) / np.abs(actual) * 100.0
    closer = (err_d < err_c).astype(float)
    diff = err_d - err_c
    tri_ids = sorted({r["triangle"] for r in rows})
    members = [np.flatnonzero(np.array([r["triangle"] == t for r in rows])) for t in tri_ids]
    rng = np.random.default_rng(seed)
    bs_closer = np.empty(B)
    bs_med_diff = np.empty(B)
    for b in range(B):
        pick = rng.integers(0, len(members), len(members))
        ii = np.concatenate([members[k] for k in pick])
        bs_closer[b] = closer[ii].mean()
        bs_med_diff[b] = np.median(diff[ii])
    p0 = float(closer.mean())
    se_closer = float(bs_closer.std(ddof=1)) * 100.0
    se_med_diff = float(bs_med_diff.std(ddof=1))
    # Cluster design effect implied by the recorded cluster bootstrap for the closer rate.
    deff_emp = float((se_closer / 100.0) ** 2 / (p0 * (1 - p0) / len(rows)))
    # Normal-approximation MDE (two-sided 5%, 80% power) = 2.802 * SE.
    z = 1.959963984540054 + 0.8416212335729143
    mde = {}
    for n in (464, 232, 129, 73, 58, 46, 35, 16, 8, 6):
        se = float(np.sqrt(p0 * (1 - p0) / n * max(deff_emp, 1.08)))
        mde[str(n)] = round(100.0 * z * se, 2)
    return {
        "source": "results/fleet/clrd-IncurLoss.jsonl",
        "units": len(rows),
        "triangles": len(tri_ids),
        "closer_than_cl": round(p0 * 100.0, 2),
        "median_abs_error_direct_pct": round(float(np.median(err_d)), 2),
        "median_abs_error_cl_pct": round(float(np.median(err_c)), 2),
        "median_paired_diff_direct_minus_cl_pct": round(float(np.median(diff)), 2),
        "nonpositive_chainladder_units": int(np.sum(cl <= 0)),
        "nonpositive_direct_units": int(np.sum(direct <= 0)),
        "cluster_bootstrap": {
            "B": B,
            "seed": seed,
            "se_closer_pp": round(se_closer, 2),
            "closer_ci95_pct": [round(float(x) * 100.0, 2) for x in np.percentile(bs_closer, [2.5, 97.5])],
            "se_median_paired_diff_pp": round(se_med_diff, 2),
            "median_paired_diff_ci95_pp": [round(float(x), 2) for x in np.percentile(bs_med_diff, [2.5, 97.5])],
            "deff_closer_empirical": round(deff_emp, 3),
        },
        "mde_80pct_power_two_sided_05_closer_rate_pp_by_n": mde,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None,
                    help="directory containing clrd.csv and clrd2025.csv from chainladder==0.10.1")
    ap.add_argument("--out", default="results/discovery-feasibility/audit.json")
    ap.add_argument("--recorded-jsonl", default="results/fleet/clrd-IncurLoss.jsonl")
    ap.add_argument("--bootstrap-B", type=int, default=4000)
    args = ap.parse_args()

    data_dir = pathlib.Path(args.data_dir) if args.data_dir else None
    if data_dir is None:
        try:
            import chainladder  # noqa: PLC0415
            data_dir = pathlib.Path(chainladder.__file__).resolve().parent / "utils" / "data"
        except Exception as exc:  # noqa: BLE001
            raise SystemExit(f"cannot locate chainladder data; pass --data-dir ({exc})")
    clrd_path = data_dir / "clrd.csv"
    clrd2025_path = data_dir / "clrd2025.csv"
    clrd = pd.read_csv(clrd_path)
    clrd2025 = pd.read_csv(clrd2025_path)

    clrd_cols = ["IncurLoss", "CumPaidLoss", "BulkLoss", "EarnedPremDIR",
                 "EarnedPremCeded", "EarnedPremNet"]
    clrd2025_cols = ["IncurredLosses", "CumPaidLoss", "BulkLoss", "EarnedPremDIR",
                     "EarnedPremCeded", "EarnedPremNet"]

    cont_clrd = container_matrices(clrd, clrd_cols + ["Single", "PostedReserve97"])
    cont_2025 = container_matrices(clrd2025, clrd2025_cols)
    sum_clrd = dataset_summary(clrd, cont_clrd, "IncurLoss")
    sum_2025 = dataset_summary(clrd2025, cont_2025, "IncurredLosses")

    units, skip = score_units(cont_clrd, "IncurLoss")
    units2025, skip2025 = score_units(cont_2025, "IncurredLosses")

    # Triangle / cluster structure of the scored 464-unit cohort.
    tri_ids = sorted({u["triangle_index"] for u in units})
    per_tri = Counter(u["triangle_index"] for u in units)
    lookup_units = {u["triangle_index"]: u for u in units}
    grname_tris = defaultdict(set)
    grcode_tris = defaultdict(set)
    lob_tris = defaultdict(set)
    lob_units = Counter()
    for t in tri_ids:
        u = lookup_units[t]
        grname_tris[u["grname"]].add(t)
        for code in u["grcodes"]:
            grcode_tris[code].add(t)
        lob_tris[u["lob"]].add(t)
    for u in units:
        lob_units[u["lob"]] += 1

    # Cross-dataset overlap (not necessarily same definition/valuation, but identifies linked companies).
    def key_sets(df):
        return {
            "grcode_lob": {tuple(x) for x in df[["GRCODE", "LOB"]].drop_duplicates().itertuples(index=False, name=None)},
            "grname_lob": {tuple(x) for x in df[["GRNAME", "LOB"]].drop_duplicates().itertuples(index=False, name=None)},
            "grcode": set(int(x) for x in df["GRCODE"].unique()),
            "grname": set(str(x) for x in df["GRNAME"].unique()),
        }
    a_keys, b_keys = key_sets(clrd), key_sets(clrd2025)

    feature_tally = feature_availability(
        cont_clrd, units,
        clrd_cols + ["Single", "PostedReserve97"],
    )

    # Validate the reimplementation against the recorded 464-unit fleet file, if present.
    rec_path = pathlib.Path(args.recorded_jsonl)
    validation = None
    if rec_path.exists():
        rec = [json.loads(line) for line in rec_path.read_text().splitlines() if line.strip()]
        rec_by = {r["unit"]: r for r in rec}
        ours = {}
        for u in units:
            key = f"IncurLoss|k={u['anchor']}|GRNAME / LOB#{u['triangle_index']}"
            ours[key] = u
        common = sorted(set(rec_by) & set(ours))
        max_diff = None
        if common:
            max_diff = max(abs(rec_by[k]["actual"] - ours[k]["actual"]) for k in common)
        validation = {
            "recorded_units": len(rec),
            "ours_units": len(units),
            "common": len(common),
            "missing_from_ours": sorted(set(rec_by) - set(ours)),
            "extra_in_ours": sorted(set(ours) - set(rec_by)),
            "max_actual_abs_diff": None if max_diff is None else float(max_diff),
        }

    payload = {
        "audit": "discovery-feasibility read-only data/sample-size audit",
        "no_model_fitted": True,
        "source": {
            "dataset": "CAS Loss Reserve Database bundled in chainladder==0.10.1",
            "clrd": {"file": "chainladder/utils/data/clrd.csv", "sha256": sha256(clrd_path)},
            "clrd2025": {"file": "chainladder/utils/data/clrd2025.csv", "sha256": sha256(clrd2025_path)},
        },
        "datasets": {"clrd": sum_clrd, "clrd2025": sum_2025},
        "scored_cohort": {
            "units": len(units),
            "triangles": len(tri_ids),
            "unique_grname": len(grname_tris),
            "unique_grcode": len(grcode_tris),
            "unique_lob": len(lob_tris),
            "triangle_cluster_sizes": {str(k): int(v) for k, v in sorted(Counter(per_tri.values()).items())},
            "units_by_lob": {k: int(v) for k, v in sorted(lob_units.items())},
            "triangles_by_lob": {k: int(len(v)) for k, v in sorted(lob_tris.items())},
            "companies_with_multiple_triangles_grcode": {
                str(k): int(v) for k, v in sorted(Counter(len(v) for v in grcode_tris.values()).items())},
            "companies_with_multiple_triangles_grname": {
                str(k): int(v) for k, v in sorted(Counter(len(v) for v in grname_tris.values()).items())},
            "skip_counts": dict(skip),
            "horizon_counts": {str(k): int(v) for k, v in sorted(Counter(u["horizon"] for u in units).items())},
            "n_counts": {str(k): int(v) for k, v in sorted(Counter(u["n"] for u in units).items())},
            "feature_availability": feature_tally,
            "validation_against_recorded_fleet": validation,
        },
        "clrd2025_scoreable_potential": {
            "note": "same holdout/trim rule applied to clrd2025 column IncurredLosses; not frozen evidence",
            "units": len(units2025),
            "triangles": len({u["triangle_index"] for u in units2025}),
            "skip_counts": dict(skip2025),
            "units_by_lob": {k: int(v) for k, v in sorted(Counter(u["lob"] for u in units2025).items())},
        },
        "cross_dataset_overlap": {
            "common_grcode_lob": len(a_keys["grcode_lob"] & b_keys["grcode_lob"]),
            "common_grname_lob": len(a_keys["grname_lob"] & b_keys["grname_lob"]),
            "common_grcode": len(a_keys["grcode"] & b_keys["grcode"]),
            "common_grname": len(a_keys["grname"] & b_keys["grname"]),
            "clrd_grcode_lob": len(a_keys["grcode_lob"]),
            "clrd2025_grcode_lob": len(b_keys["grcode_lob"]),
        },
    }
    if rec_path.exists():
        payload["power"] = cluster_bootstrap_power(rec_path, B=args.bootstrap_B)

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
