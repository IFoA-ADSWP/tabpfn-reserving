#!/usr/bin/env python3
"""Stage 0 audit for the calendar/inflation prior test on public clrd triangles.

Reads the public `clrd` collection from the pinned chainladder package and a
temporary public CPI-U CSV (FRED CPIAUCSL). It records panel structure, cluster
and power design, the frozen macro-prior rule, and committed baseline reference
values. It does not fit or score the calendar/inflation arm.

    python scripts/calendar_apc_stage0_audit.py \
        --cpi-csv /tmp/calendar-apc-stage0/cpi_current.csv \
        --out results/calendar-apc-stage0/audit.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import platform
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

SEED = 20261221
BOOTSTRAP_B = 2000
CPI_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCSL"
CPI_SERIES = "CPIAUCSL"
CPI_YEARS = list(range(1985, 1999))


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _cluster_sizes(df: pd.DataFrame, col: str) -> dict:
    sizes = df.groupby(col).size()
    return {
        "n_clusters": int(len(sizes)),
        "mean": float(sizes.mean()),
        "median": float(sizes.median()),
        "max": int(sizes.max()),
        "distribution": {str(int(k)): int(v) for k, v in sizes.value_counts().sort_index().items()},
    }


def _panel_audit(df: pd.DataFrame) -> dict:
    return {
        "units": int(len(df)),
        "triangles": int(df.triangle.nunique()),
        "companies": int(df.company.nunique()),
        "lobs": int(df.lob.nunique()),
        "positive_actual": int((df.actual > 0).sum()),
        "negative_actual": int((df.actual < 0).sum()),
        "zero_actual": int((df.actual == 0).sum()),
        "n_distribution": {str(int(k)): int(v) for k, v in df.n.value_counts().sort_index().items()},
        "lob_counts": {str(k): int(v) for k, v in df.lob.value_counts().sort_index().items()},
        "anchor_year_counts": {str(int(k)): int(v) for k, v in
                               df.anchor_year.value_counts().sort_index().items()},
        "anchor_counts": {str(int(k)): int(v) for k, v in df.anchor.value_counts().sort_index().items()},
        "triangle_cluster_sizes": _cluster_sizes(df, "triangle"),
        "company_cluster_sizes": _cluster_sizes(df, "company"),
    }


def _boot_se(df: pd.DataFrame, indicator: np.ndarray, group_col: str,
             seed: int = SEED, B: int = BOOTSTRAP_B) -> dict:
    rng = np.random.default_rng(seed)
    groups = df.groupby(group_col).indices
    keys = list(groups)
    vals = np.empty(B, dtype=float)
    for b in range(B):
        pick = rng.choice(keys, size=len(keys), replace=True)
        idx = np.concatenate([np.asarray(groups[k]) for k in pick])
        vals[b] = float(indicator[idx].mean())
    p = float(indicator.mean())
    naive = float(np.sqrt(max(p * (1.0 - p), 0.0) / len(indicator))) if len(indicator) else float("nan")
    se = float(np.std(vals, ddof=1))
    return {
        "p": p,
        "naive_se": naive,
        "cluster_se": se,
        "deff": float((se / naive) ** 2) if naive > 0 else None,
        "ci95": [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))],
        "mde_80_two_sided_alpha05_pp": float(2.802 * se * 100.0),
    }


def _power_audit(df: pd.DataFrame) -> dict:
    actual = df["actual"].to_numpy(float)
    cl = df["cl"].to_numpy(float)
    zero_wins = (np.abs(0.0 - actual) < np.abs(cl - actual)).astype(float)
    return {
        "seed": SEED,
        "resamples": BOOTSTRAP_B,
        "metric": "zero-reserve closer than Chain Ladder indicator (planning only; no new arm scored)",
        "zero_win_vs_cl": {
            "overall": float(zero_wins.mean()),
            "triangle_cluster": _boot_se(df, zero_wins, "triangle"),
            "company_cluster": _boot_se(df, zero_wins, "company"),
        },
    }


def _cpi_audit(path: pathlib.Path) -> dict:
    df = pd.read_csv(path, parse_dates=["observation_date"])
    if list(df.columns) != ["observation_date", CPI_SERIES]:
        raise ValueError(f"unexpected CPI CSV columns: {list(df.columns)}")
    df = df.sort_values("observation_date").reset_index(drop=True)
    df["year"] = df["observation_date"].dt.year
    annual = df.groupby("year")[CPI_SERIES].mean()
    missing = [y for y in CPI_YEARS if y not in annual.index or not np.isfinite(annual.loc[y])]
    if missing:
        raise ValueError(f"CPI series misses required annual years: {missing}")
    values = {str(y): float(annual.loc[y]) for y in CPI_YEARS}
    yoy = {str(y): float(annual.loc[y] / annual.loc[y - 1] - 1.0)
           for y in CPI_YEARS if y - 1 in annual.index}
    return {
        "source": "FRED graph CSV, CPIAUCSL (CPI-U all items, U.S. city average, SA, index 1982-84=100)",
        "url": CPI_URL,
        "series": CPI_SERIES,
        "cpi_csv_sha256": sha256_file(path),
        "monthly_rows": int(len(df)),
        "monthly_start": str(df.observation_date.min().date()),
        "monthly_end": str(df.observation_date.max().date()),
        "annual_average_values": values,
        "annual_average_yoy": yoy,
        "vintage_status": "Current-vintage FRED CSV; historical vintage endpoint was not retrieved. "
                          "The run uses only calendar years <= anchor_year - 1, but historical revisions "
                          "remain a declared approximation limitation.",
        "as_of_rule": "At anchor calendar year C, use actual annual-average CPI-U for years <= C-1. "
                      "Forecast years >= C with the latest observed year-over-year rate "
                      "(CPI_{C-1}/CPI_{C-2} - 1), held constant through the triangle projection.",
    }


def _baseline_reference() -> dict:
    out = {}
    for name in ["unfiltered_baseline_gate.json", "credibility_stage0_gate.json"]:
        path = ROOT / "results" / "discovery" / name
        if path.exists():
            out[name] = json.loads(path.read_text())
    return out


def main() -> int:
    t0 = time.time()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cpi-csv", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()

    sample, cache, meta = ea.load_clrd()
    units = ea.load_units(ROOT / "results/runs/20260919-three-method-coverage/per_unit.jsonl")
    frozen = ea.build_frozen_units(sample, cache, meta, units)
    frozen = ug.add_point_methods(frozen, cache)
    frozen["zero"] = 0.0
    broad = ea.build_broad_panel(sample)
    broad = broad[np.isfinite(broad["cl"]) & (broad["cl_total"] > 0)].reset_index(drop=True)
    broad = ug.add_point_methods(broad, cache)
    broad["zero"] = 0.0

    cpi = _cpi_audit(args.cpi_csv)
    out = {
        "study": "calendar/inflation prior Stage 0 audit (public clrd panel)",
        "status": "read-only audit; no calendar/inflation arm fitted or scored",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "chainladder": __import__("chainladder").__version__,
        },
        "inputs": {
            "clrd_source": "chainladder==0.10.1 bundled clrd collection (MPL-2.0 package; CAS-derived; "
                           "no CAS clearance claim; raw data not committed)",
            "cpi": cpi,
            "frozen_units_file": "results/runs/20260919-three-method-coverage/per_unit.jsonl",
            "frozen_units_sha256": sha256_file(ROOT / "results/runs/20260919-three-method-coverage/per_unit.jsonl"),
        },
        "panel_counts": {
            "frozen_464": _panel_audit(frozen),
            "broad_sign_unfiltered": _panel_audit(broad),
        },
        "power": {
            "frozen_464": _power_audit(frozen),
            "broad_sign_unfiltered": _power_audit(broad),
        },
        "macro_prior_rule": {
            "series": CPI_SERIES,
            "anchor_calendar_year_rule": "Use only annual CPI averages through the calendar year before "
                                         "the anchor; forecast all later years with the latest observed "
                                         "year-over-year rate, held constant.",
            "future_information_guard": "No CPI observation from anchor_year or later enters an anchor's "
                                         "features or forecast. Historical CPI revisions are a declared "
                                         "current-vintage approximation because vintage data were not verified.",
            "period_limit": "clrd valuation year 1997; results are limited to the 1988-1997 period and do "
                            "not cover the 2021-23 inflation regime.",
        },
        "known_caveats": [
            "No TFM/TSFM, GPU, paid API or spend is used in Stage 0.",
            "clrd is aggregate public triangle data with no claim-level case estimates or claim covariates.",
            "The calendar/inflation arm assumes a constant inflation prior after the anchor; it is not a "
            "full age-period-cohort model and is not a TFM distillation.",
            "Baseline reference numbers are quoted from committed discovery records; the gate recomputes "
            "the paired baselines on the same panel units before scoring.",
        ],
        "baseline_reference": _baseline_reference(),
        "elapsed_s": None,
    }
    out["elapsed_s"] = time.time() - t0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {args.out} in {out['elapsed_s']:.1f}s")
    for label in ["frozen_464", "broad_sign_unfiltered"]:
        p = out["panel_counts"][label]
        pw = out["power"][label]["zero_win_vs_cl"]
        print(f"{label}: units={p['units']} triangles={p['triangles']} companies={p['companies']} "
              f"positive={p['positive_actual']} negative={p['negative_actual']} "
              f"zero_win={pw['overall']*100:.2f}% "
              f"tri_mde={pw['triangle_cluster']['mde_80_two_sided_alpha05_pp']:.2f}pp "
              f"comp_mde={pw['company_cluster']['mde_80_two_sided_alpha05_pp']:.2f}pp")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
