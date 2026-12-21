#!/usr/bin/env python3
"""Stage 0 calendar/inflation prior gate on the public clrd sign-unfiltered panel.

CPU-only, zero spend; no TFM/TSFM, GPU, paid API or raw-data commit. The frozen protocol is
docs/calendar-apc-stage0-protocol.md (commit 5a3c459 before this run).

    python scripts/calendar_apc_stage0_gate.py \
        --cpi-csv /tmp/calendar-apc-stage0/cpi_current.csv \
        --out results/calendar-apc-stage0/gate_results.json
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

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import credibility_stage0_gate as cg  # noqa: E402
import discovery_error_atlas as ea  # noqa: E402
import unfiltered_baseline_gate as ug  # noqa: E402
from tabpfn_reserving.triangle import Triangle, factor_reserve, target_ages  # noqa: E402

SEED = 20261221
STRICT_SEED = 20261218
BOOT_B = 2000
CL_BAR_PCT = 54.13
STRICT_BAR_PCT = 55.97
STRICT_REFERENCE_PCT = 60.10
ARMS = ["cl", "zero", "infl_cl", "infl_cl_shuffled", "cred_strict"]
COMPARISONS = [
    ("infl_cl", "cl"),
    ("infl_cl", "zero"),
    ("infl_cl", "cred_strict"),
    ("infl_cl", "infl_cl_shuffled"),
    ("zero", "cl"),
]


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_state() -> dict:
    def run(*args):
        try:
            return subprocess.run(
                ["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True
            ).stdout.strip()
        except Exception:  # noqa: BLE001
            return ""
    return {"revision": run("rev-parse", "HEAD"),
            "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(run("status", "--porcelain"))}


def _write_untested(out_path: pathlib.Path, reason: str, started: float) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out = {
        "study": "calendar/inflation prior Stage 0 gate on public clrd panel",
        "verdict": "UNTESTED",
        "reason": reason,
        "command": " ".join([sys.executable, *sys.argv]),
        "wall_seconds": float(time.time() - started),
    }
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"UNTESTED: {reason}")


def _out_path_from_argv(argv):
    for i, arg in enumerate(argv):
        if arg == "--out" and i + 1 < len(argv):
            return pathlib.Path(argv[i + 1])
        if arg.startswith("--out="):
            return pathlib.Path(arg.split("=", 1)[1])
    return None


def load_cpi(path: pathlib.Path) -> tuple[dict[int, float], dict]:
    df = pd.read_csv(path, parse_dates=["observation_date"])
    if list(df.columns) != ["observation_date", "CPIAUCSL"]:
        raise AssertionError(f"unexpected CPI columns {list(df.columns)}")
    df = df.sort_values("observation_date").reset_index(drop=True)
    df["year"] = df["observation_date"].dt.year
    annual = df.groupby("year")["CPIAUCSL"].mean()
    required = list(range(1987, 1998))
    missing = [y for y in required if y not in annual.index or not np.isfinite(annual.loc[y])]
    assert not missing, f"CPI annual values missing for {missing}"
    series = {int(y): float(annual.loc[y]) for y in annual.index if np.isfinite(annual.loc[y])}
    meta = {
        "monthly_rows": int(len(df)),
        "monthly_start": str(df.observation_date.min().date()),
        "monthly_end": str(df.observation_date.max().date()),
        "required_annual_years": required,
        "annual_values": {str(y): series[y] for y in required},
    }
    return series, meta


def shuffled_series(annual: dict[int, float], years=list(range(1988, 1998))) -> tuple[dict[int, float], dict]:
    rng = np.random.default_rng(SEED)
    rates = np.array([annual[y] / annual[y - 1] - 1.0 for y in years], dtype=float)
    perm = rng.permutation(len(years))
    out = {1987: annual[1987]}
    for k, y in enumerate(years):
        out[y] = out[y - 1] * (1.0 + rates[int(perm[k])])
    meta = {
        "years": years,
        "actual_growth_rates_pct": {str(y): float(rates[k] * 100.0) for k, y in enumerate(years)},
        "permutation_indices": {str(y): int(perm[k]) for k, y in enumerate(years)},
        "shuffled_annual_levels": {str(y): float(out[y]) for y in sorted(out)},
    }
    return out, meta


def _origin_year(s) -> int:
    return int(str(s)[:4])


def price_schedule(series: dict[int, float], anchor_year: int,
                   years: range) -> tuple[dict[int, float], float]:
    if anchor_year - 1 not in series or anchor_year - 2 not in series:
        raise AssertionError(f"missing CPI for anchor year {anchor_year}")
    growth = series[anchor_year - 1] / series[anchor_year - 2] - 1.0
    prices = {}
    for y in years:
        if y <= anchor_year - 1:
            prices[y] = series[y]
        else:
            prices[y] = series[anchor_year - 1] * (1.0 + growth) ** (y - (anchor_year - 1))
    return prices, growth


def inflation_adjusted_cl(tri: Triangle, anchor: int, prices: dict[int, float]) -> float:
    """Inflation-indexed Chain Ladder: deflate increments to anchor-year dollars, run CL on
    real cumulative history, then re-inflate each future increment at its calendar year."""
    n = tri.n
    known = tri.known(anchor)
    targets = target_ages(n, "backtest")
    orig_years = [_origin_year(o) for o in tri.origin]
    diag_years = {orig_years[a] + (anchor - a) for a in range(anchor + 1)}
    assert len(diag_years) == 1, f"anchor diagonal spans years {diag_years}"
    anchor_year = next(iter(diag_years))
    assert all(orig_years[a] + targets[a] == orig_years[0] + n - 1 for a in range(anchor + 1)), (
        "backtest targets do not end on the same diagonal year")
    price_base = float(prices[anchor_year])
    real_vals = np.full((n, n), np.nan, dtype=float)
    for a in range(anchor + 1):
        prev_nom = 0.0
        cum_real = 0.0
        for d in range(anchor - a + 1):
            if not known[a, d] or not np.isfinite(tri.values[a, d]):
                raise AssertionError(f"non-finite known cell a={a} d={d} at anchor={anchor}")
            y = orig_years[a] + d
            inc = float(tri.values[a, d]) - prev_nom
            prev_nom = float(tri.values[a, d])
            cum_real += inc * price_base / float(prices[y])
            real_vals[a, d] = cum_real
    real_tri = Triangle(name=f"{tri.name}|real", values=real_vals, columns=list(tri.columns),
                        origin=list(tri.origin), ages=list(tri.ages), premium=tri.premium)
    gf_real = real_tri.global_factors(real_tri.known(anchor))
    total = 0.0
    for a in range(anchor + 1):
        d0 = anchor - a
        real_prev = float(real_vals[a, d0])
        real_proj = real_prev
        for d in range(d0 + 1, targets[a] + 1):
            idx = d - 1
            f = float(gf_real[idx]) if idx < len(gf_real) else 1.0
            real_proj *= f
            real_inc = real_proj - real_prev
            real_prev = real_proj
            y = orig_years[a] + d
            total += real_inc * float(prices[y]) / price_base
    return float(total)


def point_metrics(df: pd.DataFrame, arm: str) -> dict:
    pred = df[arm].to_numpy(float)
    actual = df["actual"].to_numpy(float)
    ok = np.isfinite(pred) & np.isfinite(actual) & (np.abs(actual) > 0)
    if not ok.any():
        return {"n": 0}
    p = pred[ok]
    y = actual[ok]
    ae = np.abs(p - y)
    rel = ae / np.abs(y)
    cl_rel = np.abs(df["cl"].to_numpy(float)[ok] - y) / np.abs(y)
    zero_rel = np.ones_like(rel)
    return {
        "n": int(ok.sum()),
        "median_abs_err_pct": float(np.median(rel) * 100.0),
        "mean_abs_err_pct": float(np.mean(rel) * 100.0),
        "currency_weighted_abs_err_pct": float(np.sum(ae) / np.sum(np.abs(y)) * 100.0),
        "win_vs_cl_pct": float(np.mean(rel < cl_rel) * 100.0),
        "win_vs_zero_pct": float(np.mean(rel < zero_rel) * 100.0),
        "nonpositive_point_rate_pct": float(np.mean(p <= 0) * 100.0),
    }


def descriptive_breakdowns(df: pd.DataFrame) -> dict:
    out = {}
    for group_col in ["lob", "anchor_year"]:
        out[group_col] = {}
        for key, sub in df.groupby(group_col):
            out[group_col][str(key)] = {a: point_metrics(sub, a) for a in ARMS}
    return out


def cluster_bootstrap(df: pd.DataFrame, group_col: str, B: int = BOOT_B,
                      seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    groups = df.groupby(group_col).indices
    keys = list(groups)
    actual = df["actual"].to_numpy(float)
    abs_actual = np.abs(actual)
    denom = float(abs_actual.sum())
    pred = {a: df[a].to_numpy(float) for a in ARMS}
    rel = {a: np.abs(pred[a] - actual) / abs_actual for a in ARMS}
    abs_err = {a: np.abs(pred[a] - actual) for a in ARMS}
    win_cl = {a: rel[a] < rel["cl"] for a in ARMS}
    win_zero = {a: rel[a] < rel["zero"] for a in ARMS}
    rec = {a: {"median": [], "mean": [], "cwae": [], "win_cl": [], "win_zero": []}
           for a in ARMS}
    comp = {f"{a}_minus_{b}": [] for a, b in COMPARISONS}
    for _ in range(B):
        pick = rng.choice(keys, size=len(keys), replace=True)
        idx = np.concatenate([np.asarray(groups[k]) for k in pick])
        denom_i = float(np.abs(actual[idx]).sum())
        for a in ARMS:
            r = rel[a][idx]
            e = abs_err[a][idx]
            rec[a]["median"].append(float(np.median(r) * 100.0))
            rec[a]["mean"].append(float(np.mean(r) * 100.0))
            rec[a]["cwae"].append(float(np.sum(e) / denom_i * 100.0) if denom_i > 0 else np.nan)
            rec[a]["win_cl"].append(float(np.mean(win_cl[a][idx]) * 100.0))
            rec[a]["win_zero"].append(float(np.mean(win_zero[a][idx]) * 100.0))
        for a, b in COMPARISONS:
            comp[f"{a}_minus_{b}"].append(
                float(np.median((rel[a][idx] - rel[b][idx]) * 100.0)))
    def ci(v):
        return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]
    out = {
        "n_resamples": int(B), "seed": int(seed), "cluster_col": group_col,
        "n_clusters": int(len(keys)),
        "arm": {a: {k: {"ci95": ci(v), "se": float(np.std(v, ddof=1))}
                    for k, v in vals.items()} for a, vals in rec.items()},
        "paired_delta_median_pp": {k: {"ci95": ci(v), "se": float(np.std(v, ddof=1))}
                                   for k, v in comp.items()},
    }
    return out


def prepare_panel(label: str, df: pd.DataFrame, cache, annual: dict[int, float],
                  shuffled: dict[int, float]) -> tuple[pd.DataFrame, dict]:
    d = df.reset_index(drop=True).copy()
    infl, infl_sh = [], []
    flat_max_abs = 0.0
    flat_max_rel = 0.0
    max_actual_cpi_year_minus_c1 = -10**9
    anchor_years = set()
    for _, row in d.iterrows():
        tri = Triangle.load(cache[row["triangle"]], column="IncurLoss").trim()
        anchor = int(row["anchor"])
        n = tri.n
        orig_years = [_origin_year(o) for o in tri.origin]
        targets = target_ages(n, "backtest")
        C = orig_years[0] + anchor
        anchor_years.add(C)
        years_needed = range(min(orig_years[:anchor + 1]),
                             max(orig_years[a] + targets[a] for a in range(anchor + 1)) + 1)
        p_actual, _ = price_schedule(annual, C, years_needed)
        p_shuf, _ = price_schedule(shuffled, C, years_needed)
        p_flat = {y: 1.0 for y in years_needed}
        val = inflation_adjusted_cl(tri, anchor, p_actual)
        val_sh = inflation_adjusted_cl(tri, anchor, p_shuf)
        val_flat = inflation_adjusted_cl(tri, anchor, p_flat)
        cl = float(row["cl"])
        abs_diff = abs(val_flat - cl)
        rel_diff = abs_diff / max(1.0, abs(cl))
        flat_max_abs = max(flat_max_abs, abs_diff)
        flat_max_rel = max(flat_max_rel, rel_diff)
        assert abs_diff <= 1e-8 * max(1.0, abs(cl)) + 1e-12, (
            f"flat-price identity failed {label} {row['triangle']} anchor={anchor}: {val_flat} vs {cl}")
        assert np.isfinite(val) and np.isfinite(val_sh), f"non-finite prediction {label} {anchor}"
        max_actual_year = max([y for y in years_needed if y <= C - 1], default=-10**9)
        max_actual_cpi_year_minus_c1 = max(max_actual_cpi_year_minus_c1, max_actual_year - (C - 1))
        infl.append(val)
        infl_sh.append(val_sh)
    d["infl_cl"] = np.asarray(infl, dtype=float)
    d["infl_cl_shuffled"] = np.asarray(infl_sh, dtype=float)
    assert np.isfinite(d[["cl", "zero", "infl_cl", "infl_cl_shuffled"]].to_numpy(float)).all(), (
        f"non-finite arm prediction in {label}")
    diag = {
        "units": int(len(d)), "anchor_years": sorted(anchor_years),
        "flat_identity_max_abs_diff": float(flat_max_abs),
        "flat_identity_max_rel_diff": float(flat_max_rel),
        "max_actual_cpi_year_minus_C_minus_1": int(max_actual_cpi_year_minus_c1),
    }
    return d, diag


def add_cred_strict(df: pd.DataFrame, cache) -> tuple[pd.DataFrame, dict]:
    d = df.reset_index(drop=True).copy()
    recs = cg.collect_records(d, cache)
    out = {}
    for kind, col in [("triangle", "triangle"), ("company", "company")]:
        folds = cg._fold_assign(d, col, 5)
        pred = cg._strict_cred(recs, folds, metadata_permuted=False, seed=STRICT_SEED)
        d[f"cred_strict_{kind}"] = pred
        d["cred_strict"] = pred
        out[kind] = point_metrics(d, "cred_strict")
    d["cred_strict"] = d["cred_strict_triangle"]
    return d, out


def main() -> int:
    started = time.time()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cpi-csv", type=pathlib.Path, required=True)
    ap.add_argument("--audit-json", type=pathlib.Path,
                    default=ROOT / "results/calendar-apc-stage0/audit.json")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()
    out_path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    audit = json.loads(args.audit_json.read_text())
    assert audit["inputs"]["cpi"]["cpi_csv_sha256"] == sha256(args.cpi_csv), "CPI hash differs from audit"
    assert audit["inputs"]["frozen_units_sha256"] == sha256(
        ROOT / "results/runs/20260919-three-method-coverage/per_unit.jsonl"), "units hash differs from audit"
    annual, cpi_meta = load_cpi(args.cpi_csv)
    shuffled, shuffle_meta = shuffled_series(annual)

    sample, cache, meta = ea.load_clrd()
    units = ea.load_units(ROOT / "results/runs/20260919-three-method-coverage/per_unit.jsonl")
    frozen = ea.build_frozen_units(sample, cache, meta, units)
    frozen = ug.add_point_methods(frozen, cache)
    frozen["zero"] = 0.0
    broad = ea.build_broad_panel(sample)
    broad = broad[np.isfinite(broad["cl"]) & (broad["cl_total"] > 0)].reset_index(drop=True)
    broad = ug.add_point_methods(broad, cache)
    broad["zero"] = 0.0
    assert len(broad) == 1742 and broad.triangle.nunique() == 627 and broad.company.nunique() == 314
    assert len(frozen) == 464 and frozen.triangle.nunique() == 257 and frozen.company.nunique() == 174
    assert int((broad.actual == 0).sum()) == 0 and int((frozen.actual == 0).sum()) == 0
    assert int((broad.actual > 0).sum()) == 591 and int((broad.actual < 0).sum()) == 1151
    assert int((frozen.actual > 0).sum()) == 464
    print("assert panel counts and signs: True")

    panels = {}
    pdiag = {}
    for label, df in [("broad_sign_unfiltered", broad), ("frozen_464", frozen)]:
        dd, diag = prepare_panel(label, df, cache, annual, shuffled)
        dd, cred_ref = add_cred_strict(dd, cache)
        panels[label] = dd
        pdiag[label] = {**diag, "cred_strict_fold_reference": cred_ref}
        print(f"prepared {label}: units={len(dd)} flat_identity_rel={diag['flat_identity_max_rel_diff']:.2e} "
              f"cred_strict_winCL={cred_ref['triangle']['win_vs_cl_pct']:.2f}%")

    bt = {}
    points = {}
    for label, dd in panels.items():
        points[label] = {a: point_metrics(dd, a) for a in ARMS}
        bt[label] = {
            "company": cluster_bootstrap(dd, "company"),
            "triangle": cluster_bootstrap(dd, "triangle"),
        }
        print(f"bootstrapped {label}", flush=True)

    broad_metrics = points["broad_sign_unfiltered"]
    broad_bt = bt["broad_sign_unfiltered"]
    infl_cl_win = broad_metrics["infl_cl"]["win_vs_cl_pct"]
    infl_cl_win_ci_comp = broad_bt["company"]["arm"]["infl_cl"]["win_cl"]["ci95"]
    infl_cl_zero = broad_metrics["infl_cl"]["win_vs_zero_pct"]
    infl_cl_zero_ci_comp = broad_bt["company"]["arm"]["infl_cl"]["win_zero"]["ci95"]
    cl_mean = broad_metrics["cl"]["mean_abs_err_pct"]
    cl_cwae = broad_metrics["cl"]["currency_weighted_abs_err_pct"]
    infl_mean = broad_metrics["infl_cl"]["mean_abs_err_pct"]
    infl_cwae = broad_metrics["infl_cl"]["currency_weighted_abs_err_pct"]
    shuffle_delta_ci = broad_bt["company"]["paired_delta_median_pp"]["infl_cl_minus_infl_cl_shuffled"]["ci95"]
    strict_check = points["broad_sign_unfiltered"]["cred_strict"]["win_vs_cl_pct"]
    assert abs(strict_check - STRICT_REFERENCE_PCT) < 0.05, (
        f"strict credibility reference mismatch {strict_check} vs {STRICT_REFERENCE_PCT}")

    # Paired median differences point estimates (same sign as bootstrap arrays).
    def paired_delta(a, b, label="broad_sign_unfiltered"):
        dd = panels[label]
        rel_a = np.abs(dd[a].to_numpy(float) - dd["actual"].to_numpy(float)) / np.abs(dd["actual"].to_numpy(float))
        rel_b = np.abs(dd[b].to_numpy(float) - dd["actual"].to_numpy(float)) / np.abs(dd["actual"].to_numpy(float))
        return float(np.median((rel_a - rel_b) * 100.0))

    deltas = {f"{a}_minus_{b}": paired_delta(a, b) for a, b in COMPARISONS}
    shuffle_paired_delta = deltas["infl_cl_minus_infl_cl_shuffled"]
    shuffle_median_of_medians = (broad_metrics["infl_cl"]["median_abs_err_pct"]
                                 - broad_metrics["infl_cl_shuffled"]["median_abs_err_pct"])

    gate_conditions = {
        "cl_improvement_bar": bool(infl_cl_win >= CL_BAR_PCT and infl_cl_win_ci_comp[0] > 50.0),
        "strict_credibility_noninferiority": bool(infl_cl_win >= STRICT_BAR_PCT),
        "zero_reserve_improvement": bool(infl_cl_zero > 50.0 and infl_cl_zero_ci_comp[0] > 50.0),
        "mean_currency_guard_vs_cl": bool(infl_mean <= cl_mean and infl_cwae <= cl_cwae),
        "shuffled_calendar_control": bool(shuffle_paired_delta < 0.0 and shuffle_delta_ci[1] < 0.0),
    }
    gate_pass = bool(all(gate_conditions.values()))
    verdict = "CONFIRMED" if gate_pass else "REFUTED / No-go"
    failure_reasons = [k for k, v in gate_conditions.items() if not v]

    out = {
        "study": "calendar/inflation prior Stage 0 gate on public clrd sign-unfiltered panel",
        "date": "2026-12-21",
        "protocol": "docs/calendar-apc-stage0-protocol.md",
        "audit": "docs/calendar-apc-stage0-audit.md",
        "verdict": verdict,
        "gate_pass": gate_pass,
        "gate_conditions": gate_conditions,
        "failure_reasons": failure_reasons,
        "constants": {
            "cl_bar_pct": CL_BAR_PCT, "strict_bar_pct": STRICT_BAR_PCT,
            "strict_reference_pct": STRICT_REFERENCE_PCT,
            "seed": SEED, "strict_seed": STRICT_SEED, "bootstrap_resamples": BOOT_B,
            "arms": ARMS, "comparisons": [f"{a}_minus_{b}" for a, b in COMPARISONS],
            "price_shuffle": shuffle_meta,
            "macro_as_of_rule": "annual CPI-U values <= C-1; forecast y>=C with latest YoY held constant",
            "point_metric_definition": "relative absolute error |pred-actual|/|actual|; CWAE uses |actual| weights",
        },
        "inputs": {
            "cpi_csv_sha256": sha256(args.cpi_csv),
            "audit_json_sha256": sha256(args.audit_json),
            "audit_json": str(args.audit_json),
            "frozen_units_sha256": sha256(
                ROOT / "results/runs/20260919-three-method-coverage/per_unit.jsonl"),
            "cpi_meta": cpi_meta,
        },
        "panel_diagnostics": pdiag,
        "point_metrics": points,
        "descriptive_breakdowns": {label: descriptive_breakdowns(dd)
                                   for label, dd in panels.items()},
        "paired_delta_median_pp": deltas,
        "cluster_bootstrap": bt,
        "gate_check_values": {
            "infl_cl_win_vs_cl_pct": infl_cl_win,
            "infl_cl_win_vs_cl_company_ci95_pct": infl_cl_win_ci_comp,
            "infl_cl_win_vs_zero_pct": infl_cl_zero,
            "infl_cl_win_vs_zero_company_ci95_pct": infl_cl_zero_ci_comp,
            "infl_cl_mean_abs_err_pct": infl_mean,
            "cl_mean_abs_err_pct": cl_mean,
            "infl_cl_cwae_pct": infl_cwae,
            "cl_cwae_pct": cl_cwae,
            "infl_cl_minus_shuffled_paired_median_pp": shuffle_paired_delta,
            "infl_cl_minus_shuffled_median_of_medians_pp": shuffle_median_of_medians,
            "infl_cl_minus_shuffled_company_ci95": shuffle_delta_ci,
            "strict_credibility_recomputed_win_vs_cl_pct": strict_check,
        },
        "provenance": {
            "git": git_state(),
            "command": " ".join([sys.executable, *sys.argv]),
            "python": platform.python_version(),
            "numpy": np.__version__, "pandas": pd.__version__,
            "scikit_learn": __import__("sklearn").__version__,
            "chainladder": __import__("chainladder").__version__,
            "gate_script_sha256": sha256(pathlib.Path(__file__).resolve()),
            "audit_script_sha256": sha256(pathlib.Path(__file__).resolve().parent / "calendar_apc_stage0_audit.py"),
            "inputs": {
                "cpi_csv": str(args.cpi_csv), "cpi_csv_sha256": sha256(args.cpi_csv),
            },
            "wall_seconds": float(time.time() - started),
        },
    }
    out_path.write_text(json.dumps(out, indent=2, default=str) + "\n")
    print(f"wrote {out_path}")
    print(json.dumps({
        "verdict": verdict, "gate_pass": gate_pass, "gate_conditions": gate_conditions,
        "failure_reasons": failure_reasons,
        "infl_cl_win_vs_cl_pct": infl_cl_win, "company_ci95": infl_cl_win_ci_comp,
        "infl_cl_win_vs_zero_pct": infl_cl_zero, "zero_company_ci95": infl_cl_zero_ci_comp,
        "median_pp": infl_cl_win, "mean_pp": infl_mean, "cwae_pct": infl_cwae,
        "shuffle_paired_delta_median_pp": shuffle_paired_delta,
        "shuffle_median_of_medians_pp": shuffle_median_of_medians,
        "shuffle_delta_ci95": shuffle_delta_ci,
    }, indent=2))
    return 0


if __name__ == "__main__":
    started_at = time.time()
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        p = _out_path_from_argv(sys.argv)
        reason = f"assertion/invariance check failed: {type(exc).__name__}: {exc}"
        if p is not None:
            _write_untested(p, reason, started_at)
        else:
            print(f"UNTESTED: {reason}", file=sys.stderr)
        sys.exit(2)
