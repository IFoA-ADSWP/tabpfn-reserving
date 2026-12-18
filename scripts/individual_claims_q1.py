"""Individual-claims Q1 pilot runner (docs/preregistration-individual-claims-q1.md).

    python scripts/individual_claims_q1.py --data /path/data_claim_detail_no_case_5_F_train.xlsx --device cpu --validate-only
    python scripts/individual_claims_q1.py --data ... --device cuda --out-dir results/runs/<id>_individual-claims-q1

The script validates the frozen data/manifest and as-of snapshots before any fit, runs the
pre-registered baselines and TabPFN-3.5 local arm on shared folds, computes paired claim/cell
metrics with cluster bootstrap, applies the signed-off bars, and writes the run record.
No API calls are made.
"""
from __future__ import annotations

import argparse
import base64
import gzip
import importlib.metadata as metadata
import json
import os
import pathlib
import platform
import subprocess
import sys
import time

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent


def checkout_root() -> pathlib.Path:
    try:
        out = subprocess.run(["git", "-C", str(_HERE), "rev-parse", "--show-toplevel"],
                             capture_output=True, text=True, check=True)
        return pathlib.Path(out.stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        return _HERE.parent


_ROOT = checkout_root()
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT / "scripts"))

from tabpfn_reserving import arm  # noqa: E402
from tabpfn_reserving import individual_claims as ic  # noqa: E402

DEFAULT_ARMS = ["paid_to_date", "exposure", "glm", "tree", "triangle_cl", "triangle_mack",
                "triangle_odp", "tabpfn"]
CLAIM_ARMS = {"paid_to_date", "exposure", "glm", "tree", "tabpfn"}
TRIANGLE_ARMS = {"triangle_cl", "triangle_mack", "triangle_odp"}


def git_state() -> dict:
    def run(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=_ROOT, capture_output=True, text=True,
                                  check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""
    return {"revision": run("rev-parse", "HEAD"),
            "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(run("status", "--porcelain"))}


def package_versions() -> dict:
    names = ("tabpfn", "chainladder", "numpy", "pandas", "scikit-learn", "torch")
    out = {}
    for name in names:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def device_info(device: str) -> dict:
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        return {"device": device, "error": f"{type(exc).__name__}: {exc}"}
    info = {
        "device": device, "torch": torch.__version__, "torch_cuda": getattr(torch.version, "cuda", None),
        "cuda_available": bool(torch.cuda.is_available()), "gpu_names": [],
    }
    if info["cuda_available"]:
        info["gpu_names"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    if device == "cuda" and not info["cuda_available"]:
        raise SystemExit("FATAL: --device cuda requested but torch.cuda.is_available() is False")
    return info


def _pooled(parts: dict, fold_names: list[str]) -> dict:
    """Concatenate row metrics for folds in fold_names; returns rows dict + cluster ids."""
    rows = [parts[f] for f in fold_names if f in parts]
    if not rows:
        return {}
    return ic.concat_row_metrics(rows)


def _fold_rows(rows: dict, fold_name: str, cluster: np.ndarray, extra: dict | None = None) -> dict:
    out = {k: np.asarray(v) for k, v in rows.items()}
    out["cluster"] = np.asarray(cluster)
    out["fold"] = np.asarray([fold_name] * len(out["y"]), dtype=object)
    if extra:
        out.update({k: np.asarray(v) for k, v in extra.items()})
    return out


def _evaluate_pooled(parts_by_arm: dict, test_folds: list[str], kind: str, n_boot: int = 10_000) -> dict:
    """Pool test folds, pick strongest baseline, compute summaries and bootstrap CIs."""
    pooled = {}
    for arm_name, fold_map in parts_by_arm.items():
        rows = _pooled(fold_map, test_folds)
        if rows:
            pooled[arm_name] = rows
    summaries = {a: ic.summary_from_rows(r) for a, r in pooled.items()}
    if kind == "claim":
        baselines = [a for a in summaries if a in CLAIM_ARMS and a != "tabpfn"]
    else:
        baselines = [a for a in summaries if a != "tabpfn"]
    stronger = min(baselines, key=lambda a: summaries[a]["crps"]) if baselines else None
    out = {"summaries": summaries, "stronger_comparator": stronger}
    print(f"EVAL {kind}: pooled_arms={sorted(summaries)} stronger={stronger}", flush=True)
    # Cluster bootstrap CIs for TabPFN vs stronger comparator on key metrics.
    if "tabpfn" in pooled and stronger:
        t = pooled["tabpfn"]
        b = pooled[stronger]
        clusters = t["cluster"]
        if len(clusters) == len(b["cluster"]) and np.array_equal(clusters, b["cluster"]):
            cis = {}
            metrics = [("coverage_95", "cov_95"), ("coverage_90", "cov_90"),
                       ("upper_miss_95", "upper_95"), ("lower_miss_95", "lower_95"),
                       ("crps", "crps")]
            for label, key in metrics:
                print(f"BOOT {kind} {label}", flush=True)
                cis[label] = {
                    "tabpfn": ic.cluster_bootstrap_ratio(clusters, t[key], n_boot=n_boot),
                    "comparator": ic.cluster_bootstrap_ratio(clusters, b[key], n_boot=n_boot),
                    "paired_diff": ic.cluster_bootstrap_ratio(
                        clusters, t[key] - b[key], n_boot=n_boot),
                }
            out["bootstrap_ci"] = cis
    return out


def _write_findings(out_dir: pathlib.Path, artifact: dict) -> None:
    lines = ["# Individual-claims Q1 pilot — FINDINGS", ""]
    lines.append(f"**Status:** {artifact.get('status')}  ")
    lines.append(f"**Verdict:** {artifact.get('verdict')}  ")
    lines.append(f"**Decision:** {artifact.get('decision')}  ")
    lines.append(f"**Protocol:** `docs/preregistration-individual-claims-q1.md`  ")
    lines.append(f"**Data:** CAS 2025 RFP synthetic file 5, SHA-256 `{artifact.get('data', {}).get('file_sha256')}`")
    lines.append("")
    lines.append("## Pooled test results (T1–T6 only; V is a pipeline smoke fold and excluded from bars)")
    lines.append("")
    claim = artifact.get("claim", {})
    cell = artifact.get("aggregate_cells", {})
    for title, block in [("Claim level", claim), ("Aggregate (v, Acc_Yr) cell level", cell)]:
        s = block.get("summaries", {})
        if not s:
            continue
        lines.append(f"### {title}")
        lines.append("")
        lines.append("| arm | n | cov50 | cov75 | cov90 | cov95 | cov99 | up95 | low95 | CRPS | width95 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for arm_name in sorted(s):
            m = s[arm_name]
            lines.append(f"| {arm_name} | {m['n']} | {m['coverage_50']:.3f} | {m['coverage_75']:.3f} | "
                         f"{m['coverage_90']:.3f} | {m['coverage_95']:.3f} | {m['coverage_99']:.3f} | "
                         f"{m['upper_miss_95']:.3f} | {m['lower_miss_95']:.3f} | {m['crps']:.2f} | "
                         f"{m['median_width_95']:.2f} |")
        lines.append("")
        lines.append(f"Stronger baseline: **{block.get('stronger_comparator')}**")
        lines.append("")
    bars = artifact.get("bars", {})
    if bars:
        lines.append("## Pre-registered bars")
        lines.append("")
        lines.append(f"Passed: **{bars.get('passed')}** — verdict **{bars.get('verdict')}**")
        lines.append("")
        lines.append("Failed checks: " + (", ".join(bars.get("failed_checks", [])) or "none"))
        lines.append("")
        lines.append("| check | pass |")
        lines.append("|---|---|")
        for k, v in bars.get("checks", {}).items():
            lines.append(f"| {k} | {v} |")
        lines.append("")
    lines.append("## Provenance")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps({k: artifact.get(k) for k in ("run_id", "command", "git", "environment",
                                                          "timings", "cost")}, indent=2, default=str))
    lines.append("```")
    lines.append("")
    lines.append("See `artifact.json` and `manifest.json` in this run directory for the full record.")
    (out_dir / "FINDINGS.md").write_text("\n".join(lines))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--folds", default="all", help="comma list or all: V,T1..T6")
    ap.add_argument("--arms", default="all", help="comma list or all")
    ap.add_argument("--draws", type=int, default=ic.N_DRAWS)
    ap.add_argument("--context-cap", type=int, default=ic.CONTEXT_CAP)
    ap.add_argument("--validate-only", action="store_true")
    ap.add_argument("--no-fits", action="store_true", help="baseline/validation only; skip TabPFN")
    ap.add_argument("--budget-cap-usd", type=float, default=1.50)
    ap.add_argument("--gpu-rate-usd-hour", type=float, default=0.22)
    ap.add_argument("--max-gpu-hours", type=float, default=4.0)
    args = ap.parse_args()

    root = _ROOT
    ts = time.strftime("%Y%m%d-%H%M%S")
    out_dir = pathlib.Path(args.out_dir) if args.out_dir else root / "results/runs" / f"{ts}_individual-claims-q1"
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()

    data_path = pathlib.Path(args.data).resolve()
    df, data_info = ic.load_claims(data_path)
    all_snaps = ic.fold_snapshots(df)
    data_info = dict(data_info)
    data_info["path"] = str(data_path)
    data_info["folds"] = {
        name: {
            "test_v": s["test_v"], "train_origins": s["train_origins"],
            "test_audit": s["test_audit"], "train_rows": int(len(s["train"])),
            "train_claims": int(s["train"]["claim_num"].nunique()),
        }
        for name, s in all_snaps.items()
    }
    if args.validate_only:
        print(json.dumps({"status": "VALIDATED", "data": data_info}, indent=2))
        return 0

    if args.folds == "all":
        fold_names = [name for name, _, _ in ic.FOLDS]
    else:
        fold_names = [x.strip() for x in args.folds.split(",") if x.strip()]
        bad = [f for f in fold_names if f not in {name for name, _, _ in ic.FOLDS}]
        if bad:
            raise SystemExit(f"unknown folds: {bad}")
    arms = list(DEFAULT_ARMS) if args.arms == "all" else [x.strip() for x in args.arms.split(",") if x.strip()]
    if args.no_fits and "tabpfn" in arms:
        arms.remove("tabpfn")

    manifest = {
        "run_id": out_dir.name,
        "status": "RUNNING",
        "command": " ".join(sys.argv),
        "git": git_state(),
        "environment": {
            "python": sys.version.split()[0], "platform": platform.platform(),
            "packages": package_versions(), "device": device_info(args.device),
        },
        "protocol": "docs/preregistration-individual-claims-q1.md",
        "config": {
            "horizon": ic.HORIZON, "context_cap": args.context_cap, "context_seed": ic.CONTEXT_SEED,
            "draws": args.draws, "draw_seed": ic.DRAW_SEED, "folds": fold_names, "arms": arms,
            "budget_cap_usd": args.budget_cap_usd, "gpu_rate_usd_hour": args.gpu_rate_usd_hour,
            "max_gpu_hours": args.max_gpu_hours,
        },
        "data": data_info,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")

    claim_parts: dict[str, dict] = {a: {} for a in arms if a in CLAIM_ARMS}
    cell_parts: dict[str, dict] = {a: {} for a in arms}
    fold_metrics: dict[str, dict] = {}
    timings: dict[str, dict] = {}
    context_meta: dict[str, dict] = {}
    route_meta: dict[str, dict] = {}
    stopped_reason = None

    for name in fold_names:
        fold_start = time.time()
        print(f'FOLD_START {name}', flush=True)
        if args.device == "cuda":
            elapsed = time.time() - start
            est_spend = elapsed * args.gpu_rate_usd_hour / 3600.0
            if est_spend >= args.budget_cap_usd or elapsed >= args.max_gpu_hours * 3600:
                stopped_reason = f"budget/time cap reached before fold {name}: elapsed={elapsed:.1f}s est=${est_spend:.3f}"
                break
        s = all_snaps[name]
        test, train = s["test"], s["train"]
        Xte, yte = ic.features_and_target(test)
        test_v = int(s["test_v"])
        fold_metrics[name] = {}
        timings[name] = {}

        # Prepare claim-level model predictions and draws for this fold.
        fold_claim_draws: dict[str, np.ndarray] = {}
        rng_base = ic.DRAW_SEED + sum(ord(c) for c in name)
        if "paid_to_date" in arms:
            t0 = time.time()
            ptr = ic.paid_to_date_predict(ic.features_and_target(train)[0], train)
            pte = ic.paid_to_date_predict(Xte, test)
            draws = ic.residual_draws(ptr, ic.features_and_target(train)[1], pte, args.draws,
                                      np.random.default_rng(rng_base + 1))
            fold_claim_draws["paid_to_date"] = draws
            timings[name]["paid_to_date"] = time.time() - t0
        if "exposure" in arms:
            t0 = time.time()
            ptr, pte = ic.per_exposure_predict(train, test)
            draws = ic.residual_draws(ptr, ic.features_and_target(train)[1], pte, args.draws,
                                      np.random.default_rng(rng_base + 2))
            fold_claim_draws["exposure"] = draws
            timings[name]["exposure"] = time.time() - t0
        if "glm" in arms:
            t0 = time.time()
            ptr, pte, info = ic.fit_glm_predict(train, test)
            draws = ic.residual_draws(ptr, ic.features_and_target(train)[1], pte, args.draws,
                                      np.random.default_rng(rng_base + 3))
            fold_claim_draws["glm"] = draws
            route_meta.setdefault("glm", info)
            timings[name]["glm"] = time.time() - t0
        if "tree" in arms:
            t0 = time.time()
            ptr, pte, info = ic.fit_tree_predict(train, test)
            draws = ic.residual_draws(ptr, ic.features_and_target(train)[1], pte, args.draws,
                                      np.random.default_rng(rng_base + 4))
            fold_claim_draws["tree"] = draws
            route_meta.setdefault("tree", info)
            timings[name]["tree"] = time.time() - t0
        if "tabpfn" in arms:
            t0 = time.time()
            context, cm = ic.stratified_context(train, args.context_cap, ic.CONTEXT_SEED)
            context_meta[name] = cm
            Xtr, ytr = ic.features_and_target(context)
            from tabpfn import TabPFNRegressor
            model = TabPFNRegressor(device=args.device,
                                    categorical_features_indices=ic.CATEGORICAL_INDICES)
            model.fit(Xtr, ytr)
            draws, info = arm.draws(model, Xte, args.draws,
                                    np.random.default_rng(rng_base + 5))
            if draws is None or draws.shape != (args.draws, len(Xte)):
                raise SystemExit(f"fold {name}: TabPFN draws unusable: {info}")
            rng_draw_route = {"method": info.get("method"), "quantile_route": info.get("quantile_route"),
                              "categorical_features_indices": ic.CATEGORICAL_INDICES,
                              "context": cm, "fit_wall_s": time.time() - t0}
            try:
                rng_draw_route["constructor_params"] = {
                    k: v for k, v in model.get_params().items()
                    if k in ("categorical_features_indices", "inference_config", "device")
                }
            except Exception:  # noqa: BLE001
                pass
            route_meta["tabpfn"] = rng_draw_route
            fold_claim_draws["tabpfn"] = draws
            timings[name]["tabpfn"] = time.time() - t0

        claim_rows_for_fold = {}
        for arm_name, draws in fold_claim_draws.items():
            rows = ic.row_metrics(draws, yte)
            rows = _fold_rows(rows, name, test["claim_num"].to_numpy(), {"v": test["v"].to_numpy()})
            claim_parts[arm_name].setdefault(name, rows)
            claim_rows_for_fold[arm_name] = rows
            fold_metrics[name].setdefault(arm_name, {})["claim"] = ic.summary_from_rows(rows)

        # Aggregate cell baseline computation once per fold if needed.
        tri_res = None
        if any(a in arms for a in TRIANGLE_ARMS):
            t0 = time.time()
            tri_res = ic.aggregate_triangle_draws(df, test_v, args.draws, ic.DRAW_SEED)
            timings[name]["triangle_baselines"] = time.time() - t0

        # Cell-level metrics: claim arms aggregated by summing independent claim draws.
        cells = sorted(test["cell"].unique())
        cell_keys = np.array([f"{int(v)}|{int(a)}" for v, a in cells], dtype=object)
        cell_acc = np.array([int(a) for _, a in cells], dtype=object)
        cell_y = np.array([test.loc[test["cell"] == c, "target_defl"].sum() for c in cells])
        for arm_name, draws in fold_claim_draws.items():
            cdraws, cy, keys = ic.cell_draws_from_claim_draws(draws, test)
            rows = ic.row_metrics(cdraws, cy)
            rows = _fold_rows(rows, name, cell_acc, {"v": np.array([test_v] * len(cy)),
                                                     "cell_key": np.asarray(keys, dtype=object)})
            cell_parts[arm_name].setdefault(name, rows)
            fold_metrics[name][arm_name]["cell"] = ic.summary_from_rows(rows)

        if tri_res is not None:
            cl_pt, mack_d, odp_d, ty, tkeys = ic.aggregate_triangle_cell_draws(tri_res, test_v, test)
            # Chain Ladder is point-only; its pre-declared predictive distribution is Mack's normal
            # around the Chain Ladder point (same point), while Mack and ODP carry their own draws.
            for arm_name, draws in [("triangle_cl", mack_d), ("triangle_mack", mack_d),
                                    ("triangle_odp", odp_d)]:
                if arm_name not in arms:
                    continue
                rows = ic.row_metrics(draws, cy)
                rows = _fold_rows(rows, name, cell_acc, {"v": np.array([test_v] * len(cy)),
                                                         "cell_key": np.asarray(tkeys, dtype=object)})
                cell_parts[arm_name].setdefault(name, rows)
                fold_metrics[name].setdefault(arm_name, {})["cell"] = ic.summary_from_rows(rows)
                if arm_name == "triangle_cl":
                    rows["pred_mean"] = np.nan  # keep point estimate separate below
                    rows["pred_mean"] = np.asarray(cl_pt, dtype=float)
                    fold_metrics[name][arm_name]["cell"]["cl_point"] = [
                        float(x) for x in cl_pt
                    ]
            if "triangle_cl" in arms:
                # record point-only CL summary using cell_y separately
                cl_summary = dict(fold_metrics[name]["triangle_cl"]["cell"])
                cl_summary["cl_point_abs_error"] = float(np.abs(cl_pt - cy).sum())
                fold_metrics[name]["triangle_cl"]["cell"] = cl_summary

        timings[name]["fold_total_s"] = time.time() - fold_start
        elapsed = time.time() - start
        fold_metrics[name]["_elapsed_s"] = elapsed
        fold_metrics[name]["_est_spend_usd"] = elapsed * args.gpu_rate_usd_hour / 3600.0
        (out_dir / "fold_metrics.json").write_text(json.dumps(fold_metrics, indent=2, default=str) + "\n")
        print(f'FOLD_DONE {name} elapsed={time.time()-start:.1f}s spend_est=${(time.time()-start)*args.gpu_rate_usd_hour/3600.0:.4f}', flush=True)

    # Pooled test metrics (exclude V from bars; report V separately as validation smoke).
    print("POOLING_START", flush=True)
    test_folds = [f for f in fold_names if f in ic.TEST_FOLD_NAMES]
    claim_eval = _evaluate_pooled(claim_parts, test_folds, "claim")
    print("CLAIM_EVAL_DONE", flush=True)
    cell_eval = _evaluate_pooled(cell_parts, test_folds, "cell")
    print("CELL_EVAL_DONE", flush=True)
    # Per-fold mean-error guard for TabPFN vs strongest claim comparator.
    fold_guard = {}
    stronger_claim = claim_eval.get("stronger_comparator")
    if "tabpfn" in claim_parts and stronger_claim and test_folds:
        for f in test_folds:
            if f not in claim_parts["tabpfn"] or f not in claim_parts[stronger_claim]:
                continue
            t = claim_parts["tabpfn"][f]
            b = claim_parts[stronger_claim][f]
            fold_guard[f] = {
                "pred_sum": float(np.sum(t["pred_mean"])),
                "actual_sum": float(np.sum(t["y"])),
                "comparator_pred_sum": float(np.sum(b["pred_mean"])),
            }
    bars = None
    verdict = "UNTESTED"
    decision = "No-go"
    if claim_eval.get("summaries") and cell_eval.get("summaries") and \
            "tabpfn" in claim_eval["summaries"] and "tabpfn" in cell_eval["summaries"] and \
            claim_eval.get("stronger_comparator") and cell_eval.get("stronger_comparator") and \
            len(test_folds) == len(ic.TEST_FOLD_NAMES):
        bars = ic.evaluate_bars(
            fold_metrics,
            claim_eval["summaries"]["tabpfn"],
            claim_eval["summaries"][claim_eval["stronger_comparator"]],
            cell_eval["summaries"]["tabpfn"],
            cell_eval["summaries"][cell_eval["stronger_comparator"]],
            fold_guard,
        )
        verdict = bars["verdict"]
        decision = bars["decision"]
    if stopped_reason:
        verdict = "UNTESTED"
        decision = "No-go"
    elapsed = time.time() - start
    artifact = {
        "run_id": out_dir.name,
        "status": "COMPLETE" if not stopped_reason and not args.no_fits else "PARTIAL",
        "verdict": verdict,
        "decision": decision,
        "stopped_reason": stopped_reason,
        "command": " ".join(sys.argv),
        "git": manifest["git"],
        "environment": manifest["environment"],
        "data": data_info,
        "config": manifest["config"],
        "folds_run": fold_names,
        "test_folds": test_folds,
        "validation_fold_metrics": fold_metrics.get("V", {}),
        "fold_metrics": fold_metrics,
        "claim": claim_eval,
        "aggregate_cells": cell_eval,
        "fold_guard": fold_guard,
        "bars": bars,
        "context_sampling": context_meta,
        "routes": route_meta,
        "timings": timings,
        "elapsed_s": elapsed,
        "cost": {
            "estimated_usd_in_script": elapsed * args.gpu_rate_usd_hour / 3600.0,
            "gpu_rate_usd_hour": args.gpu_rate_usd_hour,
            "budget_cap_usd": args.budget_cap_usd,
            "max_gpu_hours": args.max_gpu_hours,
            "note": "estimate excludes instance provisioning/model download; actual billed cost from provider.",
        },
    }
    manifest["status"] = artifact["status"]
    manifest["verdict"] = verdict
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    (out_dir / "artifact.json").write_text(json.dumps(artifact, indent=2, default=str) + "\n")
    _write_findings(out_dir, artifact)
    print(f"wrote {out_dir}", flush=True)
    print(f"status={artifact['status']} verdict={verdict} decision={decision} elapsed={elapsed:.1f}s", flush=True)
    if stopped_reason:
        print("STOPPED:", stopped_reason, flush=True)
    # Print compressed artifacts to stdout so the run can be retrieved from the container log.
    for name in ("artifact.json", "manifest.json"):
        payload = base64.b64encode(gzip.compress((out_dir / name).read_bytes())).decode()
        print(f"__{name.split('.')[0].upper()}_GZ_B64_START__", flush=True)
        for i in range(0, len(payload), 400):
            print(payload[i:i+400], flush=True)
        print(f"__{name.split('.')[0].upper()}_GZ_B64_END__", flush=True)
    print("__FINDINGS_START__", flush=True)
    print((out_dir / "FINDINGS.md").read_text(), flush=True)
    print("__FINDINGS_END__", flush=True)
    print("__ARTIFACT_PRINTED__", flush=True)
    return 0


if __name__ == "__main__":
    _rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_rc)
