"""E2b / #10: the fleet as context — guarded cross-triangle context for the direct delta arm.

Point-estimate runner on the frozen 464-unit cohort. For each unit it fits seven arms: the direct arm
(`none`), the same-LOB and random context arms (T's own rows plus up to 256 context transitions from other
`clrd` triangles, clamped by R1/R2), the two R3 context-only nulls, and the two R4 shuffled-context-target
placebos. Model pin: TabPFN-3.5 `tabpfn==9.0.0`, local open weights, default inference configuration; no
API tokens. Point reserves only (no draws).

    .venv/bin/python scripts/fleet_context.py --device cuda --workers 8
    .venv/bin/python scripts/fleet_context.py --validate-only
"""
from __future__ import annotations

import argparse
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
        out = subprocess.run(
            ["git", "-C", str(_HERE), "rev-parse", "--show-toplevel"],
            capture_output=True, text=True, check=True,
        )
        return pathlib.Path(out.stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        return _HERE.parent


_ROOT = checkout_root()
sys.path.insert(0, str(_ROOT / "src"))
sys.path.insert(0, str(_ROOT / "scripts"))

from tabpfn_reserving import arm, fleet_context as fc  # noqa: E402
from tabpfn_reserving.cluster import (  # noqa: E402
    COHORT_BAR,
    DEFAULT_RESAMPLES,
    DEFAULT_SEED,
    EXPECTED_POINT_ESTIMATES,
    CohortError,
    ReproductionError,
    canonical_cohort_sha256_16,
    load_jsonl,
    reproduce_point_estimates,
    sha256_16,
    validate_cohort,
)
from tabpfn_reserving.triangle import Triangle, direct_training_rows, factor_reserve, target_ages  # noqa: E402

COLUMN = "IncurLoss"
EXPECTED_COVERAGE_SHA16 = "48ced99e64455752"
EXPECTED_FLEET_SHA16 = "1804170a0e968ed0"
EXPECTED_POOL_TRIANGLES = 639


def git_state() -> dict:
    def run(*args: str) -> str:
        try:
            return subprocess.run(
                ["git", *args], cwd=_ROOT, capture_output=True, text=True, check=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""
    return {
        "revision": run("rev-parse", "HEAD"),
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(run("status", "--porcelain")),
    }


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
        "device": device, "torch": torch.__version__,
        "torch_cuda": getattr(torch.version, "cuda", None),
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_names": [],
    }
    if info["cuda_available"]:
        info["gpu_names"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return info


def _require_device(device: str) -> str | None:
    if device == "cpu":
        return None
    if device != "cuda":
        return f"unknown device {device!r}"
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        return f"PyTorch is not importable: {type(exc).__name__}: {exc}"
    if not torch.cuda.is_available():
        return "torch.cuda.is_available() is False"
    try:
        a = torch.ones((8, 8), device="cuda")
        float((a @ a).sum())
    except Exception as exc:  # noqa: BLE001
        return f"CUDA kernel test failed: {type(exc).__name__}: {exc}"
    return None


def _preflight(coverage_path, fleet_path):
    cov_sha = sha256_16(coverage_path)
    fleet_sha = sha256_16(fleet_path)
    if cov_sha != EXPECTED_COVERAGE_SHA16:
        raise fc.FleetContextError(f"coverage sha256_16 {cov_sha} != {EXPECTED_COVERAGE_SHA16}")
    if fleet_sha != EXPECTED_FLEET_SHA16:
        raise fc.FleetContextError(f"fleet sha256_16 {fleet_sha} != {EXPECTED_FLEET_SHA16}")
    rows = load_jsonl(coverage_path)
    fleet_rows = load_jsonl(fleet_path)
    cohort = validate_cohort(rows, fleet_rows, expected=COHORT_BAR)
    reproduction = reproduce_point_estimates(rows, fleet_rows, expected=EXPECTED_POINT_ESTIMATES)
    inputs = {
        "coverage": {"path": str(coverage_path), "sha256_16": cov_sha},
        "fleet": {"path": str(fleet_path), "sha256_16": fleet_sha},
        "cohort_canonical_sha256_16": canonical_cohort_sha256_16(rows),
    }
    return rows, cohort, reproduction, inputs


def _load_unit_triangle(sample, row) -> Triangle:
    label = str(row["triangle"])
    idx = int(label.rsplit("#", 1)[1])
    tri = Triangle.load(sample.iloc[idx], column=COLUMN).trim()
    if tri.n != int(row["n"]):
        raise ReproductionError(f"{row['unit']}: loaded n={tri.n} != frozen {row['n']}")
    anchor = int(row["anchor"])
    actual = tri.actual_future(anchor)
    if not np.isclose(actual, float(row["actual"]), rtol=1e-9, atol=1e-9):
        raise ReproductionError(f"{row['unit']}: actual {actual} != frozen {row['actual']}")
    ga = tri.global_factors(tri.known(anchor))
    cl_reserve = factor_reserve(tri, anchor, ga, targets=target_ages(tri.n, "backtest"))
    if not np.isclose(cl_reserve, float(row["chainladder"]), rtol=1e-9, atol=1e-9):
        raise ReproductionError(f"{row['unit']}: CL reserve {cl_reserve} != frozen {row['chainladder']}")
    return tri


def _abc_replication(device: str) -> dict:
    """Mandatory `abc` direct replication cell: fit direct delta arm at production anchor and check reserve."""
    tri = Triangle.load("abc").trim()
    anchor = tri.n - 1
    X, y = direct_training_rows(tri, list(range(2, tri.n - 1)), target="delta")
    model = arm.make_model("local", device=device)
    model.fit(X, y)
    out = arm.reserve_direct(model, tri, anchor, 0, np.random.default_rng(0), target="delta")
    reserve = float(out["reserve"])
    rel_diff = abs(reserve - fc.MANDATORY_ABC_RESERVE) / fc.MANDATORY_ABC_RESERVE
    return {
        "triangle": "abc", "anchor": int(anchor), "n_train_rows": int(len(y)),
        "reserve": reserve, "rounded": int(round(reserve)),
        "expected_reserve": fc.MANDATORY_ABC_RESERVE,
        "expected_rounded": fc.MANDATORY_ABC_ROUNDED,
        "relative_difference": float(rel_diff),
        "relative_tolerance": float(fc.ABC_REL_TOLERANCE),
        "passed": bool(rel_diff <= fc.ABC_REL_TOLERANCE),
    }


def _unit_record(sample, pool: fc.ContextPool, row: dict, device: str) -> dict:
    unit = str(row["unit"])
    try:
        tri = _load_unit_triangle(sample, row)
        rec = fc.unit_record(
            tri, row=row, pool=pool,
            model_factory=lambda: arm.make_model("local", device=device), device=device,
        )
    except Exception as exc:  # noqa: BLE001
        return {"unit": unit, "triangle": row["triangle"], "n": int(row["n"]),
                "anchor": int(row["anchor"]), "horizon": int(row["horizon"]),
                "actual": float(row["actual"]), "chainladder": float(row["chainladder"]),
                "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
    return rec


def _read_records(path: pathlib.Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except Exception:  # noqa: BLE001
            continue
    return out


def _merge_parts(units_path: pathlib.Path, rows) -> list[dict]:
    order = {r["unit"]: i for i, r in enumerate(rows)}
    by_unit = {}
    for path in [units_path, *sorted(units_path.parent.glob("units.part-*.jsonl"))]:
        for rec in _read_records(path):
            unit = rec.get("unit")
            if unit is not None and unit not in by_unit:
                by_unit[unit] = rec
    ordered = sorted(by_unit.values(), key=lambda r: order.get(r.get("unit"), len(order)))
    if ordered or units_path.exists():
        units_path.write_text("".join(json.dumps(r) + "\n" for r in ordered))
    for part in sorted(units_path.parent.glob("units.part-*.jsonl")):
        part.unlink(missing_ok=True)
    return ordered


def _worker_main(rows, args, out_dir: pathlib.Path) -> int:
    wi, wc = int(args.worker_index), int(args.worker_count)
    if wc <= 0 or not (0 <= wi < wc):
        print(f"REFUSED: bad worker shard {wi}/{wc}", flush=True)
        return 2
    reason = _require_device(args.device)
    if reason:
        print(f"REFUSED: device {args.device!r} unusable: {reason}", flush=True)
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)
    part_path = out_dir / f"units.part-{wi:02d}.jsonl"
    done = {r.get("unit") for p in (out_dir / "units.jsonl", part_path) for r in _read_records(p)}
    import chainladder as cl
    sample = cl.load_sample("clrd")
    pool = fc.ContextPool(sample, column=COLUMN)
    assigned = [(i, r) for i, r in enumerate(rows) if i % wc == wi]
    t0 = time.time()
    n_new = 0
    with part_path.open("a") as fh:
        for _, row in assigned:
            unit = str(row["unit"])
            if unit in done:
                continue
            rec = _unit_record(sample, pool, row, args.device)
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            if "error" in rec:
                print(f"  worker {wi}: unit failed {unit}: {rec['error']}", flush=True)
                continue
            n_new += 1
            if n_new % 10 == 0:
                print(f"  worker {wi}: {n_new} new | {(time.time()-t0)/60:.1f} min | "
                      f"{str(row['triangle'])[:36]} k={int(row['anchor'])}", flush=True)
    print(f"worker {wi}/{wc}: wrote {n_new} new units in {(time.time()-t0)/60:.1f} min", flush=True)
    return 0


def _fmt_pct_ci(entry):
    return (f"{entry['estimate_pct']:.1f}% [{entry['cluster_ci95_pct'][0]:.2f}, "
            f"{entry['cluster_ci95_pct'][1]:.2f}]")


def _findings(artifact: dict, out_dir: pathlib.Path) -> str:
    m = artifact["metrics"]
    v = artifact["verdict_detail"]
    arms = m["arms"]
    c = m["contrasts"]
    fid = m["harness_fidelity"]
    arm_lines = []
    for a in fc.ARMS:
        s = arms[a]
        arm_lines.append(
            f"| {a} | {s['closer_rate']['estimate_pct']:.1f}% "
            f"[{s['closer_rate']['cluster_ci95_pct'][0]:.2f}, {s['closer_rate']['cluster_ci95_pct'][1]:.2f}] | "
            f"{s['median_abs_error_pct']:.1f}% | {s['mean_abs_error_pct']:.1f}% |"
        )
    horizon_lines = []
    for h, hb in m["horizon_breakdown"].items():
        row = [str(h), str(hb["n_units"])]
        for a in ("none", "same_lob", "random"):
            row.append(f"{hb['arms'][a]['closer_rate_pct']:.1f}% / {hb['arms'][a]['median_abs_error_pct']:.1f}%")
        horizon_lines.append("| " + " | ".join(row) + " |")
    bar_lines = [f"| {k} | {val} |" for k, val in v["bar_checks"].items()]
    fals_lines = [f"| {k} | {val} |" for k, val in v["falsifier_checks"].items()]
    decision_text = {
        "Go": "cross-triangle context makes the Chain-Ladder deviation learnable; next step is a new ticket (distribution routes remain closed)",
        "No-go": "fleet-as-context route is closed without re-tuning; the negative becomes definitive",
        "Inconclusive": "power-boundary/mixed result; report intervals and do not re-tune",
    }.get(v["decision"], v["decision"])
    p = c["closer_same_lob_minus_none"]
    rnd = c["closer_random_minus_none"]
    med = c["median_error_same_lob_minus_none"]
    sh = c["closer_same_lob_minus_shuffled"]
    return f"""# E2b / #10 — the fleet as context — **{v['verdict']}**

## Registered result

| endpoint | value |
|---|---|
| primary: `same_lob` closer-than-CL gain over `none` | **{p['estimate_pp']:+.2f}pp** (cluster 95% CI [{p['cluster_ci95_pp'][0]:+.2f}, {p['cluster_ci95_pp'][1]:+.2f}]) |
| secondary: `random` closer-than-CL gain over `none` | {rnd['estimate_pp']:+.2f}pp (cluster 95% CI [{rnd['cluster_ci95_pp'][0]:+.2f}, {rnd['cluster_ci95_pp'][1]:+.2f}]) |
| `same_lob` median absolute error minus `none` | **{med['estimate_median_pp']:+.2f}pp** (cluster 95% CI [{med['cluster_ci95_pp'][0]:+.2f}, {med['cluster_ci95_pp'][1]:+.2f}]) |
| `same_lob` mean abs error vs Chain Ladder | {arms['same_lob']['mean_abs_error_pct']:.1f}% vs {m['chainladder_mean_abs_error_pct']:.1f}% |
| `same_lob` primary gain over shuffled placebo | {sh['estimate_pp']:+.2f}pp (cluster 95% CI [{sh['cluster_ci95_pp'][0]:+.2f}, {sh['cluster_ci95_pp'][1]:+.2f}]) |
| R3 guard broken | **{m['guard']['guard_broken']}** (null same_lob beats self={m['guard']['null_same_lob_beats_self']}, null random beats self={m['guard']['null_random_beats_self']}) |
| harness fidelity gate | **{fid['passed']}** (observed {fid['observed_closer_rate_pct']}% / {fid['observed_median_abs_error_pct']:.1f}% vs recorded {fid['recorded_closer_rate_pct']}% / {fid['recorded_median_abs_error_pct']:.1f}%) |
| `abc` replication cell | **{artifact['abc_replication']['passed']}** ({artifact['abc_replication']['reserve']:,.2f} vs expected {artifact['abc_replication']['expected_reserve']:,.2f}; rel diff {artifact['abc_replication']['relative_difference']:.4%}, tolerance {artifact['abc_replication']['relative_tolerance']:.1%}) |
| falsifier hit | **{v['falsifier_hit']}** |
| verdict / decision | **{v['verdict']}** / **{v['decision']}** — {decision_text} |

## Arms on the 464 frozen units (point reserves; no draws)

| arm | closer-than-CL rate (cluster 95% CI) | median abs error | mean abs error |
|---|---|---|---|
{chr(10).join(arm_lines)}

## Horizon breakdown (closer rate / median abs error)

| horizon | n | none | same_lob | random |
|---|---|---|---|---|
{chr(10).join(horizon_lines)}

## Bar checks

| condition | met |
|---|---|
{chr(10).join(bar_lines)}

## Falsifier checks

| condition | hit |
|---|---|
{chr(10).join(fals_lines)}

## Context audit (R1–R5)

- Units: {m['n_units']} in {m['n_clusters']} triangles; all seven arms present on every unit.
- Context sample cap: {fc.CONTEXT_CAP} rows per fit; deterministic per-unit seed from sha256(unit).
- R5 all passed: {artifact['context_audit']['r5_all_ok']}; R1 exclusions recorded per unit; context target valuation years ≤ T anchor years.
- Same-LOB / random pool row counts (min/median/max): {artifact['context_audit']['pool_same_lob']} / {artifact['context_audit']['pool_random']}.
- Same-LOB / random used rows (min/median/max): {artifact['context_audit']['used_same_lob']} / {artifact['context_audit']['used_random']}.

## Run record

| field | value |
|---|---|
| command | `{artifact['command']}` |
| revision | `{artifact['git']['revision']}` (branch `{artifact['git']['branch']}`, dirty={str(artifact['git']['dirty']).lower()}) |
| environment | Python {artifact['environment']['python']}; `tabpfn=={artifact['environment']['packages'].get('tabpfn')}`, `chainladder=={artifact['environment']['packages'].get('chainladder')}`, `numpy=={artifact['environment']['packages'].get('numpy')}`, `torch=={artifact['environment']['packages'].get('torch')}`; device={artifact['environment']['device']}; workers={artifact['design']['workers']} |
| artifact | `artifact.json` |
| manifest | `manifest.json` |
| units | {m['n_units']} paired units in {m['n_clusters']} triangles; context cap {fc.CONTEXT_CAP}; draws=0 (point arm only) |
"""


def _write_record(out_dir: pathlib.Path, *, status: str, command: str, git: dict, env: dict,
                  cohort: dict, reproduction: dict, inputs: dict, args, design: dict,
                  artifact: dict | None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = out_dir / "artifact.json"
    rel_out = out_dir.relative_to(_ROOT) if out_dir.is_relative_to(_ROOT) else out_dir
    registered = f".venv/bin/python scripts/fleet_context.py --out-dir {rel_out}"
    if artifact is None:
        artifact = {
            "issue": 10, "status": "UNTESTED", "verdict": "UNTESTED", "decision": "Untested",
            "command": command, "registered_run_command": registered, "git": git, "environment": env,
            "inputs": inputs, "cohort": cohort, "reproduction": reproduction, "design": design,
            "result": None,
        }
    artifact_path.write_text(json.dumps(artifact, indent=2) + "\n")
    manifest = {
        "run_id": out_dir.name, "issue": 10, "status": status,
        "verdict": artifact.get("verdict"), "decision": artifact.get("decision"),
        "command": command, "registered_run_command": registered, "git": git,
        "environment": env, "inputs": inputs,
        "artifact": {"path": str(artifact_path.relative_to(_ROOT)) if artifact_path.is_relative_to(_ROOT) else str(artifact_path),
                     "sha256_16": sha256_16(artifact_path)},
        "context_cap": fc.CONTEXT_CAP, "bootstrap_seed": args.seed, "bootstrap_resamples": args.resamples,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coverage", type=pathlib.Path, default=pathlib.Path("results/fleet/coverage.jsonl"))
    ap.add_argument("--fleet", type=pathlib.Path, default=pathlib.Path("results/fleet/clrd-IncurLoss.jsonl"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=None)
    ap.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--worker-index", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--worker-count", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--validate-only", action="store_true")
    args = ap.parse_args()
    if args.workers < 1:
        ap.error("--workers must be >= 1")
    started = time.time()
    lines: list[str] = []

    def say(msg: str = "") -> None:
        print(msg, flush=True)
        lines.append(msg)

    git = git_state()
    env = {
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": package_versions(), "device": args.device, "workers": int(args.workers),
        "context_cap": fc.CONTEXT_CAP, "draws": 0,
    }
    if args.device == "cuda":
        env["gpu"] = device_info("cuda")
    command = ".venv/bin/python scripts/fleet_context.py" + (
        " " + " ".join(sys.argv[1:]) if len(sys.argv) > 1 else ""
    )
    try:
        rows, cohort, reproduction, inputs = _preflight(args.coverage, args.fleet)
    except (CohortError, ReproductionError, fc.FleetContextError, ValueError) as exc:
        say(f"REFUSED: {exc}")
        return 2
    say(f"cohort: {cohort['n_units']} units in {cohort['n_triangles']} triangles "
        f"(sizes {cohort['cluster_sizes']}), canonical hash {cohort['cohort_sha256_16']}")
    say(f"point estimates reproduce: {reproduction['matched']}")
    reason = _require_device(args.device)
    if reason:
        say(f"REFUSED: device {args.device!r} unusable: {reason}")
        return 2
    if args.worker_index is None:
        import chainladder as cl
        sample = cl.load_sample("clrd")
        pool = fc.ContextPool(sample, column=COLUMN)
        if pool.n_triangles != EXPECTED_POOL_TRIANGLES:
            say(f"REFUSED: context pool has {pool.n_triangles} usable triangles, expected {EXPECTED_POOL_TRIANGLES}")
            return 2
        say(f"context pool: {pool.n_triangles} usable clrd triangles; {len(set(pool._lob_by_index.values()))} LOBs")
    else:
        # Workers only need cohort validation; the full record was validated by the coordinator.
        say(f"worker {args.worker_index}/{args.worker_count}: starting")
        out_dir = args.out_dir or pathlib.Path(".")
        if not out_dir.is_absolute():
            out_dir = _ROOT / out_dir
        return _worker_main(rows, args, out_dir)
    if args.validate_only:
        say("validate-only: frozen cohort, point estimates and context pool validate; no model fitted")
        return 0
    design = {
        "model": f"arm.make_model('local', device='{args.device}') = TabPFNRegressor(device='{args.device}'); target='delta'; point reserve only (draws=0)",
        "column": COLUMN, "anchors": "frozen cohort anchors (last three diagonals held out)",
        "context_cap": fc.CONTEXT_CAP, "context_pool": "all 639 usable trimmed clrd IncurLoss triangles",
        "leakage_rules": "R1 exclude T own clrd container; R2 context target valuation year <= T anchor year; R3 context-only null; R4 shuffled context targets; R5 date/observability assertion",
        "arms": list(fc.ARMS), "bar_closer_gain_pp": fc.BAR_CLOSER_GAIN_PP,
        "recorded_closer_rate_pct": fc.RECORDED_CLOSER_RATE_PCT,
        "recorded_median_abs_error_pct": fc.RECORDED_MEDIAN_ABS_ERROR_PCT,
        "mandatory_abc_reserve": fc.MANDATORY_ABC_RESERVE,
        "workers": int(args.workers),
        "bootstrap_seed": int(args.seed), "bootstrap_resamples": int(args.resamples),
    }
    abc = _abc_replication(args.device)
    say(f"abc replication gate: reserve={abc['reserve']:.6f} rounded={abc['rounded']} "
        f"expected={abc['expected_reserve']:.6f} rel_diff={abc['relative_difference']:.6%} "
        f"tol={abc['relative_tolerance']:.3%} passed={abc['passed']}")
    if not abc["passed"]:
        say("REFUSED: mandatory abc replication cell did not match the recorded direct reserve")
        return 2
    run_id = time.strftime("%Y%m%d-%H%M%S") + "_fleet-context"
    out_dir = args.out_dir or (_ROOT / "results" / "runs" / run_id)
    if not out_dir.is_absolute():
        out_dir = _ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    units_path = out_dir / "units.jsonl"
    lock_path = out_dir / "units.lock"
    if lock_path.exists():
        pid = lock_path.read_text().strip()
        try:
            os.kill(int(pid), 0)
            say(f"REFUSED: another writer holds {lock_path} (pid {pid})")
            return 1
        except (ProcessLookupError, ValueError):
            pass
    lock_path.write_text(str(os.getpid()))
    _merge_parts(units_path, rows)
    done = {r["unit"] for r in _read_records(units_path) if "unit" in r}
    say(f"units already on disk: {len(done)}; device={args.device}; workers={args.workers}")
    t0 = time.time()
    parallel_rc = 0
    try:
        remaining = sum(1 for r in rows if r["unit"] not in done)
        if remaining and args.workers > 1:
            say(f"parallel: {args.workers} workers for {remaining} remaining units")
            worker_env = os.environ.copy()
            for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                worker_env.setdefault(var, "1")
            base_cmd = [
                sys.executable, str(pathlib.Path(__file__).resolve()),
                "--coverage", str(args.coverage.resolve()), "--fleet", str(args.fleet.resolve()),
                "--out-dir", str(out_dir), "--resamples", str(args.resamples), "--seed", str(args.seed),
                "--device", args.device, "--worker-count", str(args.workers),
            ]
            procs = []
            for i in range(args.workers):
                log_path = out_dir / f"worker-{i:02d}.log"
                log_fh = log_path.open("w")
                proc = subprocess.Popen(base_cmd + ["--worker-index", str(i)], stdout=log_fh,
                                        stderr=subprocess.STDOUT, env=worker_env)
                procs.append((i, proc, log_fh, log_path))
            last_progress = time.time()
            try:
                while any(p.poll() is None for _, p, _, _ in procs):
                    time.sleep(5)
                    now = time.time()
                    if now - last_progress >= 30:
                        counts = [len(_read_records(out_dir / f"units.part-{i:02d}.jsonl"))
                                  for i in range(args.workers)]
                        print(f"  progress: {sum(counts)} new / {remaining} assigned | per-worker {counts} | "
                              f"{(now-t0)/60:.1f} min", flush=True)
                        last_progress = now
            except KeyboardInterrupt:
                for _, proc, _, _ in procs:
                    proc.terminate()
                raise
            finally:
                for _, _, fh, _ in procs:
                    fh.close()
            rcs = [proc.wait() for _, proc, _, _ in procs]
            for i, (_, _, _, lp) in enumerate(procs):
                say(f"  worker {i:02d} rc={int(rcs[i])} log={lp.name}")
            merged = _merge_parts(units_path, rows)
            say(f"merged {len(merged)} unit records in {(time.time()-t0)/60:.1f} min")
            if any(rc != 0 for rc in rcs):
                parallel_rc = 1
        elif remaining:
            import chainladder as cl
            sample = cl.load_sample("clrd")
            pool = fc.ContextPool(sample, column=COLUMN)
            with units_path.open("a") as fh:
                for row in rows:
                    if row["unit"] in done:
                        continue
                    rec = _unit_record(sample, pool, row, args.device)
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
                    if "error" in rec:
                        say(f"  unit failed: {row['unit']}: {rec['error']}")
                    elif sum(1 for _ in units_path.open()) % 10 == 0:
                        say(f"  {sum(1 for _ in units_path.open())} units | {(time.time()-t0)/60:.1f} min")
        else:
            say("no new units to fit")
    finally:
        lock_path.unlink(missing_ok=True)
    if parallel_rc:
        say("REFUSED: at least one worker failed; partial units kept for resume")
        (out_dir / "run.log").write_text("\n".join(lines) + "\n")
        return 1
    records = _read_records(units_path)
    say(f"wrote {len(records)} unit records in {(time.time()-t0)/60:.1f} min")
    if len(records) != fc.EXPECTED_UNITS:
        say(f"REFUSED: {len(records)} unit records on disk, expected {fc.EXPECTED_UNITS}")
        return 2
    bad = [r for r in records if "error" in r]
    if bad:
        say(f"REFUSED: {len(bad)} unit(s) recorded errors; first: {bad[0]['unit']}: {bad[0]['error']}")
        return 2
    # Arm-level errors also refuse the verdict.
    arm_errors = []
    for r in records:
        for a in fc.ARMS:
            if "error" in (r.get("arms", {}).get(a) or {}):
                arm_errors.append((r["unit"], a, r["arms"][a]["error"]))
    if arm_errors:
        say(f"REFUSED: {len(arm_errors)} arm errors; first: {arm_errors[0]}")
        return 2
    try:
        metrics = fc.metrics_from_records(records, resamples=args.resamples, seed=args.seed)
    except (fc.FleetContextError, ValueError) as exc:
        say(f"REFUSED: {exc}")
        return 2
    say(f"harness fidelity: {metrics['harness_fidelity']}")
    if not metrics["harness_fidelity"]["passed"]:
        say("REFUSED: in-run none arm did not reproduce recorded direct harness fidelity")
        (out_dir / "run.log").write_text("\n".join(lines) + "\n")
        return 2
    verdict = fc.decide_verdict(metrics)
    pool_stats = {
        "pool_same_lob": {"min": int(min(r["context"]["pool_same_lob_rows"] for r in records)),
                          "median": float(np.median([r["context"]["pool_same_lob_rows"] for r in records])),
                          "max": int(max(r["context"]["pool_same_lob_rows"] for r in records))},
        "pool_random": {"min": int(min(r["context"]["pool_random_rows"] for r in records)),
                        "median": float(np.median([r["context"]["pool_random_rows"] for r in records])),
                        "max": int(max(r["context"]["pool_random_rows"] for r in records))},
        "used_same_lob": {"min": int(min(r["context"]["used_same_lob_rows"] for r in records)),
                          "median": float(np.median([r["context"]["used_same_lob_rows"] for r in records])),
                          "max": int(max(r["context"]["used_same_lob_rows"] for r in records))},
        "used_random": {"min": int(min(r["context"]["used_random_rows"] for r in records)),
                        "median": float(np.median([r["context"]["used_random_rows"] for r in records])),
                        "max": int(max(r["context"]["used_random_rows"] for r in records))},
        "r5_all_ok": bool(all(r["context"]["r5_ok"] for r in records)),
    }
    artifact = {
        "issue": 10, "status": "RUN", "verdict": verdict["verdict"], "decision": verdict["decision"],
        "command": command, "git": git, "environment": env, "inputs": inputs, "cohort": cohort,
        "reproduction": reproduction, "design": design, "abc_replication": abc,
        "context_audit": pool_stats, "metrics": metrics, "verdict_detail": verdict,
        "seconds": time.time() - started,
    }
    findings = _findings(artifact, out_dir)
    import hashlib
    artifact["findings_sha256_16"] = hashlib.sha256(findings.encode()).hexdigest()[:16]
    _write_record(out_dir, status="COMPLETE", command=command, git=git, env=env, cohort=cohort,
                  reproduction=reproduction, inputs=inputs, args=args, design=design, artifact=artifact)
    (out_dir / "FINDINGS.md").write_text(findings)
    say("")
    say(f"primary closer gain same_lob-none: {verdict['primary_closer_gain_pp']:+.2f}pp "
        f"(CI {verdict['primary_closer_gain_ci95_pp']})")
    say(f"falsifier hit: {verdict['falsifier_hit']}; verdict: {verdict['verdict']} / {verdict['decision']}")
    say(f"wrote {out_dir / 'FINDINGS.md'}, artifact.json, manifest.json, units.jsonl")
    (out_dir / "run.log").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
