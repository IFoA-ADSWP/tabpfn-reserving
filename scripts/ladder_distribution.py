"""H2 / R3 (#38): a threshold-ladder distribution rebuilt from the survival curve.

Nine binary `TabPFNClassifier` rungs are placed on the direct delta target's standardised scale
(`mean(y_train) + z_k * sd(y_train)` for CDF levels 0.01..0.99). Each query row's survival curve is turned
into a CDF over the rungs, sampled by inverse CDF, and combined across origins with the direct delta arm's
arithmetic. The paired baseline is the recorded bar-bins `TabPFNRegressor` route refitted on the same units,
same anchors, 300 draws and seed 0.

The script refuses (exit 2) before any model fit if the frozen 464-unit cohort or its recorded point
estimates do not reproduce, reusing `tabpfn_reserving.cluster`. Triangle access is lazy: one triangle is
loaded at a time from `clrd` and released, so the 2 GB sandbox does not hold all 257 triangles.

    .venv/bin/python scripts/ladder_distribution.py                  # 464-unit run (resumable)
    .venv/bin/python scripts/ladder_distribution.py --validate-only  # cohort/reproduction gate only
    .venv/bin/python scripts/ladder_distribution.py --register-only  # write UNTESTED run record, no fits
"""
from __future__ import annotations

import argparse
import gc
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

from tabpfn_reserving import arm, ladder  # noqa: E402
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
from tabpfn_reserving.triangle import (  # noqa: E402
    Triangle,
    direct_training_rows,
    factor_reserve,
    target_ages,
)

COLUMN = "IncurLoss"
DEFAULT_DRAWS = 300
DEFAULT_DRAW_SEED = 0
EXPECTED_UNITS = ladder.EXPECTED_UNITS
MIN_TRAIN_ROWS = ladder.MIN_TRAIN_ROWS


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
    names = ("tabpfn", "chainladder", "numpy", "pandas", "scikit-learn", "matplotlib", "torch")
    versions = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def device_info(device: str) -> dict:
    """Record the actual compute device and GPU(s) used, without inventing values."""
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        return {"device": device, "error": f"{type(exc).__name__}: {exc}"}
    info: dict = {
        "device": device,
        "torch": torch.__version__,
        "torch_cuda": getattr(torch.version, "cuda", None),
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_names": [],
    }
    if info["cuda_available"]:
        info["gpu_names"] = [
            torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
        ]
    return info


def _require_device(device: str) -> str | None:
    """Return a refusal reason if the requested local device is not actually usable."""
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


def _preflight_units(coverage_rows, fleet_rows):
    """Validate the frozen cohort and reproduce every recorded point estimate before any fit."""
    cohort = validate_cohort(coverage_rows, fleet_rows, expected=COHORT_BAR)
    reproduction = reproduce_point_estimates(
        coverage_rows, fleet_rows, expected=EXPECTED_POINT_ESTIMATES
    )
    fleet_by_unit = {row["unit"]: row for row in fleet_rows}
    checks = []
    for row in coverage_rows:
        other = fleet_by_unit[row["unit"]]
        checks.append({
            "unit": row["unit"],
            "triangle": row["triangle"],
            "anchor": int(row["anchor"]),
            "n": int(row["n"]),
            "actual": float(row["actual"]),
            "chainladder": float(other["chainladder"]),
            "direct_recorded": float(other["direct"]),
        })
    return cohort, reproduction, checks


def _verify_triangle(tri: Triangle, row) -> Triangle:
    if tri.n != int(row["n"]):
        raise ReproductionError(
            f"unit {row['unit']!r}: loaded triangle has n={tri.n}, frozen cohort has n={row['n']}"
        )
    anchor = int(row["anchor"])
    actual = tri.actual_future(anchor)
    if not np.isclose(actual, float(row["actual"]), rtol=1e-9, atol=1e-9):
        raise ReproductionError(
            f"unit {row['unit']!r}: actual future {actual} != recorded {row['actual']}"
        )
    ga = tri.global_factors(tri.known(anchor))
    cl_reserve = factor_reserve(tri, anchor, ga, targets=target_ages(tri.n, "backtest"))
    if not np.isclose(cl_reserve, float(row["chainladder"]), rtol=1e-9, atol=1e-9):
        raise ReproductionError(
            f"unit {row['unit']!r}: Chain Ladder reserve {cl_reserve} != recorded "
            f"{row['chainladder']}"
        )
    return tri


def _load_unit_triangle(sample, row) -> Triangle:
    """Load and verify one frozen unit's triangle from an already-loaded clrd sample."""
    label = str(row["triangle"])
    idx = int(label.rsplit("#", 1)[1])
    tri = Triangle.load(sample.iloc[idx], column=COLUMN).trim()
    tri.name = label
    return _verify_triangle(tri, row)


def _preflight_triangles(coverage_rows, sample=None) -> None:
    """Verify every frozen unit's loaded observables, one triangle at a time (never cached)."""
    if sample is None:
        import chainladder as cl
        sample = cl.load_sample("clrd")
    for row in coverage_rows:
        tri = _load_unit_triangle(sample, row)
        del tri


def _empty_cache_if_cuda(device: str) -> None:
    if device == "cuda":
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass


def _fit_unit(tri: Triangle, anchor: int, draws: int, draw_seed: int,
              device: str = "cpu") -> dict:
    tgt = target_ages(tri.n, "backtest")
    train = list(range(2, max(3, anchor)))
    actual = tri.actual_future(anchor)
    if not np.isfinite(actual):
        raise ValueError(f"{tri.name!r} at anchor {anchor}: actual future is not finite")

    X, y = direct_training_rows(tri, train, target="delta", known_until=anchor)
    if len(y) < MIN_TRAIN_ROWS:
        raise ValueError(f"too few training rows for the direct ladder ({len(y)})")

    model = arm.make_model("local", device=device)
    model.fit(X, y)
    bar_out = arm.reserve_direct(
        model, tri, anchor, draws, np.random.default_rng(draw_seed),
        target="delta", targets=tgt,
    )
    bar_samples = bar_out["samples"]
    if bar_samples is None or not np.isfinite(bar_samples).all():
        raise RuntimeError("bar-bins baseline produced no usable draws")
    baseline = ladder.score_reserve_samples(bar_samples, actual)
    baseline.update({
        "point": float(bar_out["reserve"]),
        "distribution_route": str(bar_out.get("distribution_route", "none")),
        "draws_method": str(bar_out.get("draws_method", "none")),
    })
    # Release the regressor's built model before the nine classifiers: under the 2 GB sandbox limit,
    # holding both model stacks at once was killed (exit 137) on a single unit.
    del model
    gc.collect()
    _empty_cache_if_cuda(device)

    ladder_out = ladder.ladder_reserve_direct(
        tri, anchor, draws, np.random.default_rng(draw_seed),
        train_anchors=train, targets=tgt,
        classifier_factory=lambda: ladder.make_classifier(device),
    )
    ladder_samples = ladder_out["samples"]
    if ladder_samples is None or not np.isfinite(ladder_samples).all():
        raise RuntimeError("threshold ladder produced no usable draws")
    ladder_stats = ladder.score_reserve_samples(ladder_samples, actual)
    ladder_stats.update({
        "point": float(ladder_out["reserve"]),
        "distribution_route": str(ladder_out.get("distribution_route", "none")),
        "draws_method": str(ladder_out.get("draws_method", "none")),
        "thresholds": ladder_out["thresholds"],
        "ladder_levels": ladder_out["ladder_levels"],
        "ladder_mean": float(ladder_out["ladder_mean"]),
        "ladder_sd": float(ladder_out["ladder_sd"]),
        "rung_status": ladder_out["rung_status"],
        "n_constant_rungs": int(ladder_out["n_constant_rungs"]),
        "monotone_adjustments": int(ladder_out["monotone_adjustments"]),
        "max_monotone_adjustment": float(ladder_out["max_monotone_adjustment"]),
        "n_train_rows": int(ladder_out["n_train_rows"]),
    })

    return {
        "actual": float(actual),
        "n_train_rows": int(len(y)),
        "baseline": baseline,
        "ladder": ladder_stats,
    }


def _unit_record(sample, row, draws: int, draw_seed: int, device: str = "cpu") -> dict:
    """Fit one frozen unit and return its per-unit record (or a recorded failure)."""
    unit = str(row["unit"])
    anchor = int(row["anchor"])
    try:
        tri = _load_unit_triangle(sample, row)
        fitted = _fit_unit(tri, anchor, draws, draw_seed, device=device)
    except Exception as exc:  # noqa: BLE001
        return {
            "unit": unit, "triangle": row["triangle"], "n": int(row["n"]),
            "anchor": anchor, "horizon": int(row["horizon"]),
            "actual": float(row["actual"]), "chainladder": float(row["chainladder"]),
            "error": f"{type(exc).__name__}: {str(exc)[:200]}",
        }
    return {
        "unit": unit, "triangle": row["triangle"], "n": int(row["n"]),
        "anchor": anchor, "horizon": int(row["horizon"]),
        "actual": float(row["actual"]), "chainladder": float(row["chainladder"]),
        "draws": int(draws), "n_train_rows": int(fitted["n_train_rows"]),
        "baseline": fitted["baseline"], "ladder": fitted["ladder"],
    }


def _read_records(path: pathlib.Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except Exception:  # noqa: BLE001
            continue
    return rows


def _merge_part_files(units_path: pathlib.Path, coverage_rows) -> list[dict]:
    """Fold worker part files into one cohort-ordered `units.jsonl`, de-duplicating by unit."""
    order = {row["unit"]: i for i, row in enumerate(coverage_rows)}
    by_unit: dict = {}
    paths = [units_path, *sorted(units_path.parent.glob("units.part-*.jsonl"))]
    for path in paths:
        if not path.exists():
            continue
        for record in _read_records(path):
            unit = record.get("unit")
            if unit is not None and unit not in by_unit:
                by_unit[unit] = record
    ordered = sorted(by_unit.values(), key=lambda r: order.get(r.get("unit"), len(order)))
    if ordered or units_path.exists():
        units_path.write_text("".join(json.dumps(r) + "\n" for r in ordered))
    for part in sorted(units_path.parent.glob("units.part-*.jsonl")):
        part.unlink(missing_ok=True)
    return ordered


def _worker_main(coverage_rows, args, out_dir: pathlib.Path) -> int:
    """One shard worker: process indices i with i % worker_count == worker_index."""
    worker_index = int(args.worker_index)
    worker_count = int(args.worker_count)
    if worker_count <= 0 or not (0 <= worker_index < worker_count):
        print(f"REFUSED: bad worker shard {worker_index}/{worker_count}", flush=True)
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)
    part_path = out_dir / f"units.part-{worker_index:02d}.jsonl"
    done: set[str] = set()
    for path in (out_dir / "units.jsonl", part_path):
        for record in _read_records(path):
            if "unit" in record:
                done.add(record["unit"])

    import chainladder as cl

    sample = cl.load_sample("clrd")
    assigned = [
        (idx, row) for idx, row in enumerate(coverage_rows)
        if idx % worker_count == worker_index
    ]
    t0 = time.time()
    n_new = 0
    with part_path.open("a") as fh:
        for _, row in assigned:
            unit = row["unit"]
            if unit in done:
                continue
            record = _unit_record(sample, row, args.draws, args.draw_seed, args.device)
            fh.write(json.dumps(record) + "\n")
            fh.flush()
            if "error" in record:
                print(f"  worker {worker_index}: unit failed: {unit}: {record['error']}",
                      flush=True)
                continue
            n_new += 1
            if n_new % 10 == 0:
                print(f"  worker {worker_index}: {n_new} new units | "
                      f"{(time.time() - t0) / 60:.1f} min | {str(row['triangle'])[:36]} "
                      f"k={int(row['anchor'])}", flush=True)
    print(f"worker {worker_index}/{worker_count}: wrote {n_new} new units in "
          f"{(time.time() - t0) / 60:.1f} min ({len(assigned)} assigned, "
          f"{len(done)} already on disk)", flush=True)
    return 0


def _register_findings(cohort: dict, command: str, env: dict, git: dict,
                       out_dir: pathlib.Path) -> str:
    rel_out = out_dir.relative_to(_ROOT) if out_dir.is_relative_to(_ROOT) else out_dir
    real_command = f".venv/bin/python scripts/ladder_distribution.py --out-dir {rel_out}"
    levels = ", ".join(str(v) for v in ladder.LADDER_LEVELS)
    device = env.get("device", "cpu")
    workers = env.get("workers", 1)
    gpu = env.get("gpu") or {}
    gpu_names = ", ".join(gpu.get("gpu_names") or [])
    gpu_text = f"; GPU(s) {gpu_names}" if gpu_names else ""
    return f"""# H2 / R3 (#38) — threshold-ladder distribution rebuilt from the survival curve — **UNTESTED**

> **Status: UNTESTED.** This run record registers the design and pre-registered bar for H2 / R3; no model
> was fitted and no result is claimed. The registered 464-unit run has not been executed in this sandbox.

## Design (pre-registered)

- **Question.** Does rebuilding the direct arm's predictive distribution from a ladder of binary threshold
  classifiers (`P(development exceeds threshold)`, distribution rebuilt from the survival curve) fix the
  too-short upper tail before any widening?
- **Target.** The direct delta factor `y` (realised factor divided by Chain Ladder's factor); the same
  features, anchors and frozen 464-unit cohort as the recorded run.
- **Ladder.** Nine rungs on the standardised target scale,
  `t_k = mean(y_train) + z_k * sd(y_train)`, at CDF levels `[{levels}]` (`z_k` standard-normal quantiles).
- **Survival rebuild.** For each unit and rung fit `TabPFNClassifier(device="{device}")` on `I(y_train > t_k)`;
  read `S_k(x) = P(y > t_k | x)`; enforce a non-increasing survival curve across ascending rungs (running
  minimum); form the per-row CDF `F_k = 1 - S_k`, interpolate linearly between rungs and sample by inverse
  CDF (clamped at the outermost rungs). A one-class rung is a constant survival (`1.0` if all training
  labels are above, `0.0` otherwise), not a model failure.
- **Combining origins.** Same independent-per-origin draw rule as the recorded direct delta arm,
  `samples = sum(draw_delta * cl * base) - sum(base)`, 300 draws/unit, draw seed 0.
- **Paired baseline.** The recorded bar-bins route (`TabPFNRegressor` direct arm, 300 draws, seed 0) refitted
  on the same units and verified against the recorded coverage **39.2 / 59.9 / 78.0 / 84.7%** at nominal
  50 / 75 / 90 / 95%.
- **Primary endpoints.** 90% and 95% coverage of the ladder distribution, and pinball/CRPS loss versus the
  bar-bins route on the same 464 units. **Bar:** 90/95 coverage within ±{ladder.BAR_MARGIN_PP}pp of nominal
  before widening (90% ≥ 87.8%, 95% ≥ 92.8%, and inside the corresponding band), and pinball/CRPS lower
  (better) than bar-bins.
- **Inference.** Triangle-level cluster bootstrap (B = {DEFAULT_RESAMPLES}, seed {DEFAULT_SEED}) for
  coverage with binomial intervals alongside; paired cluster bootstrap for the pinball/CRPS difference
  (ladder − bar-bins; negative = better). 95% and 99% tail coverage reported separately as a diagnostic.
- **Falsifier.** Rebuilt 95% coverage stays ≤ {ladder.FALSIFIER_95_CEILING:.0f}%, or pinball/CRPS loss is no
  better than bar-bins on the same units → A4 is closed for good; do not re-tune the ladder. If 95%
  coverage is >86% but below 92.8%, or pinball/CRPS is mixed, with no falsifier hit → UNRESOLVED
  power-boundary; report the intervals and do not re-tune.

## Frozen cohort (validated before recording)

```
units                     {cohort['n_units']}
unique triangles          {cohort['n_triangles']}
cluster sizes             {cohort['cluster_sizes']}
canonical cohort sha256   {cohort['cohort_sha256_16']}
```

## Run record

| field | value |
|---|---|
| status | **UNTESTED** |
| verdict | **UNTESTED** |
| command | `{command}` |
| registered run command | `{real_command}` |
| revision | `{git['revision']}` (branch `{git['branch']}`, dirty={str(git['dirty']).lower()}) |
| environment | Python {platform.python_version()}; `tabpfn=={env['packages'].get('tabpfn')}`, `chainladder=={env['packages'].get('chainladder')}`, `numpy=={env['packages'].get('numpy')}`, `pandas=={env['packages'].get('pandas')}`, `scikit-learn=={env['packages'].get('scikit-learn')}`, `torch=={env['packages'].get('torch')}`; device={device}{gpu_text}; workers={workers} |
| run directory | `{rel_out}` |
| artifact | expected `artifact.json` (status UNTESTED; no result) |
| manifest | `manifest.json` |

The real registered run writes its fitted result to the same directory (`--out-dir`), replacing the
UNTESTED artifact with coverage, proper scores, paired cluster intervals and per-unit `units.jsonl`.
Nothing in this record is a result.
"""


def _complete_findings(artifact: dict, out_dir: pathlib.Path) -> str:
    cov_lines = []
    for arm_name in ("baseline", "ladder"):
        for lv in ladder.COVERAGE_LEVELS:
            c = artifact["coverage"][arm_name][str(lv)]
            cov_lines.append(
                f"| {arm_name} | {lv}% | {c['estimate_pct']:.1f}% | "
                f"[{c['binomial_ci95_pct'][0]:.2f}, {c['binomial_ci95_pct'][1]:.2f}] | "
                f"[{c['cluster_ci95_pct'][0]:.2f}, {c['cluster_ci95_pct'][1]:.2f}] | "
                f"{c['design_effect']:.3f} |"
            )
    cov_table = "\n".join(cov_lines)
    tail_lines = []
    for arm_name in ("baseline", "ladder"):
        for lv in ladder.TAIL_LEVELS:
            t = artifact["tail_diagnostics"][arm_name][str(lv)]
            up = t["upper_miss"]
            lo = t["lower_miss"]
            tail_lines.append(
                f"| {arm_name} | {lv}% | {t['nominal_each_tail_pct']:.1f}% | "
                f"{up['estimate_pct']:.1f}% [{up['cluster_ci95_pct'][0]:.2f}, "
                f"{up['cluster_ci95_pct'][1]:.2f}] | "
                f"{lo['estimate_pct']:.1f}% [{lo['cluster_ci95_pct'][0]:.2f}, "
                f"{lo['cluster_ci95_pct'][1]:.2f}] |"
            )
    tail_table = "\n".join(tail_lines)
    score_lines = []
    for metric in ("pinball", "crps"):
        s = artifact["scoring"][metric]
        score_lines.append(
            f"| {metric} | {s['baseline_mean']:.4g} | {s['ladder_mean']:.4g} | "
            f"{s['difference_mean_ladder_minus_baseline']:+.4g} "
            f"[{s['difference_cluster_ci95'][0]:+.4g}, "
            f"{s['difference_cluster_ci95'][1]:+.4g}] | "
            f"{'yes' if s['ladder_better'] else 'no'} |"
        )
    score_table = "\n".join(score_lines)
    bar = artifact["bar"]
    falsifier = artifact["falsifier"]
    decision_text = {
        "Go": "distribution repair is live",
        "No-go": "A4 is closed for good; do not re-tune the ladder",
        "Inconclusive": "power-boundary result; report the intervals and do not re-tune",
    }.get(artifact["decision"], artifact["decision"])
    env = artifact["environment"]
    gpu = env.get("gpu") or {}
    gpu_names = ", ".join(gpu.get("gpu_names") or [])
    gpu_text = f"; GPU(s) {gpu_names}" if gpu_names else ""
    device = env.get("device", "cpu")
    workers = artifact["design"].get("workers", 1)
    return f"""# H2 / R3 (#38) — threshold-ladder distribution rebuilt from the survival curve — **{artifact['verdict']}**

## Registered result

| endpoint | value |
|---|---|
| 90% coverage (ladder) | **{artifact['coverage']['ladder']['90']['estimate_pct']:.1f}%** (pre-registered band [{bar['band_90_pct'][0]:.1f}, {bar['band_90_pct'][1]:.1f}]%; within={bar['within_band_90']}) |
| 95% coverage (ladder) | **{artifact['coverage']['ladder']['95']['estimate_pct']:.1f}%** (pre-registered band [{bar['band_95_pct'][0]:.1f}, {bar['band_95_pct'][1]:.1f}]%; within={bar['within_band_95']}) |
| pinball/CRPS better than bar-bins | pinball={falsifier['pinball_better']}, CRPS={falsifier['crps_better']}, mixed={falsifier['scoring_mixed']} |
| falsifier hit | **{falsifier['falsifier_hit']}** (95% ≤ {bar['falsifier_95_ceiling_pct']:.0f}%: {falsifier['coverage_95_at_or_below_ceiling']}; scoring no better: {falsifier['scoring_no_better']}) |
| verdict / decision | **{artifact['verdict']}** / **{artifact['decision']}** — {decision_text} |

## Coverage (paired, same units/anchors/draws)

| arm | nominal | empirical | binomial 95% CI | cluster 95% CI | design effect |
|---|---|---|---|---|---|
{cov_table}

## Tail diagnostics (central interval tail misses)

| arm | nominal | nominal each tail | upper miss (cluster 95% CI) | lower miss (cluster 95% CI) |
|---|---|---|---|---|
{tail_table}

## Proper scoring rules (lower is better; difference = ladder − bar-bins)

| metric | bar-bins mean | ladder mean | paired diff [cluster 95% CI] | ladder better |
|---|---|---|---|---|
{score_table}

## Run record

| field | value |
|---|---|
| command | `{artifact['command']}` |
| revision | `{artifact['git']['revision']}` (branch `{artifact['git']['branch']}`, dirty={str(artifact['git']['dirty']).lower()}) |
| environment | Python {artifact['environment']['python']}; `tabpfn=={artifact['environment']['packages'].get('tabpfn')}`, `chainladder=={artifact['environment']['packages'].get('chainladder')}`, `numpy=={artifact['environment']['packages'].get('numpy')}`, `pandas=={artifact['environment']['packages'].get('pandas')}`, `scikit-learn=={artifact['environment']['packages'].get('scikit-learn')}`, `torch=={artifact['environment']['packages'].get('torch')}`; device={device}{gpu_text}; workers={workers} |
| artifact | `artifact.json` |
| manifest | `manifest.json` |
| units | {artifact['n_units']} paired units in {artifact['n_clusters']} triangles; draws/unit {artifact['design']['draws']} |
| baseline reproduction | matched={artifact['baseline_reproduction']['matched'] if artifact['baseline_reproduction'] else None}; {artifact['baseline_reproduction']['rounded'] if artifact['baseline_reproduction'] else ''} |
"""


def _write_record(out_dir: pathlib.Path, *, status: str, command: str, git: dict, env: dict,
                  cohort: dict, reproduction: dict, args, artifact: dict | None,
                  inputs: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = out_dir / "artifact.json"
    rel_out = out_dir.relative_to(_ROOT) if out_dir.is_relative_to(_ROOT) else out_dir
    registered_run_command = f".venv/bin/python scripts/ladder_distribution.py --out-dir {rel_out}"
    design = {
        "model_baseline": f"arm.make_model('local', device='{args.device}') = TabPFNRegressor(device='{args.device}') (bar-bins route)",
        "model_ladder": f"TabPFNClassifier(device='{args.device}') per rung",
        "device": args.device,
        "workers": int(args.workers),
        "column": COLUMN,
        "target": "delta",
        "features": "direct, unchanged",
        "anchors": "frozen cohort anchors, last three diagonals held out",
        "training_anchors": "range(2, max(3, anchor))",
        "known_until": "anchor",
        "ladder_cdf_levels": list(ladder.LADDER_LEVELS),
        "threshold_rule": "t_k = mean(y_train) + z_k * sd(y_train), ddof=0",
        "survival_rule": "S_k(x) = P(y > t_k | x); non-increasing by running minimum; F_k = 1 - S_k",
        "sampling_rule": "piecewise-linear inverse CDF between rungs, clamped at outermost rungs",
        "constant_rung_rule": "all labels above -> 1.0; otherwise -> 0.0; no classifier fit",
        "combining": "samples = sum(draw_delta * cl * base) - sum(base), independent per origin",
        "draws": args.draws,
        "draw_seed": args.draw_seed,
        "bootstrap_seed": args.seed,
        "resamples": args.resamples,
        "scoring_levels": list(ladder.PINBALL_LEVELS),
    }
    if artifact is None:
        artifact = {
            "issue": 38,
            "hypothesis": (
                "Rebuilding the direct arm's predictive distribution from a ladder of binary threshold "
                "classifiers (survival curve) fixes the too-short upper tail before any widening."
            ),
            "status": "UNTESTED",
            "verdict": "UNTESTED",
            "decision": "Untested",
            "command": command,
            "registered_run_command": registered_run_command,
            "git": git,
            "environment": env,
            "inputs": inputs,
            "cohort": cohort,
            "reproduction": {
                "matched": reproduction["matched"],
                "rounded": reproduction["rounded"],
                "expected": reproduction["expected"],
            },
            "design": design,
            "bar": {
                "primary": "90/95 coverage within 2 binomial SE (2.2pp) of nominal, and pinball/CRPS better",
                "nominal_90_pct": ladder.BAR_NOMINAL_90,
                "nominal_95_pct": ladder.BAR_NOMINAL_95,
                "margin_pp": ladder.BAR_MARGIN_PP,
                "band_90_pct": [90.0 - ladder.BAR_MARGIN_PP, 90.0 + ladder.BAR_MARGIN_PP],
                "band_95_pct": [95.0 - ladder.BAR_MARGIN_PP, 95.0 + ladder.BAR_MARGIN_PP],
                "baseline_recorded_coverage_pct": ladder.EXPECTED_BASELINE_COVERAGE,
                "falsifier": (
                    "95% coverage <= 86% or pinball/CRPS no better than bar-bins => A4 closed for good; "
                    "95% >86% but <92.8% or mixed scoring => UNRESOLVED power-boundary; do not re-tune"
                ),
            },
            "result": None,
        }
        artifact_path.write_text(json.dumps(artifact, indent=2) + "\n")
        findings = _register_findings(cohort, command, env, git, out_dir)
    else:
        artifact_path.write_text(json.dumps(artifact, indent=2) + "\n")
        findings = _complete_findings(artifact, out_dir)
    (out_dir / "FINDINGS.md").write_text(findings)

    artifact_display = (
        str(artifact_path.relative_to(_ROOT)) if artifact_path.is_relative_to(_ROOT)
        else str(artifact_path)
    )
    manifest = {
        "run_id": out_dir.name,
        "issue": 38,
        "status": status,
        "verdict": artifact["verdict"],
        "decision": artifact.get("decision"),
        "command": command,
        "registered_run_command": registered_run_command,
        "git": git,
        "environment": env,
        "inputs": inputs,
        "artifact": {"path": artifact_display, "sha256_16": sha256_16(artifact_path)},
        "n_resamples": args.resamples,
        "seed": args.seed,
        "draws": args.draws,
        "draw_seed": args.draw_seed,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coverage", type=pathlib.Path, default=pathlib.Path("results/fleet/coverage.jsonl"))
    ap.add_argument("--fleet", type=pathlib.Path, default=pathlib.Path("results/fleet/clrd-IncurLoss.jsonl"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=None)
    ap.add_argument("--draws", type=int, default=DEFAULT_DRAWS)
    ap.add_argument("--draw-seed", type=int, default=DEFAULT_DRAW_SEED)
    ap.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                    help="local Torch device for TabPFN (default cpu, the pre-registered device)")
    ap.add_argument("--workers", type=int, default=1,
                    help="number of parallel unit-shard worker processes (default 1, sequential)")
    ap.add_argument("--worker-index", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--worker-count", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--validate-only", action="store_true",
                    help="validate the frozen cohort and point estimates, then exit")
    ap.add_argument("--register-only", action="store_true",
                    help="write an UNTESTED run record and artifact without fitting")
    args = ap.parse_args()
    if args.workers < 1:
        ap.error("--workers must be >= 1")

    started = time.time()
    lines: list[str] = []

    def say(message: str = "") -> None:
        print(message, flush=True)
        lines.append(message)

    git = git_state()
    env = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": package_versions(),
        "pins": {
            "tabpfn": "9.0.0",
            "chainladder": "0.10.1",
            "numpy": "2.5.3",
            "pandas": "2.3.3",
            "scikit-learn": "1.6.1",
        },
        "device": args.device,
        "workers": int(args.workers),
    }
    if args.device == "cuda":
        env["gpu"] = device_info(args.device)
    command = ".venv/bin/python scripts/ladder_distribution.py" + (
        " " + " ".join(sys.argv[1:]) if len(sys.argv) > 1 else ""
    )

    coverage_rows = load_jsonl(args.coverage)
    fleet_rows = load_jsonl(args.fleet)
    try:
        cohort, reproduction, _ = _preflight_units(coverage_rows, fleet_rows)
    except (CohortError, ReproductionError, ValueError) as exc:
        say(f"REFUSED: {exc}")
        return 2

    inputs = {
        "coverage": {"path": str(args.coverage), "sha256_16": sha256_16(args.coverage)},
        "fleet": {"path": str(args.fleet), "sha256_16": sha256_16(args.fleet)},
        "cohort_canonical_sha256_16": canonical_cohort_sha256_16(coverage_rows),
    }
    say(f"cohort: {cohort['n_units']} units in {cohort['n_triangles']} triangles "
        f"(sizes {cohort['cluster_sizes']}), canonical hash {cohort['cohort_sha256_16']}")
    say(f"point estimates reproduce from primitives: {reproduction['matched']}")

    if args.validate_only:
        say("validate-only: cohort and recorded point estimates reproduce; no model fitted")
        return 0

    run_id = time.strftime("%Y%m%d-%H%M%S") + "_r3-ladder"
    out_dir = args.out_dir or (_ROOT / "results" / "runs" / run_id)
    if not out_dir.is_absolute():
        out_dir = _ROOT / out_dir

    if args.worker_index is not None:
        if args.worker_count is None or int(args.worker_count) <= 0:
            say("REFUSED: --worker-index requires a positive --worker-count")
            return 2
        reason = _require_device(args.device)
        if reason:
            say(f"REFUSED: requested device {args.device!r} is unusable: {reason}")
            return 2
        return _worker_main(coverage_rows, args, out_dir)

    import chainladder as cl

    preflight_sample = cl.load_sample("clrd")
    try:
        _preflight_triangles(coverage_rows, sample=preflight_sample)
    except (ValueError, ReproductionError) as exc:
        say(f"REFUSED: {exc}")
        return 2
    say("loaded and verified every frozen unit triangle lazily (no cache)")

    if args.register_only:
        _write_record(
            out_dir, status="UNTESTED", command=command, git=git, env=env, cohort=cohort,
            reproduction=reproduction, args=args, artifact=None, inputs=inputs,
        )
        say("registered UNTESTED run record (no model fitted)")
        say(f"wrote {out_dir / 'FINDINGS.md'}, manifest.json, artifact.json")
        (out_dir / "run.log").write_text("\n".join(lines) + "\n")
        return 0

    reason = _require_device(args.device)
    if reason:
        say(f"REFUSED: requested device {args.device!r} is unusable: {reason}")
        return 2

    # Lazy fleet access: one triangle at a time, never a dict of all 257 (2 GB sandbox).
    sample = preflight_sample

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
    _merge_part_files(units_path, coverage_rows)
    done: set[str] = {r["unit"] for r in _read_records(units_path) if "unit" in r}
    say(f"units already on disk: {len(done)}; draws/unit: {args.draws}; draw seed: {args.draw_seed}; "
        f"device: {args.device}; workers: {args.workers}")

    t0 = time.time()
    n_new = 0
    parallel_rc = 0
    try:
        if args.workers > 1:
            remaining = sum(1 for row in coverage_rows if row["unit"] not in done)
            if remaining:
                say(f"parallel: {args.workers} workers for {remaining} remaining units")
                worker_env = os.environ.copy()
                for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                            "NUMEXPR_NUM_THREADS"):
                    worker_env.setdefault(var, "1")
                base_cmd = [
                    sys.executable, str(pathlib.Path(__file__).resolve()),
                    "--coverage", str(args.coverage.resolve()),
                    "--fleet", str(args.fleet.resolve()),
                    "--out-dir", str(out_dir), "--draws", str(args.draws),
                    "--draw-seed", str(args.draw_seed), "--resamples", str(args.resamples),
                    "--seed", str(args.seed), "--device", args.device,
                    "--worker-count", str(args.workers),
                ]
                procs = []
                for i in range(args.workers):
                    log_path = out_dir / f"worker-{i:02d}.log"
                    log_fh = log_path.open("w")
                    proc = subprocess.Popen(
                        base_cmd + ["--worker-index", str(i)],
                        stdout=log_fh, stderr=subprocess.STDOUT, env=worker_env,
                    )
                    procs.append((i, proc, log_fh, log_path))
                last_progress = time.time()
                try:
                    while any(p.poll() is None for _, p, _, _ in procs):
                        time.sleep(5)
                        now = time.time()
                        if now - last_progress >= 30:
                            counts = [
                                len(_read_records(out_dir / f"units.part-{i:02d}.jsonl"))
                                for i in range(args.workers)
                            ]
                            print(f"  progress: {sum(counts)} new / {remaining} assigned | "
                                  f"per-worker {counts} | {(now - t0) / 60:.1f} min", flush=True)
                            last_progress = now
                except KeyboardInterrupt:
                    for _, proc, _, _ in procs:
                        proc.terminate()
                    raise
                finally:
                    for _, _, log_fh, _ in procs:
                        log_fh.close()
                rcs = [proc.wait() for _, proc, _, _ in procs]
                for i, (_, _, _, log_path) in enumerate(procs):
                    say(f"  worker {i:02d} rc={int(rcs[i])} log={log_path.name}")
                rows_merged = _merge_part_files(units_path, coverage_rows)
                say(f"merged {len(rows_merged)} unit records after parallel run in "
                    f"{(time.time() - t0) / 60:.1f} min")
                if any(rc != 0 for rc in rcs):
                    parallel_rc = 1
            else:
                say("no new units to fit")
        else:
            with units_path.open("a") as fh:
                for row in coverage_rows:
                    unit = row["unit"]
                    if unit in done:
                        continue
                    record = _unit_record(
                        sample, row, args.draws, args.draw_seed, device=args.device
                    )
                    fh.write(json.dumps(record) + "\n")
                    fh.flush()
                    if "error" in record:
                        say(f"  unit failed: {unit}: {record['error']}")
                        continue
                    n_new += 1
                    if n_new % 20 == 0:
                        say(f"  {n_new} new units | {(time.time() - t0) / 60:.1f} min | "
                            f"{str(row['triangle'])[:36]} k={int(row['anchor'])}")
    finally:
        lock_path.unlink(missing_ok=True)

    if parallel_rc:
        say("REFUSED: at least one worker failed; partial units kept for resume")
        (out_dir / "run.log").write_text("\n".join(lines) + "\n")
        return 1

    rows = _read_records(units_path)
    if args.workers > 1:
        n_new = max(0, len(rows) - len(done))
    say(f"wrote {n_new} new units ({len(rows)} total) in {(time.time() - t0) / 60:.1f} min")

    try:
        result = ladder.analyze_units(
            rows, resamples=args.resamples, seed=args.seed, expected_n=EXPECTED_UNITS,
            baseline_expected=ladder.EXPECTED_BASELINE_COVERAGE,
        )
    except (ValueError, ReproductionError) as exc:
        say(f"REFUSED: {exc}")
        return 2

    artifact = {
        "issue": 38,
        "hypothesis": (
            "Rebuilding the direct arm's predictive distribution from a ladder of binary threshold "
            "classifiers (survival curve) fixes the too-short upper tail before any widening."
        ),
        "status": "RUN",
        "command": command,
        "git": git,
        "environment": env,
        "inputs": inputs,
        "cohort": cohort,
        "reproduction": {
            "matched": reproduction["matched"],
            "rounded": reproduction["rounded"],
            "expected": reproduction["expected"],
        },
        "design": {
            "model_baseline": f"arm.make_model('local', device='{args.device}') = TabPFNRegressor(device='{args.device}') (bar-bins route)",
            "model_ladder": f"TabPFNClassifier(device='{args.device}') per rung",
            "device": args.device,
            "workers": int(args.workers),
            "column": COLUMN,
            "target": "delta",
            "features": "direct, unchanged",
            "anchors": "frozen cohort anchors, last three diagonals held out",
            "training_anchors": "range(2, max(3, anchor))",
            "known_until": "anchor",
            "ladder_cdf_levels": list(ladder.LADDER_LEVELS),
            "threshold_rule": "t_k = mean(y_train) + z_k * sd(y_train), ddof=0",
            "survival_rule": "S_k(x) = P(y > t_k | x); non-increasing by running minimum; F_k = 1 - S_k",
            "sampling_rule": "piecewise-linear inverse CDF between rungs, clamped at outermost rungs",
            "constant_rung_rule": "all labels above -> 1.0; otherwise -> 0.0; no classifier fit",
            "combining": "samples = sum(draw_delta * cl * base) - sum(base), independent per origin",
            "draws": args.draws,
            "draw_seed": args.draw_seed,
            "bootstrap_seed": args.seed,
            "resamples": args.resamples,
            "scoring_levels": list(ladder.PINBALL_LEVELS),
        },
        "inference": {
            "method": "triangle-level cluster bootstrap, percentile 95% CI, binomial interval alongside",
            "resampling_unit": "triangle (keep all units of each sampled triangle)",
            "n_resamples": args.resamples,
            "seed": args.seed,
        },
        "n_units": result["n_units"],
        "n_clusters": result["n_clusters"],
        "baseline_reproduction": result["baseline_reproduction"],
        "coverage": result["coverage"],
        "tail_diagnostics": result["tail_diagnostics"],
        "scoring": result["scoring"],
        "bar": result["bar"],
        "falsifier": result["falsifier"],
        "verdict": result["verdict"],
        "decision": result["decision"],
        "seconds": time.time() - started,
    }

    _write_record(
        out_dir, status="COMPLETE", command=command, git=git, env=env, cohort=cohort,
        reproduction=reproduction, args=args, artifact=artifact, inputs=inputs,
    )
    say("")
    say(f"90% coverage ladder: {result['coverage']['ladder']['90']['estimate_pct']:.2f}% "
        f"(cluster CI [{result['coverage']['ladder']['90']['cluster_ci95_pct'][0]:.2f}, "
        f"{result['coverage']['ladder']['90']['cluster_ci95_pct'][1]:.2f}])")
    say(f"95% coverage ladder: {result['coverage']['ladder']['95']['estimate_pct']:.2f}% "
        f"(cluster CI [{result['coverage']['ladder']['95']['cluster_ci95_pct'][0]:.2f}, "
        f"{result['coverage']['ladder']['95']['cluster_ci95_pct'][1]:.2f}])")
    say(f"paired CRPS diff (ladder - bar-bins): "
        f"{result['scoring']['crps']['difference_mean_ladder_minus_baseline']:+.4g}")
    say(f"falsifier hit: {result['falsifier']['falsifier_hit']}; "
        f"verdict: {result['verdict']} / {result['decision']}")
    say(f"wrote {out_dir / 'FINDINGS.md'}, manifest.json, artifact.json, units.jsonl")
    (out_dir / "run.log").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
