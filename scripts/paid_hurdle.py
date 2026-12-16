"""P2 (#44): per-cell paid-increment hurdle on the frozen cohort.

Paired comparison on the frozen 464-unit cohort, restricted to the 455 increment-complete units (the 9
pre-declared partial-future units are excluded before any model fit). The hurdle fits, for each unit:

* a binary `TabPFNClassifier` for `increment > 0` vs `increment <= 0` on per-cell incremental `CumPaidLoss`;
* a positive-severity `TabPFNRegressor` on `log1p(increment)` for the positive rows;

and samples 300 independent future-cell draws per unit (seed 0), reconstructing non-positive cells as zero
and summing across the future cells. The paired baseline is the recorded bar-bins `TabPFNRegressor` direct
Delta arm fitted on the paid column on the same units/anchors, 300 draws and seed 0. Its distribution route
must be `exact` and draws method `bar-bins` on every unit.

The script refuses (exit 2) before any model fit if the frozen cohort does not validate, the 9-unit
exclusion list does not match the data, or the 455-unit paid sample has a missing future increment. All
model work is local open weights (no API calls): device defaults to CPU; `--device cuda` is the
maintainer-approved pre-outcome amendment for the recorded run.

    .venv/bin/python scripts/paid_hurdle.py                  # 455-unit run (resumable, CPU)
    .venv/bin/python scripts/paid_hurdle.py --device cuda --workers 8
    .venv/bin/python scripts/paid_hurdle.py --workers 4      # local CPU worker processes
    .venv/bin/python scripts/paid_hurdle.py --validate-only  # cohort/sample validation gate only
    .venv/bin/python scripts/paid_hurdle.py --register-only  # write UNTESTED run record, no fits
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

from tabpfn_reserving import arm, ladder, paid_hurdle  # noqa: E402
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
PAID_COLUMN = "CumPaidLoss"
DEFAULT_DRAWS = 300
DEFAULT_DRAW_SEED = 0
EXPECTED_UNITS = 455
# Pre-declared in docs/preregistration-paid-hurdle.md (#44), before any model fit.
EXCLUDED_UNITS = frozenset({
    "IncurLoss|k=7|GRNAME / LOB#8",
    "IncurLoss|k=6|GRNAME / LOB#106",
    "IncurLoss|k=7|GRNAME / LOB#141",
    "IncurLoss|k=8|GRNAME / LOB#337",
    "IncurLoss|k=4|GRNAME / LOB#390",
    "IncurLoss|k=6|GRNAME / LOB#455",
    "IncurLoss|k=4|GRNAME / LOB#460",
    "IncurLoss|k=7|GRNAME / LOB#480",
    "IncurLoss|k=6|GRNAME / LOB#622",
})
MIN_TRAIN_ROWS = 1  # protocol fits all 455 units; no minimum-row exclusion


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
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        return {"device": device, "error": f"{type(exc).__name__}: {exc}"}
    cuda_available = bool(torch.cuda.is_available())
    info = {
        "device": device,
        "torch": torch.__version__,
        "torch_cuda": getattr(torch.version, "cuda", None),
        "cuda_available": cuda_available,
        "mps_available": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
        "gpu_names": [],
    }
    if cuda_available:
        info["gpu_names"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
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


def _load_paid_triangle(sample, row) -> Triangle:
    """Load `CumPaidLoss` on the same `regular_block()` window as `IncurLoss` (do not trim paid separately)."""
    label = str(row["triangle"])
    idx = int(label.rsplit("#", 1)[1])
    sub = sample.iloc[idx]
    raw = Triangle.load(sub, column=COLUMN)
    block = raw.regular_block()
    if block is None:
        raise ValueError(f"unit {row['unit']!r}: IncurLoss has no regular block")
    start, size = block
    if size != int(row["n"]):
        raise ReproductionError(
            f"unit {row['unit']!r}: IncurLoss regular block size {size} != frozen n {row['n']}"
        )
    paid_raw = Triangle.load(sub, column=PAID_COLUMN)
    values = paid_raw.values[start:start + size, :size].astype(float).copy()
    if values.shape != (size, size):
        raise ReproductionError(
            f"unit {row['unit']!r}: CumPaidLoss slice has shape {values.shape}, expected {(size, size)}"
        )
    return Triangle(
        name=label,
        values=values,
        columns=[PAID_COLUMN],
        origin=raw.origin[start:start + size],
        ages=raw.ages[:size],
        raw=paid_raw,
        column_index=paid_raw.column_index,
        column=PAID_COLUMN,
    )


def _future_increments(paid: np.ndarray, anchor: int, n: int) -> tuple[np.ndarray, bool]:
    """All future cell increments and whether every endpoint is finite."""
    out = []
    complete = True
    for a in range(anchor + 1):
        for d in range(anchor - a + 1, n - a):
            prev, cur = paid[a, d - 1], paid[a, d]
            if not (np.isfinite(prev) and np.isfinite(cur)):
                complete = False
                continue
            out.append(float(cur - prev))
    return np.asarray(out, dtype=float), complete


def _verify_paid_unit(tri: Triangle, row) -> dict:
    if tri.n != int(row["n"]):
        raise ReproductionError(
            f"unit {row['unit']!r}: paid triangle has n={tri.n}, frozen cohort has n={row['n']}"
        )
    anchor = int(row["anchor"])
    if int(row["horizon"]) != tri.n - 1 - anchor:
        raise ReproductionError(
            f"unit {row['unit']!r}: frozen horizon {row['horizon']} != n-1-anchor {tri.n - 1 - anchor}"
        )
    inc, complete = _future_increments(tri.values, anchor, tri.n)
    if not complete:
        raise ReproductionError(f"unit {row['unit']!r}: included unit has a missing future increment endpoint")
    actual = tri.actual_future(anchor)
    if not np.isfinite(actual):
        raise ReproductionError(f"unit {row['unit']!r}: paid actual future is not finite")
    if not np.isclose(actual, float(np.sum(inc)), rtol=1e-9, atol=1e-9):
        raise ReproductionError(
            f"unit {row['unit']!r}: paid actual future {actual} != sum of future increments {float(np.sum(inc))}"
        )
    return {"actual": float(actual), "future_cells": int(inc.size)}


def _preflight(sample, coverage_rows, fleet_rows):
    """Validate frozen cohort, the 9-unit exclusion list, and the 455-unit paid sample."""
    cohort = validate_cohort(coverage_rows, fleet_rows, expected=COHORT_BAR)
    reproduction = reproduce_point_estimates(
        coverage_rows, fleet_rows, expected=EXPECTED_POINT_ESTIMATES
    )
    partial: set[str] = set()
    included: list[dict] = []
    for row in coverage_rows:
        label = str(row["triangle"])
        idx = int(label.rsplit("#", 1)[1])
        raw = Triangle.load(sample.iloc[idx], column=COLUMN)
        block = raw.regular_block()
        if block is None:
            raise ReproductionError(f"unit {row['unit']!r}: IncurLoss has no regular block")
        start, size = block
        if size != int(row["n"]):
            raise ReproductionError(
                f"unit {row['unit']!r}: IncurLoss regular block size {size} != frozen n {row['n']}"
            )
        paid = Triangle.load(sample.iloc[idx], column=PAID_COLUMN).values[start:start + size, :size].astype(float)
        _, complete = _future_increments(paid, int(row["anchor"]), size)
        if not complete:
            partial.add(str(row["unit"]))
        else:
            included.append(row)
    if partial != set(EXCLUDED_UNITS):
        missing = sorted(set(EXCLUDED_UNITS) - partial)
        extra = sorted(partial - set(EXCLUDED_UNITS))
        raise ValueError(
            "partial-future exclusion list does not match the frozen data: "
            f"pre-declared-but-complete {missing}, undeclared-partial {extra}"
        )
    if len(included) != EXPECTED_UNITS:
        raise ValueError(f"paid sample has {len(included)} units, expected {EXPECTED_UNITS}")
    sample_checks = []
    for row in included:
        tri = _load_paid_triangle(sample, row)
        check = _verify_paid_unit(tri, row)
        sample_checks.append({
            "unit": row["unit"], "triangle": row["triangle"], "n": int(row["n"]),
            "anchor": int(row["anchor"]), "horizon": int(row["horizon"]),
            "actual": check["actual"], "future_cells": check["future_cells"],
        })
        del tri
    return cohort, reproduction, included, sample_checks


def _fit_unit(tri: Triangle, anchor: int, draws: int, draw_seed: int,
              device: str = "cpu") -> dict:
    """Fit the paid bar-bins baseline and the paid-increment hurdle for one unit."""
    n = tri.n
    tgt = target_ages(n, "backtest")
    actual = tri.actual_future(anchor)
    if not np.isfinite(actual):
        raise ValueError(f"{tri.name!r} at anchor {anchor}: actual future is not finite")
    inc, complete = _future_increments(tri.values, anchor, n)
    if not complete:
        raise ValueError(f"{tri.name!r} at anchor {anchor}: incomplete future increments")

    # Paired baseline: recorded bar-bins direct Delta arm on the paid column, same cells/draws/seed.
    X_base, y_base = direct_training_rows(tri, list(range(2, max(3, anchor))),
                                          target="delta", known_until=anchor)
    if len(y_base) < MIN_TRAIN_ROWS:
        raise ValueError(f"no paid baseline training rows ({len(y_base)})")
    model = arm.make_model("local", device=device)
    model.fit(X_base, y_base)
    bar_out = arm.reserve_direct(
        model, tri, anchor, draws, np.random.default_rng(draw_seed),
        target="delta", targets=tgt,
    )
    route = str(bar_out.get("distribution_route", "none"))
    method = str(bar_out.get("draws_method", "none"))
    if route != "exact" or method != "bar-bins":
        raise RuntimeError(
            f"baseline distribution route {route!r}/{method!r} != required 'exact'/'bar-bins'"
        )
    bar_samples = bar_out["samples"]
    if bar_samples is None or not np.isfinite(bar_samples).all():
        raise RuntimeError("paid bar-bins baseline produced no usable draws")
    baseline = ladder.score_reserve_samples(bar_samples, actual)
    baseline.update({
        "point": float(bar_out["reserve"]),
        "distribution_route": route,
        "draws_method": method,
        "n_train_rows": int(len(y_base)),
    })
    del model
    gc.collect()

    hurdle_out = paid_hurdle.sample_hurdle_reserve(
        tri, anchor, draws, draw_seed, device=device
    )
    hurdle_samples = hurdle_out["samples"]
    if hurdle_samples is None or not np.isfinite(hurdle_samples).all():
        raise RuntimeError("paid-increment hurdle produced no usable draws")
    hurdle = ladder.score_reserve_samples(hurdle_samples, actual)
    hurdle.update({
        "n_train_rows": int(hurdle_out["n_train_rows"]),
        "n_positive_rows": int(hurdle_out["n_positive_rows"]),
        "n_nonpositive_rows": int(hurdle_out["n_nonpositive_rows"]),
        "n_query_cells": int(hurdle_out["n_query_cells"]),
        "classifier_fitted": bool(hurdle_out["classifier_fitted"]),
        "fallback_probability": hurdle_out["fallback_probability"],
        "positive_probability_min": float(hurdle_out["positive_probability_min"]),
        "positive_probability_max": float(hurdle_out["positive_probability_max"]),
        "positive_probability_mean": float(hurdle_out["positive_probability_mean"]),
        "severity_fitted": bool(hurdle_out["severity_fitted"]),
        "severity_info": hurdle_out["severity_info"],
    })

    ga = tri.global_factors(tri.known(anchor))
    cl_reserve = factor_reserve(tri, anchor, ga, targets=tgt)
    future_counts = {
        "n": int(inc.size),
        "positive": int((inc > 0).sum()),
        "zero": int((inc == 0).sum()),
        "negative": int((inc < 0).sum()),
        "nonpositive": int((inc <= 0).sum()),
        "negative_share_pct": float(100.0 * (inc < 0).mean()) if inc.size else 0.0,
        "nonpositive_share_pct": float(100.0 * (inc <= 0).mean()) if inc.size else 0.0,
    }
    return {
        "actual": float(actual),
        "chainladder": float(cl_reserve),
        "future_increment_counts": future_counts,
        "baseline": baseline,
        "hurdle": hurdle,
    }


def _unit_record(sample, row, draws: int, draw_seed: int, device: str = "cpu") -> dict:
    unit = str(row["unit"])
    anchor = int(row["anchor"])
    try:
        tri = _load_paid_triangle(sample, row)
        _verify_paid_unit(tri, row)
        fitted = _fit_unit(tri, anchor, draws, draw_seed, device=device)
    except Exception as exc:  # noqa: BLE001
        return {
            "unit": unit, "triangle": row["triangle"], "n": int(row["n"]),
            "anchor": anchor, "horizon": int(row["horizon"]),
            "actual": float(row["actual"]), "error": f"{type(exc).__name__}: {str(exc)[:300]}",
        }
    return {
        "unit": unit, "triangle": row["triangle"], "n": int(row["n"]),
        "anchor": anchor, "horizon": int(row["horizon"]),
        "actual": fitted["actual"], "chainladder": fitted["chainladder"],
        "draws": int(draws),
        "future_increment_counts": fitted["future_increment_counts"],
        "baseline": fitted["baseline"], "hurdle": fitted["hurdle"],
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


def _merge_part_files(units_path: pathlib.Path, included_rows) -> list[dict]:
    order = {row["unit"]: i for i, row in enumerate(included_rows)}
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


def _worker_main(included_rows, args, out_dir: pathlib.Path) -> int:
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
        (idx, row) for idx, row in enumerate(included_rows)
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
                print(f"  worker {worker_index}: unit failed: {unit}: {record['error']}", flush=True)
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


def _design(args) -> dict:
    return {
        "model_baseline": f"arm.make_model('local', device='{args.device}') = TabPFNRegressor(device='{args.device}') (bar-bins route)",
        "model_hurdle_classifier": f"TabPFNClassifier(device='{args.device}') on increment > 0 vs <= 0",
        "model_hurdle_severity": f"TabPFNRegressor(device='{args.device}') on log1p(positive increment), bar-bins draws inverted with expm1",
        "device": args.device,
        "workers": int(args.workers),
        "column": PAID_COLUMN,
        "window": "CumPaidLoss sliced to the same regular_block() window as IncurLoss",
        "excluded_units": sorted(EXCLUDED_UNITS),
        "n_expected": EXPECTED_UNITS,
        "target": "per-cell incremental CumPaidLoss",
        "event": "increment > 0 vs increment <= 0",
        "negative_increment_rule": "non-positive class; reconstructed as zero; actual data not clipped",
        "features": "direct_features(tri, a, k', gf_k', d) at training/evaluation anchor",
        "training_anchors": "range(2, max(3, anchor))",
        "known_until": "anchor",
        "one_class_fallback": "(n_pos + 0.5) / (n + 1)",
        "severity_scale": "log1p(amount), inverse expm1; positive severity lower-bounded at 0",
        "sampling_rule": "one rng(default_rng(draw_seed)) per unit, severity draws first then Bernoulli masks; cells independent and summed",
        "draws": args.draws,
        "draw_seed": args.draw_seed,
        "bootstrap_seed": args.seed,
        "resamples": args.resamples,
        "scoring_levels": list(ladder.PINBALL_LEVELS),
        "coverage_levels": list(ladder.COVERAGE_LEVELS),
        "tail_levels": list(ladder.TAIL_LEVELS),
    }


def _diagnostics_from_rows(rows: list[dict]) -> dict:
    future_n = future_pos = future_zero = future_neg = 0
    fallback_units = 0
    degenerate_zero_units = 0
    classifier_fitted = 0
    route_counts: dict[str, int] = {}
    draws_method_counts: dict[str, int] = {}
    severity_method_counts: dict[str, int] = {}
    for r in rows:
        if "future_increment_counts" in r:
            c = r["future_increment_counts"]
            future_n += int(c["n"])
            future_pos += int(c["positive"])
            future_zero += int(c["zero"])
            future_neg += int(c["negative"])
        b = r.get("baseline") or {}
        key = f"{b.get('distribution_route')}/{b.get('draws_method')}"
        route_counts[key] = route_counts.get(key, 0) + 1
        dm = str(b.get("draws_method"))
        draws_method_counts[dm] = draws_method_counts.get(dm, 0) + 1
        h = r.get("hurdle") or {}
        if h.get("classifier_fitted") is False:
            fallback_units += 1
        if h.get("severity_fitted") is False:
            degenerate_zero_units += 1
        if h.get("classifier_fitted") is True:
            classifier_fitted += 1
        sm = str((h.get("severity_info") or {}).get("method"))
        severity_method_counts[sm] = severity_method_counts.get(sm, 0) + 1
    return {
        "future_increments": {
            "n": future_n,
            "positive": future_pos,
            "zero": future_zero,
            "negative": future_neg,
            "nonpositive": future_zero + future_neg,
            "positive_share_pct": 100.0 * future_pos / future_n if future_n else None,
            "zero_share_pct": 100.0 * future_zero / future_n if future_n else None,
            "negative_share_pct": 100.0 * future_neg / future_n if future_n else None,
            "nonpositive_share_pct": 100.0 * (future_zero + future_neg) / future_n if future_n else None,
        },
        "hurdle_one_class_fallback_units": int(fallback_units),
        "hurdle_degenerate_zero_units": int(degenerate_zero_units),
        "hurdle_classifier_fitted_units": int(classifier_fitted),
        "baseline_route_counts": route_counts,
        "baseline_draws_method_counts": draws_method_counts,
        "hurdle_severity_method_counts": severity_method_counts,
    }


def _chainladder_summary(rows: list[dict]) -> dict:
    actual = np.array([float(r["actual"]) for r in rows], dtype=float)
    cl = np.array([float(r["chainladder"]) for r in rows], dtype=float)
    denom = np.maximum(np.abs(actual), 1e-12)
    return {
        "n": int(len(rows)),
        "mean_actual": float(np.mean(actual)),
        "mean_chainladder": float(np.mean(cl)),
        "median_actual": float(np.median(actual)),
        "median_chainladder": float(np.median(cl)),
        "median_abs_error_chainladder_pct": float(np.median(100.0 * np.abs(cl - actual) / denom)),
    }


def _register_findings(cohort: dict, command: str, env: dict, git: dict,
                       out_dir: pathlib.Path, inputs: dict) -> str:
    rel_out = out_dir.relative_to(_ROOT) if out_dir.is_relative_to(_ROOT) else out_dir
    real_command = f".venv/bin/python scripts/paid_hurdle.py --out-dir {rel_out}"
    return f"""# P2 (#44) — per-cell paid-increment hurdle — **UNTESTED**

> **Status: UNTESTED.** This run record registers the design and maintainer-approved bar/falsifier for P2;
> no model was fitted and no result is claimed.

## Design (pre-registered, bar approved by maintainer)

- **Question.** On the frozen cohort, does a two-stage hurdle on per-cell incremental paid amounts — a binary
  classifier for `increment > 0` vs `increment <= 0` plus a positive-severity regressor for `increment > 0` —
  produce a better-calibrated reserve distribution than the paired bar-bins paid-development baseline?
- **Target/event.** Per-cell incremental `CumPaidLoss` on the same `regular_block()` window as `IncurLoss`;
  binary event `increment > 0` vs `increment <= 0`; negatives stay non-positive and reconstruct as zero
  (limitation recorded).
- **Sample.** The 455 increment-complete units of the frozen 464-unit cohort; the 9 pre-declared
  partial-future units are excluded before fitting.
- **Model.** TabPFN-3.5 (`tabpfn==9.0.0`) local CPU: binary `TabPFNClassifier` plus positive-severity
  `TabPFNRegressor` on `log1p(increment)`; one-class fallback `(n_pos + 0.5)/(n + 1)`; direct-arm
  anchor-time features at each cell; 300 draws/unit, seed 0, independent cells summed.
- **Paired baseline.** Recorded bar-bins direct Delta `TabPFNRegressor` arm on the paid column, same 455
  units/anchors/cells/draws/seed; distribution route must be `exact` and draws method `bar-bins` on every
  unit or the run stops.
- **Inference.** Triangle-level cluster bootstrap (B = {DEFAULT_RESAMPLES}, seed {DEFAULT_SEED}) with binomial
  intervals alongside; paired cluster bootstrap for pinball/CRPS differences.
- **Bar.** 90% coverage in [87.8, 92.2] **and** 95% coverage in [92.8, 97.2], **and** both pinball and CRPS
  lower than the paired baseline with paired cluster 95% CI entirely below zero.
- **Falsifier.** 95% coverage ≤86% **or** pinball/CRPS no better than the paired baseline (mean difference ≥0
  or cluster 95% CI includes 0) → REFUTED. Otherwise UNRESOLVED. No re-tuning.

## Frozen cohort (validated before recording)

```
units                     {cohort['n_units']}
unique triangles          {cohort['n_triangles']}
cluster sizes             {cohort['cluster_sizes']}
canonical cohort sha256   {cohort['cohort_sha256_16']}
paid analysis sample      {EXPECTED_UNITS} units (9 partial-future excluded)
```

## Run record

| field | value |
|---|---|
| status | **UNTESTED** |
| verdict | **UNTESTED** |
| command | `{command}` |
| registered run command | `{real_command}` |
| revision | `{git['revision']}` (branch `{git['branch']}`, dirty={str(git['dirty']).lower()}) |
| environment | Python {platform.python_version()}; `tabpfn=={env['packages'].get('tabpfn')}`, `chainladder=={env['packages'].get('chainladder')}`, `numpy=={env['packages'].get('numpy')}`, `pandas=={env['packages'].get('pandas')}`, `scikit-learn=={env['packages'].get('scikit-learn')}`, `torch=={env['packages'].get('torch')}`; device={env['device']}; workers={env['workers']} |
| run directory | `{rel_out}` |
| artifact | expected `artifact.json` (status UNTESTED; no result) |
| manifest | `manifest.json` |

The real registered run writes its fitted result to the same directory (`--out-dir`), replacing the
UNTESTED artifact with coverage, proper scores, paired cluster intervals, diagnostics and per-unit
`units.jsonl`. Nothing in this record is a result.
"""


def _complete_findings(artifact: dict, out_dir: pathlib.Path) -> str:
    cov_lines = []
    for arm_name in ("baseline", "hurdle"):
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
    for arm_name in ("baseline", "hurdle"):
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
            f"| {metric} | {s['baseline_mean']:.4g} | {s['hurdle_mean']:.4g} | "
            f"{s['difference_mean_hurdle_minus_baseline']:+.4g} "
            f"[{s['difference_cluster_ci95'][0]:+.4g}, "
            f"{s['difference_cluster_ci95'][1]:+.4g}] | "
            f"{'yes' if s['hurdle_better'] else 'no'} |"
        )
    score_table = "\n".join(score_lines)
    bar = artifact["bar"]
    falsifier = artifact["falsifier"]
    diag = artifact["diagnostics"]
    fut = diag["future_increments"]
    decision_text = {
        "Go": "the paid-increment hurdle is a live distribution repair arm",
        "No-go": "P2 is refuted; close the route without re-tuning",
        "Inconclusive": "power-boundary result; report the intervals and do not re-tune",
    }.get(artifact["decision"], artifact["decision"])
    return f"""# P2 (#44) — per-cell paid-increment hurdle — **{artifact['verdict']}**

## Registered result

| endpoint | value |
|---|---|
| 90% coverage (hurdle) | **{artifact['coverage']['hurdle']['90']['estimate_pct']:.1f}%** (pre-registered band [{bar['band_90_pct'][0]:.1f}, {bar['band_90_pct'][1]:.1f}]%; within={bar['within_band_90']}) |
| 95% coverage (hurdle) | **{artifact['coverage']['hurdle']['95']['estimate_pct']:.1f}%** (pre-registered band [{bar['band_95_pct'][0]:.1f}, {bar['band_95_pct'][1]:.1f}]%; within={bar['within_band_95']}) |
| pinball/CRPS better than paid bar-bins | pinball={falsifier['pinball_better']}, CRPS={falsifier['crps_better']} |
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

## Proper scoring rules (lower is better; difference = hurdle − paid bar-bins)

| metric | baseline mean | hurdle mean | paired diff [cluster 95% CI] | hurdle better |
|---|---|---|---|---|
{score_table}

## Diagnostics and limitations

- Future paid increments on the 455 units: {fut['n']} cells; positive {fut['positive']} ({fut['positive_share_pct']:.1f}%), zero {fut['zero']} ({fut['zero_share_pct']:.1f}%), negative {fut['negative']} ({fut['negative_share_pct']:.1f}%), non-positive {fut['nonpositive']} ({fut['nonpositive_share_pct']:.1f}%).
- **Limitation:** non-positive predictions reconstruct as zero; the hurdle cannot represent negative paid releases ({fut['negative_share_pct']:.1f}% of future cells).
- One-class fallback used on **{diag['hurdle_one_class_fallback_units']}** units (degenerate-zero severity on **{diag.get('hurdle_degenerate_zero_units', 0)}**); classifier fitted on {diag['hurdle_classifier_fitted_units']} units.
- Baseline route counts: `{diag['baseline_route_counts']}`; draws method counts: `{diag['baseline_draws_method_counts']}`; hurdle severity method counts: `{diag['hurdle_severity_method_counts']}`.
- Paid Chain Ladder reference on the same cells: mean reserve {artifact['chainladder_reference']['mean_chainladder']:.4g} vs actual mean {artifact['chainladder_reference']['mean_actual']:.4g}; median abs error {artifact['chainladder_reference']['median_abs_error_chainladder_pct']:.1f}% (diagnostic only).

## Run record

| field | value |
|---|---|
| command | `{artifact['command']}` |
| revision | `{artifact['git']['revision']}` (branch `{artifact['git']['branch']}`, dirty={str(artifact['git']['dirty']).lower()}) |
| environment | Python {artifact['environment']['python']}; `tabpfn=={artifact['environment']['packages'].get('tabpfn')}`, `chainladder=={artifact['environment']['packages'].get('chainladder')}`, `numpy=={artifact['environment']['packages'].get('numpy')}`, `pandas=={artifact['environment']['packages'].get('pandas')}`, `scikit-learn=={artifact['environment']['packages'].get('scikit-learn')}`, `torch=={artifact['environment']['packages'].get('torch')}`; device={artifact['environment']['device']}; workers={artifact['design']['workers']} |
| artifact | `artifact.json` |
| manifest | `manifest.json` |
| units | {artifact['n_units']} paired units in {artifact['n_clusters']} triangles; draws/unit {artifact['design']['draws']} |
| exclusions | 9 pre-declared partial-future units excluded; {artifact['n_units']}/{artifact['cohort']['n_units']} frozen units analysed |
"""


def _write_record(out_dir: pathlib.Path, *, status: str, command: str, git: dict, env: dict,
                  cohort: dict, reproduction: dict, args, artifact: dict | None,
                  inputs: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = out_dir / "artifact.json"
    rel_out = out_dir.relative_to(_ROOT) if out_dir.is_relative_to(_ROOT) else out_dir
    registered_run_command = f".venv/bin/python scripts/paid_hurdle.py --out-dir {rel_out}"
    design = _design(args)
    if artifact is None:
        artifact = {
            "issue": 44,
            "hypothesis": (
                "A two-stage per-cell paid-increment hurdle (positive/non-positive classifier plus "
                "log1p positive severity) repairs the zero-shot regression/zero-inflation distribution "
                "failure on the frozen 455 increment-complete units."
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
                "primary": "90/95 coverage within 2.2pp of nominal before widening, and pinball/CRPS better than paired paid bar-bins with cluster 95% CI entirely below 0",
                "nominal_90_pct": 90.0,
                "nominal_95_pct": 95.0,
                "margin_pp": paid_hurdle.BAR_MARGIN_PP,
                "band_90_pct": [90.0 - paid_hurdle.BAR_MARGIN_PP, 90.0 + paid_hurdle.BAR_MARGIN_PP],
                "band_95_pct": [95.0 - paid_hurdle.BAR_MARGIN_PP, 95.0 + paid_hurdle.BAR_MARGIN_PP],
                "falsifier": (
                    "95% coverage <= 86% or pinball/CRPS no better than baseline (mean diff >= 0 or "
                    "cluster CI includes 0) => REFUTED; otherwise UNRESOLVED; do not re-tune"
                ),
            },
            "result": None,
        }
        artifact_path.write_text(json.dumps(artifact, indent=2) + "\n")
        findings = _register_findings(cohort, command, env, git, out_dir, inputs)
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
        "issue": 44,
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
        "excluded_units": sorted(EXCLUDED_UNITS),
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
                    help="local Torch device; default cpu, cuda via pre-outcome amendment (no API spend)")
    ap.add_argument("--workers", type=int, default=1,
                    help="number of parallel unit-shard worker processes (default 1, sequential)")
    ap.add_argument("--worker-index", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--worker-count", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--validate-only", action="store_true",
                    help="validate frozen cohort and 455-unit paid sample, then exit")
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
        "model_cache_dir": os.environ.get("TABPFN_MODEL_CACHE_DIR"),
        "compute": device_info(args.device),
    }
    if args.device == "cuda":
        env["gpu"] = device_info(args.device)
    command = ".venv/bin/python scripts/paid_hurdle.py" + (
        " " + " ".join(sys.argv[1:]) if len(sys.argv) > 1 else ""
    )

    coverage_rows = load_jsonl(args.coverage)
    fleet_rows = load_jsonl(args.fleet)
    try:
        validate_cohort(coverage_rows, fleet_rows, expected=COHORT_BAR)
    except (CohortError, ValueError) as exc:
        say(f"REFUSED: {exc}")
        return 2

    if args.worker_index is None:
        import chainladder as cl
        sample = cl.load_sample("clrd")
        try:
            cohort, reproduction, included_rows, sample_checks = _preflight(
                sample, coverage_rows, fleet_rows
            )
        except (CohortError, ReproductionError, ValueError) as exc:
            say(f"REFUSED: {exc}")
            return 2
    else:
        # Workers re-check the frozen cohort cheaply, then process their share of the 455 paid units.
        cohort = validate_cohort(coverage_rows, fleet_rows, expected=COHORT_BAR)
        reproduction = {"matched": True, "rounded": None, "expected": dict(EXPECTED_POINT_ESTIMATES)}
        excluded = set(EXCLUDED_UNITS)
        included_rows = [r for r in coverage_rows if str(r["unit"]) not in excluded]
        sample_checks = []
        if len(included_rows) != EXPECTED_UNITS:
            print(f"REFUSED: worker sees {len(included_rows)} included units, expected {EXPECTED_UNITS}",
                  flush=True)
            return 2

    inputs = {
        "coverage": {"path": str(args.coverage), "sha256_16": sha256_16(args.coverage)},
        "fleet": {"path": str(args.fleet), "sha256_16": sha256_16(args.fleet)},
        "cohort_canonical_sha256_16": canonical_cohort_sha256_16(coverage_rows),
        "excluded_units": sorted(EXCLUDED_UNITS),
        "n_frozen_units": len(coverage_rows),
        "n_paid_sample_units": len(included_rows),
    }
    say(f"cohort: {cohort['n_units']} units in {cohort['n_triangles']} triangles "
        f"(sizes {cohort['cluster_sizes']}), canonical hash {cohort['cohort_sha256_16']}")
    say(f"point estimates reproduce from primitives: {reproduction['matched']}")
    say(f"paid analysis sample: {len(included_rows)}/{cohort['n_units']} units; "
        f"9 pre-declared partial-future units excluded; future increments verified on all included units")

    run_id = time.strftime("%Y%m%d-%H%M%S") + "_paid-hurdle"
    out_dir = args.out_dir or (_ROOT / "results" / "runs" / run_id)
    if not out_dir.is_absolute():
        out_dir = _ROOT / out_dir

    reason = _require_device(args.device)
    if reason:
        say(f"REFUSED: requested device {args.device!r} is unusable: {reason}")
        return 2

    if args.worker_index is not None:
        if args.worker_count is None or int(args.worker_count) <= 0:
            say("REFUSED: --worker-index requires a positive --worker-count")
            return 2
        return _worker_main(included_rows, args, out_dir)

    if args.validate_only:
        say("validate-only: frozen cohort and 455-unit paid sample validate; no model fitted")
        return 0

    if args.register_only:
        _write_record(
            out_dir, status="UNTESTED", command=command, git=git, env=env, cohort=cohort,
            reproduction=reproduction, args=args, artifact=None, inputs=inputs,
        )
        say("registered UNTESTED run record (no model fitted)")
        say(f"wrote {out_dir / 'FINDINGS.md'}, manifest.json, artifact.json")
        (out_dir / "run.log").write_text("\n".join(lines) + "\n")
        return 0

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
    _merge_part_files(units_path, included_rows)
    done: set[str] = {r["unit"] for r in _read_records(units_path) if "unit" in r}
    say(f"units already on disk: {len(done)}; draws/unit: {args.draws}; draw seed: {args.draw_seed}; "
        f"device: {args.device}; workers: {args.workers}")

    t0 = time.time()
    n_new = 0
    parallel_rc = 0
    try:
        if args.workers > 1:
            remaining = sum(1 for row in included_rows if row["unit"] not in done)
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
                rows_merged = _merge_part_files(units_path, included_rows)
                say(f"merged {len(rows_merged)} unit records after parallel run in "
                    f"{(time.time() - t0) / 60:.1f} min")
                if any(rc != 0 for rc in rcs):
                    parallel_rc = 1
            else:
                say("no new units to fit")
        else:
            import chainladder as cl
            sample = cl.load_sample("clrd")
            with units_path.open("a") as fh:
                for row in included_rows:
                    unit = row["unit"]
                    if unit in done:
                        continue
                    record = _unit_record(sample, row, args.draws, args.draw_seed, device=args.device)
                    fh.write(json.dumps(record) + "\n")
                    fh.flush()
                    if "error" in record:
                        say(f"  unit failed: {unit}: {record['error']}")
                        continue
                    n_new += 1
                    if n_new % 10 == 0:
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

    error_rows = [r for r in rows if "error" in r]
    if error_rows:
        say(f"REFUSED: {len(error_rows)} unit(s) recorded errors; first: {error_rows[0]['unit']}: "
            f"{error_rows[0]['error']}")
        return 2
    if len(rows) != EXPECTED_UNITS:
        say(f"REFUSED: {len(rows)} unit records on disk, expected {EXPECTED_UNITS}")
        return 2
    bad_route = [
        r["unit"] for r in rows
        if (r.get("baseline") or {}).get("distribution_route") != "exact"
        or (r.get("baseline") or {}).get("draws_method") != "bar-bins"
    ]
    if bad_route:
        say(f"REFUSED: {len(bad_route)} unit(s) did not use baseline exact/bar-bins "
            f"(first {bad_route[:3]}) -- stopping before comparison")
        return 2

    try:
        result = paid_hurdle.analyze_units(
            rows, resamples=args.resamples, seed=args.seed, expected_n=EXPECTED_UNITS
        )
    except (ValueError, ReproductionError) as exc:
        say(f"REFUSED: {exc}")
        return 2

    artifact = {
        "issue": 44,
        "hypothesis": (
            "A two-stage per-cell paid-increment hurdle (positive/non-positive classifier plus "
            "log1p positive severity) repairs the zero-shot regression/zero-inflation distribution "
            "failure on the frozen 455 increment-complete units."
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
            "paid_sample_validation": {
                "n_frozen_units": len(coverage_rows),
                "n_excluded_units": len(EXCLUDED_UNITS),
                "n_included_units": len(included_rows),
                "excluded_units": sorted(EXCLUDED_UNITS),
                "all_included_future_increments_complete": True,
            },
        },
        "design": _design(args),
        "inference": {
            "method": "triangle-level cluster bootstrap, percentile 95% CI, binomial interval alongside",
            "resampling_unit": "triangle (keep all units of each sampled triangle)",
            "n_resamples": args.resamples,
            "seed": args.seed,
        },
        "n_units": result["n_units"],
        "n_clusters": result["n_clusters"],
        "coverage": result["coverage"],
        "tail_diagnostics": result["tail_diagnostics"],
        "scoring": result["scoring"],
        "bar": result["bar"],
        "falsifier": result["falsifier"],
        "diagnostics": _diagnostics_from_rows(rows),
        "chainladder_reference": _chainladder_summary(rows),
        "verdict": result["verdict"],
        "decision": result["decision"],
        "seconds": time.time() - started,
    }

    _write_record(
        out_dir, status="COMPLETE", command=command, git=git, env=env, cohort=cohort,
        reproduction=reproduction, args=args, artifact=artifact, inputs=inputs,
    )
    say("")
    say(f"90% coverage hurdle: {result['coverage']['hurdle']['90']['estimate_pct']:.2f}% "
        f"(cluster CI [{result['coverage']['hurdle']['90']['cluster_ci95_pct'][0]:.2f}, "
        f"{result['coverage']['hurdle']['90']['cluster_ci95_pct'][1]:.2f}])")
    say(f"95% coverage hurdle: {result['coverage']['hurdle']['95']['estimate_pct']:.2f}% "
        f"(cluster CI [{result['coverage']['hurdle']['95']['cluster_ci95_pct'][0]:.2f}, "
        f"{result['coverage']['hurdle']['95']['cluster_ci95_pct'][1]:.2f}])")
    say(f"paired CRPS diff (hurdle - paid bar-bins): "
        f"{result['scoring']['crps']['difference_mean_hurdle_minus_baseline']:+.4g}")
    say(f"falsifier hit: {result['falsifier']['falsifier_hit']}; "
        f"verdict: {result['verdict']} / {result['decision']}")
    say(f"wrote {out_dir / 'FINDINGS.md'}, manifest.json, artifact.json, units.jsonl")
    (out_dir / "run.log").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
