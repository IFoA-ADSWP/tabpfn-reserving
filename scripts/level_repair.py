"""H1 / R1 (#35): exposure-anchored level repair with a Bornhuetter-Ferguson/CapeCod prior.

The registered run re-anchors the direct arm's delta target to `premium * a-priori loss ratio *
%developed` (premium per origin from `EarnedPremDIR`; a-priori LR from the anchor's mature origins; the
%developed fraction from the anchor's own volume-weighted factors).  Everything else in the direct arm and
the frozen anchors are held fixed.  The paired null is **BF's own reserve on the same cells**, not Chain
Ladder's.

The script refuses (exit 2) before any model fit if the frozen 464-unit cohort or its recorded point
estimates do not reproduce, reusing `tabpfn_reserving.cluster`.  It writes a run directory under
`results/runs/<id>_r1-level/` with `FINDINGS.md`, `manifest.json`, `run.log`, the per-unit `units.jsonl`
and the `level_repair.json` artifact.  `--register-only` records the pre-registration as UNTESTED without
fitting anything; the default invocation performs the registered 464-unit run.

    .venv/bin/python scripts/level_repair.py                 # 464-unit run (300 draws/unit default)
    .venv/bin/python scripts/level_repair.py --draws 0       # point-only (~0.85 h)
    .venv/bin/python scripts/level_repair.py --validate-only # cohort/reproduction gate only
    .venv/bin/python scripts/level_repair.py --register-only # write UNTESTED run record, no fits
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

from tabpfn_reserving import arm  # noqa: E402
from tabpfn_reserving.cluster import (  # noqa: E402
    COHORT_BAR,
    DEFAULT_RESAMPLES,
    DEFAULT_SEED,
    EXPECTED_POINT_ESTIMATES,
    LEVELS,
    CohortError,
    ReproductionError,
    bootstrap_indices,
    canonical_cohort_sha256_16,
    closer_than_baseline_outcomes,
    cluster_bootstrap,
    load_jsonl,
    median_move_off_reference_pct,
    reproduce_point_estimates,
    sha256_16,
    validate_cohort,
)
from tabpfn_reserving.triangle import (  # noqa: E402
    BF_MATURE_AGE,
    Triangle,
    bf_prior_reserve,
    direct_training_rows,
    factor_reserve,
    target_ages,
)

COLUMN = "IncurLoss"
DEFAULT_DRAWS = 300
DEFAULT_DRAW_SEED = 0
BAR_RATE_PCT = 38.8
BAR_FLOOR_PP = 2.3
RECORDED_MEDIAN_MOVE_PCT = 141.8
EXPECTED_UNITS = 464
MIN_TRAIN_ROWS = 5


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
    names = ("tabpfn", "chainladder", "numpy", "pandas", "matplotlib")
    versions = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _summary(result: dict, nominal: float | None = None) -> dict:
    def pct(value: float) -> float:
        return 100.0 * float(value)

    out = {
        "estimate_pct": pct(result["estimate"]),
        "n_units": result["n_units"],
        "n_clusters": result["n_clusters"],
        "n_resamples": result["n_resamples"],
        "binomial_se_pct": pct(result["binomial_se"]),
        "binomial_ci95_pct": [pct(result["binomial_ci_low"]), pct(result["binomial_ci_high"])],
        "bootstrap_se_pct": pct(result["bootstrap_se"]),
        "cluster_ci95_pct": [pct(result["cluster_ci_low"]), pct(result["cluster_ci_high"])],
        "binomial_width_pct": pct(result["binomial_width"]),
        "cluster_width_pct": pct(result["cluster_width"]),
        "width_ratio_cluster_over_binomial": float(result["width_ratio"]),
        "design_effect": float(result["design_effect"]),
        "icc": float(result["icc"]),
        "design_effect_anova": float(result["design_effect_anova"]),
        "m0": float(result["m0"]),
        "mean_cluster_size": float(result["mean_cluster_size"]),
    }
    if nominal is not None:
        out["nominal_pct"] = 100.0 * float(nominal)
        out["z_binomial"] = float(result["z_binomial"])
        out["z_cluster"] = float(result["z_cluster"])
    return out


def _coverage_bounds(samples: np.ndarray, actual: float) -> dict:
    out = {}
    for lv in LEVELS:
        lo, hi = np.quantile(samples, [(1 - lv / 100.0) / 2.0, 1 - (1 - lv / 100.0) / 2.0])
        out[f"lo_{lv}"] = float(lo)
        out[f"hi_{lv}"] = float(hi)
        out[f"covered_{lv}"] = bool(lo <= actual <= hi)
    return out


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


def _load_cohort_triangles(coverage_rows) -> dict[str, Triangle]:
    """Load the trimmed triangles for the frozen cohort and verify unit observables reproduce."""
    import chainladder as cl

    sample = cl.load_sample("clrd")
    out: dict[str, Triangle] = {}
    for row in coverage_rows:
        out[row["unit"]] = _load_unit_triangle(sample, row)
    return out


def _fit_unit(tri: Triangle, anchor: int, draws: int, draw_seed: int) -> dict:
    ga = tri.global_factors(tri.known(anchor))
    tgt = target_ages(tri.n, "backtest")
    prior = bf_prior_reserve(tri, anchor, gf=ga, targets=tgt, return_terms=True)
    bf_reserve = float(prior["reserve"])
    train = list(range(2, max(3, anchor)))
    X, y = direct_training_rows(tri, train, target="bf", known_until=anchor)
    if len(y) < MIN_TRAIN_ROWS:
        raise ValueError(f"too few training rows for BF direct arm ({len(y)})")
    model = arm.make_model("local")
    model.fit(X, y)
    rng = np.random.default_rng(draw_seed)
    out = arm.reserve_direct(model, tri, anchor, draws, rng, target="bf", targets=tgt)
    # The model's own reserve is NOT the prior reserve: it is the fitted correction to it.
    # Check the prior that the arm reconstructed internally (the value a 1.0 correction maps to).
    prior_in_arm = float(out["bf_prior_reserve"])
    if not np.isclose(prior_in_arm, bf_reserve, rtol=1e-9, atol=1e-9):
        raise RuntimeError(
            f"BF prior reserve inside arm {prior_in_arm} != standalone prior {bf_reserve}"
        )
    return {"out": out, "bf_reserve": bf_reserve, "prior": prior, "n_rows": int(len(y))}


def analyze_units(
    rows: list[dict],
    *,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    expected_n: int | None = EXPECTED_UNITS,
    bar_pct: float = BAR_RATE_PCT,
    floor_pp: float = BAR_FLOOR_PP,
    recorded_median_move_pct: float = RECORDED_MEDIAN_MOVE_PCT,
) -> dict:
    """Paired closer-than-BF inference and secondary endpoints from per-unit primitives only."""
    usable = [
        r for r in rows
        if all(np.isfinite(float(r.get(k, np.nan))) for k in ("actual", "point", "bf"))
    ]
    if expected_n is not None and len(usable) != expected_n:
        raise ValueError(
            f"expected {expected_n} paired units, got {len(usable)} -- refusing a partial verdict"
        )
    if not usable:
        raise ValueError("no paired units to analyse")

    actual = np.array([float(r["actual"]) for r in usable])
    point = np.array([float(r["point"]) for r in usable])
    bf = np.array([float(r["bf"]) for r in usable])
    cl = np.array([float(r["chainladder"]) for r in usable])
    clusters = np.array([str(r["triangle"]) for r in usable], dtype=object)

    outcomes = closer_than_baseline_outcomes(actual, point, bf)
    keys = sorted(set(clusters.tolist()))
    indices = bootstrap_indices(len(keys), resamples, seed)
    primary = cluster_bootstrap(
        outcomes, clusters, n_resamples=resamples, seed=seed, indices=indices
    )
    primary_summary = _summary(primary)
    rate_pct = primary_summary["estimate_pct"]
    low = bar_pct - floor_pp
    high = bar_pct + floor_pp
    clears_bar = bool(rate_pct > high)
    inside_band = bool(low <= rate_pct <= high)
    below_band = bool(rate_pct < low)
    falsifier_hit = inside_band
    median_move_off_cl = median_move_off_reference_pct(point, cl)
    median_move_bf_off_cl = median_move_off_reference_pct(bf, cl)
    median_move_falls = bool(median_move_off_cl < recorded_median_move_pct)

    denom = np.maximum(np.abs(actual), 1e-12)
    err_arm = 100.0 * np.abs(point - actual) / denom
    err_bf = 100.0 * np.abs(bf - actual) / denom
    err_cl = 100.0 * np.abs(cl - actual) / denom
    paired_diff = err_arm - err_bf
    paired_diff_cl = err_arm - err_cl

    coverage = {}
    if all(f"lo_{lv}" in usable[0] for lv in LEVELS):
        for lv in LEVELS:
            cover = np.array(
                [1.0 if float(r[f"lo_{lv}"]) <= float(r["actual"]) <= float(r[f"hi_{lv}"])
                 else 0.0 for r in usable],
                dtype=float,
            )
            cov_result = cluster_bootstrap(
                cover, clusters, n_resamples=resamples, seed=seed, nominal=lv / 100.0,
                indices=indices,
            )
            coverage[str(lv)] = _summary(cov_result, nominal=lv / 100.0)

    if clears_bar and median_move_falls:
        verdict = "CONFIRMED"
    elif clears_bar:
        verdict = "UNRESOLVED"
    else:
        verdict = "REFUTED"

    return {
        "n_units": len(usable),
        "n_clusters": len(keys),
        "primary_closer_than_bf": primary_summary,
        "falsifier": {
            "bar_rate_pct": bar_pct,
            "noise_floor_pp": floor_pp,
            "bar_low_pct": low,
            "bar_high_pct": high,
            "clears_bar_above_high": clears_bar,
            "inside_noise_floor_band": inside_band,
            "below_band": below_band,
            "falsifier_hit": falsifier_hit,
        },
        "secondary": {
            "median_move_off_chainladder_pct": median_move_off_cl,
            "median_move_bf_baseline_off_chainladder_pct": median_move_bf_off_cl,
            "recorded_median_move_off_chainladder_pct": recorded_median_move_pct,
            "median_move_falls": median_move_falls,
            "paired_error_diff_vs_bf_median_pp": float(np.median(paired_diff)),
            "paired_error_diff_vs_bf_mean_pp": float(np.mean(paired_diff)),
            "paired_error_diff_vs_chainladder_median_pp": float(np.median(paired_diff_cl)),
            "paired_error_diff_vs_chainladder_mean_pp": float(np.mean(paired_diff_cl)),
            "median_abs_error_arm_pct": float(np.median(err_arm)),
            "median_abs_error_bf_pct": float(np.median(err_bf)),
            "median_abs_error_chainladder_pct": float(np.median(err_cl)),
        },
        "coverage": coverage,
        "verdict": verdict,
    }


def _register_findings(cohort: dict, command: str, env: dict, git: dict,
                       out_dir: pathlib.Path) -> str:
    rel_out = out_dir.relative_to(_ROOT) if out_dir.is_relative_to(_ROOT) else out_dir
    real_command = f".venv/bin/python scripts/level_repair.py --out-dir {rel_out}"
    return f"""# H1 / R1 (#35) — exposure-anchored level repair with a BF/CapeCod prior — **UNTESTED**

> **Status: UNTESTED.** This run record registers the design and pre-registered bar for H1 / R1; no model
> was fitted and no result is claimed. The registered 464-unit run has not been executed in this sandbox.

## Design (pre-registered)

- **Question.** Does re-anchoring the direct arm's delta target to a Bornhuetter-Ferguson/CapeCod prior
  stop the model inventing a level where it should make a correction?
- **Prior.** `premium × a-priori loss ratio × %developed`:
  - premium per origin from `EarnedPremDIR` (age-0 cell, anchor-observable);
  - a-priori loss ratio = CapeCod aggregate over the anchor's mature origins
    (`age = anchor - origin >= {BF_MATURE_AGE}`), `sum(loss) / sum(premium × %developed)`;
  - `%developed = 1 / anchor factor(age -> ultimate)`, from the anchor's own volume-weighted factors.
- **Arms.** The direct arm, features, anchors and frozen 464 units are unchanged; only the delta target is
  re-anchored so a prediction of `1.0` reproduces the BF prior's reserve.
- **Paired null.** The BF prior's own reserve on the same cells, **not** Chain Ladder.
- **Primary endpoint.** Paired closer-than-BF rate over the frozen 464 units; bar: above the recorded
  noise floor **{BAR_RATE_PCT}% ± {BAR_FLOOR_PP}pp** (upper threshold {BAR_RATE_PCT + BAR_FLOOR_PP:.1f}%).
- **Secondary endpoints.** Median move off Chain Ladder (recorded {RECORDED_MEDIAN_MOVE_PCT}%);
  90/95 coverage; paired error differences. Secondary, not primary.
- **Inference.** Triangle-level cluster bootstrap (B = {DEFAULT_RESAMPLES}, seed {DEFAULT_SEED}, all units of
  each resampled triangle) with binomial intervals reported alongside for continuity.
- **Falsifier.** If the paired rate stays inside the {BAR_RATE_PCT}% ± {BAR_FLOOR_PP}pp band, the
  exposure-anchored level family is dropped — do not re-tune.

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
| command | `{command}` |
| registered run command | `{real_command}` |
| revision | `{git['revision']}` (branch `{git['branch']}`, dirty={str(git['dirty']).lower()}) |
| environment | Python {platform.python_version()}; `tabpfn=={env['packages'].get('tabpfn')}`, `chainladder=={env['packages'].get('chainladder')}`, `numpy=={env['packages'].get('numpy')}`, `pandas=={env['packages'].get('pandas')}` |
| run directory | `{rel_out}` |
| artifact | expected `level_repair.json` (status UNTESTED; no result) |
| manifest | `manifest.json` |

The real registered run writes its fitted result to the same directory (`--out-dir`), replacing the
UNTESTED artifact with the paired inference and the per-unit `units.jsonl`. Nothing in this record is a
result.
"""


def _complete_findings(artifact: dict, out_dir: pathlib.Path) -> str:
    p = artifact["primary_closer_than_bf"]
    s = artifact["secondary"]
    bar = artifact["falsifier"]
    cov_lines = []
    for lv, c in artifact.get("coverage", {}).items():
        cov_lines.append(
            f"| {lv}% | {c['estimate_pct']:.1f}% | "
            f"[{c['binomial_ci95_pct'][0]:.2f}, {c['binomial_ci95_pct'][1]:.2f}] | "
            f"[{c['cluster_ci95_pct'][0]:.2f}, {c['cluster_ci95_pct'][1]:.2f}] | "
            f"{c['design_effect']:.3f} |"
        )
    cov_table = "\n".join(cov_lines) if cov_lines else "| — | no draws in this run | | | |"
    return f"""# H1 / R1 (#35) — exposure-anchored level repair with a BF/CapeCod prior — **{artifact['verdict']}**

## Registered result

| endpoint | value |
|---|---|
| paired closer-than-BF rate | **{p['estimate_pct']:.1f}%** (binomial 95% CI [{p['binomial_ci95_pct'][0]:.2f}, {p['binomial_ci95_pct'][1]:.2f}]; cluster 95% CI [{p['cluster_ci95_pct'][0]:.2f}, {p['cluster_ci95_pct'][1]:.2f}]) |
| pre-registered bar | > {bar['bar_high_pct']:.1f}% (recorded {bar['bar_rate_pct']}% ± {bar['noise_floor_pp']}pp); clears={bar['clears_bar_above_high']}, falsifier_hit={bar['falsifier_hit']} |
| median move off Chain Ladder | **{s['median_move_off_chainladder_pct']:.1f}%** (recorded {s['recorded_median_move_off_chainladder_pct']}%; falls={s['median_move_falls']}) |
| paired error difference vs BF | median {s['paired_error_diff_vs_bf_median_pp']:+.1f}pp, mean {s['paired_error_diff_vs_bf_mean_pp']:+.1f}pp |
| median abs error | arm {s['median_abs_error_arm_pct']:.1f}% · BF {s['median_abs_error_bf_pct']:.1f}% · CL {s['median_abs_error_chainladder_pct']:.1f}% |
| verdict | **{artifact['verdict']}** |

## Secondary coverage (paired, same units/anchors)

| level | empirical | binomial 95% CI | cluster 95% CI | design effect |
|---|---|---|---|---|
{cov_table}

## Run record

| field | value |
|---|---|
| command | `{artifact['command']}` |
| revision | `{artifact['git']['revision']}` (branch `{artifact['git']['branch']}`, dirty={str(artifact['git']['dirty']).lower()}) |
| environment | Python {artifact['environment']['python']}; `tabpfn=={artifact['environment']['packages'].get('tabpfn')}`, `chainladder=={artifact['environment']['packages'].get('chainladder')}`, `numpy=={artifact['environment']['packages'].get('numpy')}`, `pandas=={artifact['environment']['packages'].get('pandas')}` |
| artifact | `level_repair.json` |
| manifest | `manifest.json` |
| units | {artifact['n_units']} paired units in {artifact['n_clusters']} triangles; draws/unit {artifact['design']['draws']} |
"""


def _write_record(out_dir: pathlib.Path, *, status: str, command: str, git: dict, env: dict,
                  cohort: dict, reproduction: dict, args, artifact: dict | None,
                  inputs: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = out_dir / "level_repair.json"
    rel_out = out_dir.relative_to(_ROOT) if out_dir.is_relative_to(_ROOT) else out_dir
    registered_run_command = f".venv/bin/python scripts/level_repair.py --out-dir {rel_out}"
    if artifact is None:
        artifact = {
            "issue": 35,
            "hypothesis": (
                "Re-anchoring the direct-arm delta target to a BF/CapeCod prior stops the model inventing "
                "a level where it should make a correction."
            ),
            "status": "UNTESTED",
            "verdict": "UNTESTED",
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
            "design": {
                "model": "arm.make_model('local') = TabPFNRegressor(device='cpu')",
                "column": COLUMN,
                "target": "bf",
                "paired_baseline": "BF/CapeCod prior reserve on the same cells",
                "features": "direct, unchanged",
                "anchors": "frozen cohort anchors, last three diagonals held out",
                "training_anchors": "range(2, max(3, anchor))",
                "known_until": "anchor",
                "mature_age": BF_MATURE_AGE,
                "draws": args.draws,
                "draw_seed": args.draw_seed,
                "bootstrap_seed": args.seed,
                "resamples": args.resamples,
            },
            "bar": {
                "primary": "paired closer-than-BF rate over the frozen 464 units",
                "rate_pct": BAR_RATE_PCT,
                "noise_floor_pp": BAR_FLOOR_PP,
                "secondary_median_move_off_chainladder_pct": RECORDED_MEDIAN_MOVE_PCT,
                "falsifier": (
                    "if the paired rate stays inside 38.8% ± 2.3pp, drop the level-anchoring family; "
                    "do not re-tune"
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
        "issue": 35,
        "status": status,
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
    ap.add_argument("--validate-only", action="store_true",
                    help="validate the frozen cohort and point estimates, then exit")
    ap.add_argument("--register-only", action="store_true",
                    help="write an UNTESTED run record and artifact without fitting")
    args = ap.parse_args()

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
        "pins": {"tabpfn": "9.0.0", "chainladder": "0.10.1", "numpy": "2.5.3", "pandas": "2.3.3"},
    }
    command = ".venv/bin/python scripts/level_repair.py" + (
        " " + " ".join(sys.argv[1:]) if len(sys.argv) > 1 else ""
    )

    coverage_rows = load_jsonl(args.coverage)
    fleet_rows = load_jsonl(args.fleet)
    try:
        cohort, reproduction, _ = _preflight_units(coverage_rows, fleet_rows)
    except (CohortError, ReproductionError) as exc:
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
    say("paired baseline: BF/CapeCod prior reserve on the same cells (not Chain Ladder)")

    if args.validate_only:
        say("validate-only: cohort and recorded point estimates reproduce; no model fitted")
        return 0

    run_id = time.strftime("%Y%m%d-%H%M%S") + "_r1-level"
    out_dir = args.out_dir or (_ROOT / "results" / "runs" / run_id)
    if not out_dir.is_absolute():
        out_dir = _ROOT / out_dir

    if args.register_only:
        try:
            _load_cohort_triangles(coverage_rows)
        except ReproductionError as exc:
            say(f"REFUSED: {exc}")
            return 2
        _write_record(
            out_dir, status="UNTESTED", command=command, git=git, env=env, cohort=cohort,
            reproduction=reproduction, args=args, artifact=None, inputs=inputs,
        )
        say("registered UNTESTED run record (no model fitted)")
        say(f"wrote {out_dir / 'FINDINGS.md'}, manifest.json, level_repair.json")
        (out_dir / "run.log").write_text("\n".join(lines) + "\n")
        return 0

    # Lazy fleet access: holding all 257 triangles plus the TabPFN model exceeded the 2 GB
    # sandbox container on 2026-12-15. Load only the triangle a unit names, by its #i index.
    import chainladder as cl

    sample = cl.load_sample("clrd")

    # Preflight the prior itself on every frozen unit so a bad input stops before the first fit.
    try:
        for row in coverage_rows:
            tri = _load_unit_triangle(sample, row)
            anchor = int(row["anchor"])
            ga = tri.global_factors(tri.known(anchor))
            prior = bf_prior_reserve(
                tri, anchor, gf=ga, targets=target_ages(tri.n, "backtest"), return_terms=True
            )
            if not np.isfinite(float(prior["reserve"])):
                raise ReproductionError(f"unit {row['unit']!r}: BF prior reserve is not finite")
            del tri
    except (ValueError, ReproductionError) as exc:
        say(f"REFUSED: {exc}")
        return 2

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

    done: set[str] = set()
    if units_path.exists():
        for line in units_path.read_text().splitlines():
            try:
                done.add(json.loads(line)["unit"])
            except Exception:  # noqa: BLE001
                pass
    say(f"units already on disk: {len(done)}; draws/unit: {args.draws}; draw seed: {args.draw_seed}")

    t0 = time.time()
    n_new = 0
    try:
        with units_path.open("a") as fh:
            for row in coverage_rows:
                unit = row["unit"]
                if unit in done:
                    continue
                try:
                    tri = _load_unit_triangle(sample, row)
                    anchor = int(row["anchor"])
                    fitted = _fit_unit(tri, anchor, args.draws, args.draw_seed)
                except Exception as exc:  # noqa: BLE001
                    record = {
                        "unit": unit, "triangle": row["triangle"], "n": int(tri.n),
                        "anchor": anchor, "horizon": int(row["horizon"]),
                        "actual": float(row["actual"]), "chainladder": float(row["chainladder"]),
                        "error": f"{type(exc).__name__}: {str(exc)[:160]}",
                    }
                    fh.write(json.dumps(record) + "\n")
                    fh.flush()
                    say(f"  unit failed: {unit}: {record['error']}")
                    continue
                out = fitted["out"]
                prior = fitted["prior"]
                samples = out["samples"]
                actual = float(row["actual"])
                point = float(out["reserve"])
                bf_reserve = float(fitted["bf_reserve"])
                cl_reserve = float(row["chainladder"])
                record = {
                    "unit": unit, "triangle": row["triangle"], "n": int(tri.n),
                    "anchor": anchor, "horizon": int(row["horizon"]), "actual": actual,
                    "point": point, "bf": bf_reserve, "chainladder": cl_reserve,
                    "draws": int(args.draws), "n_train_rows": int(fitted["n_rows"]),
                    "apriori_loss_ratio": float(prior["apriori_loss_ratio"]),
                    "mature_origins": [int(a) for a in prior["mature_origins"]],
                    "error_point_pct": 100.0 * (point - actual) / actual,
                    "error_bf_pct": 100.0 * (bf_reserve - actual) / actual,
                    "error_chainladder_pct": 100.0 * (cl_reserve - actual) / actual,
                }
                if samples is not None and np.isfinite(samples).all():
                    record["median"] = float(np.median(samples))
                    record["mean"] = float(np.mean(samples))
                    record.update(_coverage_bounds(np.asarray(samples), actual))
                fh.write(json.dumps(record) + "\n")
                fh.flush()
                n_new += 1
                if n_new % 20 == 0:
                    say(f"  {n_new} new units | {(time.time() - t0) / 60:.1f} min | "
                        f"{row['triangle'][:36]} k={anchor}")
    finally:
        lock_path.unlink(missing_ok=True)

    rows = [json.loads(l) for l in units_path.read_text().splitlines() if l.strip()]
    say(f"wrote {n_new} new units ({len(rows)} total) in {(time.time() - t0) / 60:.1f} min")

    try:
        result = analyze_units(rows, resamples=args.resamples, seed=args.seed,
                               expected_n=EXPECTED_UNITS)
    except ValueError as exc:
        say(f"REFUSED: {exc}")
        return 2

    artifact = {
        "issue": 35,
        "hypothesis": (
            "Re-anchoring the direct-arm delta target to a BF/CapeCod prior stops the model inventing a "
            "level where it should make a correction."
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
            "model": "arm.make_model('local') = TabPFNRegressor(device='cpu')",
            "column": COLUMN,
            "target": "bf",
            "paired_baseline": "BF/CapeCod prior reserve on the same cells",
            "features": "direct, unchanged",
            "anchors": "frozen cohort anchors, last three diagonals held out",
            "training_anchors": "range(2, max(3, anchor))",
            "known_until": "anchor",
            "mature_age": BF_MATURE_AGE,
            "draws": args.draws,
            "draw_seed": args.draw_seed,
            "bootstrap_seed": args.seed,
            "resamples": args.resamples,
        },
        "inference": {
            "method": "triangle-level cluster bootstrap, percentile 95% CI, binomial interval alongside",
            "resampling_unit": "triangle (keep all units of each sampled triangle)",
            "n_resamples": args.resamples,
            "seed": args.seed,
        },
        **result,
        "seconds": time.time() - started,
    }

    _write_record(
        out_dir, status="COMPLETE", command=command, git=git, env=env, cohort=cohort,
        reproduction=reproduction, args=args, artifact=artifact, inputs=inputs,
    )
    say("")
    say(f"paired closer-than-BF: {result['primary_closer_than_bf']['estimate_pct']:.2f}% "
        f"(binomial [{result['primary_closer_than_bf']['binomial_ci95_pct'][0]:.2f}, "
        f"{result['primary_closer_than_bf']['binomial_ci95_pct'][1]:.2f}], cluster "
        f"[{result['primary_closer_than_bf']['cluster_ci95_pct'][0]:.2f}, "
        f"{result['primary_closer_than_bf']['cluster_ci95_pct'][1]:.2f}])")
    say(f"falsifier hit: {result['falsifier']['falsifier_hit']}; "
        f"median move off CL: {result['secondary']['median_move_off_chainladder_pct']:.1f}%; "
        f"verdict: {result['verdict']}")
    say(f"wrote {out_dir / 'FINDINGS.md'}, manifest.json, level_repair.json, units.jsonl")
    (out_dir / "run.log").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
