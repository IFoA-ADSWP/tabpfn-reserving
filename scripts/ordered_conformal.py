"""P3 (#45): ordered / cluster-blocked conformal recalibration of recorded reserve intervals.

Arithmetic-only local CPU runner for `docs/preregistration-ordered-conformal.md`. It validates the frozen
464-unit / 257-triangle cohort and point-estimate reproduction, applies the pre-registered deterministic
triangle split and horizon-stratified conformal score, runs the 1,000-permutation within-horizon placebo,
computes coverage/gap/width and triangle-cluster bootstrap intervals, and writes the run record under
`results/runs/<timestamp>_ordered-conformal/`.

No model is fitted, no API call is made, and no GPU is used.

    .venv/bin/python scripts/ordered_conformal.py
    .venv/bin/python scripts/ordered_conformal.py --validate-only
    .venv/bin/python scripts/ordered_conformal.py --out-dir results/runs/<id>_ordered-conformal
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

from tabpfn_reserving import ordered_conformal as oc  # noqa: E402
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

EXPECTED_COVERAGE_SHA16 = "48ced99e64455752"
EXPECTED_FLEET_SHA16 = "1804170a0e968ed0"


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
    names = ("numpy", "pandas", "scikit-learn", "matplotlib")
    out = {}
    for name in names:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def _verify_split(info: dict) -> None:
    checks = {
        "calibration_triangles": oc.CALIBRATION_TRIANGLES,
        "evaluation_triangles": oc.EXPECTED_TRIANGLES - oc.CALIBRATION_TRIANGLES,
        "calibration_units": oc.EXPECTED_CAL_UNITS,
        "evaluation_units": oc.EXPECTED_EVAL_UNITS,
        "calibration_horizons": oc.EXPECTED_CAL_HORIZONS,
        "evaluation_horizons": oc.EXPECTED_EVAL_HORIZONS,
        "calibration_unit_hash": oc.EXPECTED_CAL_HASH,
        "evaluation_unit_hash": oc.EXPECTED_EVAL_HASH,
    }
    mismatches = [f"{k}: {info.get(k)!r} != {want!r}" for k, want in checks.items()
                  if info.get(k) != want]
    if mismatches:
        raise oc.ConformalError("pre-registered split does not match frozen data: " + "; ".join(mismatches))


def _preflight(coverage_path: pathlib.Path, fleet_path: pathlib.Path):
    cov_sha = sha256_16(coverage_path)
    fleet_sha = sha256_16(fleet_path)
    if cov_sha != EXPECTED_COVERAGE_SHA16:
        raise oc.ConformalError(f"coverage sha256_16 {cov_sha} != expected {EXPECTED_COVERAGE_SHA16}")
    if fleet_sha != EXPECTED_FLEET_SHA16:
        raise oc.ConformalError(f"fleet sha256_16 {fleet_sha} != expected {EXPECTED_FLEET_SHA16}")
    rows = load_jsonl(coverage_path)
    fleet_rows = load_jsonl(fleet_path)
    cohort = validate_cohort(rows, fleet_rows, expected=COHORT_BAR)
    reproduction = reproduce_point_estimates(rows, fleet_rows, expected=EXPECTED_POINT_ESTIMATES)
    intervals = oc.validate_intervals(rows)
    split = oc.split_triangles(rows)
    _verify_split(split["info"])
    inputs = {
        "coverage": {"path": str(coverage_path), "sha256_16": cov_sha},
        "fleet": {"path": str(fleet_path), "sha256_16": fleet_sha},
        "cohort_canonical_sha256_16": canonical_cohort_sha256_16(rows),
    }
    return rows, cohort, reproduction, intervals, split, inputs


def _post_width_medians(eval_arrays, post_bounds) -> dict:
    out = {}
    for p in oc.LEVELS:
        widths = np.concatenate([post_bounds[h][p]["width"] for h in sorted(post_bounds)])
        out[str(p)] = float(np.median(widths))
    return out


def _unit_records(rows, split, quantiles, pre_bounds, post_bounds, eval_arrays):
    cal_by_unit = {r["unit"] for r in split["calibration_rows"]}
    eval_index = {}
    for h, data in eval_arrays.items():
        for i, unit in enumerate(data["units"]):
            eval_index[unit] = (h, i)
    out = []
    for row in rows:
        unit = str(row["unit"])
        rec = {
            "unit": unit,
            "triangle": str(row["triangle"]),
            "horizon": int(row["horizon"]),
            "actual": float(row["actual"]),
            "split": "calibration" if unit in cal_by_unit else "evaluation",
        }
        for p in oc.LEVELS:
            rec[f"lo_{p}"] = float(row[f"lo_{p}"])
            rec[f"hi_{p}"] = float(row[f"hi_{p}"])
            rec[f"covered_{p}"] = bool(row[f"covered_{p}"])
            rec[f"width_{p}"] = float(row[f"hi_{p}"]) - float(row[f"lo_{p}"])
        if unit in eval_index:
            h, i = eval_index[unit]
            for p in oc.LEVELS:
                q = quantiles[(h, p)]
                pb = post_bounds[h][p]
                rec[f"cal_lo_{p}"] = float(pb["lo"][i])
                rec[f"cal_hi_{p}"] = float(pb["hi"][i])
                rec[f"cal_covered_{p}"] = bool(pb["covered"][i])
                rec[f"cal_invalid_{p}"] = bool(pb["invalid"][i])
                rec[f"q_upper_{p}"] = float(q["q_upper"])
                rec[f"q_lower_{p}"] = float(q["q_lower"])
        out.append(rec)
    return out


def _write_findings(artifact: dict, out_dir: pathlib.Path) -> str:
    post = artifact["post"]
    pre = artifact["pre"]
    verdict = artifact["verdict"]
    decision = artifact["decision"]
    checks = artifact["bar_checks"]
    fals = artifact["falsifier_checks"]
    boot = artifact["bootstrap"]
    wid = artifact["widths"]
    placebo = artifact["placebo"]
    cov_lines = []
    for p in oc.LEVELS:
        pre_c = boot["coverage"]["pre"][str(p)]
        post_c = boot["coverage"]["post"][str(p)]
        cov_lines.append(
            f"| {p}% | {pre_c['estimate_pct']:.1f}% [{pre_c['cluster_ci95_pct'][0]:.2f}, "
            f"{pre_c['cluster_ci95_pct'][1]:.2f}] | {post_c['estimate_pct']:.1f}% "
            f"[{post_c['cluster_ci95_pct'][0]:.2f}, {post_c['cluster_ci95_pct'][1]:.2f}] | "
            f"{pre['coverage'][str(p)]['abs_gap_pct']:.1f}pp → "
            f"{post['coverage'][str(p)]['abs_gap_pct']:.1f}pp |"
        )
    cov_table = "\n".join(cov_lines)
    hz_lines = []
    for h in oc.HORIZONS:
        ph = pre["horizons"][str(h)]
        qh = post["horizons"][str(h)]
        hz_lines.append(
            f"| {h} | {ph['n_units']} | {ph['gap_pct']:.1f}% | {qh['gap_pct']:.1f}% | "
            f"{ph['coverage']['90']['coverage_pct']:.1f}% → {qh['coverage']['90']['coverage_pct']:.1f}% | "
            f"{ph['coverage']['95']['coverage_pct']:.1f}% → {qh['coverage']['95']['coverage_pct']:.1f}% |"
        )
    hz_table = "\n".join(hz_lines)
    width_lines = []
    for p in oc.LEVELS:
        w = wid[str(p)]
        width_lines.append(
            f"| {p}% | {w['pre_median_width']:.4g} | {w['post_median_width']:.4g} | "
            f"{w['widening_median_width']:.4g} | {'yes' if w['post_median_width'] <= w['widening_median_width'] else 'no'} |"
        )
    width_table = "\n".join(width_lines)
    bar_lines = [f"| {k} | {v} |" for k, v in checks.items()]
    fals_lines = [f"| {k} | {v} |" for k, v in fals.items()]
    decision_text = {
        "Go": "ordered/cluster-blocked conformal is a live interval-only recalibration wrapper (with its measured width cost; not a point-estimate repair)",
        "No-go": "P3 is refuted; close the interval-only ordered-conformal route without re-tuning",
        "Inconclusive": "power-boundary result; report intervals and do not re-tune",
    }.get(decision, decision)
    return f"""# P3 (#45) — ordered / cluster-blocked conformal recalibration — **{verdict}**

## Registered result

| endpoint | value |
|---|---|
| held-out mean absolute coverage gap (50/75/90/95) | **{post['gap_pct']:.2f}%** (pre-calibration {pre['gap_pct']:.2f}%; recorded widening 4.3%, recorded placebo 5.5%) |
| permutation placebo | mean {placebo['mean_gap_pct']:.2f}%, 5th pct {placebo['p05_gap_pct']:.2f}%; one-sided p = **{artifact['verdict_detail']['permutation_p']:.4f}** |
| 90% coverage (pre → post) | {pre['coverage']['90']['coverage_pct']:.1f}% → **{post['coverage']['90']['coverage_pct']:.1f}%** (cluster CI {boot['coverage']['post']['90']['cluster_ci95_pct'][0]:.2f}–{boot['coverage']['post']['90']['cluster_ci95_pct'][1]:.2f}) |
| 95% coverage (pre → post) | {pre['coverage']['95']['coverage_pct']:.1f}% → **{post['coverage']['95']['coverage_pct']:.1f}%** (cluster CI {boot['coverage']['post']['95']['cluster_ci95_pct'][0]:.2f}–{boot['coverage']['post']['95']['cluster_ci95_pct'][1]:.2f}) |
| 95% tail miss upper/lower (post) | {post['tail_miss_95']['upper_miss_pct']:.1f}% / {post['tail_miss_95']['lower_miss_pct']:.1f}% (pre {pre['tail_miss_95']['upper_miss_pct']:.1f}% / {pre['tail_miss_95']['lower_miss_pct']:.1f}%) |
| falsifier hit | **{artifact['falsifier_hit']}** |
| verdict / decision | **{verdict}** / **{decision}** — {decision_text} |

## Coverage on held-out evaluation triangles (cluster 95% CI)

| nominal | pre-calibration | post-calibration | absolute gap pre → post |
|---|---|---|---|
{cov_table}

## Horizon / depth breakdown (evaluation triangles)

| horizon | n units | pre mean gap | post mean gap | 90% coverage pre → post | 95% coverage pre → post |
|---|---|---|---|---|---|
{hz_table}

## Width cap (median width on evaluation units)

| level | pre-calibration | post-calibration | recorded widening cap | within cap |
|---|---|---|---|---|
{width_table}

## Bar checks

| condition | met |
|---|---|
{chr(10).join(bar_lines)}

## Falsifier checks

| condition | hit |
|---|---|
{chr(10).join(fals_lines)}

## Uncertainty

- Held-out coverage uses triangle-cluster bootstrap (B = {boot['n_resamples']}, seed {boot['seed']}), resampling the {boot['n_clusters']} evaluation triangles; binomial intervals are reported in `artifact.json`.
- Paired gap difference (post − pre): **{boot['gap_difference_post_minus_pre']['difference_post_minus_pre_pct']:+.2f}pp**, cluster 95% CI [{boot['gap_difference_post_minus_pre']['cluster_ci95_pct'][0]:+.2f}, {boot['gap_difference_post_minus_pre']['cluster_ci95_pct'][1]:+.2f}]; the paired noise floor is 2.3pp.
- Placebo: {placebo['n_permutations']} within-horizon permutations (seed {placebo['seed']}); observed is below the 5th percentile: {bool(artifact['verdict_detail']['permutation_p'] < 0.05)}.

## Run record

| field | value |
|---|---|
| command | `{artifact['command']}` |
| revision | `{artifact['git']['revision']}` (branch `{artifact['git']['branch']}`, dirty={str(artifact['git']['dirty']).lower()}) |
| environment | Python {artifact['environment']['python']}; numpy {artifact['environment']['packages'].get('numpy')}, pandas {artifact['environment']['packages'].get('pandas')}; local CPU arithmetic only; no model fits/tokens/GPU |
| artifact | `artifact.json` |
| manifest | `manifest.json` |
| units | {artifact['split']['evaluation_units']} evaluation units in {artifact['split']['evaluation_triangles']} triangles (calibration {artifact['split']['calibration_units']} units / {artifact['split']['calibration_triangles']} triangles) |
"""


def _write_record(out_dir: pathlib.Path, *, status: str, command: str, git: dict, env: dict,
                  cohort: dict, reproduction: dict, inputs: dict, args, artifact: dict | None,
                  design: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = out_dir / "artifact.json"
    rel_out = out_dir.relative_to(_ROOT) if out_dir.is_relative_to(_ROOT) else out_dir
    registered_command = f".venv/bin/python scripts/ordered_conformal.py --out-dir {rel_out}"
    if artifact is None:
        artifact = {
            "issue": 45,
            "status": "UNTESTED",
            "verdict": "UNTESTED",
            "decision": "Untested",
            "command": command,
            "registered_run_command": registered_command,
            "git": git,
            "environment": env,
            "inputs": inputs,
            "cohort": cohort,
            "reproduction": reproduction,
            "design": design,
            "result": None,
        }
    artifact_path.write_text(json.dumps(artifact, indent=2) + "\n")
    manifest = {
        "run_id": out_dir.name,
        "issue": 45,
        "status": status,
        "verdict": artifact.get("verdict"),
        "decision": artifact.get("decision"),
        "command": command,
        "registered_run_command": registered_command,
        "git": git,
        "environment": env,
        "inputs": inputs,
        "artifact": {"path": str(artifact_path.relative_to(_ROOT)) if artifact_path.is_relative_to(_ROOT) else str(artifact_path),
                     "sha256_16": sha256_16(artifact_path)},
        "split_seed": oc.SPLIT_SEED,
        "placebo_seed": oc.PLACEBO_SEED,
        "placebo_resamples": args.placebo_b,
        "bootstrap_seed": args.seed,
        "bootstrap_resamples": args.resamples,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coverage", type=pathlib.Path, default=pathlib.Path("results/fleet/coverage.jsonl"))
    ap.add_argument("--fleet", type=pathlib.Path, default=pathlib.Path("results/fleet/clrd-IncurLoss.jsonl"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=None)
    ap.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--placebo-b", type=int, default=oc.PLACEBO_RESAMPLES)
    ap.add_argument("--placebo-seed", type=int, default=oc.PLACEBO_SEED)
    ap.add_argument("--validate-only", action="store_true")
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
        "device": "cpu",
        "model_fits": 0,
        "api_calls": 0,
    }
    command = ".venv/bin/python scripts/ordered_conformal.py" + (
        " " + " ".join(sys.argv[1:]) if len(sys.argv) > 1 else ""
    )
    try:
        rows, cohort, reproduction, intervals, split, inputs = _preflight(args.coverage, args.fleet)
    except (CohortError, ReproductionError, oc.ConformalError, ValueError) as exc:
        say(f"REFUSED: {exc}")
        return 2
    say(f"cohort: {cohort['n_units']} units in {cohort['n_triangles']} triangles "
        f"(sizes {cohort['cluster_sizes']}), canonical hash {cohort['cohort_sha256_16']}")
    say(f"point estimates reproduce: {reproduction['matched']}")
    say(f"intervals validated: {intervals['horizons']}; split cal={split['info']['calibration_units']} units/"
        f"{split['info']['calibration_triangles']} triangles, eval={split['info']['evaluation_units']} units/"
        f"{split['info']['evaluation_triangles']} triangles")
    if args.validate_only:
        say("validate-only: frozen cohort, intervals and split validate; no calibration or placebo run")
        return 0

    design = {
        "levels": list(oc.LEVELS),
        "horizons": list(oc.HORIZONS),
        "split_seed": oc.SPLIT_SEED,
        "calibration_triangles": oc.CALIBRATION_TRIANGLES,
        "placebo_seed": int(args.placebo_seed),
        "placebo_resamples": int(args.placebo_b),
        "bootstrap_seed": int(args.seed),
        "bootstrap_resamples": int(args.resamples),
        "score": "signed normalised exceedance: upper=(actual-hi)/w, lower=(lo-actual)/w; w=hi-lo",
        "tail_target": "tau_p=(1-p/100)/2; k=ceil((n_h+1)(1-tau_p)); conformal quantile index k-1",
        "width_scale": "recorded interval width w=hi-lo (point/median not used: non-positive on some units)",
        "widening_scales": {str(k): list(v) for k, v in oc.WIDENING_SCALES.items()},
        "bar_gap_pct": oc.BAR_GAP_PCT,
        "recorded_widening_gap_pct": oc.RECORDED_WIDENING_GAP_PCT,
        "recorded_placebo_gap_pct": oc.RECORDED_PLACEBO_GAP_PCT,
        "permutation_alpha": oc.PERM_ALPHA,
        "paired_noise_floor_pp": oc.PAIRED_NOISE_FLOOR_PP,
    }
    run_id = time.strftime("%Y%m%d-%H%M%S") + "_ordered-conformal"
    out_dir = args.out_dir or (_ROOT / "results" / "runs" / run_id)
    if not out_dir.is_absolute():
        out_dir = _ROOT / out_dir

    cal_rows = split["calibration_rows"]
    eval_rows = split["evaluation_rows"]
    eval_arrays = oc._arrays_for_rows(eval_rows)
    say("fitting horizon-stratified conformal quantiles ...")
    quantiles = oc.fit_quantiles(cal_rows)
    pre_bounds = oc._pre_bounds(eval_arrays)
    post_bounds = oc.apply_quantiles(eval_arrays, quantiles)
    pre_summary = oc.summarize_bounds(eval_arrays, pre_bounds)
    post_summary = oc.summarize_bounds(eval_arrays, post_bounds)
    width_caps = oc.widening_width_cap(eval_arrays)
    post_width_medians = _post_width_medians(eval_arrays, post_bounds)
    widths = {}
    for p in oc.LEVELS:
        widths[str(p)] = {
            "pre_median_width": width_caps[str(p)]["pre_median_width"],
            "post_median_width": post_width_medians[str(p)],
            "widening_median_width": width_caps[str(p)]["widening_median_width"],
            "widening_scales": width_caps[str(p)]["widening_scales"],
            "within_cap": bool(post_width_medians[str(p)] <= width_caps[str(p)]["widening_median_width"]),
        }
    say(f"held-out gap pre={pre_summary['gap_pct']:.2f}% post={post_summary['gap_pct']:.2f}%; "
        f"90/95 post={post_summary['coverage']['90']['coverage_pct']:.1f}%/"
        f"{post_summary['coverage']['95']['coverage_pct']:.1f}%")
    say(f"running {args.placebo_b} within-horizon permutation placebo fits ...")
    placebo = oc.placebo_distribution(cal_rows, eval_arrays, n_permutations=args.placebo_b,
                                      seed=args.placebo_seed)
    verdict = oc.verdict_from_result(pre_summary, post_summary, placebo, width_caps, post_width_medians)
    say(f"placebo mean={placebo['mean_gap_pct']:.2f}% p05={placebo['p05_gap_pct']:.2f}%; "
        f"perm p={verdict['permutation_p']:.4f}")
    say("running triangle-cluster bootstrap ...")
    bootstrap = oc.bootstrap_analysis(eval_arrays, pre_bounds, post_bounds,
                                      resamples=args.resamples, seed=args.seed)
    record_rows = _unit_records(rows, split, quantiles, pre_bounds, post_bounds, eval_arrays)

    artifact = {
        "issue": 45,
        "status": "RUN",
        "verdict": verdict["verdict"],
        "decision": verdict["decision"],
        "command": command,
        "git": git,
        "environment": env,
        "inputs": inputs,
        "cohort": cohort,
        "reproduction": reproduction,
        "split": split["info"],
        "design": design,
        "quantiles": {f"h{h}_p{p}": q for (h, p), q in sorted(quantiles.items())},
        "pre": pre_summary,
        "post": post_summary,
        "widths": widths,
        "placebo": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in placebo.items()},
        "bootstrap": bootstrap,
        "bar_checks": verdict["bar_checks"],
        "bar_met": verdict["bar_met"],
        "falsifier_checks": verdict["falsifier_checks"],
        "falsifier_hit": verdict["falsifier_hit"],
        "verdict_detail": {
            "observed_gap_pct": verdict["observed_gap_pct"],
            "permutation_p": verdict["permutation_p"],
        },
        "seconds": time.time() - started,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "units.jsonl").write_text("".join(json.dumps(r) + "\n" for r in record_rows))
    (out_dir / "run.log").write_text("\n".join(lines) + "\n")
    findings = _write_findings(artifact, out_dir)
    artifact["findings_sha256_16"] = __import__("hashlib").sha256(findings.encode()).hexdigest()[:16]
    _write_record(out_dir, status="COMPLETE", command=command, git=git, env=env, cohort=cohort,
                  reproduction=reproduction, inputs=inputs, args=args, artifact=artifact, design=design)
    (out_dir / "FINDINGS.md").write_text(findings)
    say("")
    say(f"held-out mean |gap|: pre {pre_summary['gap_pct']:.2f}% -> post {post_summary['gap_pct']:.2f}%")
    say(f"90% coverage: {pre_summary['coverage']['90']['coverage_pct']:.2f}% -> "
        f"{post_summary['coverage']['90']['coverage_pct']:.2f}%")
    say(f"95% coverage: {pre_summary['coverage']['95']['coverage_pct']:.2f}% -> "
        f"{post_summary['coverage']['95']['coverage_pct']:.2f}%")
    say(f"falsifier hit: {verdict['falsifier_hit']}; verdict: {verdict['verdict']} / {verdict['decision']}")
    say(f"wrote {out_dir / 'FINDINGS.md'}, artifact.json, manifest.json, units.jsonl, run.log")
    (out_dir / "run.log").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
