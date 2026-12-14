"""H0 (#32): freeze the 464-unit cohort and recompute fleet inference by triangle.

The 464 paired fleet evaluations in `results/fleet/coverage.jsonl` come from 257 unique triangles (one to
three anchor/horizon units each). This script freezes that cohort by hash, reproduces every recorded point
estimate from the per-unit primitives, and reports triangle-level cluster bootstrap intervals alongside the
binomial intervals already in the record. It reads committed units only: no model fits, draws, or tokens.

    .venv/bin/python scripts/cluster_inference.py \
        --out-dir results/runs/20261214-223000_cluster-inference

Refuses before any inference if the cohort invariants fail or if the point estimates do not reproduce from
the primitives.
"""
from __future__ import annotations

import argparse
import importlib.metadata as metadata
import json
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
    cluster_bootstrap,
    load_jsonl,
    point_estimates_from_primitives,
    reproduce_point_estimates,
    sha256_16,
    unit_outcomes,
    validate_cohort,
)

DEFAULT_OUT_DIR = pathlib.Path("results/runs/20261214-223000_cluster-inference")
DEFAULT_DEPTH_BIAS = pathlib.Path("results/runs/20260918-023600_depth-bias/depth_bias.json")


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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coverage", type=pathlib.Path, default=pathlib.Path("results/fleet/coverage.jsonl"))
    ap.add_argument("--fleet", type=pathlib.Path, default=pathlib.Path("results/fleet/clrd-IncurLoss.jsonl"))
    ap.add_argument("--depth-bias", type=pathlib.Path, default=DEFAULT_DEPTH_BIAS)
    ap.add_argument("--out-dir", type=pathlib.Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args()

    started = time.time()
    lines: list[str] = []

    def say(message: str = "") -> None:
        print(message)
        lines.append(message)

    git = git_state()
    command = ".venv/bin/python scripts/cluster_inference.py" + (
        " " + " ".join(sys.argv[1:]) if len(sys.argv) > 1 else ""
    )

    coverage_rows = load_jsonl(args.coverage)
    fleet_rows = load_jsonl(args.fleet)

    try:
        cohort = validate_cohort(coverage_rows, fleet_rows, expected=COHORT_BAR)
        reproduction = reproduce_point_estimates(
            coverage_rows, fleet_rows, expected=EXPECTED_POINT_ESTIMATES
        )
    except (CohortError, ReproductionError) as exc:
        say(f"REFUSED: {exc}")
        return 2

    outcomes, clusters = unit_outcomes(coverage_rows, fleet_rows)
    keys = sorted(set(clusters.tolist()))
    indices = bootstrap_indices(len(keys), args.resamples, args.seed)

    inference: dict = {"coverage": {}}
    for lv in LEVELS:
        result = cluster_bootstrap(
            outcomes["coverage"][lv],
            clusters,
            n_resamples=args.resamples,
            seed=args.seed,
            nominal=lv / 100.0,
            indices=indices,
        )
        inference["coverage"][str(lv)] = _summary(result, nominal=lv / 100.0)
    closer_result = cluster_bootstrap(
        outcomes["closer_than_chainladder"],
        clusters,
        n_resamples=args.resamples,
        seed=args.seed,
        indices=indices,
    )
    inference["closer_than_chainladder"] = _summary(closer_result)

    depth_raw = json.loads(args.depth_bias.read_text())
    depth_bias = {
        "source": str(args.depth_bias),
        "source_sha256_16": sha256_16(args.depth_bias),
        "recorded_fit": depth_raw["fit"],
        "recorded_per_triangle_delta": depth_raw.get("per_triangle_delta"),
        "cluster_bootstrap_estimable": False,
        "reason": (
            "the depth-bias run has two triangles (abc, genins); a triangle-level cluster bootstrap is "
            "not estimable from two clusters and is not claimed"
        ),
    }

    all_stats = [inference["coverage"][str(lv)] for lv in LEVELS]
    all_stats.append(inference["closer_than_chainladder"])
    widened = [s["cluster_width_pct"] > s["binomial_width_pct"] for s in all_stats]
    deff_gt_one = [s["design_effect"] > 1.0 for s in all_stats]
    all_widened = bool(all(widened))
    all_deff_gt_one = bool(all(deff_gt_one))
    falsifier_hit = bool((not all_widened) and (not all_deff_gt_one))
    verdict = "CONFIRMED" if not falsifier_hit else "REFUTED"
    decision_branch = (
        "report cluster-robust intervals alongside binomial and use cluster-robust inference for R1/R3"
        if all_widened and all_deff_gt_one
        else "no measurable clustering effect; keep binomial intervals and record why"
    )

    artifact = {
        "issue": 32,
        "hypothesis": (
            "The 464 paired fleet evaluations cluster into 257 triangles; the recorded point estimates "
            "reproduce from per-unit primitives and triangle-cluster bootstrap intervals quantify the "
            "inference change."
        ),
        "command": command,
        "git": git,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": package_versions(),
            "pins": {"tabpfn": "9.0.0", "chainladder": "0.10.1", "numpy": "2.5.3", "pandas": "2.3.3"},
        },
        "cohort": {
            **cohort,
            "coverage_file": str(args.coverage),
            "coverage_file_sha256_16": sha256_16(args.coverage),
            "fleet_file": str(args.fleet),
            "fleet_file_sha256_16": sha256_16(args.fleet),
            "unit_set_matches_fleet_file": True,
            "point_equals_direct": True,
            "bounds_match_stored_flags": True,
        },
        "reproduction": {
            "method": (
                "coverage recomputed from actual and lo_/hi_ bounds per unit; closer-than-CL and median "
                "|error| recomputed from joined actual, direct, chainladder primitives, not from the "
                "stored derived percentage fields"
            ),
            "matched": reproduction["matched"],
            "exact": {
                "coverage_pct": {
                    str(lv): reproduction["exact"]["coverage_pct"][lv] for lv in LEVELS
                },
                "coverage_counts": {
                    str(lv): reproduction["exact"]["coverage_counts"][lv] for lv in LEVELS
                },
                "closer_than_chainladder_pct": reproduction["exact"]["closer_than_chainladder_pct"],
                "closer_than_chainladder_count": reproduction["exact"]["closer_than_chainladder_count"],
                "median_abs_error_direct_pct": reproduction["exact"]["median_abs_error_direct_pct"],
                "median_abs_error_chainladder_pct": reproduction["exact"][
                    "median_abs_error_chainladder_pct"
                ],
                "n_units": reproduction["exact"]["n_units"],
            },
            "rounded": reproduction["rounded"],
            "expected_bar": EXPECTED_POINT_ESTIMATES,
        },
        "inference": {
            "method": "triangle-level cluster bootstrap, percentile 95% CI",
            "resampling_unit": "triangle (keep all units of each sampled triangle)",
            "n_clusters": cohort["n_triangles"],
            "n_resamples": args.resamples,
            "seed": args.seed,
            "design_effect_definition": "(cluster bootstrap SE / binomial SE)^2",
            "icc_definition": (
                "one-way ANOVA ICC on binary unit outcomes with unequal-cluster-size correction "
                "m0=(N-sum(n_k^2)/N)/(K-1)"
            ),
            **inference,
        },
        "depth_bias": depth_bias,
        "falsifier": {
            "point_estimates_reproduce": True,
            "all_cluster_intervals_wider_than_binomial": all_widened,
            "all_design_effects_gt_one": all_deff_gt_one,
            "min_width_ratio": float(min(s["width_ratio_cluster_over_binomial"] for s in all_stats)),
            "max_width_ratio": float(max(s["width_ratio_cluster_over_binomial"] for s in all_stats)),
            "falsifier_hit": falsifier_hit,
        },
        "verdict": verdict,
        "decision_branch": decision_branch,
        "seconds": time.time() - started,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = args.out_dir / "cluster_inference.json"
    artifact_path.write_text(json.dumps(artifact, indent=2) + "\n")

    manifest = {
        "run_id": args.out_dir.name,
        "issue": 32,
        "command": command,
        "git": git,
        "environment": artifact["environment"],
        "inputs": {
            "coverage": {"path": str(args.coverage), "sha256_16": sha256_16(args.coverage)},
            "fleet": {"path": str(args.fleet), "sha256_16": sha256_16(args.fleet)},
            "depth_bias": {"path": str(args.depth_bias), "sha256_16": sha256_16(args.depth_bias)},
            "cohort_canonical_sha256_16": canonical_cohort_sha256_16(coverage_rows),
        },
        "artifact": {"path": str(artifact_path), "sha256_16": sha256_16(artifact_path)},
        "n_resamples": args.resamples,
        "seed": args.seed,
        "seconds": artifact["seconds"],
    }
    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    say(f"cohort: {cohort['n_units']} units in {cohort['n_triangles']} triangles "
        f"(sizes {cohort['cluster_sizes']}), canonical hash {cohort['cohort_sha256_16']}")
    say(f"coverage file hash {sha256_16(args.coverage)}, fleet file hash {sha256_16(args.fleet)}")
    say("point estimates reproduced from primitives:")
    for lv in LEVELS:
        exact = reproduction["exact"]["coverage_pct"][lv]
        count = reproduction["exact"]["coverage_counts"][lv]
        say(f"  coverage {lv}%: {exact:.4f}% ({count}/{cohort['n_units']}) -> {exact:.1f}%")
    say(f"  closer than Chain Ladder: {reproduction['exact']['closer_than_chainladder_pct']:.4f}% "
        f"({reproduction['exact']['closer_than_chainladder_count']}/{cohort['n_units']}) -> "
        f"{reproduction['exact']['closer_than_chainladder_pct']:.1f}%")
    say(f"  median |error| direct {reproduction['exact']['median_abs_error_direct_pct']:.1f}% vs "
        f"Chain Ladder {reproduction['exact']['median_abs_error_chainladder_pct']:.1f}%")
    say()
    say(f"=== triangle-cluster bootstrap: B={args.resamples}, seed={args.seed}, "
        f"{cohort['n_triangles']} triangles ===")
    say(f"{'statistic':<26} {'estimate':>9} {'binomial 95% CI':>20} {'cluster 95% CI':>20} "
        f"{'deff':>7} {'ICC':>7}")
    labels = [(f"coverage {lv}%", inference["coverage"][str(lv)], True) for lv in LEVELS]
    labels.append(("closer-than-CL", inference["closer_than_chainladder"], False))
    for label, s, _ in labels:
        b_lo, b_hi = s["binomial_ci95_pct"]
        c_lo, c_hi = s["cluster_ci95_pct"]
        say(f"{label:<26} {s['estimate_pct']:>8.1f}% [{b_lo:>6.2f}, {b_hi:>6.2f}] "
            f"[{c_lo:>6.2f}, {c_hi:>6.2f}] {s['design_effect']:>7.3f} {s['icc']:>7.3f}")
    say()
    say(f"depth-bias slope (recorded, {depth_bias['source']}): "
        f"{depth_bias['recorded_fit']['slope']:+.5f}/step "
        f"(se {depth_bias['recorded_fit']['slope_se']:.5f}, "
        f"n={depth_bias['recorded_fit']['n']}); cluster bootstrap not estimable from two triangles")
    say(f"falsifier hit: {falsifier_hit}; all cluster intervals wider: {all_widened}; "
        f"all design effects > 1: {all_deff_gt_one}; verdict: {verdict}")
    say(f"wrote {artifact_path} and {manifest_path}")

    (args.out_dir / "run.log").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
