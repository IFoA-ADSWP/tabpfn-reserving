# H0 (#32) — freeze the 464-unit cohort and recompute cluster-robust inference by triangle — **CONFIRMED**

The 464 paired fleet evaluations reported in `results/fleet/COVERAGE.md` and
`results/fleet/FINDINGS.md` are clustered in **257 unique triangles** (115 triangles with one unit, 77 with
two, 65 with three). Treating all 464 units as independent understates the uncertainty. This run freezes the
cohort, reproduces every recorded point estimate from the per-unit primitives, and reports the
triangle-level cluster bootstrap beside the binomial intervals for continuity. It reads committed units
only: no model fits, no draws, no tokens.

## Run record

| field | value |
|---|---|
| command | `.venv/bin/python scripts/cluster_inference.py` |
| revision | `8ec58cea8445a935f2ea74ef88bd925bcdd112d8` (branch `sandbox`, clean at run start) |
| environment | Python 3.12.16; `tabpfn==9.0.0`, `chainladder==0.10.1`, `numpy==2.5.3`, `pandas==2.3.3`, `matplotlib==3.11.2` |
| artifact | `results/runs/20261214-223000_cluster-inference/cluster_inference.json` |
| manifest | `results/runs/20261214-223000_cluster-inference/manifest.json` |
| console log | `results/runs/20261214-223000_cluster-inference/run.log` |

## Frozen cohort

The cohort is the 464 rows of `results/fleet/coverage.jsonl`, joined one-to-one by `unit` with the
`actual`, `direct` and `chainladder` primitives in `results/fleet/clrd-IncurLoss.jsonl`.

```
units                         464
unique triangles               257
cluster sizes                 {1: 115, 2: 77, 3: 65}
coverage.jsonl sha256_16        48ced99e64455752
clrd-IncurLoss.jsonl sha256_16  1804170a0e968ed0
canonical cohort sha256_16      caddb03d5f979b9f
```

Invariants enforced before any inference: no duplicate units, identical unit sets across the two files,
matching `triangle`/`actual`/`chainladder`, `point == direct`, finite non-zero actuals, valid interval
bounds whose recomputed membership matches every stored `covered_*` flag, and the frozen cluster
counts/sizes. The stored derived `error_chainladder_pct` field is not read anywhere here; the known defect
in that field is corrected in `results/fleet/FINDINGS.md`, and every point estimate below is recomputed from
`actual`, `direct` and `chainladder` (and, for coverage, from `actual` and the recorded `lo_*`/`hi_*`
bounds).

## Point-estimate reproduction (before any inference change)

| estimate | reproduced | expected | count |
|---|---|---|---|
| coverage at 50% | **39.2241%** → 39.2% | 39.2% | 182 / 464 |
| coverage at 75% | **59.9138%** → 59.9% | 59.9% | 278 / 464 |
| coverage at 90% | **78.0172%** → 78.0% | 78.0% | 362 / 464 |
| coverage at 95% | **84.6983%** → 84.7% | 84.7% | 393 / 464 |
| closer than Chain Ladder | **38.7931%** → 38.8% | 38.8% | 180 / 464 |
| median \|error\|, direct arm | **162.6%** | 162.6% | 464 units |
| median \|error\|, Chain Ladder | **121.3%** | 121.3% | 464 units |

All seven reproduce to the recorded one-decimal values. The script refuses (exit 2) if any differs, so the
falsifier's instrument-bug branch is not hit.

## Triangle-cluster bootstrap inference

Whole triangles are resampled with replacement, keeping all units of every sampled triangle; B = 10,000,
seed 20261214, percentile 95% CI. The same 10,000 triangle draws are used for every statistic.

| statistic | estimate | binomial 95% CI | triangle-cluster 95% CI | bootstrap design effect | ICC |
|---|---|---|---|---|---|
| coverage 50% | 39.2% | [34.78, 43.67] | **[34.43, 43.92]** | 1.141 | 0.060 |
| coverage 75% | 59.9% | [55.45, 64.37] | **[54.96, 64.81]** | 1.200 | 0.181 |
| coverage 90% | 78.0% | [74.25, 81.79] | **[73.96, 81.86]** | 1.080 | 0.232 |
| coverage 95% | 84.7% | [81.42, 87.97] | **[81.17, 88.00]** | 1.086 | 0.275 |
| closer-than-CL | 38.8% | [34.36, 43.23] | **[34.10, 43.37]** | 1.081 | 0.070 |

Design effect is the empirical variance inflation `(cluster bootstrap SE / binomial SE)^2`. ICC is the
one-way ANOVA estimate on the binary unit outcomes with the unequal-cluster-size correction
`m0 = (N − Σn_k²/N)/(K − 1) = 1.804`; its equal-size design effects `1 + (m0 − 1)·ICC` are 1.048, 1.145,
1.187, 1.221 and 1.056, recorded in the artifact beside the bootstrap design effects. Mean cluster size is
1.805.

**The cluster intervals are wider at every statistic** (width ratios 1.043–1.105), with bootstrap design
effects 1.08–1.20 and ICC 0.060–0.275. The widening is modest — the coverage z-scores move from −4.8…−6.6
under the binomial SE to −4.4…−6.1 under the cluster bootstrap — so every substantive conclusion is
unchanged: coverage misses nominal at every level, and the direct arm is closer than Chain Ladder on 38.8%.

## Depth bias

Reported from `results/runs/20260918-023600_depth-bias/depth_bias.json` as recorded: slope **+0.03168 per
step** (se 0.00363, n = 287 scored steps, intercept +0.00011; `abc` +0.01903 se 0.00161, `genins` +0.06170
se 0.00785). A triangle-level cluster bootstrap is **not estimable** from the two triangles in that run
(`abc`, `genins`) and is not claimed.

## Falsifier and verdict

- Point estimates do not reproduce from primitives: **not hit** — all seven reproduce exactly.
- Clustering has no measurable effect and cluster intervals are narrower than or equal to binomial: **not
  hit** — cluster intervals are wider at all five statistics and every design effect exceeds 1.

**Verdict: CONFIRMED.** The cohort is frozen by hash, the point estimates reproduce from primitives, and
cluster-robust inference is reported with design effect/ICC.

## Decision

The cluster intervals widen at every statistic but modestly, so the first branch of the decision applies
while the headline conclusions do not change: **correct the uncertainty statements to report the
triangle-cluster bootstrap CIs alongside the binomial intervals, and use cluster-robust inference for the
R1/R3 repairs** rather than independent-unit binomial SEs. No point estimate is changed.
