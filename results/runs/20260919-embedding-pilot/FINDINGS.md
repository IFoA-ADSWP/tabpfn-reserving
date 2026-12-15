# Embedding pilot (#23) — UNRESOLVED (pilot screen)

**Status: UNRESOLVED.** The 100-unit pilot completed and found **no score that clears its control**.
This is not a CONFIRMED detector and not a REFUTED hypothesis: the pilot had no pre-registered AUC bar,
only 13–14 miss events, and every cluster CI contains 0.5. It cannot separate a null from a modest effect.

## Run record

| field | value |
|---|---|
| collection command | `.venv/bin/python scripts/embedding_pilot.py --limit 96` (4 existing pilot rows + 96 new = 100) |
| analysis command | `.venv/bin/python scripts/embedding_pilot.py --analyse --json results/runs/20260919-embedding-pilot/analysis.json --findings results/runs/20260919-embedding-pilot/FINDINGS.md` |
| revision | `319661d` (lazy triangle loading; analysis path from `a9b5827`) |
| environment | Python 3.12.16; `tabpfn==9.0.0`, `chainladder==0.10.1`, `numpy==2.5.3`, `pandas==2.3.3`; TabPFN 3.5 weights from the local cache, CPU only |
| artifacts | `results/runs/20260919-embedding-pilot/{scores.jsonl,pooled_vectors.npz,analysis.json,FINDINGS.md}` |
| sample | 100 units in 58 triangles; 50/75/90/95 coverage rows joined from `results/fleet/coverage.jsonl`; no model refit beyond the 100 units |

The pilot is the first 100 unscored units in the committed coverage-file order, not a random sample.
The selection is stated here because it limits how far the rates generalise.

## Outcomes

All outcomes are recomputed from `actual`, `lo_95` and `hi_95` in `results/fleet/coverage.jsonl`, never from
the stored `covered_*` flags.

| outcome | count | rate | triangle-cluster 95% CI | ICC | design effect |
|---|---|---|---|---|---|
| miss the 95% interval | 14 / 100 | 14.0% | [7.1%, 21.8%] | 0.284 | 1.20 |
| above the 95% upper bound | 13 / 100 | 13.0% | [6.2%, 20.8%] | 0.377 | 1.25 |
| below the 95% lower bound | 1 / 100 | 1.0% | — | — | — |

The one-sided shape from the full fleet is present in the pilot: nearly every miss is above the upper bound.

## Scores

`B = 10,000`, seed `20261214`, same triangle clusters for every score. Permutation preserves the outcome
marginal and destroys the score pairing. The paired delta is against uniform AUC 0.5 with the same cluster
draws.

| score | outcome | AUC | cluster 95% CI | permutation p | paired delta vs 0.5 |
|---|---|---|---|---|---|
| knn | miss | 0.429 | [0.251, 0.647] | 0.408 | −0.071 |
| knn | above | 0.439 | [0.250, 0.672] | 0.505 | −0.061 |
| centroid | miss | 0.499 | [0.329, 0.700] | 0.995 | −0.001 |
| centroid | above | 0.489 | [0.311, 0.705] | 0.901 | −0.011 |
| member | miss | 0.415 | [0.249, 0.581] | 0.313 | −0.085 |
| member | above | 0.385 | [0.216, 0.555] | 0.182 | −0.115 |

Every cluster CI includes 0.5; every permutation p is above 0.10; every paired delta CI includes zero.
Five of the six point estimates are below 0.5, but the intervals are too wide to claim an inverse detector.

## Interpretation

**No evidence for an embedding detector in this pilot.** The scores do not rank missed units above covered
units in a way that clears the permutation and paired-cluster controls. The `member` score is the lowest on
the one-sided outcome, but its CI [0.216, 0.555] still includes 0.5 and the permutation p is 0.18; it is not
an inverse result either.

**Verdict: UNRESOLVED.** A 100-unit screen with 13–14 miss events has low power. It rules out a very strong
detector; it does not rule out a modest one. Do not scale the detector on this evidence, and do not record
this as a positive or negative claim in the paper.

**Next:** the per-unit rows now exist for a larger, pre-registered screen on the frozen cohort if that is
still wanted, but the priority remains the pre-registered R1 level repair (#35). The vector contract and
analysis code are committed so a future run is mechanical.
