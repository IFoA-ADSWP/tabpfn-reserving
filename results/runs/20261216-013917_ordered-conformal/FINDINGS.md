# P3 (#45) — ordered / cluster-blocked conformal recalibration — **REFUTED**

## Registered result

| endpoint | value |
|---|---|
| held-out mean absolute coverage gap (50/75/90/95) | **3.22%** (pre-calibration 10.44%; recorded widening 4.3%, recorded placebo 5.5%) |
| permutation placebo | mean 10.15%, 5th pct 8.62%; one-sided p = **0.0010** |
| 90% coverage (pre → post) | 79.2% → **92.4%** (cluster CI 88.94–95.44) |
| 95% coverage (pre → post) | 86.4% → **98.7%** (cluster CI 97.05–100.00) |
| 95% tail miss upper/lower (post) | 0.4% / 0.8% (pre 12.3% / 1.3%) |
| falsifier hit | **True** |
| verdict / decision | **REFUTED** / **No-go** — P3 is refuted; close the interval-only ordered-conformal route without re-tuning |

## Coverage on held-out evaluation triangles (cluster 95% CI)

| nominal | pre-calibration | post-calibration | absolute gap pre → post |
|---|---|---|---|
| 50% | 41.1% [34.51, 47.58] | 55.9% [49.78, 61.97] | 8.9pp → 5.9pp |
| 75% | 61.4% [54.95, 67.57] | 75.8% [70.74, 80.69] | 13.6pp → 0.8pp |
| 90% | 79.2% [73.59, 84.36] | 92.4% [88.94, 95.44] | 10.8pp → 2.4pp |
| 95% | 86.4% [81.74, 90.62] | 98.7% [97.05, 100.00] | 8.6pp → 3.7pp |

## Horizon / depth breakdown (evaluation triangles)

| horizon | n units | pre mean gap | post mean gap | 90% coverage pre → post | 95% coverage pre → post |
|---|---|---|---|---|---|
| 1 | 89 | 10.6% | 3.1% | 78.7% → 92.1% | 85.4% → 98.9% |
| 2 | 72 | 6.0% | 4.0% | 87.5% → 88.9% | 93.1% → 100.0% |
| 3 | 75 | 14.5% | 5.2% | 72.0% → 96.0% | 81.3% → 97.3% |

## Width cap (median width on evaluation units)

| level | pre-calibration | post-calibration | recorded widening cap | within cap |
|---|---|---|---|---|
| 50% | 550.6 | 906.7 | 754.4 | no |
| 75% | 1024 | 1564 | 1353 | no |
| 90% | 1701 | 3029 | 3040 | yes |
| 95% | 2315 | 7307 | 4631 | no |

## Bar checks

| condition | met |
|---|---|
| gap_lt_recorded_widening_4_3 | True |
| permutation_p_lt_0_05 | True |
| levels_90_95_both_improve | True |
| no_horizon_mean_gap_worsened | True |
| horizon3_90_95_both_improve | True |
| width_cap_all_levels | False |
| all_bounds_valid | True |

## Falsifier checks

| condition | hit |
|---|---|
| gap_ge_recorded_placebo_5_5 | False |
| permutation_p_ge_0_05 | False |
| width_cap_or_validity_failed | True |

## Uncertainty

- Held-out coverage uses triangle-cluster bootstrap (B = 10000, seed 20261214), resampling the 129 evaluation triangles; binomial intervals are reported in `artifact.json`.
- Paired gap difference (post − pre): **-7.22pp**, cluster 95% CI [-12.66, -1.12]; the paired noise floor is 2.3pp.
- Placebo: 1000 within-horizon permutations (seed 20261217); observed is below the 5th percentile: True.

## Run record

| field | value |
|---|---|
| command | `.venv/bin/python scripts/ordered_conformal.py --out-dir results/runs/20261216-013917_ordered-conformal` |
| revision | `6a4ade4cff5c9259f3847a8d538b085a5b3bc795` (branch `feat/45-ordered-conformal`, dirty=false) |
| environment | Python 3.12.2; numpy 2.5.3, pandas 2.3.3; local CPU arithmetic only; no model fits/tokens/GPU |
| artifact | `artifact.json` |
| manifest | `manifest.json` |
| units | 236 evaluation units in 129 triangles (calibration 228 units / 128 triangles) |

## Interpretation and diagnostics

**Verdict: REFUTED / No-go under the pre-registered rule.** The ordered conformal calibration improved
coverage on every evaluation horizon and beat both the recorded widening gap (3.22% vs 4.3%) and the
permutation placebo (mean 10.15%, 5th percentile 8.62%, one-sided p = 0.0010). It also improved the deepest
horizon: horizon 3 mean gap 14.5% -> 5.2%, with 90/95 coverage 72.0%/81.3% -> 96.0%/97.3%. All coverage and
depth bar checks are met. The **width-cap falsifier is hit**: median calibrated width exceeds the recorded
coverage-matched widening median width at 50% (906.7 vs 754.4), 75% (1,563.6 vs 1,352.8) and 95% (7,307.2
vs 4,631.5); only 90% is inside the cap (3,029.1 vs 3,039.9). All bounds are finite and valid; no interval
repair or clipping was applied.

**Why the falsifier lands:** the gain is bought with more width than the pre-stated width budget. The 95%
coverage rises to 98.7% (over-coverage; 95% tail miss becomes upper 0.4% / lower 0.8% from upper 12.3% /
lower 1.3%), and median 95% width is 7,307 against a pre-calibration 2,315 and a recorded-widening cap of
4,631. The paired held-out gap difference is -7.22pp (cluster 95% CI [-12.66, -1.11]) and is bigger than
the 2.3pp noise floor, but the pre-registered width condition is not met.

**Scope:** this is an interval-only wrapper on recorded intervals; it cannot repair the point estimate or
underlying distribution. Only the four recorded bound levels exist on disk, so no proper score was
recomputed. No re-tuning of the score, split, horizon strata, placebo or width cap is authorised; P3 is
closed. Run is local CPU arithmetic (~1.5 s), no model fits, tokens or GPU.
