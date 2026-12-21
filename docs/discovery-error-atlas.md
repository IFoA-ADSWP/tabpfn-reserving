# Discovery error atlas — where classical reserving fails and whether a TFM lever is justified

**Status:** current discovery note, 18 December 2026, branch `research/error-atlas`. Read-only CPU analysis
on committed evidence and the `clrd` sample shipped with `chainladder==0.10.1`; **no TFM was fitted, no GPU
or paid API was used, and no frozen result, code or document was modified**.

**Deliverable.** This note plus [`../scripts/discovery_error_atlas.py`](../scripts/discovery_error_atlas.py)
and its summary output [`../results/discovery/error_atlas.json`](../results/discovery/error_atlas.json).
Every number below is from that JSON (or the frozen files named in §1); the table keys are named in §6.

## Bottom line

1. **Classical failure is concentrated in an observable regime.** Chain Ladder's point is `<= 0` on
   **223/464** units (48.1%); those units carry **55.2%** of summed relative error and **75.3%** of
   currency-weighted absolute error. Mack's 95% coverage there is **70.0%** (upper miss **30.0%**) against
   **88.0%** (upper miss **8.3%**) where the Chain Ladder point is positive; ODP is **88.8%** vs **92.9%**.
2. **The regime is downward/volatile development, not noise.** Across quartiles of negative-increment share
   the median absolute error rises **80.4 → 91.8 → 121.3 → 235.2%** and Mack 95% coverage falls
   **84.6 → 89.6 → 80.6 → 59.8%**; downward-factor share, factor volatility and low paid/loss ratios show
   the same pattern. Horizon and line of business matter less and are partly confounded with this regime.
3. **The baseline is fragile.** A constant **zero reserve** has 100% absolute error on every unit, yet beats
   Chain Ladder on median error (100% vs **121.3%**), mean error (100% vs **476.9%**), currency-weighted
   error (100% vs **139.1%**) and on **61.0%** of units (triangle-cluster 95% CI **55.4–66.5%**). Any future
   correction must beat this baseline, not only Chain Ladder.
4. **Apparent residual predictability is mostly that baseline and cohort selection.** Whole-triangle and
   whole-company grouped-CV models predict the Chain Ladder log-total residual with R² 0.50–0.60, but add no
   skill over the deterministic zero-reserve residual `log(obs_total / CL_total)` (triangle-grouped Ridge
   skill **−0.5%**, RF **−14.7%**). A model for future growth `g = log((obs+actual)/obs)` has modest
   out-of-sample skill (R² vs mean 0.15–0.20 on the selected cohort; 0.06–0.07 on the sign-unfiltered
   panel), heavy-tail mean errors worse than zero reserve, and **feature associations flip sign** between
   positive and negative futures. Upper-tail/100%-error classification is stably predictable out of fold
   (AUC 0.72–0.90), mainly because it identifies the observable unstable regime.
5. **Selection is the main blocker.** Of 1,742 broader `clrd` units with finite future and finite Chain
   Ladder point (627 triangles), **1,151 (66.1%) have a negative realised future**; the frozen study excluded
   all non-positive futures before scoring. The atlas describes classical failure conditional on a positive
   future increment, and the signal gate does not survive sign-unfiltered validation as a correction rule.
6. **Recommendation: NO-GO for a new TFM fit, GPU or API spend on this evidence.** Only a CPU-only classical
   falsifier for the top two candidate mechanisms (regime-conditional classical-interval dispersion/tail, or
   classical hierarchical factor shrinkage) is warranted, and only with a sign-unfiltered evaluation panel,
   naive baselines and shared code/version pins. See §4.

## 1. Data, definitions and what each number is

- **Frozen atlas cohort:** 464 units in 257 triangles (174 companies) from
  [`../results/runs/20260919-three-method-coverage/per_unit.jsonl`](../results/runs/20260919-three-method-coverage/per_unit.jsonl),
  the same units as [`../results/fleet/clrd-IncurLoss.jsonl`](../results/fleet/clrd-IncurLoss.jsonl) and
  [`../results/fleet/coverage.jsonl`](../results/fleet/coverage.jsonl). 3/2/1-unit triangle counts are
  65/77/115.
- **Classical points:** Chain Ladder point is `chainladder_recorded` (the harness factor reserve on the same
  cells); Mack point, SE and bounds are `mack_*`; ODP median and bounds are `odp_*`. Coverage flags are
  recomputed from stored bounds and `actual` (identical to the recorded flags). The frozen TabPFN-3.5 column
  is shown once as a reference and is not re-analysed.
- **Anchor-observable features** are reconstructed by arithmetic from `clrd` only: observed origins
  `0..anchor`, cells with `origin + development <= anchor`, age-0 premium for observed origins, and Chain
  Ladder factors from `global_factors(known(anchor))`. No future cell enters a feature; `reserve_to_obs` is
  the Chain Ladder point divided by the observed diagonal total; `neg_share` is the share of negative
  observed incremental cells; `down_factor_share` is the share of estimated age-to-age factors below 1;
  `gf_sd_log` is the standard deviation of log estimated factors; `paid_ratio` is cumulative paid / incurred
  on the anchor diagonal. The seven units where `mack_point` differs from `chainladder_recorded` (the
  coverage run's own log records max relative error 2.17) are retained for the frozen comparison; excluding
  them moves median error 121.3%→119.2%, zero win 61.0%→60.6%, Mack 90/95 74.6/79.3→74.4/79.2%, ODP
  87.1/90.9→86.9/90.8% (`atlas.sensitivity_excluding_7_point_mismatch_units`).
- **Broad sign-unfiltered panel:** same arithmetic over every usable `clrd` triangle and fleet anchor
  (`anchor in {n-2, n-3, n-4}`) with finite realised future and finite Chain Ladder point: **1,742 units in
  627 triangles**, of which **591 positive** and **1,151 negative** futures. This is the sensitivity check
  for the frozen cohort's `actual > 0` scoreability filter.
- **Metrics:** absolute error is `|point − actual| / actual`; signed error is `(point − actual)/actual`;
  "under" means `point < actual` (positive signed error = over-reserve). Currency-weighted error is
  `sum|point − actual| / sum(actual)`. Intervals are evaluated at nominal 50/75/90/95%.

## 2. Error atlas of the classical methods

### 2.1 Overall performance on the frozen 464

| method | median \|err\| | mean \|err\| | currency-weighted | under-reserve | point ≤ 0 | coverage 50/75/90/95 | upper miss 50/75/90/95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chain Ladder (point) | 121.3% | 476.9% | 139.1% | 77.6% | 48.1% | — | — |
| Mack (point + normal interval) | 119.1% | 476.0% | 139.0% | 77.6% | 47.4% | 43.8 / 63.4 / 74.6 / 79.3% | 48.3 / 32.5 / 22.4 / 18.8% |
| ODP bootstrap (median + percentile) | 108.9% | 400.0% | 133.8% | 77.8% | 44.2% | 55.2 / 74.8 / 87.1 / 90.9% | 37.7 / 21.1 / 11.0 / 7.3% |
| TabPFN-3.5 (frozen reference) | 162.6% | 4613.1% | 34944.1% | 57.5% | 36.2% | 39.2 / 59.9 / 78.0 / 84.7% | 47.2 / 33.2 / 19.6 / 13.8% |
| **Zero reserve (naive)** | **100.0%** | **100.0%** | **100.0%** | 100.0% | — | — | — |

Zero reserve beats Chain Ladder on **283/464 = 61.0%** of units (cluster 95% CI 55.4–66.5%); the median
absolute error of Chain Ladder is 121.3% (cluster CI 111.0–134.8%) and its non-positive point rate is 48.1%
(cluster CI 42.1–53.8%). The frozen TabPFN row reproduces the recorded paper numbers.

### 2.2 The regime split: Chain Ladder point ≤ 0

| stratum | n | median \|err\| | mean \|err\| | currency-weighted | under | Mack cov 90/95 | Mack upper 95 | ODP cov 90/95 | ODP upper 95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Chain Ladder point > 0 | 241 | 70.7% | 411.2% | 92.7% | 56.8% | 85.1 / 88.0% | 8.3% | 90.9 / 92.9% | 3.7% |
| Chain Ladder point ≤ 0 | 223 | 194.4% | 547.9% | 166.4% | 100.0% | 63.2 / 70.0% | 30.0% | 83.0 / 88.8% | 11.2% |

The failure is **one-sided and regime-specific**: on every `CL ≤ 0` unit the realised future is positive and
the Chain Ladder reserve is negative (`under = 100%`), so every error is ≥100% by construction and the upper
tail misses are 3.6× more frequent for Mack (30.0% vs 8.3%) and 3.0× for ODP (11.2% vs 3.7%).

Selected observable regimes (all quartile rows and other group tables are in
`atlas.by_group` of the JSON):

| grouping | n | median \|err\| | mean \|err\| | under | CL ≤ 0 | Mack 90/95 | Mack upper 95 | ODP 90/95 | ODP upper 95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| horizon 1 | 177 | 114.8% | 455.3% | 80.2% | 46.9% | 78.5 / 83.1% | 16.9% | 83.1 / 86.4% | 13.0% |
| horizon 3 | 139 | 134.3% | 447.1% | 74.8% | 51.8% | 69.8 / 75.5% | 20.9% | 90.6 / 92.8% | 3.6% |
| neg_share Q1 (≤0.357) | 123 | 80.4% | 396.8% | 56.1% | 15.4% | 80.5 / 84.6% | 10.6% | 84.6 / 87.0% | 6.5% |
| neg_share Q4 (>0.571) | 102 | 235.2% | 808.4% | 98.0% | 90.2% | 53.9 / 59.8% | 39.2% | 78.4 / 86.3% | 13.7% |
| down_factor Q4 (>0.625) | 107 | 236.4% | 948.5% | 96.3% | 88.8% | 55.1 / 60.7% | 39.3% | 83.2 / 89.7% | 10.3% |
| gf_sd_log Q4 (>0.114) | 116 | 175.2% | 524.7% | 76.7% | 56.0% | 69.0 / 72.4% | 24.1% | 94.0 / 98.3% | 0.9% |
| reserve/observed Q1 (<−0.026) | 116 | 270.2% | 774.4% | 100.0% | 100.0% | 50.9 / 57.8% | 42.2% | 85.3 / 93.1% | 6.9% |
| reserve/observed Q4 (>0.032) | 116 | 70.7% | 547.5% | 40.5% | 0.0% | 79.3 / 83.6% | 8.6% | 88.8 / 89.7% | 3.4% |
| paid/incurred Q1 (≤0.53) | 116 | 146.4% | 529.8% | 76.7% | 50.9% | 69.0 / 73.3% | 25.9% | 94.0 / 99.1% | 0.9% |
| loss ratio Q1 (≤0.30) | 116 | 151.5% | 403.2% | 84.5% | 61.2% | 66.4 / 69.8% | 29.3% | 88.8 / 94.0% | 6.0% |
| wkcomp | 46 | 272.3% | 1015.9% | 67.4% | 56.5% | 73.9 / 82.6% | 10.9% | 84.8 / 91.3% | 4.3% |
| prodliab | 35 | 213.3% | 957.4% | 88.6% | 71.4% | 74.3 / 82.9% | 11.4% | 97.1 / 97.1% | 2.9% |
| medmal | 8 | 378.4% | 485.3% | 100.0% | 100.0% | 62.5 / 62.5% | 37.5% | 100.0 / 100.0% | 0.0% |

Triangle size (n=6: 7 units, 178.5% median error, 85.7% CL≤0, Mack 95% 42.9%; n=10: 383 units, 121.4%,
48.6%, 79.4%) and anchor year (1994–1996: 134.4%→114.6%) add little beyond the development-instability
regime. Premium quartiles and carried-forward share are not monotone; carried share has a middle-quartile
bump (194.1% at 0.0–0.119) driven by small triangles.

### 2.3 Headroom and concentration

Error concentration is extreme and aligned with the observable regime:

| quantity | value |
|---|---:|
| top 10% of units by absolute error, share of summed relative error | 69.5% |
| top 25% of units, share of summed relative error | 83.7% |
| top 50% of units, share of summed relative error | 93.0% |
| CL ≤ 0 units (48.1% of units), share of summed relative error | 55.2% |
| CL ≤ 0 units, share of currency-weighted absolute error | 75.3% |

Oracle upper bounds (perfect correction of the named subset, leaving all other units at Chain Ladder):

| oracle subset | fraction of units | median \|err\| after | mean \|err\| after | share of summed error removed |
|---|---:|---:|---:|---:|
| CL point ≤ 0 | 48.1% | 5.2% | 213.6% | 55.2% |
| CL ≤ 0 or 0 < CL < 0.5·actual | 66.6% | 0.0% | 199.7% | 58.1% |
| top 25% by absolute error | 25.0% | 68.8% | 77.9% | 83.7% |
| neg_share top quartile | 25.4% | 70.5% | 272.9% | 42.8% |
| horizon 3 | 30.0% | 74.2% | 342.9% | 28.1% |
| n < 10 | 17.5% | 100.8% | 406.7% | 14.7% |

The headroom is real but **the subset is already identifiable without a model** (CL sign is deterministic
from the anchor triangle), and the naive zero-reserve baseline captures a large share of what the oracle
would remove on the `CL ≤ 0` regime. The oracle numbers are upper bounds, not a method.

## 3. Signal gate: can simple observable features predict the classical residual?

All models are out-of-fold under repeated grouped CV (5 folds × 3 repeats, seed 20261218), grouped by whole
triangle (primary) or whole company; features are the 21 numeric anchor-observable features plus LOB. No
TFM is fitted. Targets:

- `y = log((obs_total + actual) / (obs_total + CL_point))`: log residual of the projected total; baseline
  `y_zero = log(obs_total / (obs_total + CL_point))` is the deterministic zero-reserve prediction.
- `g = log((obs_total + actual) / obs_total)`: log future growth ratio; baseline `g = 0` is zero reserve;
  converting a prediction back to a reserve uses `obs_total · (exp(g) − 1)`.

On the frozen 464: Chain Ladder median/mean/currency error 121.3 / 476.9 / 139.1%; zero reserve 100 /
100 / 100%; `y_zero` RMSE = `g=0` RMSE = 0.1405.

| target / model (triangle-grouped CV) | RMSE | skill vs baseline | R² vs mean | Spearman | median \|err\| | mean \|err\| | currency error | win vs CL | win vs zero |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `y` Ridge (baseline `y_zero`) | 0.141 | **−0.005** | 0.560 | 0.681 | 110.3% | 777.6% | 128.5% | 55.0% | 47.0% |
| `y` RF (baseline `y_zero`) | 0.151 | **−0.147** | 0.497 | 0.663 | 86.4% | 741.8% | 123.8% | 59.9% | 54.1% |
| `g` Ridge (baseline `g=0`) | 0.111 | **+0.379** | 0.151 | 0.552 | 77.8% | 593.6% | 93.3% | 60.8% | 55.6% |
| `g` RF (baseline `g=0`) | 0.107 | **+0.418** | 0.204 | 0.530 | 77.1% | 688.4% | 103.3% | 59.9% | 55.2% |

Interpretation of the table: the apparent R² of the `y` models over Chain Ladder is the deterministic
zero-reserve baseline (`y_zero`), not a learned residual; the `y` models fail to improve on it
(grouping by company gives the same picture: Ridge skill +0.054, RF −0.152). The `g` models show a real but
modest mean-structure signal (win vs CL ~60%, median error ~77–78% vs 121% and 100% for zero), but their
*mean* absolute error (594–688%) is worse than Chain Ladder's 477% and far worse than zero reserve's 100%
because exponential corrections blow up on tail cases; currency-weighted error is only modestly better than
zero (93–103% vs 100%). Company-grouped results are nearly identical (`g` Ridge skill +0.383, RF +0.401;
win vs CL 62.1/59.7%, win vs zero 55.0/55.6%).

Out-of-fold classification of where classical methods fail (triangle-grouped, cluster-bootstrap 95% CI over
triangles):

| outcome (n positive) | model | AUC | cluster 95% CI |
|---|---|---:|---|
| `high_err` = \|CL error\| > 100% (283/464) | logistic | 0.751 | 0.699–0.800 |
| `high_err` | random forest | 0.897 | 0.862–0.928 |
| `upper_miss95` = actual > Mack 95% upper bound (87/464) | logistic | 0.756 | 0.681–0.832 |
| `upper_miss95` | random forest | 0.720 | 0.636–0.807 |

This is the strongest positive in the gate: observable anchor features rank the 100%-error and upper-tail-miss
units out of fold (company-grouped AUCs 0.753/0.903 and 0.745/0.714). It is mainly regime detection — the
deterministic CL≤0 sign is itself a feature — not a claim that an unseen residual is forecastable.

**Sign-unfiltered sensitivity.** Rebuilding the same arithmetic on the broad panel shows why the frozen
signal cannot be accepted as a general correction:

| panel (triangle-grouped CV) | n | CL median \|err\| | zero win vs CL | CL ≤ 0 | `y_zero` RMSE | `g` Ridge skill vs `g=0` / R² vs mean | `g` RF skill vs `g=0` / R² vs mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| all finite (positive + negative futures) | 1,742 | 105.2% | 52.5% | 59.4% | 0.236 | +0.102 / 0.061 | +0.109 / 0.068 |
| positive futures | 591 | 125.5% | 62.1% | 46.5% | 0.196 | +0.374 / 0.148 | +0.435 / 0.231 |
| negative futures | 1,151 | 95.5% | 47.6% | 66.0% | 0.254 | +0.457 / 0.277 | +0.452 / 0.271 |

The `y` models on the broad panel do not beat `y_zero` either (all finite: Ridge skill −0.868, RF −0.603).
More importantly, feature associations with `g` **flip sign** between the two outcome signs:

| feature | Spearman with `g`, actual > 0 | Spearman with `g`, actual < 0 | all finite |
|---|---:|---:|---:|
| `paid_ratio` | −0.481 | +0.542 | +0.182 |
| `log_obs` | −0.523 | +0.449 | +0.061 |
| `gf_sd_log` | +0.451 | −0.538 | −0.182 |
| `horizon` | +0.204 | −0.231 | −0.122 |
| `anchor` | −0.457 | +0.385 | +0.074 |

The frozen 464 are a positive-future-selected subset (the broad panel with finite Chain Ladder point has
591 positive units, 1,151 negative). Conditioning on positive future increments creates
the apparent feature–growth relationship; it is not stable when negative futures are included. There is
some usable magnitude signal in `g` on both signs, but not enough to support a claim of a robust residual
correction, and no TFM was tested against it.

## 4. Candidate mechanisms ranked

All candidates are for a **future TFM-informed classical model** (improving Chain Ladder, Mack, ODP or
BF/CapeCod), not for re-tuning a closed TabPFN route. The closed list is respected: R1/R2/R3/P2/P3/E2b/#23,
configuration cells, paid column, widening, row expansion, speed and TabICL transfer are not reopened.

| rank | mechanism | evidence from this atlas | feasibility / cost | distinctness from closed routes | first cheap falsifier |
|---:|---|---|---|---|---|
| 1 | **Regime-conditional dispersion/tail prior for Mack/ODP intervals** (TFM-built covariates for an SE/tail-scale model of classical intervals) | Classical interval failure is concentrated: Mack 95% coverage 70.0% / upper miss 30.0% in CL≤0 vs 88.0% / 8.3% in CL>0; neg_share Q4 Mack 95% 59.8% / upper 39.2%; anchor features predict `upper_miss95` OOS AUC 0.720–0.756 and `high_err` 0.751–0.897 | Low: all 464 units already have Mack/ODP bounds; a classical scale model is CPU-only, no TFM fit needed for the first test | P3 was conformal recalibration of TabPFN's own intervals; R3/P2 were TabPFN distribution targets; a conditional scale for **classical** Mack/ODP intervals is different, but must not become a global widening (closed placebo) | Leave-triangle-out scale model `|actual−point| / mack_se` (or tail exceedance) using anchor features only; apply to Mack and ODP; require improved interval score and 90/95 coverage without exceeding a pre-stated width cap, on both the 464 and sign-unfiltered 1,742 panel. If simple features fail, no TFM covariate test is justified |
| 2 | **Cross-triangle empirical-Bayes prior / credibility shrinkage for age-to-age factor curves and tails** (TFM only as prior hyperparameter generator after a classical gate) | CL≤0 and huge errors track downward/volatile factors: down_factor Q4 median error 236.4% vs 73.4% Q1; Mack 95% coverage 60.7% vs 85.3%; `neg_share`/`down_factor`/`gf_sd_log` are monotone with error and predict future growth `g` modestly OOS (R² vs mean 0.15–0.20 selected) | Low CPU for classical hierarchical prior; 257 frozen triangles / 6 LOBs and 627 broader triangles may be thin per LOB, but a pooled/volatility-shrunk prior can be tested without TFM | Must be explicitly distinguished from **E2b fleet-context** (which gave raw context rows to a per-cell TFM fit and closed on blowups); this is a classical factor-level prior/shrinkage, not raw context rows; R1 was exposure-anchored BF/CapeCod level, not a factor-curve prior | Leave-triangle-out and leave-company-out classical shrinkage of the estimated factor vector toward a portfolio/LOB prior (weighted by triangle factor volatility); require lower reserve error **and** better 90/95 coverage/interval score than CL, zero reserve and Mack on sign-unfiltered data. If classical shrinkage cannot clear this, do not test TFM-generated priors |
| 3 | **TFM-built covariates (embeddings/features) for a classical mean-structure GLM/GBM of future development `g` or reserve level** | `g` has modest OOS signal (frozen 464: Ridge/RF skill vs `g=0` 0.379/0.418, R² vs mean 0.151/0.204; broad all-finite 0.102/0.109, R² 0.061/0.068); win vs zero only 51–56%; sign flips and heavy-tail means; #23 embedding detector was a null pilot (100 units) and no full-cohort embeddings exist | Higher than 1–2: needs TFM embeddings/fits for the full cohort or a pre-registered subset; no GPU/API spend justified until 1–2 return positive incremental signal | Distinct from #23 (embedding **detector** for miss vs covariate for a classical mean model) and E2b (context rows vs static covariates); but only worth testing if simple anchor features leave residual headroom on sign-unfiltered data | Use existing 100-unit embedding vectors or a tiny CPU-only feature table first; require incremental OOS R²/AUC over the simple anchor-feature baseline of §3 (e.g. >0.05 R² or >0.05 AUC) and better interval/point score than zero reserve on a pre-registered sign-unfiltered subset; stop if no increment |
| 4 | **Robust-regime fallback / shrinkage gate for the classical reserve** (deterministic instability flag such as CL≤0, high `neg_share`, factor volatility; TFM only to predict magnitude inside the flag) | Largest raw headroom: CL≤0 48.1% of units carry 55.2% of summed relative error and 75.3% of currency-weighted error; zero reserve beats CL on 61.0% of units; `high_err` OOS AUC 0.897 (RF) | Very low CPU; the flag is deterministic from anchor data, so it can be tested immediately without TFM | Closest to the **closed R1 level family** and to a naive baseline; must not re-open R1/R2 level repair or be a disguised global widening; lower rank because the gain is partly baseline fragility and the cohort is positive-future selected | Pre-register a deterministic flag-only rule (e.g. shrink reserve toward 0 or empirical-Bayes when CL≤0/high negative development) on the sign-unfiltered 1,742 panel; require it to beat CL **and** zero reserve on median/mean/currency error and interval score. If a zero-cost rule already does this, no TFM is needed; if it fails sign-unfiltered, close it |

**Overall go/no-go:** **NO-GO for any TFM fit, GPU or API spend now.** The evidence is strong enough to
justify at most a CPU-only classical falsifier for candidate 1 (and, if it clears, candidate 2): build a
regime-conditional scale/tail model for Mack/ODP on the existing 464 units, evaluate it on the sign-unfiltered
1,742-unit panel, and require improvement over Mack/ODP, global widening and zero reserve on proper interval
score, coverage and a pre-stated width cap. If that classical falsifier fails, close the route; if it
passes, the first TFM question is only whether TFM covariates add incremental OOS score beyond the simple
anchor features already shown in §3.

## 5. Limits and blockers

- **Positive-future selection (largest blocker).** The frozen 464 cohort excludes all negative/absent futures
  (`actual <= 0` skipped before scoring). On the same arithmetic panel 1,151/1,742 (66.1%) finite futures are
  negative. Classic Chain Ladder on IncurLoss often produces negative development reserves; conditioning on
  positive realised futures makes zero reserve look strong and flips feature associations. Any prospective
  claim must be evaluated on both signs.
- **Naive baseline not in the frozen record.** Zero reserve beats Chain Ladder on every aggregate error
  measure in this cohort; future corrections must beat it, not just Chain Ladder. The frozen record's
  comparison remains valid for TabPFN vs Chain Ladder, but Chain Ladder is not a strong benchmark on this
  selected metric.
- **Mack/ODP point mismatch on 7 units.** `per_unit.jsonl` records `cl_point_relative_error > 1e-6` on 7/464
  units (worst 2.17, noted in the run log); excluding them leaves every conclusion unchanged (§1).
- **No TFM evaluated in the signal gate.** The gate tests simple observable features only; it cannot say a
  TFM embedding adds nothing, only that simple features already identify the regimes and that the signal
  beyond the zero baseline is modest and selection-sensitive. #23's embedding detector pilot remains null
  and closed.
- **Heavy tails and small clusters.** 257 triangles, 174 companies, 6 LOBs; median and win-rate metrics are
  more reliable than means; cluster-bootstrap CIs are reported for the headline rates/AUCs. ODP intervals are
  extreme in width (median 28.1× own point), and the bootstrap mean is tail-unstable (recorded in the frozen
  three-method report).
- **Derived `clrd` outputs share the project's data-rights caveat:** no claim of CAS data clearance for
  external publication of derived results; no raw data are committed in this work.
- **Exploratory, not confirmatory.** This discovery pass was not pre-registered, uses no confirmatory bar,
  and should not be cited as a positive result for any TFM route.

## 6. Reproduce

With the pinned environment used for the frozen record (`chainladder==0.10.1`, `numpy==2.5.3`,
`pandas==2.3.3`, plus scikit-learn 1.6.1 and scipy; no TabPFN import or fit):

```bash
python scripts/discovery_error_atlas.py --out results/discovery/error_atlas.json
```

The script reads only the committed unit JSONL and the `clrd` sample shipped with `chainladder`; it writes
only the output path. JSON keys: `atlas.overall`, `atlas.by_cl_sign`, `atlas.by_group`,
`atlas.error_concentration`, `atlas.oracle_exact_correction`, `atlas.cluster_bootstrap_95ci`,
`atlas.sensitivity_excluding_7_point_mismatch_units`, `signal_gate.baselines_frozen_464`,
`signal_gate.frozen_464_grouped_cv`, `signal_gate.frozen_464_auc_cluster_bootstrap_ci`,
`signal_gate.broad_panel_sign_unfiltered_sensitivity`.
