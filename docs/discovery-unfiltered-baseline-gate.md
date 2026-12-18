# Discovery gate — sign-unfiltered baseline comparison and interval-scale test

**Status:** current CPU-only discovery analysis, 18 December 2026, branch `research/unfiltered-baseline-gate`.
No TFM was fitted, no GPU or paid API was used, and no frozen file was modified. Reproduce with
`python scripts/unfiltered_baseline_gate.py --out results/discovery/unfiltered_baseline_gate.json`
(about 7 minutes on the host CPU; 500 bootstrap simulations per broad ODP interval).

## Bottom line

- **No simple baseline dominates both Chain Ladder and zero reserve.** Zero reserve wins on median/mean
  error on the frozen 464; Chain Ladder has lower currency-weighted error on the broad panel; every
  candidate fails at least one metric.
- **Metadata-only credibility shrinkage (`cred_cl`) is the one simple baseline with a visible point-accuracy
  signal over Chain Ladder on both panels** (median error lower, paired closer-than-CL rate above 50 % with
  cluster CIs excluding 50 %). It is not a full win: on the broad panel its mean error is worse than zero
  reserve, and on the frozen 464 its median/currency error is worse than zero reserve.
- **The interval-scale model does not pass.** On the frozen 464 it improves Mack coverage only by violating
  the 1.10× width cap and worsens the median interval score; ODP scaling lowers score but worsens coverage.
  On the broad panel, Mack scaling fails score/width; ODP scaling passes the 95 % level only, and fails the
  90 % level. No Mack/ODP interval-scale arm passes both 90 % and 95 % on both panels.
- **Broad-panel Mack/ODP intervals are unstable on sign-unfiltered triangles:** 2 Mack fits failed, 119 ODP
  bootstraps failed, 124 Mack point estimates differ from Chain Ladder by >1e-6 (max relative mismatch
  19,322), and the maximum Mack standard error is 7.8e129. Interval results are reported with that caveat.
- **Decision rule:** a simple baseline (`cred_cl`) shows partial genuine incremental signal over Chain
  Ladder, so a **bounded TFM prior/covariate test is designed below**, subject to a strict leakage/as-of
  validation of the credibility prior first. If that validation fails, close the route and do no TFM work.
  No TFM/GPU/API spend is authorised by this note.

## 1. Panels and methods

| Panel | Units | Triangles | Positive actual | Negative actual |
|---|---:|---:|---:|---:|
| Frozen 464 | 464 | 257 | 464 | 0 |
| Broad sign-unfiltered | 1,742 | 627 | 591 | 1,151 |

Data: frozen units from `results/runs/20260919-three-method-coverage/per_unit.jsonl`; broad panel rebuilt
from `clrd` in `chainladder==0.10.1` with the same anchor arithmetic as `docs/discovery-error-atlas.md`.
Absolute error is `|point − actual| / |actual|`; currency-weighted error is
`Σ|point − actual| / Σ|actual|`; `win vs CL` is the fraction of units with strictly lower absolute error
than Chain Ladder; `win vs zero` is the fraction with absolute error < 100 %.

Methods:
- **Chain Ladder**: the harness's factor reserve on the anchor-known triangle.
- **Zero reserve**: point 0.
- **Mack**: Mack point (`classical.mack_horizon`) and normal intervals.
- **ODP bootstrap**: ODP median and percentile intervals (`classical.odp_horizon`; 500 sims on the broad
  panel, committed 1,000-sim intervals on the frozen 464; seed 20261218).
- **Geometric/log-error CL**: volume-weighted geometric mean of observed link ratios, carried forward;
  projected by the same Chain Ladder arithmetic (Grove & Marais 2026 mechanism).
- **Metadata-only credibility shrinkage (`cred_cl`)**: shrink each observed estimable age-to-age factor 50/50
  (log scale) toward the same-`(LOB, n, anchor)` peer mean log factor from other triangles at the same
  anchor, with fallback to `(LOB, anchor)` / `(anchor)` peer pools when fewer than 5 peers; factors are then
  projected by the same Chain Ladder arithmetic. No TFM is involved.
- **Deterministic unstable-regime rules**: `cl_clamped = max(CL, 0)`; `unstable_negshare_cl = 0` when
  `CL ≤ 0` or `neg_share ≥ 0.5`, otherwise CL. Both are deterministic from anchor data.

## 2. Point comparison

### 2.1 Frozen 464 (positive futures only)

| Method | n | median \|err\| | mean \|err\| | currency-weighted | win vs CL | win vs zero |
|---|---:|---:|---:|---:|---:|---:|
| Chain Ladder | 464 | 121.3 % | 476.9 % | 139.1 % | 0.0 % | 39.0 % |
| Zero reserve | 464 | **100.0 %** | **100.0 %** | **100.0 %** | 61.0 % | 0.0 % |
| Mack point | 464 | 119.1 % | 476.0 % | 139.0 % | 40.1 % | 39.7 % |
| ODP median | 464 | 108.9 % | 400.0 % | 133.8 % | 64.2 % | 43.5 % |
| Geometric CL | 464 | 138.8 % | 499.7 % | 152.5 % | 19.4 % | 33.0 % |
| **Metadata credibility** | 464 | 103.5 % | 276.6 % | 115.9 % | **65.1 %** | 46.8 % |
| CL clamped at 0 | 464 | 100.0 % | 261.6 % | 97.3 % | 48.1 % | 39.0 % |
| Unstable-negshare rule | 464 | 100.0 % | 210.4 % | 102.7 % | 49.8 % | 31.7 % |

Key cluster-bootstrap CIs (triangle-cluster, 800 resamples): metadata credibility median error
**97.5–111.3 %** vs Chain Ladder **109.3–133.9 %** and zero 100 %; win vs CL **59.7–70.5 %**; win vs zero
**41.6–51.9 %** (includes 50 %). Mean error **218–346 %** vs zero 100 %; the tail still dominates mean error.

### 2.2 Broad sign-unfiltered panel (1,742 units / 627 triangles)

| Method | n | median \|err\| | mean \|err\| | currency-weighted | win vs CL | win vs zero |
|---|---:|---:|---:|---:|---:|---:|
| Chain Ladder | 1,742 | 105.2 % | 666.1 % | 69.6 % | 0.0 % | 46.2 % |
| Zero reserve | 1,742 | 100.0 % | **100.0 %** | 100.0 % | 52.5 % | 0.0 % |
| Mack point | 1,740 | 104.2 % | 4,263.6 % | 87.5 % | 38.9 % | 46.7 % |
| ODP median | 1,623 | 99.4 % | 427.7 % | 68.4 % | 52.0 % | 50.3 % |
| Geometric CL | 1,742 | 106.5 % | 661.5 % | 69.6 % | 49.1 % | 45.9 % |
| **Metadata credibility** | 1,742 | **93.2 %** | 318.7 % | 70.2 % | **61.1 %** | **54.5 %** |
| CL clamped at 0 | 1,742 | 100.0 % | 546.6 % | 107.7 % | 24.3 % | 12.3 % |
| Unstable-negshare rule | 1,742 | 100.0 % | 503.2 % | 106.1 % | 30.7 % | 10.3 % |

Key cluster-bootstrap CIs: metadata credibility median **88.4–97.4 %** (excludes zero 100 % and Chain
Ladder **100.0–112.6 %**), vs CL win **58.2–63.8 %**, vs zero win **51.7–57.5 %**; mean error **258–400 %**
worse than zero 100 %. Currency-weighted error is 70.2 % vs CL 69.6 % (essentially tied; both better than
zero 100 %).

### 2.3 Reading the point comparison

- **Zero reserve is a real competitor**, not a formality; any future correction must beat it as well as
  Chain Ladder. The frozen cohort's positive-future selection hides this.
- **Geometric/log-error CL is worse than Chain Ladder** on both panels (median 138.8 % frozen, 106.5 %
  broad); no support for that estimator on these data.
- **Deterministic unstable-regime rules** improve mean/median on the frozen 464 but do poorly on the broad
  panel (win vs zero 10–12 %; currency error >100 %) — they are not robust.
- **Metadata-only credibility shrinkage is the only simple baseline that moves point accuracy in the
  right direction against Chain Ladder on both panels.** It improves the paired closer-than-CL rate and
  median error; on the broad panel it also beats zero on median/win/currency. It loses to zero on mean error
  (heavy tails) and, on the frozen 464, on median/currency error. This is a partial but genuine
  incremental signal, not a deployable method.

## 3. Interval-scale test for Mack/ODP

**Model.** For each method (`mack`, `odp`) and level (90/95), whole-triangle 5-fold cross-fitting fits a
histogram gradient-boosted quantile model (`loss="quantile"`, `quantile=level`, 100 trees, depth 15) to
the normalized absolute error `|actual − point| / half_width`, using anchor-observable features only
(`n`, anchor, horizon, neg_share, down_factor_share, gf_sd_log, paid_ratio, reserve_to_obs, loss_ratio,
log_prem, log_obs, tail_factor, carried_point_share, anchor_year, LOB dummies, cl_neg). Predicted scale
`clip(qhat, 0.25, 5)` multiplies both sides of the baseline interval around the point. A global scalar
quantile (same target, no features) is the simple widening control. **Pass requires** lower mean and
median interval score, closer coverage, and median width ≤1.10× baseline at the level.

### 3.1 Frozen 464

| Method / level | Baseline coverage (width) | Baseline median IS (mean IS) | Feature-scale coverage (width ratio) | Feature median IS (mean IS) | Pass |
|---|---:|---:|---:|---:|---|
| Mack 90 | 0.746 (1,403) | 2,105 (23,995) | 0.832 (1.27×) | 2,457 (19,855) | **No** (width cap; median IS worse) |
| Mack 95 | 0.793 (1,672) | 2,481 (37,866) | 0.897 (1.29×) | 2,704 (29,349) | **No** (width cap; median IS worse) |
| ODP 90 | 0.871 (2,948) | 4,504 (41,437) | 0.804 (0.81×) | 3,630 (32,056) | **No** (coverage worse) |
| ODP 95 | 0.909 (5,294) | 7,175 (115,134) | 0.879 (0.79×) | 6,537 (94,266) | **No** (coverage worse) |

Global widening controls improve Mack coverage (0.894/0.950) but with width ratios 1.74×/1.95× (same cap
breach). No method passes at either level on the frozen 464.

### 3.2 Broad sign-unfiltered panel

Broad interval availability: Mack finite for 1,740/1,742 (2 failed); ODP finite for 1,623/1,742 (119 failed);
124 Mack points differ from Chain Ladder by >1e-6. The Mack mean interval score is dominated by one
extreme standard-error unit (7.8e129), so median interval score is shown beside it; the failure conclusion
does not depend on that unit.

| Method / level | Baseline coverage (width) | Baseline median IS | Feature coverage (width ratio) | Feature median IS (mean IS) | Pass |
|---|---:|---:|---:|---:|---|
| Mack 90 | 0.664 (1,361) | 2,335 | 0.801 (1.61×) | 2,861 (unstable) | **No** (score worse; width cap) |
| Mack 95 | 0.707 (1,622) | 2,858 | 0.884 (2.35×) | 4,766 (unstable) | **No** (score worse; width cap) |
| ODP 90 | 0.834 (3,989) | 5,698 | 0.825 (0.82×) | 4,733 (100,082) | **No** (coverage worse) |
| ODP 95 | 0.874 (6,922) | 9,278 | 0.880 (0.81×) | 7,393 (255,111) | **Yes at 95 only** |

ODP 95 passes that single level (improved score and coverage error, width within cap) but ODP 90 fails;
therefore no Mack/ODP interval-scale arm passes both 90 % and 95 %. Global widening on broad ODP reaches
0.867/0.930 coverage but violates the width cap (1.21×/1.52×).

## 4. Decision and TFM test design

**Decision:** the interval-scale route is closed for now (no level-consistent pass; Mack/ODP unstable on
sign-unfiltered degenerate triangles). **Metadata-only credibility shrinkage is the one simple baseline with
partial genuine incremental point signal over Chain Ladder**, so per the stated rule a **bounded TFM
prior/covariate test on the same sign-unfiltered panel is designed** — but not run here and not authorised
for spend.

### 4.1 Mandatory pre-step before any TFM fit

Validate the metadata credibility signal with **strict leakage controls**:
- peer factors must come only from training triangles in each whole-triangle fold (not all other triangles
  including future calendar periods), with whole-company holdout and anchor-calendar-year observability;
- repeat the comparison against zero reserve, CL, geometric CL and shuffled-peer permutation;
- primary endpoint: paired closer-than-CL rate with triangle-cluster CI and median absolute error; require
  improvement over CL and no mean-error blowup.

If the strict credibility baseline does not retain a positive signal, **stop: no TFM prior/covariate test is
justified**.

### 4.2 Candidate TFM prior test (Stage 1, only if Stage 0 passes)

- **Hypothesis:** a TabPFN-3.5 prior for age-to-age factors, learned across training triangles from
  anchor-observable triangle features, shrinks held-out factors better than metadata-only credibility
  shrinkage and improves point accuracy against Chain Ladder and zero reserve on the sign-unfiltered panel.
- **Panel:** same 1,742 units / 627 triangles (primary); frozen 464 reported separately (secondary).
- **Arm:** TabPFN-3.5 local (`tabpfn==9.0.0`) predicts a low-dimensional log-factor prior from
  anchor-observable features and development step for each training triangle/anchor; held-out triangle
  factors are shrunk 50/50 (fixed before run) toward that prior, then projected with classical Chain Ladder
  arithmetic. No raw context rows (E2b is closed); no new pretrained weights.
- **Baselines on identical whole-triangle folds:** CL, zero reserve, metadata-only credibility (`cred_cl`),
  geometric CL, metadata-only GLM/GBM prior control, permutation-shuffled TFM prior.
- **Primary endpoint:** paired closer-than-CL rate and median absolute error vs `cred_cl`; require beating
  both `cred_cl` and zero reserve on the primary endpoint, with triangle-cluster bootstrap CI and mean/
  currency tail guard pre-registered. Secondary: frozen 464 consistency.
- **Cost gate:** local CPU first for a small feature/prior screen; if a GPU forward pass is needed, a
  separate owner-approved cap (no spend authorised by this note). A failure closes the TFM prior route on
  the existing public data.

**Recommendation:** authorise only Stage 0 strict credibility validation first (CPU, zero spend). Do not
start Stage 1 TFM fits until Stage 0 clears its pre-registered signal bar.
