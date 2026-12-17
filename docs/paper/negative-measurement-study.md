# Short tails and shared failures: a negative measurement study of TabPFN-3.5 for loss reserving

**Working paper / technical report** · 15 December 2026 (revised 17 December 2026; record frozen)  
**Project:** IFoA Actuarial Data Science Working Party — `tabpfn-reserving`  
**Code and evidence:** <https://github.com/IFoA-ADSWP/tabpfn-reserving> (Apache-2.0)  
**Hand-off brief:** [`docs/handoff-brief.md`](../handoff-brief.md) ([PDF](../handoff-brief.pdf))  
**Pinned model and environment for the recorded runs:** TabPFN-3.5, `tabpfn==9.0.0`; `chainladder==0.10.1`; `numpy==2.5.3`; `pandas==2.3.3`; `scikit-learn==1.6.1`. The registered R3, P2 and E2b GPU runs used `torch==2.11.0+cu128` on one CUDA GPU; P3 is CPU arithmetic on recorded intervals (see §2.5 and §4).

---

## Abstract

**Question.** Can the predictive distribution of a tabular foundation model be used for loss reserving? We test TabPFN-3.5 on 464 paired backtest units from 257 real loss triangles, with Chain Ladder, Mack's method and the ODP bootstrap as comparators on the identical cells and realised futures.

**Results.** The point estimate is not competitive: the Delta arm is closer than Chain Ladder on **38.8%** of units (triangle-cluster 95% CI [34.1, 43.4]); median absolute error is **162.6%** against Chain Ladder's **121.3%**. The predictive distribution is miscalibrated at every nominal level, covering **39.2 / 59.9 / 78.0 / 84.7%** at nominal 50 / 75 / 90 / 95 (z −4.4 to −6.1 with cluster-robust SE), and the miss is one-sided: **13.8%** of truths sit above the model's own 95% upper bound against a nominal 2.5%, while only **1.5%** sit below. The classical methods also under-cover on the same units; at the levels a risk margin is read (90/95), Mack is the worst of the three (**74.6% / 79.3%** against the model's **78.0% / 84.7%** and the ODP bootstrap's **87.1% / 90.9%**). A diagnostic on 287 recursive projection steps locates one mechanism: bias is zero where the model has training examples and **+3.2% per step** where it extrapolates, with a clean zero intercept, and a backtest anchored near the ultimate hides it.

A pre-registered repair programme tested the remaining structural explanations and closed without a repair. The exposure-anchored BF/CapeCod level arm (R1) is **UNRESOLVED** at the power boundary; the bounded-support target (R2) failed; the threshold-ladder distribution (R3) is **REFUTED / No-go** — 90/95 coverage **79.5% / 84.3%**, no gain in the upper tail, and worse pinball/CRPS; the paid-increment hurdle (P2) is **REFUTED / No-go** — 90/95 coverage **79.3% / 85.7%** against paired paid bar-bins **81.8% / 88.8%**, both proper scores worse; the ordered/cluster-blocked conformal interval wrapper (P3) is **REFUTED / No-go** — it cut the held-out coverage gap from 10.44% to **3.22%** (permutation p=0.0010) but exceeded the pre-stated width cap at three of four levels; and the fleet-as-context arm (E2b) is **REFUTED / No-go** — context rows raised closer-than-Chain-Ladder from 38.8% to **50.0%** and lowered median error from 162.7% to **126.5%**, but mean absolute error blew up to **46,696%** against Chain Ladder's **476.9%** and the R3 context-only guard was broken (context-only nulls **45.7% / 43.8%** beat the self-fit 38.8%). The embedding detector (#23) is an UNRESOLVED null pilot. We found no prior reserving study that measures interval coverage of a learning method's intervals, nor an evaluation of a foundation model on loss triangles; calibration of tabular foundation models in general has been measured from n = 50 upward on i.i.d. data, and we attribute the general small-n behaviour and the fixed bar-grid mechanism to the prior/vendor sources. The practical conclusion is negative: on this regime, TabPFN-3.5's reserve and predictive distribution are not fit for use without independent validation, and simple structural repairs do not fix them.

**Keywords:** loss reserving; tabular foundation models; TabPFN; predictive distribution; calibration; coverage; negative result.

---

## 1. Introduction

A non-life insurer must hold a **reserve** against claims that have occurred but are not yet settled. The reserve is estimated from a **loss triangle**, a table of cumulative claim amounts by accident year and development period. Classical practice fills the unknown lower-right corner with **Chain Ladder** arithmetic, and attaches uncertainty with **Mack's method** or the **ODP bootstrap** (England and Verrall's framework; implemented here through the CAS `chainladder` package). The uncertainty matters as much as the central estimate: a risk margin, an IFRS 17 risk adjustment and a Solvency II capital figure are **quantiles** of the reserve distribution, not standard errors.

This project asks a narrow question: **is a tabular foundation model's predictive distribution calibrated for the reserving problem?** The model is TabPFN-3.5 (`tabpfn` 9.0.0, open weights, default inference configuration). Each triangle is reframed as a supervised prediction problem: every cell of the unknown lower triangle is a target, features are restricted to cells observable at the valuation date, and the reserve is the sum of the predicted future cells. The model returns a predictive distribution in one call (`output_type="full"`). We evaluate it on the CAS Loss Reserve Database (`clrd`, `IncurLoss`) against the classical methods on the same units.

### Contributions

1. **A paired coverage measurement for a learning method on reserving triangles.** We measure empirical coverage of TabPFN-3.5's predictive intervals at 50/75/90/95 and the one-sided tail behaviour, paired with Mack and the ODP bootstrap on identical units, with triangle-cluster inference (464 units in 257 triangles; frozen cohort). We found no prior reserving study that measures the coverage of a learning method's intervals; the adjacent neural-reserving literature scores distributions with proper scores and quantile losses but does not report empirical coverage of its intervals [1, 2], the working party's uncertainty work reports components but no coverage rate [5], and ensemble distributional reserving compares quantiles rather than realised coverage [6].
2. **A negative point-estimate and distribution result with a diagnosed mechanism.** The point estimate loses to Chain Ladder; the distribution under-covers at every level with a too-short upper tail; the failure is shared with the classical methods rather than unique to the model. A per-depth diagnostic measures bias that is zero in-training and grows where the model extrapolates, and identifies an anchoring trap that hides the effect in short backtests; multi-step error accumulation itself is known [7], while the per-depth reserving measurement is ours.
3. **A pre-registered repair programme, closed without a repair.** R1 (exposure-anchored level) is UNRESOLVED; R2 (bounded-support target) failed; R3 (threshold-ladder distribution) is REFUTED / No-go; P2 (paid-increment hurdle) is REFUTED / No-go; P3 (ordered/cluster-blocked conformal wrapper) is REFUTED / No-go on its width cap; E2b (fleet-as-context) is REFUTED / No-go on mean-error blowups and a broken R3 guard; the #23 embedding detector is an UNRESOLVED null pilot. The falsifiers and bars were fixed before the runs and are reported unchanged; pre-outcome device/tolerance amendments are recorded in §2.5.
4. **A reproducible evidence record.** Every number in this paper comes from a committed run directory or artifact with command, revision, environment, cohort hash and per-unit data. Figures are regenerated from committed commands.

We also state clearly what is **not** new. Calibration of tabular foundation model distributions has been measured for conditional density estimation on i.i.d. tabular regression from n = 50 to 20,000, where calibration is competitive at small n and degrades at larger n [4]; the fixed bucket-grid mechanism and the lack of an automatic out-of-distribution flag are documented by the vendor (`results/conditions/FINDINGS.md`); and on temporal and grouped splits the vendor documents parity with tuned conventional models rather than a lead. Our regime (6–33 training rows per fit) sits below the non-i.i.d. benchmark's stated 100-row floor [10], and an evaluation of TabPFN for insurance pricing was negative [3]. What is ours is the paired reserving measurement, the depth-bias measurement on a reserving recursion, and the one-sided tail result — not the general behaviour of the model family or the mechanism behind the bucket grid (`results/prior-art/FINDINGS.md`).

---

## 2. Data, model and evaluation

### 2.1 Data and frozen cohort

**Data.** The CAS Loss Reserve Database (`clrd`), `IncurLoss` column, distributed inside the pinned `chainladder` package (0.10.1), so no data are downloaded or vendored. The fleet scan saw **775 containers**; **136** were refused because they are not usable triangles (sparse or fragmented histories), leaving **639 usable triangles** (383 of size 10 and 256 between 6 and 9). Holding out the last three diagonals gave **464 scored units** in **257 unique triangles**; the horizons are 177 one-step, 148 two-step and 139 three-step units. Of the remaining containers, 1,288 had no scoreable future, 165 had too few training rows for the direct arm, and 136 were not usable triangles; nothing was silently dropped and zero model failures were recorded (`results/fleet/FINDINGS.md`, `results/fleet/COVERAGE.md`).

**Frozen cohort.** Every analysis after H0 (#32) reads the same 464-row cohort, joined to its `actual`, `direct` and `chainladder` primitives: `results/fleet/coverage.jsonl` (sha256_16 `48ced99e64455752`), `results/fleet/clrd-IncurLoss.jsonl` (sha256_16 `1804170a0e968ed0`), canonical cohort hash `caddb03d5f979b9f`. The cluster sizes are 115 triangles with one unit, 77 with two and 65 with three; mean cluster size 1.805. Before inference, the cohort gate checks uniqueness, matching unit sets, matching triangle/actual/Chain Ladder values, finite actuals and all recorded interval memberships; the point-estimate gate reproduces all seven recorded headline figures before any new fit (`results/runs/20261214-223000_cluster-inference/FINDINGS.md`).

**Anchor-time features.** Each unit is a `(triangle, anchor)` backtest with the last three diagonals held out. Features are computed only from cells with `origin + development <= anchor`, and training labels are clamped to the anchor (`known_until`) so the model cannot train on the future it is about to predict. Each fit sees **6–33 training rows, median 25** (no unit above 40); the feature matrix has ten numeric columns including identifiers, development age, calendar index, cumulative level, ratios, Chain Ladder's implied factor and horizon (`results/conditions/FINDINGS.md`, `results/conditions/rows_per_fit.log`).

### 2.2 Model arm and target

**Model.** TabPFN-3.5 via the open-weights `tabpfn==9.0.0` package, `TabPFNRegressor(device="cpu")` with the default inference configuration; no tuning, no Thinking mode and no fine-tuning. The **Delta arm** predicts the development factor relative to Chain Ladder's own factor: `y = realised factor / Chain Ladder factor`, so a prediction of 1.0 reproduces Chain Ladder exactly. The direct arm predicts each origin's whole remaining development in one row; the recursive arm predicts one diagonal at a time. The fleet point-estimate and coverage results use the direct arm's Delta target; the depth-bias diagnostic uses the recursive arm (`docs/method.md`, `results/fleet/FINDINGS.md`, `results/runs/20260918-023600_depth-bias/FINDINGS.md`).

**Distribution.** The predictive distribution is read from the model's own bar distribution returned by `output_type="full"` (bin edges and logits), and sampled by exact inverse-CDF over the bins, 300 draws per unit with `default_rng(0)` reseeded per unit. The earlier 15-level quantile-grid fallback clamped the tail (it understated the `abc` p99 by 62%); the recorded runs use the bar-bins route (`distribution_route="exact"`, `draws_method="bar-bins"`). The draw-noise floor is about 1.6% on the median at 300 draws; the point estimate is seed-independent (`results/fleet/COVERAGE.md`, `results/runs/abc-reserve.md`).

### 2.3 Baselines and paired comparison

**Chain Ladder** is the CAS package's arithmetic on the same cells; the repository's hand-written Chain Ladder reproduces the package to the pound on three sample triangles and per column on a two-column sample under tests. **Mack** and the **ODP bootstrap** are fitted on the as-of-anchor triangle and evaluated on the same target diagonal as the model unit. Ages beyond the last observation for the oldest origins use the last estimated factor carried forward (median 2.1% of the classical point; maximum 92.0% on the smallest triangles). Mack's recursion is re-implemented so it can stop at each origin's target and is pinned to `chainladder`'s `ibnr_`, `mack_std_err_` and process risk to 1e-9 at run-off; its intervals are normal-based as the method assumes. The ODP bootstrap uses `BootstrapODPSample(n_sims=1000, random_state=20260919)` plus a Chain Ladder refit on every resample; 1000 finite draws were obtained on every unit. The pre-registered comparison rule was a gap larger than 2 binomial SE (about 2.2pp at n = 464); the result showed that neither the model nor the standard methods are within 2 SE at the levels that matter, as reported in §3.3 (`results/runs/20260919-three-method-coverage/FINDINGS.md`).

### 2.4 Metrics and inference

- **Coverage and tails.** For each unit we take the central interval bounds of the 300 draws at nominal 50/75/90/95 (and 99 in R3) and record whether the realised future lies inside. We report empirical coverage, binomial 95% CI, triangle-cluster bootstrap 95% CI (10,000 resamples of whole triangles, seed 20261214), design effect and ICC; and separately the upper- and lower-tail miss rates, following the tail-calibration view that marginal coverage alone can hide a short tail [9]. The paired win rate ("closer than Chain Ladder") has a recorded noise floor of 2.3pp.
- **Proper scores.** R3 compares the mean pinball loss over its nine ladder levels and the empirical CRPS on the same 300-draw samples, paired by unit, with a triangle-cluster bootstrap interval on the ladder-minus-baseline difference.
- **Versions and provenance.** Every result names its evidence file; the `clrd` matrices are fingerprinted in each manifest. The model is pinned at TabPFN-3.5 (`tabpfn==9.0.0`) throughout; no number mixes model eras (`results/fleet/FINDINGS.md`, `results/fleet/COVERAGE.md`, `docs/preregistration-structural-extrapolation.md`).

### 2.5 Protocol deviations and amendments

R3 was pre-registered as a local-CPU run. It was executed on one rented NVIDIA RTX PRO 4000 Blackwell GPU (24.5GB) with PyTorch `2.11.0+cu128`, 8 parallel unit-shard worker processes, 23.7 minutes wall time. The model weights and version (`tabpfn==9.0.0`), cohort, threshold definitions, draw count and seed, baseline and pre-registered bar were unchanged; the baseline reproduction gate matched the recorded 39.2/59.9/78.0/84.7% exactly, and all 464 baseline units used the `exact`/`bar-bins` route. The move to the GPU required fixing a CUDA tensor conversion so that `borders`/`logits` were read from the full output instead of silently falling back to the quantile grid; this is recorded in the code commit `3be2ec8` and the run manifest (`results/runs/20261215-212211_r3-ladder/manifest.json`). No pre-registered bar or threshold was changed.

P2 was pre-registered as a local-CPU run. After the local CPU run had written 26/455 partial units (no paired outcome analysed), the maintainer directed cancelling it and running on GPU; the partial directory was discarded and the device change was recorded as a pre-outcome amendment before the run. A second pre-outcome implementation fix lowered the inherited minimum-row guard to one row so that the one unit in the 455-unit sample with four paid baseline training rows (`IncurLoss|k=4|GRNAME / LOB#657`) was kept and fitted; the 4-row `TabPFNRegressor` fit was verified to return the required `exact`/`bar-bins` route. The target, sample, severity scale, fallback, bar and falsifier were unchanged. The recorded run used one RTX PRO 4000 GPU with 8 workers (10.8 min fitting); earlier refused GPU attempts are not used (recorded run cost ~$0.054; total P2 GPU spend ~$0.141).

P3 was pre-registered as local CPU arithmetic on recorded intervals; a GPU was offered but not needed (1.5 s arithmetic, no model fits, tokens or GPU). Its bar and falsifier were approved on 2026-12-16 and unchanged.

E2b was pre-registered with the R1–R5 leakage rules and executed on one RTX PRO 4000 GPU with 8 workers. Two harness gates were amended before any fleet context-arm outcome was inspected: the mandatory `abc` direct replication cell to a **0.1% relative tolerance** (measured CPU/GPU numerical drift 0.00006% / 0.043%), and the in-run `none` harness-fidelity gate to **±0.2pp** on the recorded closer rate (38.8%) and median absolute error (162.6%) after GPU drift left the in-run values at 38.79% and 162.72%. The primary endpoint, paired contrasts, bar and falsifier were unchanged; refused earlier GPU runs' units were not used. The recorded run completed 464/464 units in 15.0 min fitting (recorded run cost ~$0.061; total E2b GPU spend ~$0.67 including failed attempts and a launcher idle-billing incident).

---

## 3. Results I — the base fleet evaluation

All results in this section use TabPFN-3.5 (`tabpfn==9.0.0`) in the default local configuration.

### 3.1 The point estimate loses

The direct Delta arm is closer than Chain Ladder on **38.8%** of the 464 paired evaluations (triangle-cluster 95% CI [34.1, 43.4], binomial [34.4, 43.2]); median absolute error is **162.6%** against Chain Ladder's **121.3%**, and the arm moves the reserve by a median of **141.8%** of Chain Ladder's reserve. It loses at every horizon: closer than Chain Ladder on 35.6% at one step, 41.9% at two and 39.6% at three. The paired absolute-error change has median **+30.9pp** (worse); the arm is better by at least 25pp on 30.6% of evaluations and worse by that much on 51.3%. On `abc`, the recursive arm is +66.8% against Chain Ladder and the direct arm is −1.2%; deleting the recursion removes the compounding but does not make the estimate competitive (`results/fleet/FINDINGS.md`).

### 3.2 The distribution under-covers, one-sidedly at the top

The same 464 units give:

| nominal | empirical coverage | binomial 95% CI | triangle-cluster 95% CI | design effect | ICC | z (cluster) |
|---:|---:|---:|---:|---:|---:|---:|
| 50% | **39.2%** | [34.8, 43.7] | [34.4, 43.9] | 1.14 | 0.060 | −4.4 |
| 75% | **59.9%** | [55.5, 64.4] | [55.0, 64.8] | 1.20 | 0.181 | −6.1 |
| 90% | **78.0%** | [74.2, 81.8] | [74.0, 81.9] | 1.08 | 0.232 | −6.0 |
| 95% | **84.7%** | [81.4, 88.0] | [81.2, 88.0] | 1.09 | 0.275 | −5.9 |

*Source: `results/fleet/COVERAGE.md`, `results/runs/20261214-223000_cluster-inference/FINDINGS.md`. Model: TabPFN-3.5 (`tabpfn==9.0.0`); n = 464 units in 257 triangles.*

The intervals are not too narrow — the median 90% interval is **4.55×** the point estimate — and the truth exceeds the sampled median in **67.7%** of units. The miss is not spread across both tails: over all 464 units **13.8%** of truths sit above the model's own 95% upper bound against a claimed 2.5%, while only **1.5%** fall below (a held-out-half estimate used for calibration gives 14.7% above and 0.9% below; the full-sample pair is canonical). At nominal 99%, the recorded R3 baseline refit covers **93.5%**, with **6.2%** above and **0.2%** below the bound. Coverage is similar across horizons: at nominal 90%, coverage is 78%, 85% and 71% at one, two and three steps (`results/fleet/COVERAGE.md`, `results/fleet/CALIBRATION.md`, `results/runs/20261215-212211_r3-ladder/artifact.json`).

![Coverage curve and tail asymmetry](../../results/figures/coverage_curve.png)

*Figure 1. Empirical coverage against nominal on the 464 fleet units. Source: `results/fleet/coverage.jsonl`; generated by `scripts/make_figures.py`.*

![Tail asymmetry](../../results/figures/tail_asymmetry.png)

*Figure 2. Where the truth lands relative to the model's own 95% bounds. Source: `results/fleet/coverage.jsonl`; generated by `scripts/make_figures.py`.*

### 3.3 The classical methods also under-cover — and Mack is worse at 90/95

On the identical 464 units and realised futures, the three methods compare as follows:

| nominal | TabPFN-3.5 | Mack | ODP bootstrap | 2 SE (pp) |
|---:|---:|---:|---:|---:|
| 50% | **39.2%** (−10.8pp) | **43.8%** (−6.2pp) | **55.2%** (+5.2pp) | 4.6 |
| 75% | **59.9%** (−15.1pp) | **63.4%** (−11.6pp) | **74.8%** (−0.2pp) | 4.0 |
| 90% | **78.0%** (−12.0pp) | **74.6%** (−15.4pp) | **87.1%** (−2.9pp) | 2.8 |
| 95% | **84.7%** (−10.3pp) | **79.3%** (−15.7pp) | **90.9%** (−4.1pp) | 2.0 |

*Source: `results/runs/20260919-three-method-coverage/FINDINGS.md`; model side read from `results/fleet/coverage.jsonl` without refit.*

All three under-cover at the levels a risk margin is read; the model is not uniquely miscalibrated, and at 90/95 Mack is the worst of the three. The failures overlap: at 95%, of the 71 units the model misses, Mack also misses 37 (59 units are covered by the model and missed by Mack, 34 the reverse). The tail is one-sided for all three: above the 95% upper bound, TabPFN-3.5 **13.8%**, Mack **18.8%**, ODP bootstrap **7.3%**; below the lower bound, 1.5%, 1.9% and 1.7%. The truth sits above the classical point estimate in 77.6% (Mack) and 77.8% (bootstrap) of units, against 67.7% for the model. Median 95% interval width relative to the method's own point is 6.38× for the model, 7.37× for Mack and 28.12× for the bootstrap; the 95% interval score is 850,661 for the model, 37,866 for Mack and 115,134 for the bootstrap (`results/runs/20260919-three-method-coverage/FINDINGS.md`).

### 3.4 A measured mechanism: depth bias and the anchoring trap

The recursive arm's per-step error was measured on every scored step of `abc` and `genins` (287 steps; log(predicted ratio / actual ratio) against depth, where depth is steps past the last observed cell):

| depth | steps | mean log error | × per step |
|---:|---:|---:|---:|
| 0 | 88 | +0.0102 | 1.010 |
| 1 | 69 | +0.0209 | 1.021 |
| 2 | 52 | +0.0501 | 1.051 |
| 3 | 37 | +0.0979 | 1.103 |
| 4 | 24 | +0.1374 | 1.147 |
| 5 | 13 | +0.1881 | 1.207 |
| 6 | 4 | +0.1446 | 1.156 |

*Source: `results/runs/20260918-023600_depth-bias/FINDINGS.md`; model TabPFN-3.5 (`tabpfn==9.0.0`), recursive Delta arm.*

Regression on depth gives slope **+0.0317 per step** (se 0.0036, t ≈ 8.7) and intercept **+0.0001** — unbiased at depth 0 by construction. Compounded over the nine steps production asks for, this is ×1.33 against a measured over-reserve on `abc` of ×1.67; per triangle the slopes are `abc` +0.0190 (se 0.0016) and `genins` +0.0617 (se 0.0079). The trap is methodological: anchors at the last three valuation dates have projections of at most two steps, and the same slope reads **−0.0018 (se 0.0030)** — flat, so the effect appears dead; anchored from nine years back the same triangle reads **+0.0190 (se 0.0016)**. A backtest that stops near the ultimate cannot see the depths production uses and reports a flat line while doing so (`results/runs/20260918-023600_depth-bias/FINDINGS.md`).

### 3.5 Where the regime sits and which explanations were closed

The vendor documentation states no minimum row floor, does not exclude extrapolation, and states that for inputs outside the training range the bucket boundaries are fixed at training time and the model does not flag OOD inputs automatically; on temporal and grouped splits it documents parity with tuned conventional models rather than a lead (quoted in `results/conditions/FINDINGS.md`; Prior Labs report [8]). The non-i.i.d. benchmark's evidence spans 100–1M rows and declares sub-100-row prediction out of scope, while our fits see 6–33 rows, median 25. We therefore report the regime as unreached by the vendor's non-i.i.d. evidence rather than refuted by it; what the documentation does predict — parity on our split — is the shape of our result. The bar-grid mechanism (a distribution fixed on the pretraining prior and rescaled to the training target's mean and sd) is the vendor's, and we attribute it; the one-sided magnitude and setting are our measurement (`results/conditions/FINDINGS.md`, `results/prior-art/FINDINGS.md`).

Other explanations were tested and closed before the structural-extrapolation programme:

| route | result | verdict | source |
|---|---|---|---|
| configuration (#22) | the vendor's categorical identifiers and extrapolating quantile transform move the centre (50% coverage 40.0% → 49.3% with both) but not the tail: 90% moves 0.0pp; 95% moves −6.7pp on the transform (n=75) | dead | `results/runs/20260919-config-cells/FINDINGS.md` |
| paid vs incurred column | paid closer than Chain Ladder 36.2% vs incurred 38.2% on 414 paired units; paired difference −1.9% (se 3.3%), inside the 2.3pp floor | no effect | `results/runs/20260919-column-comparison/FINDINGS.md` |
| widening intervals | mean coverage gap 11.8% → 4.3%, but a width-matched placebo gets 5.5% | not a result | `results/fleet/CALIBRATION.md` |
| bounded-support target (R2, #24) | 75 paired units: 95% coverage 88.0% → 70.7%; upper-tail miss 12.0% → 29.3%; McNemar p = 0.0023; negative point estimates on 72% of units | failed; route closed, support not isolated | `results/runs/20260919-bounded-target/FINDINGS.md` |
| more rows in the same triangle (#25) | median rows per fit 25 → 65 (2.6×); closer-than-CL 47.8% → 50.0% (+2.2pp, se 5.3pp, McNemar p = 0.774); direct-arm depth slope 0.06421 → 0.06371 (−0.0005, se 0.0063) | falsifier met; row count not the binding constraint | `results/runs/20260919-row-expansion/FINDINGS.md` |
| speed | Mack 0.13s and ODP bootstrap 0.38s per triangle against ~13.4s for the model; the classical methods are 25–35× faster | pre-registered speed bar falsified | `results/runs/20260919-pricing/pricing.md` |

A free arithmetic check supports the support/mechanism story: the realised future leaves the range of training labels shown to the fit on **21.1% of units** (5.3% of scored cells), one-sided upward (`results/remodel/FINDINGS.md` §4; `results/runs/20260919-target-support/support.jsonl`).

![Three-method coverage](../../results/figures/three_method_coverage.png)

*Figure 3. Coverage of TabPFN-3.5, Mack and the ODP bootstrap on the identical 464 units. Source: `results/runs/20260919-three-method-coverage/per_unit.jsonl`; generated by `scripts/make_figures.py`.*

---

## 4. Results II — the pre-registered structural repair programme

All results in this section use TabPFN-3.5 (`tabpfn==9.0.0`); R1 and #23 ran on local CPU, P3 is local CPU arithmetic on recorded intervals, and R3, P2 and E2b ran on one CUDA GPU with 8 workers (see §2.5).

The protocol (`docs/preregistration-structural-extrapolation.md`) fixed the cohort, inference and bars before the runs. It did not re-run the closed routes above. The outcomes are:

| arm | verdict | primary result | record |
|---|---|---|---|
| **H0 — cluster recount (#32)** | **CONFIRMED** | 464 units in 257 triangles; design effects 1.08–1.20, ICC 0.06–0.28; all recorded point estimates reproduce; conclusions unchanged | `results/runs/20261214-223000_cluster-inference/FINDINGS.md` |
| **R1 — exposure-anchored level (#35)** | **UNRESOLVED** (power boundary) | paired closer-than-BF 42.03% (binomial 95% CI [37.53, 46.52], cluster [37.32, 46.69]) vs bar >41.1% and baseline 38.8%; median move off Chain Ladder rose to 305.5% from 141.8%; median absolute error 288.1% vs BF 201.4% / CL 121.3%; secondary coverage 34.1/62.5/81.9/87.7% at 50/75/90/95 | `results/runs/20261215-154500_r1-level/FINDINGS.md` |
| **R2 — bounded-support target (#24)** | **failed / closed** | as above: 95% coverage 88.0% → 70.7%, upper-tail miss 12.0% → 29.3%, negative point estimates on 72% of units | `results/runs/20260919-bounded-target/FINDINGS.md` |
| **R3 — threshold-ladder distribution (#38)** | **REFUTED / No-go** | 464/464 units, 23.7 min on one GPU with 8 workers; 90/95 coverage 79.5% / 84.3% vs baseline 78.0% / 84.7%; 95% upper miss 13.1% vs 13.8%, 99% upper miss 9.3% vs 6.2%; pinball/CRPS both worse; both falsifier conditions hit; **A4 closed for good; do not re-tune** | `results/runs/20261215-212211_r3-ladder/FINDINGS.md` |
| **P2 — paid-increment hurdle (#44)** | **REFUTED / No-go** | 455/455 increment-complete units (9 partial-future excluded), 1 GPU/8 workers; 90/95 coverage 79.3% / 85.7% vs paired paid bar-bins 81.8% / 88.8%; 95% tail miss lower 11.9% / upper 2.4% vs lower 2.4% / upper 8.8%; median pinball 195.8 vs 105.4 and median CRPS 305,391 vs 300, means dominated by extreme log1p severity draws; both falsifier conditions hit; **P2 closed, do not re-tune** | `results/runs/20261216-005328_paid-hurdle/FINDINGS.md` |
| **P3 — ordered/cluster-blocked conformal (#45)** | **REFUTED / No-go (width cap)** | 464 units, deterministic 128/129 triangle split, local arithmetic; held-out mean gap 10.44% → 3.22% vs recorded widening 4.3% / placebo 5.5%, permutation p=0.0010; 90/95 coverage 79.2%/86.4% → 92.4%/98.7%; horizon-3 gap 14.5% → 5.2%; median width exceeded recorded-widening cap at 50/75/95 (7,307 vs 4,631 at 95%) — width-cap falsifier hit; **P3 closed** | `results/runs/20261216-013917_ordered-conformal/FINDINGS.md` |
| **E2b — fleet as context (#10)** | **REFUTED / No-go** | 464 units × 7 arms, 256 context rows; same-LOB closer 50.0% vs self 38.8% (+11.2pp), median error 126.5% vs 162.7%, shuffled placebo 18.3%; but mean error 46,696% vs Chain Ladder 476.9% and R3 context-only nulls beat self-fit (45.7% / 43.8% vs 38.8%) — blowups + guard broken; both falsifiers hit, arm not interpreted; **E2b closed** | `results/runs/20261217-014601_fleet-context/FINDINGS.md` |
| **#23 — embedding detector** | **UNRESOLVED null pilot** | 100 units/58 triangles; miss 14.0%, above-95 13.0%, below 1.0%; six scores AUC 0.385–0.499; every cluster CI includes 0.5; permutation p 0.18–0.995; not scaled | `results/runs/20260919-embedding-pilot/FINDINGS.md` |

### 4.1 R1 — exposure-anchored BF/CapeCod level

R1 replaced the Chain-Ladder-relative prior with a Bornhuetter–Ferguson/CapeCod prior (`premium × a-priori loss ratio × %developed`), making the BF reserve itself the paired null. The primary closer-than-BF rate is **42.03%** (binomial 95% CI [37.53, 46.52]; cluster [37.32, 46.69]); it sits 0.9pp above the pre-registered 41.1% upper edge of the 38.8% ± 2.3pp noise band, but both intervals include both the bar and the baseline. The pre-registered falsifier is literally not hit, so the verdict is **UNRESOLVED (power boundary)**, not CONFIRMED and not REFUTED. The secondary expectation failed decisively in the wrong direction: median move off Chain Ladder rose to **305.5%** from 141.8% (the BF baseline itself moves 201.9%), and median absolute error is **288.1%** against BF's 201.4% and Chain Ladder's 121.3%. Secondary coverage is 34.1 / 62.5 / 81.9 / 87.7% at 50/75/90/95 — wider, not calibrated. Per decision, the level family is not re-tuned. A design caveat is recorded: `mature_age=2` was chosen for the a-priori loss-ratio cut because the protocol did not fix a threshold (CapeCod is pinned to `chainladder.CapeCod` at `mature_age=0`), so another cut would be a new arm, not a replication (`results/runs/20261215-154500_r1-level/FINDINGS.md`).

### 4.2 R3 — threshold-ladder distribution

**Design.** For each unit, nine thresholds were placed on the standardised training-target scale, `t_k = mean(y_train) + z_k * sd(y_train)` for CDF levels `[0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]`. At each rung a binary `TabPFNClassifier` was fitted on `I(y_train > t_k)`; a one-class rung is a constant survival (1.0 or 0.0) and skips the classifier (1,247 constant rungs across the 464 units). Predicted survival probabilities were made non-increasing by running minimum; the per-row CDF over the nine thresholds was linearly interpolated and sampled by inverse CDF (300 draws/unit, seed 0), then combined across origins with the direct Delta arm arithmetic. The paired baseline refitted the recorded bar-bins `TabPFNRegressor` direct arm on the same units with the same draws and seed; the baseline reproduction gate before analysis matched **39.2 / 59.9 / 78.0 / 84.7%** at 50/75/90/95 exactly (`results/runs/20261215-212211_r3-ladder/FINDINGS.md`, `artifact.json`).

**Coverage and tails.** The ladder distribution was compared with the bar-bins baseline on all 464 units:

| arm | 50% | 75% | 90% | 95% | 99% |
|---|---:|---:|---:|---:|---:|
| bar-bins baseline | 39.2% | 59.9% | 78.0% | 84.7% | 93.5% |
| threshold ladder | **41.6%** | **65.1%** | **79.5%** | **84.3%** | **88.8%** |

*Source: `results/runs/20261215-212211_r3-ladder/artifact.json`; 464 units, 257 triangles. Ladder 90% cluster 95% CI [75.45, 83.30]; 95% [80.72, 87.58].*

The pre-registered bands were 90% within [87.8, 92.2] and 95% within [92.8, 97.2]; both miss. Tail diagnostics show the target failure was not repaired:

| arm | 95% upper miss | 95% lower miss | 99% upper miss | 99% lower miss |
|---|---:|---:|---:|---:|
| bar-bins baseline | 13.8% | 1.5% | 6.2% | 0.2% |
| threshold ladder | **13.1%** | **2.6%** | **9.3%** | **1.9%** |

*Source: `results/runs/20261215-212211_r3-ladder/artifact.json`; nominal upper/lower tail rates are 2.5% at 95% and 0.5% at 99%.*

**Proper scores.** Both proper scores were worse for the ladder (differences are ladder − bar-bins; negative would be better):

| metric | bar-bins mean | ladder mean | paired mean difference [cluster 95% CI] | bar-bins median | ladder median | median difference |
|---|---:|---:|---:|---:|---:|---:|
| pinball | 16,077 | 304,887 | **+288,810** [+408, +774,729] | 109.1 | 174.8 | +17.5 |
| CRPS | 18,153 | 983,190 | **+965,037** [+1,193, +2,576,698] | 297.5 | 525.4 | +50.9 |

*Source: `results/runs/20261215-212211_r3-ladder/artifact.json`; pinball is the mean over the nine ladder levels; intervals are triangle-cluster bootstrap (10,000 resamples); means are dominated by a few extreme units, hence the medians are shown beside them.*

**Verdict.** **REFUTED / No-go.** Both pre-registered falsifier conditions fired: 95% coverage is ≤86% (84.3%) and pinball/CRPS are not better than bar-bins (both worse). A4 is closed for good; the ladder is not to be re-tuned (`results/runs/20261215-212211_r3-ladder/FINDINGS.md`).

### 4.3 Embedding pilot (#23)

The embedding pilot tested whether TabPFN's internal representations rank missed units above covered units. It used the first 100 unscored units in the committed coverage-file order (100 units, 58 triangles; 14 misses, 13 misses above the upper bound and 1 below; it is not a random sample). Three scores (`knn`, `centroid`, `member`) on two outcomes (`miss`, `above-95`) gave AUCs from **0.385 to 0.499**; every triangle-cluster 95% CI includes 0.5 and every permutation p is 0.18–0.995. The verdict is **UNRESOLVED** (a null pilot with low power: 13–14 miss events); it rules out a very strong detector, not a modest one, and is not scaled (`results/runs/20260919-embedding-pilot/FINDINGS.md`).

### 4.4 P2 — paid-increment hurdle (#44)

The hurdle targeted per-cell development-to-development increments of `CumPaidLoss` on the same `regular_block()` window as `IncurLoss`, leaving negatives in the non-positive class and reconstructing non-positive predictions as zero (4.5% of future increment cells were negative). It fitted one `TabPFNClassifier` for `increment > 0` vs `<= 0` and one `TabPFNRegressor` on `log1p(amount)` for the positive rows, using the direct-arm anchor-time features; one 455-unit sample excluded the nine pre-declared partial-future units. One-class fallback `(n_pos + 0.5)/(n + 1)` covered 128 units (127 all-positive plus one zero-positive `degenerate-zero` severity unit); the classifier was fitted on 327 units. The paired baseline was the direct Delta bar-bins arm refitted on the paid column on the same 455 units: baseline route was `exact`/`bar-bins` on 455/455 units (`results/runs/20261216-005328_paid-hurdle/FINDINGS.md`).

**Result.** Hurdle 90/95 coverage was **79.3% / 85.7%** against paid bar-bins **81.8% / 88.8%**; pre-registered bands [87.8, 92.2] and [92.8, 97.2] were both missed. At 95% the tail miss flipped to over-reservation: hurdle lower **11.9%** / upper **2.4%** vs baseline lower **2.4%** / upper **8.8%**; at 99%, lower 5.9% / upper 0.9% vs 0.7% / 4.6%. Both pinball and CRPS were worse (paired mean differences >0 with cluster 95% CIs entirely above zero); means were dominated by extreme log1p severity draws (179/455 units with CRPS >1e10), while median pinball **195.8** vs **105.4** and median CRPS **305,391** vs **300** were also worse. Both falsifier conditions hit; **REFUTED / No-go**, P2 closed without re-tuning (`results/runs/20261216-005328_paid-hurdle/FINDINGS.md`).

### 4.5 P3 — ordered / cluster-blocked conformal recalibration (#45)

P3 tested whether horizon-stratified, triangle-cluster-blocked split conformal calibration of the **recorded 464-unit interval bounds** can move coverage toward nominal better than the recorded widening placebo. Triangles were split deterministically (seed 20261216) into 128 calibration triangles (228 units) and 129 evaluation triangles (236 units). Signed normalized exceedance scores for the upper and lower bounds were calibrated separately per horizon (1/2/3) and level (50/75/90/95) on the calibration triangles; a 1,000-permutation within-horizon placebo (seed 20261217) preserved marginal outcomes (`results/runs/20261216-013917_ordered-conformal/FINDINGS.md`).

**Result.** Held-out mean absolute coverage gap fell from **10.44%** to **3.22%** (recorded widening 4.3%, recorded placebo 5.5%; permutation p=0.0010); 90% coverage 79.2% → **92.4%** (cluster CI 88.94–95.44) and 95% 86.4% → **98.7%** (97.05–100.00); 95% tail miss went from upper 12.3% / lower 1.3% to 0.4% / 0.8%; horizon-3 mean gap 14.5% → 5.2%. Every coverage/depth check passed, but the pre-registered **width cap** (median adjusted width no greater than the recorded coverage-matched widening on the same evaluation units) failed at 50% (906.7 vs 754.4), 75% (1,563.6 vs 1,352.8) and 95% (7,307.2 vs 4,631.5); only 90% passed (3,029.1 vs 3,039.9). The width-cap falsifier fired; the coverage gain came at more width than pre-stated, so **REFUTED / No-go**, P3 closed without re-tuning (`results/runs/20261216-013917_ordered-conformal/FINDINGS.md`).

### 4.6 E2b — fleet as context (#10)

E2b gave each fit in-context transitions from other `clrd` triangles (639 usable/trimmed pools, 6 LOBs), capped at 256 context rows per fit, under the five leakage rules: R1 excluded T's own container; R2 required context target valuation year ≤ T anchor year; R3 was a context-only cross-triangle null; R4 shuffled context targets; R5 asserted dates and feature observability. The isolation varied context contents across seven arms on the same 464 units: `none`, `same_lob`, `random`, two R3 nulls and two R4 shuffled-target placebos. All 464/464 units completed with 0 errors and all R5 audits clean; 256 context rows were used on every fitting unit (`results/runs/20261217-014601_fleet-context/FINDINGS.md`).

**Result.** `same_lob` improved closer-than-Chain-Ladder to **50.0%** from `none`'s **38.8%** (gain **+11.21pp**, cluster 95% CI [+5.36, +17.12]) and lowered median absolute error to **126.5%** from 162.7% (paired diff −20.53pp, CI [−33.08, −7.28]); `random` reached 48.7% closer (+9.91pp); shuffled placebos collapsed to 18.3% / 18.5%. However, `same_lob` mean absolute error blew up to **46,696%** against Chain Ladder's **476.9%** (`random` 81,985%; `none` 4,647%), and the **R3 guard was broken**: the context-only nulls scored **45.7%** (`same_lob_null`) and **43.8%** (`random_null`) closer-than-CL against the self-fit **38.8%**. Under the pre-registered stop rule both falsifier conditions hit; the arm is not interpreted as a win and **E2b/#10 is REFUTED / No-go**, closed without re-tuning (`results/runs/20261217-014601_fleet-context/FINDINGS.md`).

---

## 5. Discussion

### 5.1 What the result means

On 464 paired evaluations across 257 real `clrd` triangles, with TabPFN-3.5 in its default local configuration:

- **The point estimate is not usable.** It is closer than Chain Ladder on 38.8% of units and has worse median error; it overrides Chain Ladder by a median of 142% of Chain Ladder's reserve and loses. This is an unstable estimator, not a mildly biased one.
- **The distribution is not calibrated.** Coverage is 10–15pp below nominal at every level and is one-sided: the upper tail is too short (13.8% above the 95% bound vs 1.5% below), and the truth exceeds the sampled median in 67.7% of units. The intervals are not too narrow (median 90% interval 4.55× the point); the distribution is centred low and its upper support is too short.
- **The failure is shared with standard practice.** On the same units, Mack and the ODP bootstrap also fail to cover at the levels that matter; Mack is the worst at 90/95 (74.6% / 79.3%). The honest comparative claim is therefore not "the foundation model fails where the standards succeed" but "all three methods under-cover on these triangles; this model fails in the same weather and, at the risk-margin levels, less severely than Mack".
- **A mechanism is measured.** Bias is zero where the model has training examples and +3.2% per step where it extrapolates; a backtest that stops near the ultimate hides the effect. The fixed bucket grid rescaled to the training target's mean and sd is the vendor's documented mechanism and the likely reason the tail is one-sided, but the causal link on this task is our inference, not a vendor claim.
- **Simple repairs do not work.** Configuration changes, the paid column, widening (a placebo), a bounded target, in-triangle row expansion, an exposure-anchored prior, a threshold-ladder distribution, a paid-increment hurdle, an ordered/cluster-blocked conformal interval wrapper, fleet-as-context rows and an embedding detector were all tested; none repairs the distribution. The pre-registered repair programme closed with R1 UNRESOLVED, R2 failed, R3 REFUTED, P2 REFUTED, P3 REFUTED, E2b REFUTED and #23 an unresolved null pilot. E2b's raw closer-rate and median-error gains are not a win: mean-error blowups and a broken R3 guard trigger the pre-registered stop. Do not re-tune the closed routes.

### 5.2 Implications for practice and for benchmark claims

For a reserving actuary, a risk margin or capital percentile from this model cannot be used without independent coverage validation on their own data. A distribution that under-covers at every level and misses upward 13.8% of the time at a nominal 2.5% upper tail is materially unsafe for a risk margin. The same warning applies to the classical intervals on these units, though Chain Ladder's point estimate remains the stronger centre.

The result also qualifies benchmark claims about tabular foundation models. Conditional-density benchmarks measure calibration and coverage on i.i.d. data from n = 50 upward [4]; reserving triangles are temporal, small-n (6–33 rows per fit, median 25), recursive objects with a deterministic domain baseline. The vendor's own non-i.i.d. evidence base excludes sub-100-row prediction [10] and its report expects parity, not a lead, on temporal and grouped splits. Our negative is consistent with that envelope; it is not evidence that foundation models cannot help reserving, only that this zero-shot default configuration does not.

### 5.3 Limitations

- **Horizons and data:** the fleet measures horizons of 1–3 steps in `IncurLoss` on `clrd`; production can ask for 9 steps. The depth-bias diagnostic reaches greater depths on two sample triangles but is not a fleet estimate. The paid column was checked as a robustness arm (414 paired units), not used for the main coverage result. The unit of inference is a triangle; cluster bootstrap is used throughout, but conditional calibration by triangle size or reserve magnitude is not tested.
- **Model scope:** one model version (TabPFN-3.5, `tabpfn==9.0.0`) in its default local configuration; no Thinking mode or fine-tuning. Cross-triangle context was tested in E2b and refuted on blowups and a broken R3 guard. R3, P2 and E2b ran on one CUDA GPU with 8 worker processes (P3 on local CPU arithmetic; model, cohort, targets, draws and bars unchanged); the device and numerical-tolerance amendments are recorded in §2.5.
- **Distribution construction:** draws assume independent origins/cells within the sum; the joint correlation structure of a triangle is not modelled ([#15]). The model has no tail factor; the reserve stops at the longest observed development age. Coverage is marginal, not conditional row-by-row, and the 99% baseline diagnostics come from the R3 baseline refit (recorded reproductions at 50/75/90/95 were exact).
- **Repair-arm limits:** R1's `mature_age=2` was not fixed by the protocol; #23's 100-unit pilot is not random and has only 13–14 miss events; R2 used a 75-unit screen; configuration/column/widening screens are smaller subsets than the 464-unit fleet. P2 excludes nine pre-declared partial-future units (455-unit sample) and has one degenerate-zero fallback; P3 has only the four recorded bound levels and one fixed triangle split; E2b fixes one 256-row context cap, two pools, and its GPU tolerance gates/unsuccessful attempts are recorded. These limits are reported with each arm and none is used to claim a positive effect.
- **Evidence about "first":** our literature search found no prior reserving study measuring coverage or evaluating a foundation model on triangles, but absence of evidence is not proof; the scoped wording and the required attribution are recorded in `results/prior-art/FINDINGS.md`.

### 5.4 Future work

The remaining open routes are future work, not blockers for this paper and not re-tunings of closed arms: a regime map of where the method is least bad (#11); joint/correlation structure for the tail (#15); the residual over-reserve mechanism (#17); clean timing measurement (#9); and a spend-gated hosted Thinking-mode comparison (#46) if a vendor-configuration diagnostic is wanted. Cross-triangle context (E2b, #10) and ordered/conformal recalibration (P3) were subsequently tested and are closed by recorded outcomes, not open; a moved bar or variant would be a new pre-registration rather than an edit to them.

---

## 6. Reproducibility and evidence

The repository is the artefact. The model is pinned at `tabpfn==9.0.0` and `chainladder==0.10.1` (`requirements.txt`), the reproducibility tests are `pytest -q tests/` (144 tests, no token and no model fit), and the figure check is `python scripts/check_figures.py`. Each result names its run directory under `results/runs/`; the frozen 464-unit cohort was validated before fitting in every registered run, with hashes recorded in the manifest. The R3 code and result landed on `main` in commits `3be2ec8` and `590ec9a` (squash merge `b85be85`), and the base evidence files are under `results/fleet/`.

### Evidence map

| Claim / table | Source file(s) |
|---|---|
| Cohort, funnel, point-estimate results | `results/fleet/FINDINGS.md`; `results/runs/20261214-223000_cluster-inference/FINDINGS.md` |
| Base coverage and tail rates | `results/fleet/COVERAGE.md`; `results/fleet/coverage.jsonl`; `results/fleet/CALIBRATION.md` |
| Three-method coverage, width, overlap | `results/runs/20260919-three-method-coverage/FINDINGS.md`; `per_unit.jsonl` |
| Depth bias and anchoring trap | `results/runs/20260918-023600_depth-bias/FINDINGS.md`; `depth_bias.json` |
| Conditions and row count | `results/conditions/FINDINGS.md`; `results/conditions/rows_per_fit.log` |
| Configuration / column / row expansion / pricing | `results/runs/20260919-config-cells/FINDINGS.md`; `20260919-column-comparison/FINDINGS.md`; `20260919-row-expansion/FINDINGS.md`; `20260919-pricing/pricing.md` |
| R2 bounded target; target support | `results/runs/20260919-bounded-target/FINDINGS.md`; `results/remodel/FINDINGS.md` §4 |
| H0 cluster recount | `results/runs/20261214-223000_cluster-inference/FINDINGS.md` |
| R1 level repair | `results/runs/20261215-154500_r1-level/FINDINGS.md`; `level_repair.json` |
| R3 threshold ladder | `results/runs/20261215-212211_r3-ladder/FINDINGS.md`; `artifact.json`; `manifest.json` |
| P2 paid-increment hurdle | `results/runs/20261216-005328_paid-hurdle/FINDINGS.md`; `artifact.json`; `docs/preregistration-paid-hurdle.md` |
| P3 ordered conformal | `results/runs/20261216-013917_ordered-conformal/FINDINGS.md`; `artifact.json`; `docs/preregistration-ordered-conformal.md` |
| E2b fleet as context | `results/runs/20261217-014601_fleet-context/FINDINGS.md`; `artifact.json`; `docs/preregistration-fleet-context.md` |
| #23 embedding pilot | `results/runs/20260919-embedding-pilot/FINDINGS.md` |
| Pre-registration and outcomes | `docs/preregistration-structural-extrapolation.md`; `docs/preregistration-paid-hurdle.md`; `docs/preregistration-ordered-conformal.md`; `docs/preregistration-fleet-context.md`; `docs/experiments.md` §7 |
| Prior art and attribution | `results/prior-art/FINDINGS.md` |

---

## 7. Conclusion

We tested whether TabPFN-3.5 can supply a reserve and a usable reserve distribution for loss triangles. On 464 paired backtests from 257 CAS triangles, the point estimate loses to Chain Ladder; the predictive distribution under-covers at every nominal level with a one-sided short upper tail; and Mack and the ODP bootstrap also under-cover, with Mack worse at the levels a risk margin is read. A per-depth diagnostic locates a projection bias that is zero in-training and grows where the model extrapolates, and a backtest anchored near the ultimate hides it. The pre-registered repair programme — exposure-anchored level, bounded target, threshold-ladder distribution, paid-increment hurdle, ordered conformal wrapper, fleet-as-context rows and embedding detector — closed without a repair: R1 is UNRESOLVED, R2 failed, R3/P2/P3/E2b are **REFUTED / No-go**, and #23 is an UNRESOLVED null pilot. The result is a negative measurement study with a precise mechanism and a reusable diagnostic: on this regime, a tabular foundation model should not be trusted to produce a reserving reserve or risk margin without independent coverage validation.

---

## References

1. Kuo, K. (2019). *DeepTriangle: A Deep Learning Approach to Loss Reserving.* Risks 7(3):97. arXiv:1804.09253v4. **Status: verified** (`results/prior-art/FINDINGS.md` P1).
2. Al-Mudafer, M., Avanzi, B., Taylor, G. & Wong, B. *Stochastic loss reserving with mixture density neural networks.* Insurance: Mathematics and Economics (2022). arXiv:2108.07924; DOI: 10.1016/j.insmatheco.2022.03.010. **Status: verified** (P2; published version not reached).
3. Deprez, P., Verbeke, W. & Verdonck, T. (2026). *Is TabPFN the Silver Bullet for Insurance Pricing?* arXiv:2605.22892v2. **Status: verified** (P4).
4. *Benchmarking Tabular Foundation Models for Conditional Density Estimation in Regression* (2026). arXiv:2603.26611v1. **Status: verified** (P5).
5. Taylor, G. & McGuire, T. (2023). *Model Error (or Ambiguity) and Its Estimation, with Particular Application to Loss Reserving.* Risks 11(11):185. DOI: 10.3390/risks11110185. **Status: verified** (P10).
6. Avanzi, B., Li, Y., Wong, B. & Xian, M. *Ensemble distributional forecasting for insurance loss reserving.* arXiv:2206.08541. **Status: verified** (P25).
7. Ben Taieb, S. & Atiya, A. (2016). *A Bias and Variance Analysis for Multistep-Ahead Time Series Forecasting.* IEEE TNNLS. DOI: 10.1109/TNNLS.2015.2411629. **Status: bibliographic record verified; wording unverified** (P12).
8. Prior Labs Team. *TabPFN-3: Technical Report.* arXiv:2605.13986v2. **Status: verified** (P7).
9. *Tail calibration of probabilistic forecasts.* arXiv:2407.03167. **Status: verified (search snippet / referenced in `12-after-r1-decision.md` §5)**.
10. *Beyond IID: How General Are Tabular Foundation Models, Really?* arXiv:2606.30410. **Status: verified** (conditions check S5).
11. *Conformal Prediction Algorithms for Time Series Forecasting: Methods and Benchmarking* (2026). arXiv:2601.18509v2. **Status: verified** (P15).
12. *Copula Conformal Prediction for Multi-step Time Series Forecasting.* arXiv:2212.03281 (ICLR 2024). **Status: verified** (P16).

*The repository's `references.bib` carries the same entries keyed by identifier. Vendor documentation and the TabPFN-3.5 technical report are cited through their recorded URLs and quotes in `results/conditions/FINDINGS.md` and `results/prior-art/FINDINGS.md`.*

---

## Appendix A — reproducibility notes

- **Base fleet run:** `python scripts/fleet_coverage.py`; recorded log `results/fleet/coverage.log`; 464 coverage units in 104.2 min on CPU; manifest under `results/fleet/` and the per-unit file `results/fleet/coverage.jsonl`.
- **Three-method comparison:** `python scripts/three_method_coverage.py`; 464 units, 1000 ODP simulations per unit, seed 20260919; output `results/runs/20260919-three-method-coverage/`.
- **Depth bias:** `python scripts/depth_bias.py --triangles abc genins --targets delta --anchors-from 3`; output `results/runs/20260918-023600_depth-bias/`.
- **Pre-registered H0/R1/R3:** `docs/preregistration-structural-extrapolation.md`; H0 `scripts/cluster_inference.py`; R1 `scripts/level_repair.py`; R3 `scripts/ladder_distribution.py --device cuda --workers 8 --out-dir results/runs/20261215-212211_r3-ladder` (recorded run; CPU default remains `device="cpu"`).
- **R3 manifest:** `results/runs/20261215-212211_r3-ladder/manifest.json` records commit `3be2ec8`, Python 3.12.3, `tabpfn==9.0.0`, `chainladder==0.10.1`, `numpy==2.5.3`, `pandas==2.3.3`, `scikit-learn==1.6.1`, `torch==2.11.0+cu128`, 8 workers, GPU RTX PRO 4000 Blackwell, 300 draws, draw seed 0, 10,000 cluster resamples, bootstrap seed 20261214. Its `dirty=true` field reflects untracked runtime cache/result files in the fresh clone; no tracked source edits were made past commit `3be2ec8`.
- **Figures:** `python scripts/make_figures.py` regenerates the figures in `results/figures/` from committed records; `python scripts/check_figures.py` checks the document corpus against superseded figures.
