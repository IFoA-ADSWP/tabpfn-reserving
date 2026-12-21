# Claim-level reserving Stage 0 — frozen anchors and pre-registered gate protocol

**Status:** frozen protocol, 21 December 2026, branch `research/claim-level-stage0` based on `main`
commit `aa8847d`. This document is committed **before** any model fit, any outcome scoring or any
arm comparison. Anchors, folds, features, model settings, baselines, metrics, cluster inference and
the gate are frozen here and may not be changed after outcomes are seen. Research lane; new files
only; CPU-only; no TFM/TSFM/GPU/paid API; no spend; no raw data committed; no frozen file changes.

**Companion audit:** [`claim-level-stage0-audit.md`](claim-level-stage0-audit.md),
[`../results/claim-level-stage0/audit.json`](../results/claim-level-stage0/audit.json).

---

## 1. Question and hypothesis

**Question.** On the public synthetic SPLICE claim-event histories (primary) with SYNTHETIC
payment-only histories as a matched control, does a simple classical claim-level model that uses
anchor-observable case-estimate history predict the fixed 12-month future paid amount of claims open
at rolling valuation anchors better than the stronger anchor baseline, without worsening mean or
currency-weighted error?

**Hypothesis (one falsifiable sentence).** On claims open at the frozen rolling anchors, a
pre-specified claim-level Tweedie GLM using anchor-observable payment plus case-estimate history
improves paired claim-level median absolute error over the stronger of the paid-to-date, latest
case-estimate and zero-reserve anchor baselines, with a two-way claim × valuation cluster bootstrap
95% CI excluding zero, and has mean absolute error and currency-weighted absolute error no worse
than that baseline.

**Falsifier.** The gate fails (as defined in §9) if the improvement CI includes or lies above zero,
or if either guard is worse than the stronger anchor baseline. A failed gate is recorded as the
Stage 0 outcome and closes the claim-level route; no re-tuning, no new anchors/features/models and
no TFM/TSFM escalation follow from a failed gate.

---

## 2. Data, currency and leakage rules

- **Primary data:** SPLICE 1.1.2 built-in `test_incurred_dataset_noInf` (31,250 transactions,
  3,624 claims; constant-dollar/no-inflation case-estimate histories). **Control:** SynthETIC 1.1.2
  built-in `test_claim_dataset` (3,624 claims) and `test_transaction_dataset` (18,983 payment
  rows). Both extracted from CRAN tarballs to a temporary directory (hashes in the audit §1; raw
  data not committed).
- **Time unit:** one quarter; `H = 4` quarters = 12 months. Anchors are year-end quarters.
- **Currency:** constant-dollar payments (`payment_size` / SPLICE `cumpaid` increments in the
  `_noInf` dataset). No deflator is applied; the no-inflation SPLICE dataset and constant-dollar
  SynthETIC `payment_size` agree (max diff `< 1e-8`).
- **Anchor-observable rule:** for every claim at anchor `T`, every feature and the open/closed
  status use **only** SPLICE transactions with `txn_time <= T` (and, for payment-only features,
  SYNTHETIC payment rows with `payment_time <= T`) and claim metadata known by report
  (`occurrence_time`, `occurrence_period`, `notidel`). The protocol script must assert
  `max(event_time) <= T` for every feature row and print/record the assertion.
- **Open-claim population:** reported by `T` (first transaction/notification `<= T`) and open at
  `T`, defined observably as the last transaction at or before `T` having `OCL > 0`. The script
  must assert this equals "final settlement transaction is after `T`" on every row. Claims not yet
  reported at `T` (IBNR) are excluded from the primary claim-level population. No claim is dropped
  for size, paid-to-date, tail, future outcome or outlier status.
- **Forbidden features (leakage):** `claim_size` (true ultimate), `setldel`, `no_payment`, any
  future transaction/payment/revision, future OCL/incurred/cumpaid, future settlement status,
  `claim_no` as a feature, and any outcome-derived aggregate. Accident-year/occurrence metadata is
  allowed only from occurrence/report facts known by `T`.
- **Censoring caveat:** the built-in SPLICE/SYNTHETIC portfolio is complete — all 3,624 claims
  settle inside the data (max transaction time 89.61 quarters). No claim is right-censored at the
  end of the portfolio. The primary 12-month target is fully observed after every frozen anchor
  (`T + 4 <= 52`). The secondary ultimate-to-settlement target is fully observed in this simulator
  but would be right-censored in a real portfolio; results are simulator-conditional and no
  real-data generalisation is claimed.

---

## 3. Frozen anchors and rolling-origin folds

**Test anchors (frozen from audit counts, not outcomes):** `T ∈ {12, 16, 20, 24, 28, 32, 36, 40,
44, 48}` quarters (end of occurrence years 3–12). These yield 7,473 claim-anchor rows from 2,876
unique claims, 10 valuation clusters and 10 accident-year clusters (audit §3).

**Training anchors / rolling origin:** for each test anchor `T`, fit every model only on rows from
earlier anchors `u ∈ {4, 8, 12, ..., T - 4}` (annual anchors, including warm-up anchors 4 and 8),
with the embargo `u + 4 <= T` so every training target window `(u, u+4]` ends at or before `T`.
T=4 and T=8 are training-only (no test rows). There is no random row split and no future anchor in
any training fold. The same folds, training rows, test rows and realised targets are used for every
arm; no arm-specific row filtering.

All arms are evaluated out-of-fold on the pooled test rows across all ten test anchors.

---

## 4. Targets

- **Primary target:** for an open claim at anchor `T`, `y = sum of payments with T < payment_time <=
  T + 4` quarters (12 months), constant dollars. Computed from SPLICE `cumpaid` increments between
  the last transaction at or before `T` and the last transaction at or before `T + 4`; cross-checked
  against the SYNTHETIC `payment_size` sum (assert max abs diff `< 1e-6`). Zero future payment is a
  valid target value; no transformation of the target for evaluation.
- **Secondary target:** ultimate-to-settlement future paid, `y_ult = final cumpaid - cumpaid_at_T`
  (`= claim_size - cumpaid_at_T`), reported with the right-censoring caveat above. It is secondary
  only and does not decide the gate.

**Exclusions:** none beyond reported/open status and anchor/horizon feasibility; no winsorisation,
no outlier removal, no dropping zero-paid or zero-future claims.

---

## 5. Frozen features

All features are computed from data at or before `T`. `log1p` means natural log of `1 + x`.
Features are finite by construction; any missing value is filled with a fixed rule stated below.

### 5.1 Payment-only feature set `P` (used in both SPLICE and SYNTHETIC)

1. `log_paid = log1p(paid_to_date)` — cumulative paid at `T`.
2. `paid_zero = 1[paid_to_date <= 0]`.
3. `n_payments` — number of payment events with `payment_time <= T`.
4. `log_last_payment = log1p(last payment amount <= T)` (0 if none).
5. `log_mean_payment = log1p(paid_to_date / n_payments)` (0 if `n_payments = 0`).
6. `time_since_notification = T - notification_time` (quarters; notification time is the first
   transaction time).
7. `time_since_last_payment = T - last_payment_time` (if no payment yet, set to
   `time_since_notification`).
8. `notification_delay = notification_time - occurrence_time` (quarters; equals `notidel`).
9. `age_at_anchor = T - occurrence_time` (quarters).
10. `occurrence_period` (1–40 quarter label; numeric).

Payment-only features are derived from payment events common to both datasets. The script must
assert that the payment-only feature matrix and target are identical between SPLICE and SYNTHETIC
on the same test rows before fitting the control.

### 5.2 Case-estimate history feature set `C` (SPLICE only)

Added to `P` for the "with case-estimate history" arms:

11. `log_ocl = log1p(OCL at last transaction <= T)`.
12. `log_incurred = log1p(incurred at last transaction <= T)`.
13. `paid_to_incurred = cumpaid / max(incurred, 1)` (clipped above at 2.0; `incurred > 0` on all
    rows).
14. `log_n_major_rev = log1p(count of txn_type in {Ma, PMa} with txn_time <= T)`.
15. `log_n_minor_rev = log1p(count of txn_type in {Mi, PMi} with txn_time <= T)`.
16. `log_last_multiplier = log(clip(latest non-missing multiplier <= T, 0.1, 20))` (fallback 1.0
    so log = 0 if none, though every claim has a first `Ma` multiplier 1.0).
17. `ocl_relative_change = (OCL_latest - OCL_previous) / (OCL_previous + 1)` where `OCL_previous`
    is the OCL on the transaction immediately before the last transaction <= T (0 if the claim
    has only one transaction <= T); clipped to [-10, 10].
18. `time_since_last_revision = T - last revision time <= T` (quarters; revision types Ma/Mi/PMa/
    PMi; 0 if none).

No other features are added after outcomes. No outcome-dependent feature selection is permitted.

---

## 6. Frozen baselines and models

All arms produce nonnegative point predictions of the primary target on every test row; negative
model predictions are clipped at 0. Every arm uses identical test rows, anchors, folds and outcomes.

### 6.1 Anchor baselines

- **Paid-to-date anchor (`paid_anchor`):** prediction = `paid_to_date` at `T`. Available in SPLICE
  and SYNTHETIC.
- **Latest case-estimate anchor (`ocl_anchor`):** prediction = latest `OCL` at `T` (outstanding
  case estimate after the last transaction <= T). Available in SPLICE only.
- **Zero reserve (`zero_anchor`):** prediction = 0. Available in SPLICE and SYNTHETIC.

### 6.2 Induced aggregate Chain Ladder / Mack / ODP baselines

For each test anchor `T`, build an induced annual cumulative paid triangle from **all** claims by
accident year (occurrence year 1–10; `occurrence_period` grouped in fours) and development age in
months since the start of the accident year, using payments with `payment_time <= T`. Fit
`chainladder==0.10.1`:

- **Chain Ladder** point ultimate (`Chainladder()`), reserve by accident year = ultimate minus
  cumulative paid at `T`; total reserve = sum over accident years.
- **Mack** point and standard error (`MackChainladder()`); Mack point equals the Chain Ladder
  point; report Mack SE alongside.
- **ODP bootstrap** (`BootstrapODPSample(n_sims=500, random_state=20261221)` then
  `Chainladder()` on resampled triangles), using the median over 500 simulations as the point
  reserve and percentile 5/95 and 2.5/97.5 bounds for aggregate description. Any non-finite fit is
  recorded as a failure for that anchor/method, never silently imputed.

**Aggregate evaluation:** for each anchor and accident year, compare each induced aggregate
reserve point with the actual aggregate **ultimate outstanding** (`sum over all claims in that
accident year of payments after T`, including claims unreported at `T`). Report portfolio and
accident-year relative errors alongside the claim-level results.

**Claim-level allocation (for the identical-claims comparison):** to place induced CL/Mack/ODP in
the claim-level table, allocate the accident-year aggregate reserve across open reported claims in
that accident year at `T` in proportion to anchor-observable `paid_to_date`; if a cell's open
claims have zero total paid-to-date, split equally. The allocation uses no future information and is
fixed before outcomes. Report these allocated arms as `cl_alloc`, `mack_alloc`, `odp_alloc`
(ODP point = median across simulations). The raw aggregate reserves are also reported directly.

### 6.3 Claim-level classical models

All models are fitted per rolling-origin fold (test anchor `T`) using only training rows from
`u <= T - 4`; fixed hyperparameters below; no tuning, no seed search, no per-fold changes.

- **Target scale:** `SCALE = 200000` (SynthETIC default `ref_claim`, a documented constant), so the
  fitted target is `y / SCALE`; predictions are multiplied back by `SCALE` and clipped at 0.
- **GLM (`glm_pay`, `glm_ce`):** `sklearn.linear_model.TweedieRegressor(power=1.5, alpha=1.0,
  link="log", fit_intercept=True, max_iter=2000, tol=1e-6)`. Continuous features are standardised
  using the training-fold mean and standard deviation (std floored at `1e-8`). `glm_pay` uses `P`;
  `glm_ce` uses `P + C`.
- **Gradient-boosted tree (`gbm_pay`, `gbm_ce`):** `sklearn.ensemble.HistGradientBoostingRegressor(
  loss="poisson", learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=50,
  l2_regularization=1.0, early_stopping=False, random_state=20261221)`. Raw features (no
  standardisation needed). `gbm_pay` uses `P`; `gbm_ce` uses `P + C`.
- **Primary signal-gate model:** **`glm_ce`** (the pre-specified simple claim-estimate model).
  `gbm_ce` is a secondary supporting model; `glm_pay` and `gbm_pay` are payment-only controls
  within SPLICE. No post-outcome choice among these models is allowed for the gate.
- **SYNTHETIC control:** run `paid_anchor`, `zero_anchor`, `glm_pay` and `gbm_pay` on the identical
  claims/anchors/folds/targets (payment-only; no case-estimate arm exists because SYNTHETIC has no
  case estimates). Assert payment-only features and targets match SPLICE's payment-only rows.
  Report whether case-estimate history adds anything over the matched payment-only model by paired
  comparison of `glm_ce` vs `glm_pay` (and `gbm_ce` vs `gbm_pay`) in SPLICE, with the SYNTHETIC
  control showing the payment-only result in the absence of case estimates.

---

## 7. Metrics and cluster inference

All metrics are computed on the pooled out-of-fold test rows (7,473 rows, 2,876 claims, 10 anchors)
with the primary target unless stated. Absolute error for arm `a` on row `i` is
`AE_ai = |pred_ai - y_i|` (constant dollars).

- **Primary metric:** claim-level **median absolute error** `MedianAE_a = median_i(AE_ai)`.
- **Paired improvement:** `Δ_median = MedianAE_model - MedianAE_baseline` (negative = improvement).
- **Guards:** **mean absolute error** `MAE_a = mean_i(AE_ai)` and **currency-weighted absolute
  error** `CWAE_a = sum_i AE_ai / sum_i y_i` (equivalently a percentage of total actual 12-month
  paid).
- **Secondary descriptive metrics:** paired win rate (fraction of rows with strictly lower AE than
  baseline; ties count as not winning), per-anchor and per-accident-year summaries, aggregate
  portfolio/accident-year predicted vs actual totals and relative errors, and the secondary
  ultimate-to-settlement target metrics. CRPS, pinball and coverage are **not built** for the Stage
  0 point gate and are recorded as not built; no distributional calibration claim is made.

**Cluster inference (pre-registered):**

- Primary 95% CI for `Δ_median` uses a **two-way cluster bootstrap** resampling claim clusters and
  valuation anchors independently with replacement: draw 2,876 claims uniformly with replacement
  (claim multiplicity) and 10 anchors uniformly with replacement (anchor multiplicity), form row
  weight = product of cluster multiplicities, recompute the weighted median absolute error for each
  arm on the same resampled weighted rows, and take `MedianAE_model* - MedianAE_baseline*`.
  Use `B = 5,000` resamples and seed `20261221`; percentile 2.5%/97.5% interval (linear
  interpolation). This accounts for repeated claim appearances across anchors and shared valuation
  periods.
- Report **one-way claim-cluster bootstrap** (10,000 resamples, seed `20261221`) and **one-way
  valuation-anchor bootstrap** (5,000 resamples) 95% CIs as sensitivity. Report cluster counts,
  claim cluster-size distribution and the design effect / effective rows from the audit.
- Also report cluster bootstrap 95% CIs for paired mean absolute error difference, paired CWAE
  difference, and paired win rate (descriptive; the gate's guard is point inequality as stated in
  §9).

---

## 8. Stronger anchor baseline rule

On SPLICE primary evaluation rows, the **stronger anchor baseline** is the anchor baseline among
`{paid_anchor, ocl_anchor, zero_anchor}` with the **lowest pooled claim-level median absolute
error** on the identical test rows. If two are tied within `1e-9`, the stricter tie-break order is
`ocl_anchor` > `paid_anchor` > `zero_anchor` (prefer the case-estimate anchor, then paid-to-date).
On SYNTHETIC (no `ocl_anchor`) the stronger anchor is `paid_anchor` or `zero_anchor`, tie-break
`paid_anchor` > `zero_anchor`. This rule selects the comparator by its own outcome accuracy as the
confirmed protocol requires ("over the stronger anchor baseline") and does not select or tune the
model. The gate is evaluated against that stronger anchor; comparisons against both other anchors
are also reported.

---

## 9. Gate decision and verdict

**Gate passes only if all three conditions hold for the pre-registered primary model `glm_ce`:**

1. **Paired median improvement:** `Δ_median = MedianAE_glm_ce - MedianAE_stronger_anchor < 0` and
   the **two-way claim × valuation cluster bootstrap 95% CI for `Δ_median` excludes zero**
   (upper bound `< 0`).
2. **Mean guard:** `MAE_glm_ce <= MAE_stronger_anchor`.
3. **Currency-weighted guard:** `CWAE_glm_ce <= CWAE_stronger_anchor`.

**Verdict mapping (recorded in the findings JSON):**

- All three hold → `CONFIRMED`: Stage 0 signal gate passed; a separate Stage 1 pre-registration and
  owner budget decision may be proposed (no TFM/TSFM/GPU/API work is authorised by this document).
- Any condition fails → `REFUTED / No-go`: record the gate failure with all metrics and stop. Do
  not change anchors, features, models, folds, cluster scheme or the stronger-anchor rule; do not
  re-tune; do not start TFM/TSFM work.
- If an input/invariance check fails or the data cannot be loaded/validated → `UNTESTED`, with the
  reason recorded, rather than scoring an invalid panel.

Secondary models (`gbm_ce`, `glm_pay`, `gbm_pay`, SYNTHETIC controls, induced CL/Mack/ODP) and the
secondary ultimate target are reported descriptively and do not move the gate bar. If the primary
gate fails while a secondary model passes, that is recorded as exploratory/descriptive only and the
pre-registered verdict remains driven by `glm_ce`; it cannot be promoted to a pass after seeing it.

---

## 10. Execution, artifacts and reproducibility

- Script: `scripts/claim_level_stage0_gate.py` (CPU-only; reads the same temporary CSVs as the
  audit; no network, no TFM/TSFM/GPU/paid API).
- Outputs: `results/claim-level-stage0/gate_results.json` (all counts, gates, metrics, CIs,
  per-anchor and aggregate summaries, environment/command/revisions), and
  `docs/claim-level-stage0-findings.md` reporting the frozen-protocol results.
- Deterministic seeds: fold/model seed `20261221`; ODP bootstrap seed `20261221` (500 sims);
  two-way cluster bootstrap seed `20261221` (5,000 resamples); one-way claim bootstrap seed
  `20261221` (10,000); one-way anchor bootstrap seed `20261221` (5,000).
- Assertions before scoring: input hashes match audit inputs; payment/target parity between
  SPLICE and SYNTHETIC; feature event times `<= T`; open-status equivalence; identical test rows
  across arms; no `claim_size`/future columns in any feature matrix. A failed assertion stops the
  run (`UNTESTED`), not a best-effort score.
- No raw data are written into the repository. Results are machine-readable JSON plus summaries.

**Frozen:** anchors, folds, feature lists, model settings, baselines, stronger-anchor rule, metrics,
cluster bootstrap scheme and gate. No post-outcome changes.
