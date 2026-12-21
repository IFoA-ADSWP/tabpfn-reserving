# Claim-level reserving Stage 0 — classical signal gate findings

**Status:** Stage 0 gate result, 21 December 2026, branch `research/claim-level-stage0` based on
`main` `aa8847d`; audit/protocol committed first at `92e6ac8`. CPU-only; no TFM/TSFM, no GPU, no
paid API, no spend, no raw data committed, no frozen paper/evidence/closed-route changes.

**Verdict: REFUTED / No-go (signal gate failed).** The pre-registered simple claim-estimate model
(`glm_ce`) did **not** improve paired claim-level median absolute error over the stronger anchor
baseline (zero reserve); the paired median-error difference was worse by **+16,397** with a
two-way claim × valuation cluster bootstrap 95% CI **[13,547, 20,194]** (excludes zero in the wrong
direction). Mean and currency-weighted error guards passed, so the single failed condition is the
median-improvement condition. Per the frozen protocol the claim-level route is recorded as a gate
failure/no-go and is not re-tuned; no Stage 1 TFM/TSFM work is authorised.

**Protocol and audit:** [`claim-level-stage0-protocol.md`](claim-level-stage0-protocol.md),
[`claim-level-stage0-audit.md`](claim-level-stage0-audit.md). **Machine-readable result:**
[`../results/claim-level-stage0/gate_results.json`](../results/claim-level-stage0/gate_results.json).
**Command (inputs are temporary CSVs extracted from the CRAN package `.rda` files; raw data never
entered the repository):**

```bash
python scripts/claim_level_stage0_gate.py \
  --splice-csv /tmp/claim-level-stage0-data/splice_noInf.csv \
  --claims-csv /tmp/claim-level-stage0-data/synthetic_claims.csv \
  --txn-csv    /tmp/claim-level-stage0-data/synthetic_txn.csv \
  --out results/claim-level-stage0/gate_results.json
```

Run provenance: protocol commit `92e6ac8`; protocol-compliance fix and clean gate run revision
`1b047c9` (`dirty: false`); Python 3.12.2, numpy 2.5.3, pandas 2.3.3, scikit-learn 1.6.1,
chainladder 0.10.1, Rscript 4.6.0 (temporary CSV extraction only); wall time 61.7 s; all model
predictions, ODP fits and allocations finite (no failures); all model/bootstrap/ODP seeds
`20261221`. `gate_results.json` records input hashes matching the audit, the feature-event-time
assertion, payment-prediction parity and a clean git tree.

**Protocol-compliance correction.** The first execution (provenance revision `92e6ac8`, dirty
tree) diverged from the frozen protocol: single-transaction `ocl_relative_change` used the
current OCL instead of `OCL_previous = 0`; one-way bootstrap used seed `20261222` and win-rate
bootstrap `20261228` instead of `20261221`; target parity used `1e-5` rather than `< 1e-6`; and
input-hash, computed feature-event-time, payment-prediction-parity and failed-assertion `UNTESTED`
handling were missing. Commit `1b047c9` corrects the scripts to the frozen protocol without
changing anchors, features, folds, models, baselines, metrics or gate; the clean rerun gives the
numbers below and still fails the median gate (`REFUTED / No-go`).

---

## 1. Evaluation population and checks

- **Data:** SPLICE 1.1.2 `test_incurred_dataset_noInf` — **31,250 transactions / 3,624 claims**;
  SYNTHETIC 1.1.2 `test_claim_dataset`/`test_transaction_dataset` — **3,624 claims / 18,983 payment
  rows**; identical claim IDs and payment histories (max payment-time diff `1.1e-13`, amount diff
  `9.0e-9`; audit §2).
- **Anchors (frozen):** annual year-end quarters `T = 12, 16, 20, 24, 28, 32, 36, 40, 44, 48`
  (10 valuation clusters). Rolling-origin: for test anchor `T`, training uses only annual anchors
  `u <= T - 4`, so every training target `(u, u+4]` ends at or before `T`; warm-up anchors `4` and
  `8` are training-only.
- **Evaluation rows:** **7,473 claim-anchor rows** across **2,876 unique claims**, **10 valuation
  anchors**, **10 accident years**; open-claim definition is anchor-observable (latest transaction
  at or before `T` has `OCL > 0`; verified equal to settlement after `T` on every row). Claim
  cluster-size distribution: 899 claims appear once, 737 twice, 565 three times, 316 four times,
  177 five times, 87 six times, 48 seven times, 29 eight times, 14 nine times, 4 ten times; mean
  2.60, max 10. Target `log1p` claim ICC is 0.0; Kish design effect 1.0, effective rows 7,473
  (planning only; 10 valuation clusters remain the coarse inference limit).
- **Primary target:** constant-dollar payments in `(T, T+4]` quarters (**fixed 12 months**);
  90.2% of rows positive (729 zero rows); quartiles 0 / 5,593 / 13,434 / 42,623; p95 301,096; max
  3,360,077; pooled actual 12-month paid **457,695,607**.
- **Secondary target:** ultimate-to-settlement future paid; all 3,624 claims settle inside the
  built-in portfolio (complete-history simulator; no right-censoring observed — caveat §6).
- **Checks passed:** audit input hashes and gate input hashes match audit; 31,250/18,983 counts;
  SPLICE payment vs SYNTHETIC payment parity; SPLICE vs SYNTHETIC target parity (max diff
  `7.7e-9`); payment-only feature matrix parity between SPLICE and SYNTHETIC (max diff `1.1e-13`);
  feature event time `<= anchor` on all 16,130 SPLICE+SYNTHETIC panel rows (max
  `event_time - anchor = -0.0001` quarters); no forbidden feature (`claim_size`, `setldel`,
  `no_payment`, future fields) used; identical test rows/folds/outcomes for every arm; SPLICE
  payment-only vs SYNTHETIC payment-only predictions agree (recorded max diff `4.1e-9`; GLM
  `1.3e-9`, GBM `4.1e-9`).

---

## 2. Primary gate result (frozen protocol)

**Stronger anchor baseline** (rule §8 of protocol: lowest pooled median absolute error among the
three anchor baselines on the same rows) = **zero reserve** (`zero_anchor`).

| Anchor baseline | n | median AE | mean AE | currency-weighted AE | median AE 95% CI (two-way) |
|---|---:|---:|---:|---:|---:|
| zero reserve (**stronger**) | 7,473 | **13,434** | 61,247 | **100.0%** | 12,475–14,596 |
| paid-to-date anchor | 7,473 | 18,055 | 68,079 | 111.2% | 15,377–21,590 |
| latest case-estimate anchor (OCL) | 7,473 | 21,880 | 88,974 | 145.3% | 19,077–25,087 |

**Pre-registered primary model: `glm_ce`** (Tweedie GLM, log link, payment + case-estimate
history):

| Gate quantity | Estimate | 95% CI / comparison |
|---|---:|---|
| claim-level median AE | **29,832** | two-way CI 26,644–34,189 |
| mean AE | **60,191** | two-way CI 53,312–67,926 |
| currency-weighted AE | **98.3%** | two-way CI 95.5–101.3% |
| paired Δmedian vs zero reserve | **+16,397** (worse) | two-way CI **[13,547, 20,194]**; one-way claim CI 15,453–17,366; one-way anchor CI 13,877–19,893 |
| paired Δmean vs zero reserve | −1,056 | two-way CI −2,822 to +759 |
| paired ΔCWAE vs zero reserve | −0.0172 (−1.7pp) | two-way CI −0.0447 to +0.0129 |
| paired win rate vs zero reserve | 42.5% | two-way CI 40.4–44.4% |

**Gate conditions:**

| Condition | Result |
|---|---|
| Median improvement with claim/valuation-cluster 95% CI excluding zero | **FAIL** — Δmedian is +16,397 (worse); CI [13,547, 20,194] excludes zero on the worse side |
| Mean AE no worse than stronger anchor | PASS — 60,191 ≤ 61,247 |
| Currency-weighted AE no worse than stronger anchor | PASS — 98.3% ≤ 100.0% |

**Verdict:** `REFUTED / No-go`. Gate passes only if all three conditions hold; one failed
condition is a gate failure. The two-way primary inference includes claim and valuation clustering;
one-way sensitivities agree in sign and significance of the failure.

---

## 3. All arms on identical rows, folds and outcomes — primary 12-month target

| Arm | n | median AE | mean AE | currency-weighted AE | median AE 95% CI (two-way) |
|---|---:|---:|---:|---:|---:|
| zero reserve | 7,473 | **13,434** | 61,247 | 100.0% | 12,475–14,596 |
| paid-to-date anchor | 7,473 | 18,055 | 68,079 | 111.2% | 15,377–21,590 |
| latest case-estimate anchor (OCL) | 7,473 | 21,880 | 88,974 | 145.3% | 19,077–25,087 |
| `glm_pay` (payment-only GLM) | 7,473 | 39,267 | 66,202 | 108.1% | 33,739–44,878 |
| **`glm_ce` (primary; payment + case estimate)** | 7,473 | 29,832 | 60,191 | 98.3% | 26,644–34,189 |
| `gbm_pay` (payment-only GBM) | 7,473 | 19,661 | 52,571 | 85.8% | 17,446–22,243 |
| `gbm_ce` (payment + case estimate GBM) | 7,473 | 15,505 | 46,520 | **76.0%** | 14,108–17,241 |
| induced CL allocated to claims | 7,473 | 62,663 | 190,906 | 311.7% | 40,325–87,115 |
| induced Mack allocated to claims | 7,473 | 62,663 | 190,906 | 311.7% | 40,325–87,115 |
| induced ODP median allocated to claims | 7,473 | 62,632 | 189,015 | 308.6% | 40,347–86,901 |

Reading:

- **Zero reserve is the hardest point baseline on the primary median metric** (median AE 13,434).
  Every claim-level model and anchor has higher pooled median AE. The primary `glm_ce` also has
  worse median AE than the paid-to-date and OCL anchors.
- `gbm_ce` beats the paid-to-date and OCL anchors and beats zero reserve on **mean** and
  **currency-weighted** error (46,520 vs 61,247; 76.0% vs 100%), but its **median** AE is 15,505
  vs zero reserve 13,434, so it does not meet the pre-registered median gate either. It is a
  secondary descriptive arm and cannot be substituted for the pre-registered primary `glm_ce`.
- `glm_ce` passes both tail/mean guards against zero reserve but fails the median condition that
  the gate is built on. On the primary metric it is not a rescue of the anchor baseline.
- Induced aggregate allocations are much worse at claim level (median 62k–63k; CWAE >300%):
  allocating a total-run-off aggregate reserve to open claims proportional to paid-to-date
  overstates a one-year payment target and has no claim-level information.

### 3.1 Per-anchor behaviour

Zero reserve has lower median AE than `glm_ce` at all ten anchors and lower median AE than
`gbm_ce` at nine of ten anchors (exception T=36: `gbm_ce` 14,568 vs zero 14,596; e.g. anchor
T=12: zero 11,088, `glm_ce` 20,178, `gbm_ce` 12,710; at T=48: zero 15,579, `glm_ce` 47,898,
`gbm_ce` 18,167). The pooled result is not driven by one anchor. The model's aggregate portfolio
sums are better centred than zero/paid anchors (below), showing that mean/aggregate accuracy is
not the same as claim-level median accuracy.

---

## 4. Case-estimate history signal (descriptive; not the gate)

Within SPLICE, adding case-estimate features to the identical payment-only feature set improved
the claim-level model:

| Paired comparison | Δmedian AE | 95% CI (two-way) | Δmean AE | ΔCWAE | win rate |
|---|---:|---:|---:|---:|---:|
| `glm_ce` vs `glm_pay` | **−9,435** | −11,320 to −6,716 | −6,011 | −9.8pp | 67.4% |
| `gbm_ce` vs `gbm_pay` | **−4,156** | −5,537 to −2,965 | −6,051 | −9.9pp | 59.8% |

So case-estimate history carries genuine incremental information **relative to payment-only
features** in this simulator, but the resulting absolute claim-level median error is still worse
than the zero-reserve anchor. This is the key negative finding: the signal exists but is not
large enough in the pre-registered median-gate sense.

**SYNTHETIC payment-only control** (matched claims, anchors, folds, outcomes; no case estimates):
`paid_anchor` 18,055 median / 68,079 mean / 111.2% CWAE; `zero_anchor` 13,434 / 61,247 / 100%;
`glm_pay` 39,267 / 66,202 / 108.1%; `gbm_pay` 19,661 / 52,571 / 85.8%. These match the SPLICE
payment-only arms to numerical precision, confirming the SPLICE–SYNTHETIC mirror and that the
case-estimate increment is not a data-construction difference.

---

## 5. Portfolio / accident-year aggregate review (reported alongside)

### 5.1 Claim-level arms summed to portfolio and accident-year totals

Median absolute portfolio relative error across the 10 anchors (absolute error of sum prediction
vs sum actual 12-month paid), worst anchor, and accident-year cell medians over 71 populated
`(anchor, accident year)` cells:

| Arm | portfolio median | portfolio max | AY-cell median | AY-cell p90 |
|---|---:|---:|---:|---:|
| zero reserve | 100.0% | 100.0% | 100.0% | 100.0% |
| paid-to-date anchor | 50.4% | 72.2% | 53.3% | 91.8% |
| OCL anchor | 113.3% | 135.5% | 104.6% | 211.2% |
| `glm_ce` | **13.4%** | 26.0% | 18.0% | 56.1% |
| `gbm_ce` | **13.2%** | 19.9% | 16.5% | 49.5% |
| `glm_pay` | 13.9% | 25.8% | 20.4% | 60.9% |
| `gbm_pay` | 11.1% | 20.6% | 13.5% | 53.5% |
| induced CL allocated | 232.0% | 364.6% | 251.1% | 442.8% |
| induced ODP allocated | 227.5% | 362.2% | 244.1% | 448.6% |

Aggregate 12-month totals are much better centred by the claim models than by zero/paid anchors
(portfolio median error 11–14% vs 100%/50%). This does not rescue the pre-registered claim-level
median gate: claiming an aggregate success would be a post-outcome change of the metric, which the
protocol forbids. The AY-cell statistics are descriptive only (71 cells; some early-anchor cells
are tiny; no powered cell-level bar was pre-registered).

### 5.2 Induced aggregate Chain Ladder / Mack / ODP on the paid triangle

Triangles were built from all claim payments by accident year (10 AYs) and annual development age
as of each anchor; `chainladder==0.10.1` was fitted per anchor. All 10 anchors produced finite
Chain Ladder, Mack and 500-simulation ODP fits. Reserves target **ultimate outstanding for all
claims in the occurred accident years** (including IBNR), not the open-claim 12-month target, so
they are reported as aggregate context; the claim-level allocations above are the same methods on
identical claim rows.

| Anchor T | actual ultimate outstanding | CL reserve | CL rel. error | ODP median | ODP rel. error | Mack total SE | ODP 95% CI |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 | 153.3M | 37.6M | −75.5% | 38.5M | −74.9% | 8.7M | 23.9–58.9M |
| 16 | 177.8M | 65.9M | −62.9% | 67.3M | −62.2% | 25.3M | 28.2–139.1M |
| 20 | 200.5M | 98.7M | −50.8% | 98.5M | −50.8% | 17.9M | 60.6–150.9M |
| 24 | 205.8M | 211.8M | +2.9% | 213.2M | +3.6% | 38.2M | 140.6–328.8M |
| 28 | 209.9M | 172.9M | −17.6% | 173.3M | −17.4% | 32.3M | 110.5–247.8M |
| 32 | 202.4M | 224.8M | +11.1% | 224.9M | +11.1% | 38.9M | 149.3–340.2M |
| 36 | 203.0M | 199.9M | −1.6% | 203.4M | +0.2% | 29.1M | 133.9–282.9M |
| 40 | 194.0M | 237.8M | +22.6% | 239.0M | +23.2% | 36.1M | 171.0–323.0M |
| 44 | 140.3M | 183.4M | +30.7% | 183.4M | +30.7% | 22.7M | 141.3–227.8M |
| 48 | 98.5M | 124.8M | +26.6% | 124.3M | +26.1% | 20.0M | 88.3–166.3M |

Median absolute relative error across anchors: CL **24.6%**, ODP **24.7%**; Mack SE is 8.7–38.9M.
The aggregate triangle methods are much closer than their crude claim-level allocations (the
allocation, not the reserve level, dominates the allocated claim errors), but the pre-registered
gate is the claim-level median error of `glm_ce` vs the stronger anchor, which fails.

---

## 6. Secondary target (ultimate-to-settlement, descriptive) and caveats

Secondary ultimate-to-settlement claim-level metrics (complete simulator; right-censoring caveat):

| Arm | median AE | mean AE | CWAE |
|---|---:|---:|---:|
| OCL anchor | **22,773** | 120,861 | **55.9%** |
| `gbm_ce` | 70,368 | 166,446 | 77.0% |
| `glm_ce` | 71,995 | 176,126 | 81.5% |
| `gbm_pay` | 76,817 | 168,022 | 77.7% |
| `glm_pay` | 76,453 | 182,154 | 84.2% |
| zero reserve | 116,367 | 216,210 | 100.0% |
| paid-to-date anchor | 117,660 | 214,453 | 99.2% |

At the ultimate horizon the latest case-estimate anchor is much stronger than the models
(median 22,773 vs 70–72k), while models improve over paid-to-date/zero. This secondary target was
not a gate condition. Caveats:

- **All results are synthetic-simulator conditional.** SPLICE/SYNTHETIC encode a single simulated
  3,624-claim Australian-auto-liability-like portfolio; no real insurer claim data were used.
- **Complete built-in histories.** Every claim settles inside the data; no right-censoring is
  observed in the built-in portfolio. Real claims are censored at valuation, so the secondary
  ultimate result and any settlement-delay feature would face right-censoring not exercised here.
- **SYNTHETIC is a mirror, not an independent replicate.** It has identical claims/payments to
  SPLICE with case estimates removed; it controls for payment-only signal, not external validity.
- **Only 10 valuation anchors.** Valuation-cluster inference is coarse (two-way CI is much wider
  than one-way claim CI: [13,547, 20,194] vs [15,453, 17,366]); the failure direction is unchanged.
- **Scope of the negative.** The gate refutes the pre-registered simple model on this median-error
  bar; it does not establish that no claim-level signal exists. Case-estimate history improves on
  payment-only features descriptively, and the failure is specifically against zero reserve on
  the frozen primary metric.
- **No distributional claims.** No residual distributions were built in Stage 0; CRPS, pinball and
  coverage are **not built/not reported** (pre-registered point gate only).
- **No post-outcome re-tuning.** Features, hyperparameters, anchors, folds, stronger-anchor rule
  and gate were frozen before scoring; the primary model was `glm_ce`; secondary `gbm_ce` and
  aggregate results do not move the bar.
- **No TFM/TSFM, GPU or paid API was used.** No spend, no raw data committed, no frozen record
  changed.

---

## 7. Decision and next step

**Stage 0 signal gate: FAILED → REFUTED / No-go.** The pre-registered simple claim-estimate model
did not improve paired claim-level median absolute error over the stronger anchor baseline (zero
reserve); the claim/valuation-cluster 95% CI excludes zero on the worse side, while both
mean/currency guards passed. Per the confirmed programme record and protocol, this closes the
claim-level route on existing public synthetic SPLICE/SYNTHETIC data: **do not start TFM/TSFM
work, do not re-tune anchors/features/models, do not buy GPU/API time on this route.** The negative
result is recorded with the audit, protocol, scripts and JSON on this branch (PR #64 lands it on
`main`); the clean protocol-compliant rerun at `1b047c9` leaves the verdict unchanged.

Files added in this branch: `docs/claim-level-stage0-audit.md`,
`docs/claim-level-stage0-protocol.md`, `docs/claim-level-stage0-findings.md`,
`scripts/claim_level_stage0_prepare_data.R`, `scripts/claim_level_stage0_audit.py`,
`scripts/claim_level_stage0_gate.py`, `results/claim-level-stage0/audit.json`,
`results/claim-level-stage0/gate_results.json`.
