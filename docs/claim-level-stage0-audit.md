# Claim-level reserving Stage 0 — read-only data and power audit

**Status:** read-only data/power audit, 21 December 2026, branch `research/claim-level-stage0`
based on `main` commit `aa8847d`. This is a data audit only: **no model was fitted, no outcome was
scored against a prediction, no TFM/TSFM/GPU/paid API was used, no spend was incurred, no frozen
file was changed, and no raw data were committed.** The frozen anchors and protocol for the
subsequent gate are in [`claim-level-stage0-protocol.md`](claim-level-stage0-protocol.md).

**Flow gate / lane:** research lane — Stage 0 claim-level discovery audit on the confirmed
programme record (`docs/research-programme.md`); new files only.

**Reproduce:**

```bash
# 1. Download CRAN source packages to a temporary directory and extract the built-in test data
#    (raw data outside the repository; never committed)
curl -sSL -o /tmp/claim-stage0/SPLICE_1.1.2.tar.gz \
  https://cran.r-project.org/src/contrib/SPLICE_1.1.2.tar.gz
curl -sSL -o /tmp/claim-stage0/SynthETIC_1.1.2.tar.gz \
  https://cran.r-project.org/src/contrib/SynthETIC_1.1.2.tar.gz
tar -xzf /tmp/claim-stage0/SPLICE_1.1.2.tar.gz -C /tmp/claim-stage0
tar -xzf /tmp/claim-stage0/SynthETIC_1.1.2.tar.gz -C /tmp/claim-stage0

# 2. Write temporary CSVs from the .rda objects
Rscript scripts/claim_level_stage0_prepare_data.R \
  --splice-rda /tmp/claim-stage0/SPLICE/data/test_incurred_dataset_noInf.rda \
  --claims-rda /tmp/claim-stage0/SynthETIC/data/test_claim_dataset.rda \
  --txn-rda    /tmp/claim-stage0/SynthETIC/data/test_transaction_dataset.rda \
  --out-dir    /tmp/claim-level-stage0-data

# 3. Audit (writes only the JSON summary)
python scripts/claim_level_stage0_audit.py \
  --splice-csv /tmp/claim-level-stage0-data/splice_noInf.csv \
  --claims-csv /tmp/claim-level-stage0-data/synthetic_claims.csv \
  --txn-csv    /tmp/claim-level-stage0-data/synthetic_txn.csv \
  --out results/claim-level-stage0/audit.json
```

All numbers below are from `results/claim-level-stage0/audit.json` (produced by the command above)
unless a source hash is named. The audit does not contain any model metric or arm comparison.

---

## 1. Frozen source inputs

| Item | Version / identifier | SHA-256 |
|---|---|---|
| `SPLICE_1.1.2.tar.gz` (CRAN source, GPL-3) | SPLICE 1.1.2, DOI `10.32614/CRAN.package.SPLICE` | `95effc1e66e81d0c35a240ed9f63c90f511babfc851acb163bcb7cb1de62eaef` |
| `SynthETIC_1.1.2.tar.gz` (CRAN source, GPL-3) | SynthETIC 1.1.2, DOI `10.32614/CRAN.package.SynthETIC` | `8f8aa952bbc02b2ec7d7521d55e9a459f4575ca61093c255c8bbfac1ea273806` |
| `SPLICE/data/test_incurred_dataset_noInf.rda` | SPLICE built-in no-inflation case-estimate transactions | `fa0245e9349ec450089ac1e8c86f09e4dd1a698a1a498f83a1c24561f28b6670` |
| `SynthETIC/data/test_claim_dataset.rda` | SynthETIC built-in 3,624-claim portfolio | `566b86258e60480680b5d185a40bd4f2b433d633556bea0806bafc5fd2d3ce32` |
| `SynthETIC/data/test_transaction_dataset.rda` | SynthETIC built-in payment transactions | `db2e9093da5aab6bf8fa0c0994f65e33411cae74f5a1042daeb08e2ddd26a5bb` |
| Temporary `splice_noInf.csv` | Extracted from the `.rda` above | `ebafa831be266d1a8b635c2a7db7ac8da4f37cd9fb2dd23e9d7c9daadf56bac6` |
| Temporary `synthetic_claims.csv` | Extracted from the `.rda` above | `a49ad651fe035c18484de1228c78b7dfb6634f22ea20382e3b8972cd05f4a85e` |
| Temporary `synthetic_txn.csv` | Extracted from the `.rda` above | `c64d8a5975a7bed7d4a6e0d37d3edce19a807f775f2ea61481278e5872c4eeba` |

The two packages are public CRAN simulators. **SPLICE** is the primary data source (transaction
histories with incurred/OCL case estimates and revisions); **SynthETIC** is the payment-only
control. The built-in SPLICE dataset is explicitly documented as the case-estimate histories for
the 3,624 claims in SynthETIC's `test_claim_dataset`; we verified that linkage numerically rather
than trusting the documentation alone (checks below). Environmental pins used for the audit:
Python 3.12, numpy 2.5.3, pandas 2.3.3; R 4.6.0 was used only to read the `.rda` files.

---

## 2. Schema, quality and consistency findings

### 2.1 SPLICE primary (`test_incurred_dataset_noInf`)

| Quantity | Observed |
|---|---:|
| transaction rows | **31,250** |
| unique claims | **3,624** |
| columns | `claim_no`, `claim_size`, `txn_time`, `txn_delay`, `txn_type`, `incurred`, `OCL`, `cumpaid`, `multiplier` |
| transaction type counts | `P` 9,471; `PMi` 9,493; `Mi` 6,567; `Ma` 5,700; `PMa` 19 |
| transaction time range | 0.176–89.613 time units |
| time unit | **one quarter** (SynthETIC default `time_unit = 1/4` year); 40 occurrence quarters = 10 accident years |
| transactions per claim | mean 8.62, median 8, min 2, max 35 |
| first transaction per claim | always type `Ma`, `txn_delay = 0` (notification) |
| last transaction per claim | type `PMi` (1,836) or `P` (1,788); `OCL = 0` and `cumpaid = claim_size` on **3,624 / 3,624** |
| intermediate transactions | `OCL > 0` on **27,626 / 27,626** non-terminal rows (no premature OCL-zero rows) |
| accounting identity | `incurred = cumpaid + OCL` to `< 1e-6` on every row |
| multiplier | present on revision rows; 9,471 `NA`s (non-revision payments), otherwise 0.622–11.061 |

All 3,624 claims have a final settling transaction inside the data. The last transaction time equals
`occurrence_time + notidel + setldel` to `< 1e-9`. The dataset is therefore a **complete** claim
portfolio, not a censored snapshot: right-censoring must be imposed by the analyst when constructing
a valuation anchor (we do so by masking all transactions after the anchor), and no claim is
right-censored at the end of this built-in portfolio. This is a material limitation relative to real
claim data and is carried into the secondary target's caveat.

### 2.2 SynthETIC payment-only control

| Quantity | Observed |
|---|---:|
| claim rows | **3,624** |
| payment transaction rows | **18,983** |
| claim columns | `claim_no`, `occurrence_period`, `occurrence_time`, `claim_size`, `notidel`, `setldel`, `no_payment` |
| payment columns | `claim_no`, `pmt_no`, `occurrence_period`, `occurrence_time`, `claim_size`, `notidel`, `setldel`, `payment_time`, `payment_period`, `payment_size`, `payment_inflated`, `payment_delay` |
| occurrence periods | 1–40 quarters (**10 accident years**) |
| notification delay (`notidel`, quarters) | median 1.74, p90 4.40, max 10.90 |
| settlement delay (`setldel`, quarters) | median 7.40, p90 20.66, max 54.17 |
| `claim_size` (constant dollars) | median 74,629, p95 574,430, max 3,918,824 |
| payment count per claim | mean 5.24, median 4, min 1, max 29 |
| total payments vs `claim_size` | max absolute discrepancy 7.5e-9 across claims (all claims paid in full) |

### 2.3 Cross-dataset linkage and parity checks (all passed)

- Claim ID sets are identical across SPLICE, SynthETIC claims and SynthETIC payments
  (3,624 claims); `claim_size` matches across sources (max diff `< 1e-6`).
- SPLICE's payment-event rows (`P`, `PMa`, `PMi`) number **18,983**, the same as SynthETIC's
  payment rows; claim sequence, payment times and payment amounts match in order (max time diff
  `1.1e-13`; max amount diff `9.0e-9`).
- First SPLICE transaction time equals `occurrence_time + notidel` (max diff `< 1e-9`); last
  transaction time equals `occurrence_time + notidel + setldel` (max diff `< 1e-9`).
- Constant-dollar 12-month target computed from SPLICE `cumpaid` increments and from SynthETIC
  `payment_size` agrees to at most `7.7e-9` on every tested anchor.
- **Consequence:** SYNTHETIC is an exact payment-only mirror of the same claims used by SPLICE, not
  an independent portfolio. It is a matched control for the value of case-estimate information, not
  a second replicate for external validity.

### 2.4 Covariates and leakage hazards

Observed anchor-observable claim information: transaction type/time/size/multiplier, cumulative
paid, incurred/OCL (SPLICE only), claim notification delay and occurrence time/period (from the
SynthETIC claim table), and accident year. There are no claim covariates beyond these (no injury
severity, legal representation, age, coverage, etc. in the built-in test data).

The following columns are **not anchor-observable features** and are excluded from all feature
sets: `claim_size` (the true ultimate total cost; the first notified case estimate is smaller —
see feature rules in the protocol), `setldel`, `no_payment`, any transaction after the anchor,
and any future paid/incurred/OCL value. `claim_no` is an identifier and is not a feature.

---

## 3. Proposed anchor population and counts (frozen in the protocol)

Time is measured in quarters. A rolling anchor `T` is the end of a quarter; the primary horizon is
`H = 4` quarters (12 months). A claim is in the anchor population iff it is **reported** by `T`
(first transaction `txn_time <= T`) and **open** at `T`, defined observably from data at or before
`T` as the last observed transaction having `OCL > 0`. The audit verified for every chosen anchor
that this observable definition equals the full-history condition "settlement transaction after
`T`" on 100% of rows. Claims unreported at `T` (IBNR) are excluded from the primary claim-level
population; no claim is excluded for size, paid amount, tail or outcome.

The primary test anchors, chosen during this audit from open-claim counts and follow-up
availability **without any model or arm outcome scoring** (descriptive target summaries were
recorded but not used for selection), are the ten year-end quarters
**T = 12, 16, 20, 24, 28, 32, 36, 40, 44, 48** (end of occurrence years 3–12). Quarters 4 and 8
are available only as earlier training warm-up anchors: for a test anchor `T`, models may train
only on earlier anchors `u` with `u + 4 <= T` (so every training target ends at or before `T`).
Anchors after 48 have fewer than 432 open claims (19 at T=68, 4 at T=76, 1 at T=84) and are not
test anchors.

| anchor T (q) | year | open claims | new claims vs earlier test anchors | target > 0 | target median | target p95 | target max |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 | 3 | 632 | 632 | 90.5% | 11,088 | 201,152 | 1,797,234 |
| 16 | 4 | 748 | 301 | 92.5% | 11,940 | 232,914 | 1,450,501 |
| 20 | 5 | 823 | 320 | 88.0% | 12,614 | 303,926 | 3,360,077 |
| 24 | 6 | 865 | 305 | 90.6% | 14,155 | 283,364 | 1,457,798 |
| 28 | 7 | 847 | 286 | 89.6% | 13,392 | 316,716 | 1,483,288 |
| 32 | 8 | 824 | 290 | 90.7% | 14,852 | 298,804 | 2,664,375 |
| 36 | 9 | 799 | 288 | 91.0% | 14,596 | 393,407 | 2,140,310 |
| 40 | 10 | 846 | 327 | 90.7% | 13,170 | 283,813 | 2,831,988 |
| 44 | 11 | 657 | 119 | 89.3% | 14,582 | 315,206 | 1,452,619 |
| 48 | 12 | 432 | 8 | 89.1% | 15,579 | 412,695 | 1,616,898 |
| **pooled** | | **7,473 claim-anchor rows** | **2,876 unique claims** | **90.2%** | **13,434** | **301,096** | **3,360,077** |

Secondary (ultimate-to-settlement) target counts: every open claim has positive ultimate
outstanding; pooled median ultimate outstanding is **116,367**.

### 3.1 Candidate anchors considered (briefly)

Annual anchors T = 4, 8, ..., 84 were scanned read-only. T=4 and T=8 have 167 and 425 open claims
and are too early to be the sole test set but provide the training warm-up for early rolling folds;
T=12–48 give 432–865 open claims each and complete 12-month follow-up; T>=52 fall to 246 open
claims and below, with 1–43 open claims at T>=64. No anchor was selected by looking at model error.

### 3.2 Evaluation population structure

- **7,473 claim-anchor evaluation rows** across **2,876 unique claims** and **10 valuation anchors**.
- Claim cluster sizes: 899 claims appear once, 737 twice, 565 three times, 316 four times, 177
  five times, 87 six times, 48 seven times, 29 eight times, 14 nine times, 4 ten times; mean
  **2.60**, max **10**.
- **Valuation clusters:** 10 anchors, 432–865 rows each. **Accident-year clusters:** 10 accident
  years (all represented; 194–320 unique claims per AY, 549–910 rows per AY). The
  anchor × accident-year grid has 71 populated cells (median 91 rows, max 265, min 1) because
  accident years only enter the population as they occur and early anchors have few mature AYs.
- **Target distribution (primary):** 90.2% of rows have positive 12-month future payment (729 zero
  rows); quartiles 0 / 5,593 / 13,434 / 42,623; p90 161,276; p99 694,955; max 3,360,077. The mean is
  far above the median (heavy right tail), which is why the pre-registered primary metric is median
  absolute error with mean and currency-weighted absolute error as guards.
- **Anchor-observable baseline availability:** `paid_to_date > 0` on 79.8% of rows
  (20.2% zero-paid open claims); latest `OCL > 0` on 100% of SPLICE open-claim rows (the open
  definition). SPLICE has case estimates; SYNTHETIC has none.

### 3.3 Power reading

- The audit ran no model fit and no arm comparison. Counts indicate enough claim-level evaluation
  units for a paired claim-level comparison, but the effective information is limited by 2,876
  claim clusters and only **10 valuation clusters** (and 10 accident-year clusters).
- The raw target's claim-level ICC on `log1p(target)` was estimated at 0.0 (between-claim variance
  below within-claim variance across anchors), but that is not a claim about error clusters. For
  planning only, an 80%-power MDE for a paired binary rate at p0=0.5 is **1.68pp** on 7,473 naive
  rows and **2.71pp** under a conservative assumption that all rows in one claim are perfectly
  correlated (2,876 effective claim clusters). Anchor-level clustering has too few clusters for a
  stable analytic MDE; the protocol therefore uses a two-way claim × valuation cluster bootstrap
  and reports one-way sensitivities, and no confirmatory MDE bar is claimed for median differences.
- The audit explicitly records a limitation: with 10 valuation anchors, anchor-level bootstrap
  uncertainty is coarser than claim-level uncertainty. Results must report both, and a gate pass
  cannot hide an anchor-level failure.

---

## 4. What this audit does and does not establish

- **Establishes:** the exact schemas and hashes of the SPLICE/SYNTHETIC built-in test data; the
  quarter time unit; complete (uncensored) settlement of the built-in portfolio; matched payment
  histories between SPLICE and SYNTHETIC; consistency of case-estimate accounting; feasible rolling
  anchors with 7,473 claim-anchor rows across 2,876 claims and 10 valuation clusters; the target's
  zero-inflation and heavy tail; and the feature-availability/leakage constraints.
- **Does not establish:** any model's accuracy, any signal from case estimates, calibration of any
  distribution, or external validity to real insurer claims. No outcome was scored against any
  model or baseline here.
- **Known caveats carried forward:** SPLICE/SYNTHETIC are synthetic simulators; the built-in
  portfolio is one simulated portfolio with complete claim histories (censoring must be imposed and
  the secondary ultimate target has no observed right-censoring); SYNTHETIC is a payment-only
  mirror, not an independent replicate; only 10 valuation anchors means valuation-cluster inference
  is coarse.

**Next step:** freeze the anchors, features, models, baselines, metrics and gate in
[`claim-level-stage0-protocol.md`](claim-level-stage0-protocol.md) and commit them before running
the classical gate.
