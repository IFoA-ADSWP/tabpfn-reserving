# Pre-registration — Individual-claims Q1 pilot (signed off)

**Status:** **SIGNED OFF** pre-registration, 18 December 2026, branch `docs/individual-claims-audit`; **RUN COMPLETE — REFUTED / No-go** (§11).
Owner sign-off recorded in §9; run record `results/runs/20261218-014211_individual-claims-q1/`. This is a **new study** on a new
claim-level data regime; it is **not** a repair, re-tune, re-scope or extension of the frozen macro
record (the 464-unit `clrd` study and its closed routes R1/R2/R3/P2/P3/E2b/#23 remain frozen and
untouched). No model was fitted and no GPU or paid API was used to write this draft.

**Owner decisions recorded (project owner / team decision, 18 December 2026):**

| Decision | Recorded choice |
|---|---|
| Data | Public **synthetic** data acceptable; **one** dataset only: selected CAS 2025 RFP file `data_claim_detail_no_case_5_F_train.xlsx`; SPLICE / SynthETIC / Zenodo are **not** co-primary arms in this pilot |
| Licence | Licence/data-rights gate **waived by the owner** for public synthetic data (owner decision, **not legal advice**); raw data not committed |
| Foundation model | **TabPFN-3.5 local GPU only** (`tabpfn==9.0.0`). **TabPFN-4 is excluded**: hosted API-only at launch (vendor docs `v4_default`; local inference uses TabPFN-3.5), and **no API access, approval or budget** exists. **No paid API spend is authorised.** |
| Compute | GPU pilot cap **USD 1.50** total, and **≤4 GPU-hours** (whichever comes first); one rented GPU; expected actual likely well under USD 1.50; no model run in this task |
| Roles | No named research-lead or extra role placeholders required; owner = project owner / team decision; concise sign-off below |

---

## 1. Hypothesis, question and scope

**Question.** On the selected CAS 2025 RFP synthetic claim-detail file, with valuation-date
censoring and a fully observed fixed future-payment horizon, can a claim-level TabPFN-3.5 model
produce a predictive distribution of outstanding claim payments that is calibrated at claim and
aggregate levels and competitive on proper scores against classical micro-level and aggregate
triangle baselines?

**Falsifiable hypothesis.** At the frozen rolling-origin valuation dates and 3-year future-payment
horizon, the TabPFN-3.5 claim-level predictive distribution meets the pre-registered claim-level
coverage and tail-miss bars, is not worse than the stronger classical comparator on paired proper
scores without a width excess, and passes the aggregate cell-level pilot band and mean-error
guard; if it misses the powered claim-level bar or the falsifier triggers, the hypothesis is
**REFUTED / No-go** and is not re-tuned.

**Scope.** New individual-claims payment-history study on one public synthetic file; primary
target is aggregate outstanding-claim payments by `(valuation year, accident year)` cell over a
fixed `H=3` horizon; secondary target is the same target at claim level. The study does **not**
re-open the frozen macro cohort, does not use `clrd` triangles as evidence, does not include
SPLICE/SynthETIC/Zenodo, and does not run TabPFN-4 or any hosted API.

**Evidence context (citations in `references.bib`).** Individual-claims reserving literature
motivates a claim-level distributional evaluation rather than point-only accuracy: micro-level
chain ladder/IPW (`calcetero2024ipw`), Aalen–Johansen (`bladt2024aalenjohansen`), mCube
(`menvouta2026mcube`), LSTM (`chaoubi2023lstm`), RL (`avanzi2026rl`), case-estimate/transactional
networks (`avanzi2025caseestimates`), one-shot individual reserving (`richman2026individual`,
`richman2026oneshot`), and classical paid–incurred (`pigeon2014paidincurred`,
`delong2022collective`). The only explicit interval-coverage result read in the scoping pass
(mCube, proprietary RBNS subset) reported under-coverage (`menvouta2026mcube`); no source supplied
a pre-registered multi-level coverage/tail/width audit on public claim-level data. TabPFN
insurance-pricing evidence is negative and names reserving untested (`deprez2026tabpfn`); generic
conditional-density and tabular-FM benchmarks (`cde2026benchmark`, `beyondarena`,
`priorlabs_tabpfn3_report`) motivate checking calibration rather than assuming it. The CAS RFP
page and files are a **data-access source**, not literature evidence (no DOI).

---

## 2. Target definition and valuation-date construction

### 2.1 Frozen data and manifest

- **Dataset:** `data_claim_detail_no_case_5_F_train.xlsx` from the CAS 2025 RFP page
  (`https://www.casact.org/article/data-sets-now-available-research-rfp-forecasting-future-loss-payments-policies-sold-past`),
  downloaded and inspected read-only on 18 December 2026.
- **SHA-256 (original file):** `13103fa9b6626d7bc9cf454589c0719d6fc153293f8ffd9d47e03b9e494febd0`.
- **Canonical parsed-content SHA-256:** `de2c66900277d60d1949db7cf8788ace525c3bf6ed7ce2c2b27624fa53a774d3`
  (rows sorted by `claim_num`, `Cal_Yr`, all columns stringified in file order).
- **Shape:** 69,279 claim-year rows; 35,530 unique claims; accident years 2009–2023; calendar years
  2009–2024; development years 1–16; report lags 1–14; 12 columns.
- **Schema erratum frozen:** the dictionary prose says `0=open, 1=closed`, but the observed data
  are **`open_ind == 1` = open and `open_ind == 0` = closed**. Evidence: transitions are only
  `1→1` and `1→0`; `0` appears only on the terminal row; every terminal `1` row is at `Cal_Yr ==
  2024` (3,198 claims) while terminal `0` rows end in their closure year. All code must assert
  this observed semantics on load.
- **Storage:** raw data remain outside the repository; only manifest/audit/code/results derived
  artefacts may be committed. No raw data files are committed.

### 2.2 Valuation dates and horizon

- **Primary valuation dates:** 31 December of calendar years **`v = 2012..2021`** (10 year-end
  dates). These are the dates for which the fixed `H=3` target is fully observed and there are
  enough open claims (1,391 at 2012 rising to 3,232 at 2021).
- **Primary horizon:** **`H=3`**, target payments in calendar years **`v+1, v+2, v+3`**. Because
  `v+3 <= 2024`, every open claim's H=3 future payment is fully observed through the data cutoff.
- **Excluded from primary:** `v=2024` (no future outcome is observed); `v=2022..2023` (the third
  future year is unobserved); accident years after `v` (not yet occurred); claims unreported at `v`
  (IBNR, see §2.5). `v=2024` is not a scored valuation date.
- **As-of snapshot construction for each `v`:** (i) keep only rows with `Cal_Yr <= v`; mask every
  row with `Cal_Yr > v`; (ii) a claim is reported as-of `v` iff its first row has `Cal_Yr <= v`
  (equivalently `Acc_Yr + Rpt_Yr_Lag - 1 <= v`); (iii) among reported claims, the last kept row
  determines status: `open_ind == 1` = open, `open_ind == 0` = closed; (iv) paid-to-date is
  `Acc_Incr_Payment_Infl` or `_Defl` on that last kept row; (v) target is the sum of
  `Incr_Payment_Infl` or `_Defl` over rows with `v < Cal_Yr <= v+H`. No future `Cal_Yr`,
  `Rpt_Yr_Lag`, `Dev_Yr`, `open_ind`, payment or claim existence after `v` may enter any feature.

### 2.3 Currency/deflating rule

- **Primary currency: deflated.** Target and paid-to-date use `Incr_Payment_Defl` /
  `Acc_Incr_Payment_Defl`. Each row satisfies
  `Incr_Payment_Defl = Incr_Payment_Infl / Accum_Infl_Index_Mid` (mid-year index per calendar
  year), and cumulative deflated payment is the sum of per-year deflated increments. This removes
  the calendar-year inflation path.
- **Secondary sensitivity:** inflated (`Incr_Payment_Infl`), declared before scoring; not a
  substitute for the primary if it fails.

### 2.4 Primary and secondary targets

- **Aggregate target (principal reserving target; pilot-band test):** for each `(v, Acc_Yr)` cell, the deflated sum of H=3 future
  payments over all reported open claims with that accident year. The frozen window has **85 cells**
  across 10 valuation dates and 13 accident-year cohorts; every cell has at least 13 open claims.
  The unit of primary evaluation is the cell (portfolio totals per `v` are reported descriptively
  and are not a powered success-bar unit).
- **Claim-level target (powered calibration target):** the deflated H=3 future payment for each reported open claim
  at `v`. The frozen window has **25,539 open-claim rows** and **16,563 unique claims** (mean 1.54
  valuation-date appearances per claim; maximum 8). Zero-future claims are included: 13,040 of
  25,539 rows (51.1%) have zero H=3 future payment.
- **Open-claim inclusion:** all reported claims with observed `open_ind == 1` at `v`; include
  claims with zero paid-to-date and zero future payment; no paid-to-date threshold; no size,
  severity or outlier exclusion; no winsorization; no dropping sparse cells.
- **IBNR boundary:** **primary excludes IBNR.** IBNR claims are unreported at `v` and have no
  as-of claim-level features. **Secondary total-reserve target only:** RBNS plus observed IBNR
  (claims with `Acc_Yr <= v` and first `Cal_Yr > v`, reported by 2024), using a declared aggregate
  IBNR component and an explicit right-censoring caveat (claims reported after 2024 are absent).
  No claim-level IBNR features. Observed IBNR is large (in the frozen window, £297.8M inflated
  versus £103.8M for RBNS open claims), so it is secondary only and must not be silently mixed into
  the primary claim-level target.
- **Exclusions:** no other CAS files or scenario variants; no SPLICE/SynthETIC/Zenodo; no claims
  closed by `v`; no unreported claims from primary; no `v=2024`; no post-outcome exclusions; no
  re-scoping after seeing outcomes. Reopenings/recoveries/negative payments do not occur in this
  file.

---

## 3. Feature and leakage rules

### 3.1 Features (all as-of `v`)

Every feature is computed only from rows with `Cal_Yr <= v` and only for claims reported by `v`.
Pre-specified claim-level features:

- `Acc_Yr` (accident year; categorical/group identifier, declared as such);
- `Rpt_Yr_Lag` (report year lag; known at report; categorical/group);
- `Exp_Cnt` (earned exposure for the accident year; known at `v`);
- `age_at_v = v - Acc_Yr + 1` (development age in years; derived only from as-of facts);
- `years_reported = v - (Acc_Yr + Rpt_Yr_Lag - 1) + 1` (open duration);
- paid-to-date deflated and inflated at `v` (from last kept row), paid-to-date zero indicator,
  and cumulative number of prior payment years;
- `Cal_Yr = v` is implicit in the fold and not a free future feature.

`claim_num` is an identifier only and is **not** a feature (its components `Acc_Yr`, `Rpt_Yr_Lag`
are already declared; the numeric suffix must not leak ordering). No case estimates exist; no
future `Cal_Yr`, `Rpt_Yr_Lag`, `Dev_Yr`, `open_ind`, payment increment, closure year or claim
existence after `v` may be used. Aggregate models use only the as-of induced triangle/cohort
aggregates built from `Cal_Yr <= v` rows.

### 3.2 Printed as-of audit

Every fold/snapshot must print and assert before fitting or scoring:

1. row count before and after masking `Cal_Yr > v`;
2. maximum `Cal_Yr` in the kept snapshot `<= v` and maximum implied report year
   `Acc_Yr + Rpt_Yr_Lag - 1 <= v`;
3. `open_ind` observed semantics: transitions only `1→1`/`1→0`, terminal `1` rows at `Cal_Yr ==
   2024`, terminal `0` rows ending at closure year;
4. counts of reported/open/closed/IBNR claims and `(v, Acc_Yr)` cells; minimum cell size;
5. target rows strictly satisfy `v < Cal_Yr <= v+3` (and `v+3 <= 2024`);
6. snapshot hash and manifest SHA-256 checked against the frozen value;
7. feature matrix contains no future-dated or target-derived column.

A failed assertion is a **stop**, not a warning.

### 3.3 Rolling-origin splits and shared folds

All arms share identical folds, training origins, query units, targets and realised futures; there
is no random claim-level k-fold and no fold-specific arm exclusion. Rolling-origin folds use an
embargo of `H=3` years: for test origin `v`, training origins are `u <= v-3`, so every training
target ends at or before `v`.

| Fold | Role | Test/query origin `v` | Training origins `u` | Target window |
|---|---|---:|---|---|
| V | validation / pipeline & leakage audit only | 2015 | 2012 | 2016–2018 |
| T1 | test | 2016 | 2012–2013 | 2017–2019 |
| T2 | test | 2017 | 2012–2014 | 2018–2020 |
| T3 | test | 2018 | 2012–2015 | 2019–2021 |
| T4 | test | 2019 | 2012–2016 | 2020–2022 |
| T5 | test | 2020 | 2012–2017 | 2021–2023 |
| T6 | test | 2021 | 2012–2018 | 2022–2024 |

Test folds T1–T6 cover **17,712 open-claim rows**, **11,769 unique claims**, **63 `(v, Acc_Yr)` cells** and **6 portfolio
totals**; validation fold V is only a pipeline/leakage smoke test (its training set is small) and
**must not be used to select, tune or alter any arm**. All arms are pre-specified; if any
hyperparameter selection is later wanted, it requires a new pre-registration, not a validation
re-scope. The final run records per-fold commands, seeds, revisions, environment and snapshots.

### 3.4 Compute practicality and in-context sampling (declared before any run)

TabPFN-3.5 local GPU (`tabpfn==9.0.0`) is run per fold on the claim-level rows. To bound GPU time
within the USD 1.50 cap, **pre-declare**: context cap **`N_ctx = 8,000` training claim rows per
fit**; if a fold's training pool exceeds 8,000 rows, draw a deterministic stratified sample by
accident year and training origin with fixed seed `20261218`; if at or below 8,000 rows use all
training rows. **Query all open claims in the test origin** (no query subsampling). Use **500
predictive draws per claim** (fixed seed) for claim-level quantiles and for Monte Carlo summation
to cell/portfolio aggregate predictive distributions. No context or query sampling may be changed
after seeing outcomes; if the GPU/time cap is reached, stop and record partial/UNTESTED, not a
silently smaller evaluation. Training pools for T1–T6 are 3,280 to 16,125 open-claim rows before
sampling; test query sizes are 2,691 to 3,232 open claims.

---

## 4. Model arms (paired on identical folds and realised futures)

All arms run on the same folds, claims/cells and realised targets. Every arm must produce a
predictive distribution (not only a point) so proper scores and coverage are comparable; where a
classical method only defines a point, its predictive distribution must be a pre-declared
residual/bootstrap distribution, not an ad-hoc post-hoc interval.

### 4.1 Classical baseline set

1. **Aggregate induced-triangle baselines (required where defined):** build the deflated paid
   cumulative triangle by accident year and development year from rows with `Cal_Yr <= v` using
   `chainladder==0.10.1`; run **Chain Ladder**, **Mack** and **ODP bootstrap** on the induced
   triangle. Pre-declare how the H=3 future-payment target is read from the triangle (project
   cumulative payments and take the next-3-development-year increments for each accident year;
   for Mack/ODP use the predictive distribution of those increments). If a cell/triangle is not
   defined for an origin (too few rows/columns), record NA and report the NA rate; do not impute or
   drop the unit from paired comparisons after seeing results.
2. **Paid-to-date anchor (required):** claim-level point predictor = paid-to-date at `v`; because
   paid-to-date is nearly always zero and near-constant in this file, its predictive distribution
   is the training empirical residual distribution added to paid-to-date (pre-declare residual
   pooling by accident-year/report-lag cell or globally). This anchor is expected to be weak and
   is included to expose the closure-lump/zero-information structure.
3. **Latest case estimate anchor:** **not available** in the CAS files (no case-estimate columns);
   record as N/A/UNTESTED, not approximated with future payment.
4. **Per-exposure mean anchor (required):** training-origin mean future H=3 payment per exposure
   (by accident-year/age cell, with fallback to portfolio mean) with training empirical residual
   distribution.
5. **Micro-level classical comparator (feasibility-gated):** IPW micro-level chain ladder
   (`calcetero2024ipw`) and/or Aalen–Johansen (`bladt2024aalenjohansen`) implemented on local CPU
   if feasible before the run; if not feasible without extra budget or material delay, record the
   arm **UNTESTED** and do not substitute an unregistered comparator post hoc.
6. **Simple claim-level models (required/costed):** a claim-level GLM (zero-hurdle/lognormal or
   Tweedie-type with pre-declared features and residual/bootstrap predictive distribution) on
   local CPU; a tree/GBM comparator on local CPU if feasible; an FNN comparator only if it fits
   inside the same USD 1.50 cap and is declared before the run. All are paired on the same folds.

### 4.2 Foundation-model arm: TabPFN-3.5 local GPU only

- **Arm:** `TabPFNRegressor` from `tabpfn==9.0.0` (TabPFN-3.5 family), local GPU inference, pinned
  environment (`numpy==2.5.3`, `pandas==2.3.3`, `scikit-learn==1.6.1`), default inference
  configuration; no tuning on test; no API calls; no Thinking-mode API; no fine-tuning.
- **Task:** claim-level regression of the deflated H=3 future payment on the as-of features in
  §3.1, fitted per fold on the training origins with the context cap in §3.4; obtain 500
  predictive draws per query claim; form claim-level predictive quantiles and cell/portfolio
  aggregate predictive distributions by summing the claim draws (pre-declare the draw coupling;
  independent claim draws within cell is primary, with a cluster-aware sensitivity).
- **Model-era pinning:** only TabPFN-3.5 (`tabpfn==9.0.0`) is run. **TabPFN-4 is excluded** and
  must not be run: vendor documentation checked 18 December 2026 (`https://docs.priorlabs.ai/models`)
  states TabPFN-4 is the hosted API default (`v4_default`) with no downloadable local weights at
  launch, and local inference uses TabPFN-3.5. There is no API access, approval or budget; no paid
  API spend is authorised. Do not mix TabPFN-3.5 numbers with TabPFN-4, legacy v2, or the frozen
  macro record.

---

## 5. Metrics

All metrics are computed per fold and pooled across folds with paired units and the same realised
futures; report both cell-level and claim-level results, and portfolio totals descriptively.

- **Proper scores:** CRPS (or equivalent proper score) and pinball loss at quantiles 0.05, 0.25,
  0.50, 0.75, 0.95 (and interval score at 50/75/90/95/99%); lower is better. Report paired
  differences vs each baseline with cluster-bootstrap CIs.
- **Empirical coverage and tail asymmetry:** coverage at nominal **50/75/90/95/99%**; **separate
  upper and lower tail-miss rates** at each level (nominal one-sided miss = `(1-level)/2`, e.g.
  2.5% at 95%). Report PIT/rank histogram if feasible.
- **Width and point accuracy:** median interval width and width relative to point/strongest
  baseline at each nominal level; claim-level and aggregate bias, MAE, RMSE, relative OCL /
  zero-safe relative error with a declared zero rule; aggregate total error; paired
  closer-than-baseline rate. Never use percentage error where truth is zero without the declared
  rule.
- **Uncertainty and clustering:** claim-cluster and accident-year/period cluster-bootstrap 95% CIs
  (10,000 resamples; report design effects/ICC); valuation dates are paired rolling units, not
  independent; portfolio totals are not treated as 10 independent replicates. State the noise
  floor before comparing arms; report paired differences and realised futures.
- **Primary/secondary reporting:** primary target is the aggregate `(v, Acc_Yr)` cell; secondary
  is the claim-level target. Because the audit shows aggregate-cell precision is marginal (§6),
  the powered calibration bar is on claim level and the aggregate cell-level bar is a pilot/gross
  error check; both are reported side by side, never silently swapped.

---

## 6. Success bar and falsifier (owner-approved 18 December 2026)

**Status of this section:** numeric thresholds are **approved for this pilot** by the owner on
18 December 2026, with the power audit in `docs/individual-claims-audit.md` in hand. No bar may be
moved after seeing outcomes.

### 6.1 Approved powered claim-level bar (17,712 test rows / 11,769 unique claims)

- **Coverage:** 90% and 95% coverage within **±3 percentage points** of nominal; 50% and 75%
  within ±5pp; 99% within ±5pp (extreme-tail events are thin: only 9 claims exceed £50,000 in the
  full window, so the 99% claim is explicitly power-limited).
- **Separate tail misses:** at 95%, each one-sided tail miss **≤5%** (nominal 2.5%); at 90% each
  ≤7.5%; at 99% each ≤2% (nominal 0.5%) — placeholders to confirm; report upper and lower
  separately, never pooled.
- **Proper scores:** paired CRPS and pinball at the declared quantiles **at least as good as the
  stronger classical comparator** (pre-declare non-inferiority/paired-difference rule; placeholder
  e.g., paired mean CRPS difference CI not materially positive, margin to be fixed by owner).
- **Width cap:** median 95% interval width **no more than 1.10×** the stronger comparator (and
  1.25× at 99%); **no-widening-no-result:** a coverage gain achieved only by widening, with worse
  proper score or width above cap, is **not** success.
- **Mean-error guard:** per fold, aggregate predicted mean within **±10%** of realised aggregate
  (and no worse than the stronger classical comparator by a pre-declared margin); no mean blowup
  on cell/claim tails — placeholder, owner to confirm.

### 6.2 Approved aggregate cell-level bar — Option A pilot band (63 test cells across 6 folds)

- **Power reality:** with 63 test cells (85 in the full window), binomial SE at 95% is ≈2.7pp
  unclustered and ≈3.9–5.5pp with design effect 2–4; a strict ±3pp aggregate coverage bar is
  **not reliably powered**. Portfolio totals (6 test dates: SE ≈8.9pp at 95% unclustered; 10 in
  the full window: ≈6.9pp) are descriptive only.
- **Approved option A (pilot band):** 95% coverage within **±8pp** (not below 87%), 90% within
  ±8pp, each 95% tail miss ≤10%, proper scores/width/mean-error guard as in §6.1. This tests gross
  aggregate miscalibration, not ±3pp. Owner approved 18 December 2026.
- **Not approved (option B, strict ±3pp aggregate/portfolio bar):** with this single file the
  protocol **cannot be powered**; if that bar were required, record **UNTESTED** and do not run it
  as a confirmatory test. A new ticket/design (more independent data or a different target) would
  be required; do not re-scope this one after outcomes.
- **Falsifier (aggregate):** under option A, 95% coverage outside the approved band, or a 95%
  tail miss above the approved cap, or proper score worse than the stronger comparator without a
  width advantage, or mean-error guard breach → **REFUTED / No-go** for the aggregate clause.

### 6.3 Overall verdict and stop rules

- **REFUTED / No-go** if any powered claim-level bar in §6.1 is missed (coverage outside band,
  one-sided 95% tail miss >5%, proper score worse without width advantage, width cap breached,
  mean-error guard breached) or the aggregate clause (under option A) is missed; record once and
  do not re-tune.
- **UNTESTED** if the owner keeps a strict ±3pp aggregate/portfolio bar without a powered design,
  or if the data/manifest/as-of gate fails, or if budget/time cap stops the run before scoring;
  record the reason and keep the bar on record.
- **No re-tuning after outcome.** A moved bar is a new ticket, not an edit of this one. A
  coverage-only widening is never a success.

---

## 7. Compute plan and cost cap

| Item | Frozen/planned value |
|---|---|
| Hardware | One rented GPU for TabPFN-3.5 local inference only; classical baselines and GLM/tree on local CPU |
| GPU budget cap | **USD 1.50 total hard cap** (expected actual likely well under USD 1.50); no paid API spend; no TabPFN-4/API calls |
| GPU time cap | **≤4 GPU-hours**; stop at **USD 1.50 or 4 GPU-hours, whichever comes first** (owner-confirmed 18 December 2026) |
| TabPFN fits | Validation fold V plus test folds T1–T6 (7 fits maximum); context cap 8,000 rows; query all test open claims; 500 draws per claim; fixed seed `20261218` |
| Classical/CPU | Chain Ladder/Mack/ODP (`chainladder==0.10.1`), paid-to-date/per-exposure anchors, claim-level GLM, optional tree/micro-level comparator on local CPU |
| Stop rule | Stop immediately if spend reaches USD 1.50, GPU time reaches 4 hours, or any manifest/as-of assertion fails; record partial result/UNTESTED; no extra spend or post-outcome re-tuning without a new owner approval |
| Logging | Record GPU type/rate, wall-clock, spend, git revision, package versions, seeds, commands, snapshots and hashes in `results/runs/<run-id>/` with `FINDINGS.md`, manifest and artifact JSON |

No compute has been spent in this task; the plan is a ceiling for the later, separately approved
run.

---

## 8. Data/manifest gate and explicit UNTESTED/stop conditions

**Go gate (all must pass before any fit or scoring):**

1. Frozen manifest includes the selected file name, CAS URL, retrieval date, SHA-256
   `13103fa9b6626d7bc9cf454589c0719d6fc153293f8ffd9d47e03b9e494febd0`, canonical parsed SHA-256
   `de2c66900277d60d1949db7cf8788ace525c3bf6ed7ce2c2b27624fa53a774d3`, row/claim counts, schema,
   observed `open_ind` semantics, owner licence-waiver decision and storage location outside the
   repository; no raw data committed.
2. As-of/leakage audit (§3.2) passes on every fold with printed assertions; manifest hash matches.
3. Environment pins (`tabpfn==9.0.0`, `chainladder==0.10.1`, `numpy==2.5.3`, `pandas==2.3.3`,
   `scikit-learn==1.6.1`, Python ≥3.10) and git revision recorded; no model-era mixing.
4. Owner sign-off on this protocol (recorded in §9: Option A aggregate pilot band, claim-level
   thresholds, USD 1.50 / 4 GPU-hour cap); power confirmation recorded in the audit.
5. No API access, no paid API spend, no TabPFN-4, no extra files/scenarios.

**Explicit UNTESTED/stop conditions:**

- Manifest SHA-256/schema mismatch, `open_ind` semantics not reproduced, missing/duplicate
  claim-year rows, or any as-of assertion failure → **UNTESTED / stop**; do not fit or score.
- Target window extends beyond 2024 or is not fully observed for the chosen `H` → **stop**; do not
  silently shorten or switch targets.
- Power insufficient for the chosen aggregate bar (including strict ±3pp aggregate/portfolio bar
  on this single file) → record **UNTESTED**; do not run a knowingly underpowered confirmatory
  test.
- Budget/time cap reached, or a declared comparator (micro-level IPW/AJ, FNN) infeasible → record
  **UNTESTED** for that arm/run; do not substitute post hoc.
- Any post-outcome change to bar, folds, features, target, arms or exclusions → invalid; open a new
  pre-registration instead.

---

## 9. Owner sign-off

**Owner:** project owner / team decision (no named research-lead or extra role placeholders
required). **Status: SIGNED OFF — 18 December 2026.**

| Sign-off item | Recorded / owner confirmation |
|---|---|
| Synthetic/public data accepted; licence gate waived (owner decision, not legal advice); raw data not committed | Recorded 18 Dec 2026 |
| Single primary dataset: CAS file `data_claim_detail_no_case_5_F_train.xlsx`, SHA-256 frozen | Signed off 18 Dec 2026 |
| TabPFN-3.5 local GPU only (`tabpfn==9.0.0`); TabPFN-4 hosted API excluded; no API budget/approval; no paid API spend | Recorded 18 Dec 2026 |
| GPU cap USD 1.50 total and ≤4 GPU-hours (whichever first), one rented GPU; stop rule | Signed off 18 Dec 2026 |
| Aggregate bar choice: **option A pilot band** (±8pp at 90/95; 95% tail miss ≤10%) | Signed off 18 Dec 2026 |
| Claim-level thresholds, tail caps, width cap, mean-error guard (§6.1) | Signed off 18 Dec 2026 |
| No re-tuning after outcome; moved bar = new ticket | Recorded |
| Owner signature / date | Project owner / team decision — 18 December 2026 |

---

## 10. Reference and data-source record

- Literature keys cited: `calcetero2024ipw`, `bladt2024aalenjohansen`, `menvouta2026mcube`,
  `chaoubi2023lstm`, `avanzi2026rl`, `avanzi2025caseestimates`, `richman2026individual`,
  `richman2026oneshot`, `pigeon2014paidincurred`, `delong2022collective`, `deprez2026tabpfn`,
  `cde2026benchmark`, `beyondarena`, `priorlabs_tabpfn3_report`, `avanzi2021synthetic`,
  `avanzi2023splice`, `avanzi2024syntheticpkg`, `avanzi2024splicepkg`, `avanzi2025reservingrnn`.
  All are existing entries in `references.bib`; no new reference was added.
- CAS RFP page and data dictionary/background/addendum: data-access sources without a DOI, not
  literature evidence. Vendor model-availability statement:
  `https://docs.priorlabs.ai/models` (checked 18 December 2026) — TabPFN-4 is API-default
  (`v4_default`) with no downloadable local weights at launch; local inference uses TabPFN-3.5.
- Audit companion: `docs/individual-claims-audit.md` (read-only schema/censoring/power audit,
  18 December 2026). No raw data committed; no model fit/GPU/API/scoring performed.

## 11. Outcome — run recorded 18 December 2026

**Verdict: REFUTED / No-go.** Run record: [`results/runs/20261218-014211_individual-claims-q1/`](../results/runs/20261218-014211_individual-claims-q1/) (`artifact.json`, `manifest.json`, `FINDINGS.md`; the remote run directory was named `run_out`). No pre-registered bar or threshold was changed after the run.

**Execution.** One rented RTX PRO 4000 Blackwell (24 GB), local `tabpfn==9.0.0`, `chainladder==0.10.1`, `numpy==2.5.3`, `pandas==2.3.3`, `scikit-learn==1.6.1`, `torch==2.11.0+cu128`; data SHA-256 matched the frozen file. All seven folds (V and T1–T6) completed in **150 s** of fitting; total script elapsed 1,219 s (mostly the 10,000-resample cluster bootstraps); estimated in-script spend **$0.0785** at $0.2319/hour, well under the **$1.50** cap (instance provisioning/teardown adds a few cents). All 500-draw distributions used the model's own `bar-bins` route.

**Pooled test results (T1–T6 only; n = 17,712 claim rows, 11,769 unique claims, 63 cells):**

| Level | Metric | TabPFN-3.5 | Stronger baseline | Bar / result |
|---|---|---:|---:|---|
| Claim | coverage 50 / 75 / 90 / 95 / 99 | **0.230 / 0.783 / 0.884 / 0.921 / 0.964** | paid-to-date 0.589 / 0.684 / 0.781 / 0.849 / 0.910 | 50% outside ±5pp; 75/90/95/99 inside their bands |
| Claim | upper / lower 95% tail miss | **0.0795 / 0.0000** | 0.102 / 0.048 | upper > 5% cap; lower passes |
| Claim | CRPS / pinball | **2,291.9** / mixed | 2,403.1 / mixed | CRPS better; pinball worse at q05/q25/q50 -> fails pinball check |
| Claim | median 95% width | 8,816.8 | 8,696.0 | within 1.10× cap |
| Claim | aggregate mean error | 44.84M predicted vs 57.84M actual | 36.10M predicted | relative error 0.225 > 0.10 cap -> mean-error guard fails |
| Cell | coverage 50 / 75 / 90 / 95 / 99 | **0.095 / 0.206 / 0.254 / 0.349 / 0.429** | tree 0.032 / 0.127 / 0.127 / 0.190 / 0.349 | 90/95 far below ±8pp pilot band |
| Cell | upper / lower 95% tail miss | **0.302 / 0.349** | tree 0.286 / 0.524 | both > 10% cap |
| Cell | CRPS / width 95 | **290,209 / 179,511** | tree 214,898 / 146,519 | CRPS and both width caps fail |

**Bar summary:** **10 of 24 checks passed; 14 failed.** Failed: claim 50% coverage; claim upper-tail misses at 90/95/99; claim pinball; mean-error guard; and every aggregate-cell bar (90/95 coverage, both 95% tail misses, CRPS, pinball, 95%/99% width caps).

**Interpretation.** At claim level, TabPFN-3.5 was substantially better centred than the paid-to-date anchor on 90/95 coverage (0.884/0.921 vs 0.781/0.849) and had lower CRPS, but it remained one-sided at the upper tail and failed the pre-registered 50% coverage, tail-miss, pinball and mean-error bars. At aggregate cell level it failed every bar, including proper scores and width against the tree baseline. Under §6.3 this is a recorded **REFUTED / No-go**: the claim-level and aggregate-cell distributions are not calibrated to the pre-registered bars, and the route is not re-tuned. The frozen macro record is unchanged.
