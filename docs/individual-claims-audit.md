# Individual-claims extension — read-only schema, censoring and power audit

**Status:** read-only audit, 18 December 2026, branch `docs/individual-claims-audit`. This is a data
audit and feasibility note, **not** a signed-off pre-registration and **not** an experiment. No model
was fitted, no GPU was used, no paid API was called, no outcome was scored against a model, and the
frozen paper, evidence, code and results are unchanged. Raw CAS files were downloaded to a temporary
directory for inspection only and are **not** committed to the repository.

**Owner decisions recorded on 18 December 2026** (project owner / team decision; not legal advice):

- Public **synthetic** claim-detail data is acceptable for this study; the licence/data-rights gate
  is **waived by the owner** for public synthetic data. Raw files are still not committed.
- **One dataset only** for the Q1 pilot: the CAS 2025 RFP synthetic claim-detail files. The single
  file best supported by this audit is selected as primary and its hash is frozen in the manifest
  below. SPLICE / SynthETIC / Zenodo are **not** co-primary arms in this pilot.
- **TabPFN-3.5 local GPU only** (`tabpfn==9.0.0`). **TabPFN-4 is excluded**: vendor documentation
  checked at source on 18 December 2026 says TabPFN-4 is the hosted-API default (`v4_default`) with
  no downloadable local weights at launch; local inference uses TabPFN-3.5. No API access, approval
  or budget exists, and no paid API spend is authorised.
- GPU spend is authorised for a later, separately approved run with a pilot cap of **USD 1.50**
  and ≤4 GPU-hours (whichever comes first; one rented GPU; expected actual likely well under
  USD 1.50). **No model run occurred in this task.**
- No named research-lead or extra role placeholders are required; the owner is the project owner /
  team decision. Sign-off is kept concise in the draft pre-registration.

**Bottom line.** The selected file (`data_claim_detail_no_case_5_F_train.xlsx`, SHA-256
`13103fa9b6626d7bc9cf454589c0719d6fc153293f8ffd9d47e03b9e494febd0`) is usable for a bounded Q1
pilot, but the audit found three findings that materially change the scoping brief's reading:

1. **`open_ind` is reversed in the data dictionary's prose.** Empirically `open_ind == 1` means
   **open** and `open_ind == 0` means **closed** (all terminal `1` rows are at `Cal_Yr == 2024`; `0`
   appears only on the terminal row and ends at the closure year). The scoping brief's example
   count for file 6 (`2,202 closed, 33,328 open`) is therefore inverted; the observed count is
   **2,202 open and 33,328 closed** at 31 December 2024.
2. **Almost all payment is a closure lump.** In file 5, closed claims paid £109.5M deflated in
   total, of which essentially all is in the final closure row; open claims have almost no
   paid-to-date (across the H=3 window, paid-to-date sums to £14,489 over 25,539 open-claim rows,
   mean ≈ £0.57 per open claim). A paid-to-date anchor is therefore nearly constant at zero. There
   are no case estimates and no claim covariates beyond accident year, report lag, exposure count
   and a claim identifier.
3. **The 31 December 2024 censoring date prevents an ultimate-to-settlement target from being
   observed.** A fixed **3-year future-payment horizon** (`H=3`, payments in calendar years
   `v+1..v+3`) is fully observed for valuation years `v = 2012..2021`. That window gives **25,539
   open-claim rows**, **16,563 unique claims**, **85 accident-year cells** across **10 valuation
   dates** and **13 accident-year cohorts**. Claim-level calibration is reasonably powered;
   aggregate cell-level calibration is marginal (85 cells, 63 if only test folds are used);
   portfolio-total calibration (10 valuation dates) is **not** powered for a ±3pp coverage bar.
   The five CAS files also share claim identifiers and histories, so they are scenario variants of
   one simulated portfolio rather than five independent datasets; using one file avoids
   pseudo-replication.

**Pilot credibility.** A bounded pilot is credible **only** if its primary powered success bar is
claim-level calibration and its aggregate cell-level bar is set to what 63–85 cells can support; a
strict ±3pp aggregate/portfolio coverage bar should be recorded **UNTESTED**, not run as if powered.
The draft pre-registration states this stop condition explicitly.

---

## 1. Dataset files, hashes and selection

Source page (data-access source, not literature evidence):
`https://www.casact.org/article/data-sets-now-available-research-rfp-forecasting-future-loss-payments-policies-sold-past`
(linked files inspected 18 December 2026). Supporting documents: data dictionary
(`data_dictionary_rfp_claim_detail_05_13_2025.docx`), background
(`Longtitudinal_RFP_Background.docx`) and addendum
(`Reserves_RFP_Longitudinal_Case_Study-Addendum.pdf`). The page provides only `_train` files; no
test/scoring files were evident.

### 1.1 Files inspected and SHA-256 hashes (temporary copies, not committed)

| File | Format | Data rows | Unique claims | SHA-256 (original downloaded file) |
|---|---|---:|---:|---|
| `data_claim_detail_no_case_2_F_train.xlsx` | xlsx | 64,178 | 32,747 | `a7f64d6b4537b95c8dfeaff5d86f6296e54b8ca63f35aa129eb5188d4b2852c0` |
| `data_claim_detail_no_case_3_F_train.xlsx` | xlsx | 64,178 | 32,747 | `b567069d2e2954557a4b33eb97dc752530b1e8cf0496e9ecbad973c254d35b69` |
| `data_claim_detail_no_case_4_F_train.xlsx` | xlsx | 64,178 | 32,747 | `b6b4723f1345893236c63264c948c4ed7b0e3cbd50f95fceeefccb5794f615f9` |
| **`data_claim_detail_no_case_5_F_train.xlsx` (selected)** | **xlsx** | **69,279** | **35,530** | **`13103fa9b6626d7bc9cf454589c0719d6fc153293f8ffd9d47e03b9e494febd0`** |
| `data_claim_detail_no_case_6_F_train(Sheet1).csv` | csv | 69,279 | 35,530 | `89025d337df7a3f946c068a2d672e936cb95c2216c9db4aa340326a2e64920d6` |
| `data_dictionary_rfp_claim_detail_05_13_2025.docx` | docx | — | — | `cb98e24c5c634119bb6e2fdfaa0002520256003434aff11bfa16c5cf2f9cdd36` |
| `Longtitudinal_RFP_Background.docx` | docx | — | — | `8628e0f8d17a087df092e3ad438ba1d53749a474287de8b04092f72a9516bc37` |
| `Reserves_RFP_Longitudinal_Case_Study-Addendum.pdf` | pdf | — | — | `ce68343b4a6df92737682a4b46fec49d3748a95d6e23f4ee2639fbd4fd579092` |

The selected file's canonical parsed-content SHA-256 (rows sorted by `claim_num`, `Cal_Yr`, all
columns stringified in file order; computed from the xlsx, not the source zip) is
`de2c66900277d60d1949db7cf8788ace525c3bf6ed7ce2c2b27624fa53a774d3` (MD5
`512b4a7987a322b953e847fd0ba9c83d`). File 6 is the only CSV: its values are rounded to roughly 8
significant digits (maximum cumulative-payment discrepancy ≈ `9.5e-6`), whereas files 2–5 retain
full spreadsheet precision. File 5 was selected because it has the largest claim count, the
largest number of open claims at 31 December 2024 (3,198), the largest H=3 open-claim row count
(25,539 in the frozen 2012–2021 window), the largest unique-claim count in that window (16,563),
the most populated tail (383 claims with H=3 future payment > £25,000 and 9 > £50,000), and full
xlsx precision.

### 1.2 Cross-file structure and independence warning

All five files have the same 12 columns, the same `Exp_Cnt` by accident year (980, 1,000, 970,
1,020, 1,030, 990, 1,050, 1,030, 1,010, 1,080, 1,040, 1,000, 1,020, 990, 1,030 for 2009–2023),
and the same accident/calendar ranges. They are **not independent**:

- Files 2, 3 and 4 share the identical set of 32,747 claim identifiers; files 5 and 6 share 35,530
  identifiers; 32,720 identifiers overlap between the two groups. Global unique claim identifiers
  across all five files: **35,557**, against a sum of 169,301 per-file claims.
- Files 2 and 3 have identical history structure for all 32,747 claims but differ in total payment
  on 8,091 claims; files 2 and 4 differ in history structure on 6,028 claims; files 5 and 6 differ
  on 6,710 claims.
- The inflation index differs by scenario: files 2, 4 and 5 share one index path (2009 ≈ 1.0287 to
  2024 ≈ 1.6473); file 3 has a higher path from 2019 onward (2024 ≈ 1.7526); file 6 matches the
  higher path but is rounded.
- Scenario identities are not labelled on the CAS page. Pooling the five files would treat
  correlated scenario variants as independent replicates; the owner's single-file decision removes
  that pseudo-replication from the Q1 pilot.

---

## 2. Schema, quality and consistency audit

### 2.1 Columns and observed ranges

Every file has 12 columns: `Acc_Yr`, `Rpt_Yr_Lag`, `Exp_Cnt`, `claim_num`, `open_ind`, `Dev_Yr`,
`Cal_Yr`, `Accum_Infl_Index_Mid`, `Incr_Payment_Infl`, `Acc_Incr_Payment_Infl`,
`Acc_Incr_Payment_Defl`, `Incr_Payment_Defl`. For file 5:

- Accident years 2009–2023; calendar years 2009–2024; development years 1–16; report lags 1–14.
- 69,279 claim-year rows; 35,530 unique claims; one row per claim per calendar year from report
  year through closure (no gaps).
- No missing values, no duplicate `(claim_num, Cal_Yr)` rows, no negative payments or recoveries.
- Consistency checks all pass (file 5): `Cal_Yr == Acc_Yr + Dev_Yr - 1`; `Rpt_Yr_Lag` constant per
  claim; first report calendar year `== Acc_Yr + Rpt_Yr_Lag - 1`; no rows after `open_ind == 0`;
  cumulative inflated/deflated columns equal the running sum of increments to floating-point
  precision. Files 2–5 pass to ≈ `1e-11`; file 6 (CSV) to ≈ `1e-5` because of rounding.
- `Exp_Cnt` is constant within accident year and identical across files.
- `claim_num` has the form `Acc_Yr_Rpt_Yr_Lag_Index`; it is an identifier, not a substantive
  covariate, and should not be used as a model feature except through its declared components.
- No case estimates, no transaction-level dates, no claim covariates (no severity/type/coverage),
  no reopenings and no recoveries are present. This is a payment-only annual history.

### 2.2 `open_ind` semantics — dictionary prose is inverted

The data dictionary states: “A value of 0 indicates that the claim is still open. A value of 1
indicates that claim has been closed.” The observed data show the opposite:

- Across file 5, the only transitions are `1→1` (36,947 row pairs) and `1→0` (32,332 row pairs);
  there are no `0→1` or `0→0` transitions, and `0` occurs only on the terminal row of a claim.
- Every terminal row with `open_ind == 1` is at `Cal_Yr == 2024` (3,198 claims in file 5). Terminal
  rows with `open_ind == 0` end in their actual closure year (2009–2024).
- Claims ending with `open_ind == 1` have low ever-paid rates (file 5: 330 of 3,198, ≈10.3%) and
  are concentrated in recent accident years; claims ending with `open_ind == 0` have a 54.2%
  ever-paid rate (17,535 of 32,332). That is the pattern of open versus closed claims, not the
  reverse.
- The dictionary's “records end in the year closed” rule is consistent only with **`0 = closed`,
  `1 = open`**. The prose should be treated as a known erratum; every pipeline must assert the
  observed semantics on load. The scoping brief's file-6 example (`2,202 closed, 33,328 open`) is
  corrected here to **2,202 open, 33,328 closed**.

### 2.3 Payment timing, zero rates and tail shape

The simulated payment process is strongly back-loaded: for closed claims in file 5, total payments
are £157.7M inflated / £109.5M deflated; essentially all of it is paid in the closure row (closure
rows sum to £157.70M inflated; all pre-closure rows of closed claims sum to £12,947), while
pre-closure payments are negligible. Open claims have almost no paid-to-date: across the frozen
H=3 window, 25,539 open-claim rows have 2,593 positive paid-to-date values and a total paid-to-date
of only £14,489 (mean ≈ £0.57; maximum ≈ £24). This means:

- A paid-to-date anchor is almost a zero constant; it carries very little signal.
- Future payment is zero for about half of open claims and a closure lump for the other half
  (file 5 H=3 window: 12,499 positive / 13,040 zero, 51.1% zero).
- Tail summaries are moderate, not extreme: H=3 claim-level future payment has p50 £0, p90
  £11,582, p95 £17,284, p99 £28,385, max £72,156; top 1% of claims account for 8.7% of total
  future payment; 383 claims exceed £25,000 and only 9 exceed £50,000.
- Row-level zero-increment rate is 72.5% (50,201 of 69,279 rows); claim-level ever-paid rate is
  50.3% (17,865 of 35,530).

### 2.4 Inflation and deflation fields

`Accum_Infl_Index_Mid` is a single mid-year index per calendar year (file 5: 1.028715 in 2009
rising to 1.647349 in 2024). Every payment row satisfies
`Incr_Payment_Defl = Incr_Payment_Infl / Accum_Infl_Index_Mid` (to floating-point precision).
Cumulative deflated payment is the **sum of per-year deflated increments**, not cumulative
inflated payment divided by the current-year index. The draft pre-registration chooses deflated
currency as primary and inflated as a sensitivity, because the deflated column removes the
calendar-year inflation path and is the natural real-currency target.

---

## 3. Censoring and as-of snapshot construction

The file is censored at 31 December 2024: open claims have no rows after 2024, and claims reported
after 2024 are absent. The data dictionary explicitly notes that additional claims may be reported
for an accident year after 31 December 2024.

### 3.1 As-of snapshot algorithm for valuation year `v` (31 December `v`)

1. Keep only rows with `Cal_Yr <= v`; mask every row with `Cal_Yr > v`.
2. A claim is **reported as-of `v`** iff its first row has `Cal_Yr <= v` (equivalently
   `Acc_Yr + Rpt_Yr_Lag - 1 <= v`). A claim with no kept row is **unreported as-of `v`**; if
   `Acc_Yr <= v`, it is an **IBNR** candidate.
3. Among reported claims, take the last kept row. The claim is **open as-of `v`** iff
   `open_ind == 1`; it is **closed by `v`** iff `open_ind == 0`.
4. Paid-to-date at `v` is `Acc_Incr_Payment_Infl` (or `_Defl`) on that last kept row.
5. **Future-payment target for a fixed horizon `H`**: sum `Incr_Payment_Infl` (or `_Defl`) over rows
   with `v < Cal_Yr <= v + H`. This is fully observed for every open claim at `v` whenever
   `v + H <= 2024`.
6. **Ultimate-to-settlement target** (all rows after `v` until closure) is observed only for claims
   that close by 2024; claims still open at 2024 are right-censored. This censoring is severe at
   late valuation dates (file 5 at `v = 2023`: 1,913 complete vs 1,354 censored; at `v = 2024`:
   0 complete vs 3,198 censored) and is why the draft uses a fixed `H=3` horizon as primary.
7. **IBNR target**: for claims with `Acc_Yr <= v` and first `Cal_Yr > v`, future payments from
   report year onward; only claims reported by 2024 are observed, and claims reported after 2024
   are absent. Observed IBNR is therefore itself right-censored at the reporting tail.

Every as-of snapshot must print an audit: row count before/after masking, maximum `Cal_Yr` and
maximum implied report year (both `<= v`), open/closed claim counts, `open_ind` transition check,
and the snapshot hash.

### 3.2 Candidate valuation dates for the selected file 5

The table below reports the as-of snapshot and target counts for file 5. `H=3` columns are shown
where `v+3 <= 2024`; `complete`/`censored` compare claims closing by 2024 with claims still open at
2024; `IBNR` is observed reported-by-2024 IBNR only. Values are inflated pounds unless noted.

| `v` | Reported claims | Open at `v` | Open with paid-to-date >0 | Open future H=3 sum | H=3 positive / zero | Complete by 2024 / censored | Observed IBNR claims | Observed IBNR sum |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2012 | 4,071 | 1,391 | 163 | £3,200,295 | 716 / 675 | 1,391 / 0 | 5,935 | £13,662,253 |
| 2013 | 6,245 | 1,889 | 194 | £4,403,462 | 939 / 950 | 1,889 / 0 | 6,543 | £15,372,148 |
| 2014 | 8,458 | 2,129 | 209 | £4,851,458 | 1,024 / 1,105 | 2,129 / 0 | 6,439 | £15,563,085 |
| 2015 | 10,863 | 2,418 | 252 | £6,129,482 | 1,170 / 1,248 | 2,418 / 0 | 7,239 | £22,407,656 |
| 2016 | 13,460 | 2,691 | 257 | £7,806,840 | 1,287 / 1,404 | 2,691 / 0 | 7,570 | £33,048,366 |
| 2017 | 15,968 | 2,742 | 266 | £10,024,445 | 1,335 / 1,407 | 2,742 / 0 | 7,331 | £36,572,014 |
| 2018 | 18,634 | 2,865 | 284 | £12,491,523 | 1,378 / 1,487 | 2,861 / 4 | 8,094 | £44,947,831 |
| 2019 | 21,413 | 3,074 | 285 | £16,226,806 | 1,505 / 1,569 | 3,059 / 15 | 7,924 | £45,396,916 |
| 2020 | 24,252 | 3,108 | 313 | £18,422,242 | 1,574 / 1,534 | 3,054 / 54 | 7,089 | £39,811,715 |
| 2021 | 27,154 | 3,232 | 370 | £20,245,269 | 1,571 / 1,661 | 3,072 / 160 | 6,059 | £31,002,504 |
| 2022 | 30,013 | 3,302 | 356 | not fully observed | — | 2,846 / 456 | 4,743 | £20,078,727 |
| 2023 | 32,904 | 3,267 | 344 | not fully observed | — | 1,913 / 1,354 | 2,626 | £7,063,144 |
| 2024 | 35,530 | 3,198 | 330 | 0 observed | — | 0 / 3,198 | 0 | £0 |

The frozen primary window for `H=3` is **`v = 2012..2021`**: 10 valuation dates, 25,539 open-claim
rows, 16,563 unique claims, 85 `(v, Acc_Yr)` cells (all with at least 13 open claims), and 13
accident-year cohorts. Valuation date 2024 is feature-only (no future outcome observed); 2022–2023
are excluded from the primary H=3 target because the third future year is not observed. A
sensitivity with `H=1` (`v=2012..2023`, 32,108 rows, 114 cells) or `H=5` (`v=2012..2019`, 19,199
rows, 60 cells) can be declared without changing the primary target.

### 3.3 IBNR boundary

Primary Q1 target is **reported open claims only (RBNS)**. IBNR claims are unreported as-of `v`
and have no as-of claim-level features, so they cannot be scored by a claim-level model without a
separate aggregate component. Observed IBNR is large relative to RBNS (for file 5 in the frozen
window, observed IBNR future payment sums to £297.8M over 70,223 claim-valuation rows, versus
£103.8M for RBNS open claims), and it is right-censored at the 2024 reporting tail. The draft
therefore excludes IBNR from the primary target and defines an IBNR-inclusive total only as a
secondary target with a declared aggregate IBNR component (and a separate censoring caveat).

---

## 4. Data-only power and count assessment (no model scored)

All numbers below are counts and distribution summaries of realised future payments; no model,
prediction or outcome score was produced.

### 4.1 Primary window counts (file 5, `H=3`, `v=2012..2021`, deflated or inflated as noted)

| Unit level | Count | Notes |
|---|---:|---|
| Valuation dates | 10 | Calendar year-ends 2012–2021; rolling windows overlap |
| Open-claim rows (claim × valuation date) | 25,539 | Same claim can appear at several dates (mean 1.54; max 8; 6,215 claims appear ≥2 dates; 142 appear ≥5 dates) |
| Unique claim clusters | 16,563 | Consecutive valuation dates share ≈513–1,282 open claims |
| Accident-year cohorts | 13 | Accident years 2009–2021; repeated across valuation dates |
| `(v, Acc_Yr)` aggregate cells | 85 | All populated; minimum 13 open claims per cell |
| Portfolio totals | 10 | One per valuation date; not independent |
| Files / independent portfolios | 1 | Single selected file; other files are correlated scenario variants and are not used |

Claim-level H=3 target (inflated): n=25,539; sum £103,801,823; mean £4,064; p50 £0; p90 £11,582;
p95 £17,284; p99 £28,385; max £72,156; positive 12,499; zero 13,040 (51.1%); top 1% share 8.7%;
>£10,000: 3,821; >£25,000: 383; >£50,000: 9. Aggregate cell target: n=85; sum £103,801,823; mean
£1,221,198; p50 £931,963; p90 £3,216,987; p95 £3,866,771; p99 £4,421,729; max £4,687,743; all 85
cells positive. Portfolio totals by valuation date are £3.20M (2012) rising to £20.25M (2021);
they are sums of the cell targets.

### 4.2 Clustering and design effects

Open claims at different valuation dates overlap heavily and share accident-year shocks. A
data-only one-way ANOVA of the binary indicator “H=3 future payment > 0” by accident-year cluster
gives ICC ≈ 0.005–0.009 and design effect ≈ 2.0–2.9 for file 5 at `v = 2018/2021/2023` (similar
magnitudes in the other files). The effective sample size is therefore materially below the raw
row count. Claim and accident-year/period cluster-bootstrap inference is mandatory; valuation
dates are paired rolling units, not independent replicates. There is no independent replicate
portfolio in a single file.

### 4.3 Binomial design precision (not a model result)

Illustrative binomial standard errors (percentage points) at nominal rates, before clustering
inflation; multiply by roughly √2–√4 for the observed design effects above:

| Unit level | N | SE at 90% | SE at 95% | SE at 99% | SE at 2.5% one-sided tail |
|---|---:|---:|---:|---:|---:|
| Claim rows | 25,539 | 0.19pp | 0.14pp | 0.06pp | 0.10pp |
| Unique claims | 16,563 | 0.23pp | 0.17pp | 0.08pp | 0.12pp |
| Aggregate cells | 85 | 3.25pp | 2.36pp | 1.08pp | 1.69pp |
| Portfolio totals | 10 | 9.49pp | 6.89pp | 3.15pp | 4.94pp |

Consequences:

- **Claim-level calibration is reasonably powered.** Even with a design effect of 2–4, SE at 95%
  is ≈0.2–0.35pp on rows and ≈0.24–0.35pp on unique claims, enough to test a ±3pp coverage band
  and a 5% one-sided tail-miss cap. Extreme-tail events are thinner: only 9 claims exceed £50,000
  in the H=3 window, so 99% / extreme-tail claims are underpowered.
- **Aggregate cell-level calibration is marginal.** With 85 cells, SE at 95% is 2.36pp
  unclustered and ≈3.3–4.7pp with design effect 2–4; with only the rolling test folds
  (`v=2016..2021`, 63 cells, 17,712 rows) it is 2.74pp unclustered and ≈3.9–5.5pp with design
  effect 2–4. A ±3pp aggregate coverage bar is not reliably confirmable; gross miscalibration
  (for example 95% coverage below ~85%) and a 5% tail-miss cap are only weakly testable (2.5%
  nominal one-sided tail SE ≈1.7pp unclustered, ≈2.4–3.4pp with design effect).
- **Portfolio-total calibration is underpowered.** Ten valuation dates give SE ≈6.9pp at 95%
  unclustered and ≈9.7–13.8pp with design effect 2–4; a ±3pp portfolio bar is impossible here and
  must not be pre-registered as a powered endpoint.
- **Independence limits.** The 10 valuation dates overlap; the 13 accident-year cohorts recur
  across dates; and the selected file is one simulated portfolio. Treating claim rows as
  independent would overstate power by roughly a factor of 2–4 in variance.

**Power verdict.** Claim-level calibration is credible. Aggregate cell-level is a weak/gross-error
pilot, not a ±3pp confirmatory test. Portfolio-level is descriptive only. The draft
pre-registration records a stop/UNTESTED condition if the owner insists on a strict ±3pp aggregate
bar with this single file.

---

## 5. What must be constructed and frozen before any scoring

1. **Manifest and hashes.** Freeze the selected file name, CAS URL, retrieval date, SHA-256
   `13103fa9b6626d7bc9cf454589c0719d6fc153293f8ffd9d47e03b9e494febd0`, canonical parsed SHA-256
   `de2c66900277d60d1949db7cf8788ace525c3bf6ed7ce2c2b27624fa53a774d3`, row/claim counts, schema,
   `open_ind` observed semantics, owner licence-waiver decision (owner decision, not legal advice),
   and storage location outside the repository. No raw data files are committed. A future run must
   include a manifest JSON and an as-of audit script/test committed with the run record.
2. **Environment and model-era pins.** `tabpfn==9.0.0` (TabPFN-3.5 local), `chainladder==0.10.1`,
   `numpy==2.5.3`, `pandas==2.3.3`, `scikit-learn==1.6.1`, Python ≥3.10; record the exact git
   revision and package freeze. Do not mix TabPFN-3.5 with TabPFN-4 or legacy v2; TabPFN-4 is
   excluded (hosted API-only at launch, no API budget/approval). No API calls in the run.
3. **Inclusion/exclusion rules.** Primary: selected file 5 only; valuation years `2012..2021`;
   horizon `H=3`; deflated currency; reported open claims with observed `open_ind == 1`; include
   zero-payment and zero-future claims; no size/outlier exclusions; no dropping cells; no scenario
   selection. Exclude closed claims, unreported IBNR claims (from primary), valuation year 2024
   (no future outcome) and 2022–2023 (incomplete H=3 target). Declare any sensitivity (`H=1`,
   `H=5`, inflated, IBNR-inclusive, complete-to-settlement) up front.
4. **Currency/deflating rule.** Primary deflated (`Incr_Payment_Defl`, per-year mid-index
   deflation, summed over `v+1..v+3`); inflated sensitivity. Record the per-year index and the
   cumulative-deflation definition.
5. **Accident-year cells.** Primary aggregate unit is the `(v, Acc_Yr)` cell: 85 cells across 10
   valuation dates, all populated. Portfolio totals per `v` are reported descriptively. Do not
   aggregate away accident-year heterogeneity or treat valuation dates as independent.
6. **IBNR treatment.** Primary excludes IBNR; secondary total = RBNS + observed reported-by-2024
   IBNR with a declared aggregate component and explicit right-censoring caveat. No claim-level
   IBNR features.
7. **As-of and leakage assertions.** Every snapshot/fold must print and assert the masking rules
   in §3.1 and the feature cutoffs in the draft pre-registration.

---

## 6. Schema caveats, ambiguity and reasons Q1 may be underpowered

- **Dictionary erratum:** `open_ind` prose is reversed; observed `1=open, 0=closed`. Any pipeline
  following the prose would invert open/closed and catastrophically mis-specify the target.
- **No claim-level signal:** no case estimates and no covariates beyond `Acc_Yr`, `Rpt_Yr_Lag`,
  `Exp_Cnt`, `claim_num` and tiny paid-to-date. Open claims' paid-to-date is nearly always zero and
  carries little information; the model is effectively a cohort/age distribution model plus a
  claim identifier. This limits claim-level discrimination and makes “claim-level model” closer to
  a grouped distributional model than a rich individual-claims model.
- **Closure-lump process:** nearly all payment occurs at closure; zero future payment for ~51% of
  open claims; a paid-to-date anchor is near-constant zero. Baseline design must account for this.
- **Censoring at 2024-12-31:** ultimate-to-settlement target is unobserved for claims still open at
  2024; `v=2024` has no outcome; `H=3` is clean only through `v=2021`; IBNR reporting after 2024
  is absent and observed IBNR is right-censored.
- **Single file / correlated scenarios:** one selected file avoids pseudo-replication but leaves
  13 accident-year cohorts and 10 overlapping valuation dates; portfolio-level power is very low.
- **Annual granularity:** valuation dates are only 31 December year-ends; no monthly/quarterly
  valuation dates; no transaction timing within year.
- **Tail thinness:** only 9 claims exceed £50,000 in the H=3 window; extreme-tail/99% calibration
  is underpowered. Moderate tail (>£25,000: 383 claims) is usable.
- **Synthetic scope:** generated simulation, not real insurer data; scenario identity unknown;
  only `_train` files on the page; no test/scoring files; owner has waived the licence gate for
  public synthetic data (owner decision, not legal advice) but raw data is not committed.
- **No reopenings/recoveries/negatives:** observed data are non-negative and end at closure;
  models or baselines assuming reopenings would be outside this data regime.

---

## 7. Optional note: SPLICE / SynthETIC as primary or secondary

Per owner decision, SPLICE / SynthETIC / Zenodo are **not** co-primary arms in this pilot. From
the scoping brief's verified sources (no archive was downloaded in this audit; no model was run):
SPLICE (`avanzi2023splice`; CRAN `avanzi2024splicepkg`) and SynthETIC (`avanzi2021synthetic`;
CRAN `avanzi2024syntheticpkg`) have richer schemas (transaction-level payments, and for SPLICE
case-estimate revisions), controllable complexity and censoring, and GPL-3 code; the Zenodo
archive (`avanzi2025reservingrnn`, CC-BY-4.0) is a licensed pre-processed option but ~5 GB and
compute-heavy. They would be a sensible **future/secondary** Q1-robustness or Q2 case-estimate
study with a fresh pre-registration and budget. For this bounded pilot, the CAS file 5 remains the
better primary because it supplies ready-made annual claim-detail censoring and open-claim status
without simulation/generation compute, subject to the caveats above (especially the weak
paid-to-date signal and the dictionary erratum).

---

## 8. Provenance and limits

- **Read at source / inspected:** CAS RFP page and linked data dictionary, background, addendum
  and five data files (downloaded to a temporary directory only); the five files were parsed
  read-only to compute the counts and hashes above. Vendor documentation at
  `https://docs.priorlabs.ai/models` and the TabPFN-4/TabPFN-3.5 availability statements were
  checked on 18 December 2026; `requirements.txt` pins `tabpfn==9.0.0` and `chainladder==0.10.1`.
  Repository files read: `AGENTS.md`, `docs/individual-claims-scoping.md`,
  `docs/positioning-brief.md`, `docs/readiness.md`, `docs/agents/research-workflow.md`,
  `results/conditions/FINDINGS.md`, `references.bib`.
- **Not done:** no model fit/training, no GPU, no paid API call, no outcome scoring, no raw data
  committed, no edit to frozen paper/evidence/code/results, no push or pull request.
- **Limits:** counts are direct read-only inspection results from one pass on 18 December 2026,
  not committed evidence or fitted results. Scenario identities are not published; cross-file
  overlap is inferred from claim identifiers and histories. Power figures are binomial design
  illustrations and observed-ICC design effects, not a guarantee of model-level power.
