# Discovery feasibility — TFM-informed classical reserving ideas on the public `clrd` data

**Status:** read-only data and feasibility audit, 18 December 2026, branch `research/idea-feasibility`
based on `main` commit `1127c20`. This is a discovery note, **not** a pre-registration or an experiment:
no TFM fit, no GPU, no paid API, no claim-level model run and no frozen file or result was changed. All
counts below are recomputed by [`scripts/discovery_feasibility_audit.py`](../scripts/discovery_feasibility_audit.py)
into [`results/discovery-feasibility/audit.json`](../results/discovery-feasibility/audit.json), or quoted from
the named committed record. The closed routes remain closed.

## 1. Bottom line

- **The macro data are small and contain no hidden covariates.** The pinned `chainladder==0.10.1` bundle has
  **775 `clrd` containers**, **639 usable triangles** (sizes 3–10), and the frozen scoring rule gives the
  recorded **464 units in 257 triangles**. The scored cohort spans **176 GRCODEs / 174 GRNAMEs, 6 LOBs and
  horizons 1–3**. The six loss/premium columns are triangle aggregates only; there are **no macro covariates,
  no claim counts, no claim-level case estimates and no claim covariates**. The newer bundle also contains
  `clrd2025` (1998–2007), but it is a rectangular history (658/768 groups are full 10×10 grids), **not** a
  drop-in triangle collection under the frozen `regular_block()` rule (only 7 usable triangles, 0 scoreable
  units).
- **Power is adequate only for a whole-cohort paired endpoint.** On the recorded 464 units the cluster
  bootstrap SE of the closer-than-Chain-Ladder rate is **2.33pp** (baseline **38.79%**, 95% CI
  **34.23–43.47%**, empirical design effect **1.06**); the approximate 80%-power minimum detectable effect
  (MDE) is **6.6pp** on all 464 units (bar about **45.4%**), **9.3pp** on a half-cohort (~232 units) and
  **12–24pp** for the four LOBs with ≥46 units and **50pp** for medmal (8 units). Median absolute error is much noisier: the recorded median paired
  difference is **+30.87pp** (model worse) with cluster-bootstrap SE **8.38pp** (95% CI **15.20–48.04pp**),
  an approximate 80%-power MDE of about **24pp** on 464 units. Median error cannot be the primary endpoint
  at this sample size.
- **Most candidate TFM levers are either closed-route overlaps or data-infeasible.** Embedding-similarity /
  credibility weights overlap the closed `#23` embedding pilot and `E2b` fleet-as-context route;
  dispersion/tail priors overlap the closed distribution repairs (`R2`, `R3`, `P2`, `P3`) and the tail beyond
  age 10 is unobserved in the public data; a pooled cross-triangle TFM overlaps `E2b` and would need
  unauthorised fine-tuning or a new pretrained model. The two surfacing candidates are **a whole-triangle
  cross-fitted GLM that uses the recorded TFM correction as a covariate** (CPU-only, zero new model fits) and,
  conditionally only, **a cell-level age-to-age factor prior with hierarchical shrinkage** (needs new TFM
  forward passes and a new pre-registration).
- **Recommended next decision:** authorise only the first, falsifier-first protocol skeleton in §5
  (local CPU, **$0**, no new data, no TFM fits). If it fails its pre-registered bar, close the TFM-covariate /
  shrinkage family on the existing public data; do not open the second stage, do not re-tune any closed route
  and do not buy GPU time for embeddings or pooled context.

## 2. Data inventory at the anchor

### 2.1 Macro sources in the pinned bundle

Source files are `chainladder/utils/data/clrd.csv` (SHA-256 `5785a95d…702d9eef`) and `clrd2025.csv`
(SHA-256 `045f1055…75111456`), read from the `chainladder==0.10.1` package. Counts come from
[`audit.json`](../results/discovery-feasibility/audit.json); the `clrd` recount reproduces all **464 recorded
units with identical actuals (maximum absolute difference 0.0)** against
[`clrd-IncurLoss.jsonl`](../results/fleet/clrd-IncurLoss.jsonl).

| quantity | `clrd` (1988–1997, frozen source) | `clrd2025` (1998–2007, same bundle) |
|---|---:|---:|
| raw rows / unique origin–dev cells | 42,845 / 42,625 (220 duplicate rows from 4 multi-GRCODE containers) | 71,650 / 71,260 (390 duplicate rows) |
| `(GRNAME, LOB)` containers | 775 | 768 |
| unique GRCODE / GRNAME / LOB | 379 / 376 / 6 | 374 / 371 / 6 |
| usable triangles under the frozen `regular_block()` rule | **639** | **7** only |
| refused containers | 136 | 761 |
| usable sizes | 3:51, 4:32, 5:46, 6:28, 7:18, 8:30, 9:21, 10:413 | 3:6, 4:1 |
| raw container row counts (modal) | 55 cells for 771, 110 for 4 | 100 cells for 658, 10–90 for 106, 190–200 for 4 |
| scoreable units under frozen anchors / direct n≥5 | **464 units / 257 triangles** | **0** |
| LOB container counts | othliab 236, comauto 157, ppauto 146, wkcomp 132, prodliab 70, medmal 34 | othliab 233, comauto 156, ppauto 143, wkcomp 132, prodliab 70, medmal 34 |

The `clrd2025` table is reported because it is accessible in the pinned package and shares almost all
companies/LOBs with `clrd` (374/374 common GRCODEs, 371/371 common GRNAMEs, 772 common GRCODE–LOB pairs).
Its value column is `IncurredLosses` (not `IncurLoss`) and its post-valuation field is
`PostedReserves2007`. It is **not** a ready-made triangle collection: 658 of 768 groups are complete 10×10 accident-year ×
development-lag rectangles, so the frozen triangular-window rule refuses them; constructing historical
valuation-date triangles from the rectangles would be a new data-regime design, not an extension of the frozen
cohort, and cannot be used without a separate audit, leakage checks and pre-registration.

*Recount note.* The parenthetical in [`results/fleet/FINDINGS.md`](../results/fleet/FINDINGS.md) ("sizes:
383 of 10, and 256 between 6 and 9") does not match the raw `clrd` usable-triangle size distribution above;
383 is the number of **scored units** with `n=10` in `clrd-IncurLoss.jsonl` (n=6:7, 7:18, 8:26, 9:30, 10:383),
not the usable-triangle count. The 464/257 cohort and every recorded outcome are unchanged by this recount.

### 2.2 Scored cohort structure (464 units / 257 triangles)

From [`audit.json`](../results/discovery-feasibility/audit.json), validated against the frozen JSONL:

| structure | counts |
|---|---|
| units / triangles / unique GRNAME / unique GRCODE / LOBs | 464 / 257 / 174 / 176 / 6 |
| triangle-cluster sizes (units per triangle) | 1 unit: 115 triangles; 2: 77; 3: 65 |
| horizon counts | 1 step: 177; 2: 148; 3: 139 |
| triangle size `n` of scored units | 6:7, 7:18, 8:26, 9:30, 10:383 |
| units by LOB (triangles by LOB) | othliab 137 (73); comauto 134 (71); ppauto 104 (58); wkcomp 46 (33); prodliab 35 (16); medmal 8 (6) |
| companies with >1 scored triangle (GRCODE) | 61 GRCODEs (44 with 2, 13 with 3, 3 with 4, 1 with 5); 115 appear once |
| whole-triangle holdout | **yes**: 257 independent triangle clusters; whole-company holdout also possible on the 176 GRCODEs |
| whole-LOB holdout | only 6 LOBs, very uneven (medmal 8 units, prodliab 35); a leave-one-LOB-out slice is descriptive, not powered |

### 2.3 Features actually present, and what is missing

The macro rows carry only: `GRCODE`, `GRNAME`, `LOB`, `AccidentYear`, `DevelopmentYear`,
`DevelopmentLag`, `IncurLoss`, `CumPaidLoss`, `BulkLoss`, `EarnedPremDIR`, `EarnedPremCeded`,
`EarnedPremNet`, `Single`, `PostedReserve97` (and `PostedReserves2007` in `clrd2025`). Calendar year is
deterministic from `AccidentYear + DevelopmentLag - 1`, not an extra covariate. On the 464 scored units,
at their anchors:

| column | known cells ≥5 units | future fully observed units | future any observed units | note |
|---|---:|---:|---:|---|
| `IncurLoss` | 464 | 464 | 464 | target / baseline column |
| `CumPaidLoss` | 464 | 460 | 464 | paid column already tested and closed |
| `BulkLoss` | 454 | 88 | 428 | sparse; not an identity with incurred − paid (only 6.34% within 1e-6 in the earlier recount) |
| `EarnedPremDIR` | 464 | 464 | 464 | exposure available on every unit |
| `EarnedPremCeded` | 441 | 379 | 448 | incomplete |
| `EarnedPremNet` | 464 | 464 | 464 | exposure available on every unit |
| `Single` | 348 | 348 | 348 | indicator/identifier; 348 units have a positive known value |
| `PostedReserve97` | 459 | 459 | 459 | **post-valuation-year reserve; leakage risk if used** (see §2.5) |

The earlier read-only column recount [`results/remodel/column_availability.log`](../results/remodel/column_availability.log)
also records: `EarnedPremNet` non-zero on 464/464 units, all-zero 0, missing 0; positive premium per origin
n=3,577, median 1,515, p10 130, p90 16,078; `BulkLoss/IncurLoss` on the anchor diagonal has p50 0.073, p90
0.491 and 9.6% of cells above 0.5.

**Missing for macro modelling.** No macro covariates (inflation/GDP/interest rates/unemployment/weather),
no claim counts or frequency–severity split, no case estimates, no claim attributes or settlement
histories, no insurer financial/rating/size data beyond the triangle and earned-premium exposure, no policy
or geography features, and no development beyond age 10 (so no tail beyond the observed 10×10 square).

**Claim-level data.** The selected public synthetic CAS 2025 RFP file 5
(`data_claim_detail_no_case_5_F_train.xlsx`, SHA-256 `13103fa9…94febd0`) has **69,279 claim-year rows,
35,530 unique claims** and 12 columns (`Acc_Yr`, `Rpt_Yr_Lag`, `Exp_Cnt`, `claim_num`, `open_ind`, `Dev_Yr`,
`Cal_Yr`, `Accum_Infl_Index_Mid`, `Incr_Payment_Infl`, `Acc_Incr_Payment_Infl`,
`Acc_Incr_Payment_Defl`, `Incr_Payment_Defl`). It has **no case estimates**, no claim covariates beyond
accident year/report lag/exposure count, no transaction dates, no reopenings/recoveries; `claim_num` is an
identifier encoding, not a covariate. Files 2–4 have 64,178 rows and 32,747 claims each; file 6 has 69,279
rows and 35,530 claims; the five files share claim identifiers (35,557 unique claim IDs across 169,301
per-file claim records), so they are scenario variants of one simulated portfolio rather than five independent
replicates. The individual-claims Q1 pilot on file 5 is **REFUTED / No-go**
([`docs/two-regime-negative-record.md`](two-regime-negative-record.md), [`docs/individual-claims-scoping.md`](individual-claims-scoping.md)),
so no claim-level re-run is proposed here.

### 2.4 Leakage risks that constrain any test

1. **Future cells.** Any feature built from cells with `origin + development > anchor` leaks the held-out
   diagonal; the frozen feature builder already restricts to the anchor and clamps training labels with
   `known_until=anchor`. New covariates must carry the same assertion.
2. **`PostedReserve97` / `PostedReserves2007`.** These are reserves posted at the end of the decade, after the
   anchors being backtested (anchors in the last three diagonals of the 1988–1997 / 1998–2007 data); they are
   post-outcome for the earlier backtests. Do not use them as features without a new as-of proof.
3. **Same-triangle / same-company leakage.** A random split by unit puts anchors from the same triangle in
   both train and test (the 464 units sit in 257 triangles; 142 triangles have 2–3 units); a random split by
   triangle still shares companies (61 GRCODEs have >1 scored triangle) and LOB development patterns. Use
   whole-triangle (or whole-GRCODE) splits or cross-fitting, and report both.
4. **Zero cells are not observed cells.** `chainladder` converts zero cells to `NaN` when building the
   triangle; treating the raw CSV zeros as measurements would silently change the trim window and the
   training rows. The audit matches `chainladder`'s `num_to_nan`/duplicate-sum behaviour and validates to the
   recorded 464 units.
5. **Duplicate labels.** Four `clrd` `(GRNAME, LOB)` containers contain two GRCODEs with duplicated rows;
   `clrd` has 379 GRCODEs but 376 GRNAMEs. Join/group by GRCODE where possible and never treat duplicated
   names as independent triangles without resolving the duplicate.
6. **Claim data:** `open_ind` prose is reversed in the data dictionary (observed `1=open`, `0=closed`);
   `Cal_Yr`-based censoring at 31 December 2024 means future outcomes after that date are absent; `claim_num`
   embeds accident year/report lag/index; `Accum_Infl_Index_Mid` is a future calendar-year path if applied
   after the valuation date. These were handled in the Q1 protocol and remain constraints for any future
   claim-data work.

## 3. Cross-triangle structure, holdout feasibility and power

**Whole-triangle holdout is possible** on the frozen cohort (257 clusters; whole-GRCODE holdout uses 176
companies). Cross-fitting by whole triangle (or whole GRCODE) preserves all 464 evaluation units while
keeping every triangle out of its own training fold. A single half split (~128/129 triangles) leaves only
about **232 test units** and loses power. `clrd2025` would add at most a separate, later-period validation
regime if its rectangular histories are deliberately sliced into triangles; it is not an in-place increase
in the frozen 464-unit cohort and its zero/duplicate/label structure must be audited first.

**Power on the recorded 464-unit primitives** (cluster bootstrap, B=4,000, seed `20261218`;
[`audit.json`](../results/discovery-feasibility/audit.json)):

| quantity | value |
|---|---:|
| closer-than-Chain-Ladder rate (recorded baseline) | **38.79%** |
| cluster-bootstrap 95% CI for closer rate | **34.23–43.47%** |
| cluster-bootstrap SE of closer rate | **2.33pp** |
| empirical design effect (closer rate) | **1.06** |
| median absolute error: direct arm / Chain Ladder | **162.61% / 121.26%** |
| median paired absolute-error difference (direct − CL) | **+30.87pp** (95% CI **15.20–48.04pp**) |
| cluster-bootstrap SE of paired median difference | **8.38pp** |
| approximate 80%-power MDE (two-sided 5%) for closer-than-CL rate, n=464 units | **6.59pp** (to ~45.4%) |
| same, n=232 units (half-cohort whole-triangle split) | **9.31pp** (to ~48.1%) |
| same, n=129 / 73 / 46 / 35 / 8 units | **12.49 / 16.60 / 20.92 / 23.98 / 50.16pp** |

MDE uses `2.802 × sqrt(p0(1−p0)/n × max(deff,1.08))` with `p0=0.3879`; the recorded baseline noise floor for
paired comparisons is 2.3pp. Median error's approximate 80%-power MDE is **23.5pp** on all 464 units
(`2.802 × 8.38`), so it is a secondary/guard metric only; LOB and horizon slices are descriptive or
hypothesis-generating, not primary-powered.

## 4. Feasibility matrix — candidate TFM-informed classical ideas

Cost figures are order-of-magnitude from the committed runs: the frozen fleet took 104.2 min CPU for 464
units; GPU runs of 464 units took 10.8–23.7 min on one RTX PRO 4000 at the recorded rate (~$0.05–$0.10), and
the individual Q1 pilot cost ~$0.079 in-script. No new fit or spend is authorised by this note.

| candidate | data it needs | what existing public data can test | feasibility / closure status | approximate cost | cheapest falsifier |
|---|---|---|---|---|---|
| **Age-to-age factor prior / hierarchical shrinkage** | per-cell or age-to-age factor predictions for the 257 triangles; exposure premium, horizon, LOB, company IDs (all present); target `IncurLoss` cells at anchor; whole-triangle/company folds | classical hierarchical shrinkage of age-to-age factors can be estimated from the 639 usable / 257 scored triangles; a **TFM** factor prior needs new per-cell forward passes because only unit-level reserve outputs are recorded | **partly feasible**; cross-triangle borrowing overlaps closed `E2b/#10`; any exposure/level prior overlaps the closed `R1` family; must be framed as a new route with owner sign-off | factor-level analysis CPU seconds–minutes; new TFM factor predictions: ~104 min CPU for 464 units or one GPU ~15–25 min (~$0.06–$0.10 at recorded rate), plus analysis | whole-triangle cross-fitted shrinkage/calibration of the **recorded** TFM correction toward CL; if it does not clear the 45.4% bar, stop before any new factor fit |
| **Embedding similarity / credibility weights** | full-cohort TFM embeddings for train and query rows of all 464 units; similarity metric; cross-triangle/company folds; triangle labels for weighting | **not** on committed artifacts: only the 100-unit/58-triangle pilot vectors exist (`results/runs/20260919-embedding-pilot/pooled_vectors.npz`), not 464; recomputation needs new forward passes | **not recommended / closure-blocked**: `#23` embedding detector was an UNRESOLVED null pilot (AUC 0.385–0.499, all cluster CIs include 0.5); `E2b` fleet-context, the borrowing analogue, is REFUTED/No-go on mean-error blowups and broken R3 guard; using similarity weights would be a re-tune of closed routes | new embedding pass ~same as TFM fleet (~15–25 min GPU / ~$0.06–$0.10, or ~104 min CPU) plus seconds for similarity analysis | the committed `#23` permutation/AUC check (already null; no scale-up justified); if ever revisited, a whole-triangle positive-control falsifier must beat the recorded 38.8% baseline before any embedding pass |
| **TFM-built covariates for a GLM** | recorded unit-level TFM direct prediction (`direct`) and Chain Ladder (`chainladder`) for all 464 units — both committed; anchor-observable covariates: `n`, horizon, LOB, premium exposure (`EarnedPremDIR`/`Net`, all 464), training-row count, CL/premium ratio; whole-triangle folds | **fully testable on existing public data, CPU-only, no new TFM fit**: fit a small pre-registered GLM with CL offset on training-triangle folds, predict out-of-fold reserves for all 464 units; compare strict closer-than-CL rate with CL and uncalibrated direct arm; need sign-safe handling of negative/zero CL (223 units have non-positive `chainladder` in the recorded primitives) | **feasible / closure-free as a new route**, with one caveat: if the owner treats any recalibration of the frozen Delta arm as re-tuning, it is out of scope; it is not one of the closed arms (`R1/R2/R3/P2/P3/E2b/#23`, configuration, paid column, widening, row expansion, speed, TabICL) | **CPU seconds (<1 min), $0**, no data, no model fit, no GPU/API | the whole-triangle cross-fit itself: stop if closer-than-CL ≤41.1% or below the 45.4% bar; zero cost to falsify |
| **Dispersion / tail prior** | outcome tail beyond the observed development horizon (age >10) or independent later-maturity triangles; calibration outcomes on held-out diagonals; triangle-level exposure/LOB | horizons 1–3 are observable, but the public `clrd` square stops at age 10 so the ultimate tail is **unobservable**; dispersion-only changes on observed horizons overlap the closed distribution programme (`R2` bounded target failed, `R3` ladder REFUTED, `P2` hurdle REFUTED, `P3` conformal REFUTED on width cap, widening placebo); all three classical/model distributions under-cover one-sidedly, and a dispersion repair cannot fix mean displacement | **not feasible on existing data; closure-blocked on observed horizons**; needs new later-maturity/tail data plus a new data-rights/owner decision | low arithmetic cost, but would be an unauthorised re-tune of closed distribution routes; new data collection unknown | inspect whether any public dataset in hand has observed development beyond age 10 for matched triangles — currently none; stop without spending |
| **Pooled cross-triangle model** | pooled training rows across triangles (existing `clrd`: 639 usable / 257 scored; `clrd2025`: 768 groups / 71,650 rows but rectangular and non-drop-in); whole-company/calendar splits; for TFM pooling, either in-context context rows or fine-tuned/new weights | a classical pooled/hierarchical model can be fitted on existing triangles CPU-only as a headroom benchmark, but a **TFM** pooled model using other triangles as context is the `E2b/#10` route (REFUTED on mean-error blowups and broken R3 guard); TFM fine-tuning / new weights are parked, unauthorised or API-only | **blocked for TFM as proposed**: `E2b` closed; TFM fine-tuning/new pretrained weights need new owner/budget/pretraining decision; `clrd2025` needs separate audit/pre-registration and cannot be mixed into the frozen cohort | TFM in-context is the recorded GPU route (~15 min, ~$0.06) but closed; fine-tuning has unestimated GPU-hour cost and no public evidence at this scale; classical pooled baseline CPU seconds–minutes | classical pooled/clustered baseline on the same whole-triangle splits and the Stage 0 GLM; if it cannot beat CL beyond the 45.4% bar, do not spend on pooled TFM |

## 5. Ranked recommendation and bounded pre-registered protocol skeleton

### 5.1 Ranked choices

1. **Recommended now — Stage 0 GT (T1): whole-triangle cross-fitted GLM with the recorded TFM
   correction as a covariate.** It is the only candidate that is fully testable on existing
   public data at zero compute cost, has an exact Chain-Ladder baseline on the same 464 units, preserves all
   464 evaluation units by whole-triangle cross-fitting, and is a cheap falsifier of the entire "TFM output
   plus classical calibration/shrinkage" family. If it fails, it closes the TFM-covariate and unit-level
   shrinkage idea on existing data before any GPU spend.
2. **Conditional second — age-to-age factor prior with hierarchical shrinkage at cell level.** Only if the
   Stage 0 test clears its bar should a separate pre-registration be considered for per-cell factor prior
   extraction/shrinkage (one GPU, ≤1 GPU-hour, ≤USD 0.50, or local CPU ≤2 h). It must not import `E2b`
   context rules, exposure-anchored `R1` level priors or closed distribution wrappers.

Do **not** pursue embedding similarity/credibility (closed `#23`/`E2b`), dispersion/tail (unobservable tail
and closed distribution routes), or pooled cross-triangle TFM (closed `E2b`/unauthorised fine-tuning) on the
current evidence.

### 5.2 Protocol skeleton — Stage 0 GT (TFM-covariate GLM calibration), not run

- **Hypothesis (one sentence):** a small pre-registered classical GLM with Chain Ladder as offset that uses
  the recorded zero-shot TFM-3.5 direct correction and anchor-observable triangle attributes produces
  whole-triangle out-of-fold reserve point estimates that are strictly closer to the realised future than
  Chain Ladder more often than the frozen baseline rate.
- **Cohort and labels:** frozen 464 units in 257 triangles, `IncurLoss`, anchors `n−2..n−4` (horizons 1–3),
  exact `actual`, `chainladder` and `direct` primitives from `results/fleet/clrd-IncurLoss.jsonl`; no new
  data, no data removal, no `clrd2025` mixture, no claim-level data. Absolute percentage error uses the
  frozen definition `100 × |reserve − actual| / |actual|` with `actual > 0`.
- **Split and leakage:** deterministic 5-fold grouped by whole triangle (or leave-one-triangle-out), stratified
  by LOB and triangle size; every fold refits the GLM only on training triangles; test-triangle realisations
  are never used for fitting or feature construction (the recorded TFM `direct` output is an anchor-only
  per-triangle prediction by construction); secondary sensitivity grouped by whole `GRCODE` to check
  company-identity leakage; no random unit split. Feature set fixed before fitting: recorded TFM correction
  (e.g. signed `(direct − chainladder)` and an indicator for non-positive Chain Ladder), horizon, `n`,
  LOB dummies, log premium exposure, CL-to-premium ratio, and direct training-row count; small, no
  post-outcome feature additions. Internal handling of non-positive Chain Ladder reserves must be fixed
  before fitting (e.g. CL offset plus signed residual scale; no filtering of the 464 units).
- **Baselines on identical folds/units:** Chain Ladder exact (decisive null, same arithmetic as the frozen
  record); uncalibrated recorded direct Delta arm 38.8% (reference, not the bar); a no-TFM-covariate GLM with
  the same covariates as a secondary attribution check; Mack/ODP point estimates optional descriptive
  comparators only.
- **Primary endpoint:** strict paired closer-than-Chain-Ladder rate over all 464 out-of-fold units (ties count
  as failure), with triangle-cluster bootstrap 95% CI (10,000 resamples, fixed seed), reported beside the
  recorded baseline **38.79%** (cluster CI 34.23–43.47%). Secondary: median absolute error and paired median
  difference with cluster CI (descriptive; SE 8.38pp, MDE ~23.5pp), per-horizon/LOB breakdowns (descriptive),
  and a mean-error guard (pre-register e.g. mean absolute error not exceeding a stated multiple of Chain
  Ladder's; E2b's blowup is the standing caution).
- **Noise floor, bar and falsifier:** recorded paired noise floor **2.3pp**; Stage 0 MDE at n=464 with the conservative
  design effect 1.08 (empirical 1.06) is **6.6pp**. Pre-register **CONFIRMED if closer-than-CL ≥45.4%** (38.8 + 6.6pp) and
  the guard passes; **REFUTED / No-go if ≤41.1%** (38.8 + 2.3pp noise band) or the mean-error guard is hit;
  values in between are **UNRESOLVED**, not re-scoped. A missed bar closes the stage: no feature/covariate
  search, no LOB rescue, no threshold change, no second stage.
- **Cost cap and stop:** local CPU only, **$0**, no TFM fit, no GPU, no API call, script and analysis under
  **1 CPU-minute** (budget cap: 10 CPU-minutes); if anything requires a new TFM forward pass or new data,
  stop and return to the owner for a new pre-registration. No raw data or row-level artefacts committed.

## 6. Explicit no-go conditions

- **No re-tuning closed routes:** do not run or refit R1 (level family), R2 (bounded target), R3/A4
  (threshold ladder), P2 (paid-increment hurdle), P3 (ordered conformal/width), E2b/#10 (fleet context),
  #23 (embedding detector), configuration cells, paid-vs-incurred column, widening placebo, row expansion,
  speed, or TabICL transfer. Do not re-open individual-claims Q1; its data lack case estimates and covariates
  and the file set shares claim identifiers.
- **No unsupported data use:** do not use `PostedReserve97`/`PostedReserves2007` as features without an
  as-of proof; do not use future cells/labels across the anchor; do not split within a triangle or company
  as if independent; do not mix `clrd2025` into the frozen 464-unit cohort or treat its rectangular rows as
  ready triangles; do not commit raw CAS files or row-level data.
- **No untestable or unauthorised routes:** no dispersion/tail-prior claim from data that stop at age 10;
  no new TFM embedding passes for the closed #23 detector and no per-cell factor fits unless Stage 0 clears
  its bar, a separate pre-registration is signed off and the owner confirms it is not a re-tune of #23/E2b; no pooled TFM context re-run and no fine-tuning/new pretrained weights; no paid API or GPU
  spend in this discovery pass, and no GPU spend without a new owner-approved cap.
- **No overclaiming:** every result here is a feasibility reading of 464 public `clrd` units,
  `IncurLoss`, horizons 1–3, TabPFN-3.5 default local scope, not evidence about all TFMs, all reserving data
  or the individual-claims regime.

## 7. Provenance and reproduction

- Audit command (reads only the pinned package CSVs; with the repository `.venv`, `--data-dir` is optional):
  `./.venv/bin/python scripts/discovery_feasibility_audit.py --out results/discovery-feasibility/audit.json`
  (this environment run used `--data-dir <chainladder-0.10.1>/chainladder/utils/data` because `chainladder`
  was inspected from the uv cache; the committed hashes identify the files).
- It validates its regenerated `clrd` cohort against
  [`results/fleet/clrd-IncurLoss.jsonl`](../results/fleet/clrd-IncurLoss.jsonl): **464 common units, 0 missing,
  0 extra, max actual absolute difference 0.0**. Source-file SHA-256 values are recorded in
  [`audit.json`](../results/discovery-feasibility/audit.json).
- Frozen baseline figures quoted here are from [`docs/handoff-brief.md`](handoff-brief.md),
  [`docs/paper/negative-measurement-study.md`](paper/negative-measurement-study.md) and
  [`results/fleet/FINDINGS.md`](../results/fleet/FINDINGS.md); claim-level counts are from
  [`docs/individual-claims-audit.md`](individual-claims-audit.md) and
  [`docs/individual-claims-scoping.md`](individual-claims-scoping.md); closed-route status is from
  [`docs/readiness.md`](readiness.md) and [`docs/positioning-brief.md`](positioning-brief.md).
