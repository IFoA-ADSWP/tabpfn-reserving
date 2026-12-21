# Reserving foundation-model research programme — consolidated record and next stage

**Status:** current programme record, 21 December 2026. This records the evidence, the confirmed decisions from the programme review, and the next bounded Stage 0 work. It does not change the frozen macro record, the two-regime negative record, or any closed route. No TFM, TSFM, GPU or paid API was used for the Stage 0 records described here; the calendar prior Stage 0 used a temporary public CPI CSV (not committed).

## 1. Purpose and settled position

The project moved from asking whether a general foundation model can replace Chain Ladder on a small loss triangle to asking what **data structure and task** would let a foundation model add information to classical reserving.

The settled position is:

- The frozen macro study (464 units from 257 CAS `clrd` loss triangles) is a negative measurement result. Closed repair routes remain closed.
- The individual-claims Q1 pilot (public synthetic payment-only CAS file) is **REFUTED / No-go**.
- The interval-scale route for Mack/ODP is closed: no level-consistent pass and degenerate Mack/ODP fits on the sign-unfiltered panel.
- Stage 0 strict metadata credibility showed a partial point-accuracy signal over Chain Ladder and zero reserve on the sign-unfiltered panel, but mean error remained worse than zero reserve. It is a descriptive discovery, not a deployable method.
- Stage 1 TabPFN-3.5 factor prior is **REFUTED / No-go**: +8.72 pp worse median error and −5.17 pp closer-than-CL rate than strict credibility; no better than its shuffled permutation control.
- The TSFM audit found no empirical TSFM reserving study, and annual 6–10-point paths are far shorter than TSFM contexts (512–32,768). No TSFM test is justified on existing public data.
- The GI domain/data map found the missing structure: claim-level event histories with case estimates, revisions, reporting/settlement delays and covariates. Public synthetic SPLICE/SYNTHETIC are the richest available testbeds; no verified public real claim-level case-estimate dataset was found.

## 2. Discovery evidence map

| Record | What it established | Path |
|---|---|---|
| Frozen macro measurement | 464 paired units / 257 triangles; point estimate loses to Chain Ladder; coverage 39.2/59.9/78.0/84.7% at 50/75/90/95 with one-sided upper tail; repair programme closed; stop rule | [`handoff-brief.md`](handoff-brief.md), [`paper/negative-measurement-study.md`](paper/negative-measurement-study.md), [`two-regime-negative-record.md`](two-regime-negative-record.md) |
| Error atlas | Classical failure concentrates in observable unstable regime; frozen cohort is positive-future selected; broad sign-unfiltered panel has 1,742 units / 627 triangles, 66.1% negative futures; zero reserve beats Chain Ladder on the frozen cohort | [`discovery-error-atlas.md`](discovery-error-atlas.md), `results/discovery/error_atlas.json` |
| Mechanism scan | Primary-source mechanisms for TFM-informed classical reserving; no TFM evidence at 6–33 rows; credibility/pooling/calendar/exposure mechanisms; closed routes excluded | [`discovery-mechanism-scan.md`](discovery-mechanism-scan.md) |
| Feasibility audit | Actual `clrd` data inventory; no hidden covariates; whole-triangle holdout possible; power limited to whole-cohort paired rate; plan Stage 0 test | [`discovery-feasibility.md`](discovery-feasibility.md), `results/discovery-feasibility/audit.json` |
| Sign-unfiltered baseline gate | Zero reserve and strict credibility are hard baselines; geometric CL worse; deterministic rules not robust; interval-scale tests fail width/coverage | [`discovery-unfiltered-baseline-gate.md`](discovery-unfiltered-baseline-gate.md), `results/discovery/unfiltered_baseline_gate.json` |
| Strict credibility Stage 0 | Partial point signal over CL and zero on broad panel (median 93.8% vs 105.2% CL / 100% zero; win vs CL 60.1%); permutation weaker; mean error 326% worse than zero; passes signal bar with caveats | [`discovery-credibility-stage0.md`](discovery-credibility-stage0.md), `results/discovery/credibility_stage0_gate.json` |
| Stage 1 TabPFN factor prior | REFUTED / No-go; median 102.5% vs strict credibility 93.8% (+8.72 pp); win vs CL 54.9% vs 60.1%; shuffled prior similar/better | [`discovery-tfm-prior-stage1.md`](discovery-tfm-prior-stage1.md), `results/discovery/tfm_prior_stage1.json` |
| TSFM audit | No credible TSFM lever on existing public data; no empirical TSFM reserving study; long context mismatch; data-gated ideas only | [`discovery-tsfm-audit.md`](discovery-tsfm-audit.md) |
| GI domain/data map | Claim-level case-estimate/event histories are the strongest missing structure; SPLICE/SYNTHETIC public synthetic testbeds; no public real claim-level case-estimate data; no immediate TFM/TSFM spend | [`discovery-gi-domain-map.md`](discovery-gi-domain-map.md), `results/discovery/gi_domain_map_audit.json` |
| Calendar/inflation prior Stage 0 | REFUTED / No-go on public `clrd`: `infl_cl` closer than CL 45.18% vs 54.13% bar; zero/currency/strict-credibility guards fail; shuffled control passes; route closed | [`calendar-apc-stage0-findings.md`](calendar-apc-stage0-findings.md), `results/calendar-apc-stage0/gate_results.json` |

## 3. Confirmed programme decisions (21 December 2026)

### 3.1 Next focus

**Claim-level event histories**:

- **SPLICE primary** — transaction histories plus incurred/OCL case estimates and revisions.
- **SYNTHETIC** — payment-only control, to test whether case-estimate history adds signal.
- This is a new data/task regime, not a re-tune of closed Q1, R1/R2/R3/P2/P3/E2b/#23, configuration cells, paid column, widening, row expansion, speed, TabICL transfer, interval-scale or Stage 1 TFM routes.

### 3.2 Stage 0 scope and compute

- **CPU-only, zero spend**: no TFM/TSFM fits, no GPU rental, no paid APIs.
- First a **read-only data/power audit**: schema, claim/event counts, time span, case-estimate revisions, open-claim censoring, covariates, usable valuation anchors, power by claim and valuation cluster.
- Then a **cheap classical signal gate** on public SPLICE with SYNTHETIC control.
- **Anchors are chosen during the audit and frozen before any outcome scoring or model comparison.** No post-outcome anchor or feature choice.
- No raw data committed.

### 3.3 Target and evaluation

- **Primary target:** fixed **12-month future paid amount** for claims open at each rolling anchor.
- **Secondary target:** ultimate-to-settlement payment, reported with censoring caveat.
- **Primary evaluation unit:** claim-level; **portfolio/accident-year aggregate reserve** reported alongside with claim/period cluster inference.
- **Primary metric:** claim-level **median absolute error** (robust to heavy tails); CRPS, pinball and coverage are secondary when simple residual distributions are built.
- **Signal gate:** proceed only if a simple claim-level model using case-estimate history improves paired claim-level median absolute error over the stronger anchor baseline with a **claim/valuation-cluster 95% CI excluding zero**, and **mean and currency-weighted absolute error are no worse than the stronger anchor baseline**.
- If the gate fails, close this claim-level route and do not start TFM/TSFM work on the existing public data.

### 3.4 Stage 0 baselines

On identical anchors, claims, folds and realised outcomes:

- paid-to-date anchor;
- latest case-estimate anchor (SPLICE);
- zero reserve;
- induced aggregate Chain Ladder, Mack and ODP bootstrap;
- claim-level GLM and gradient-boosted tree models **with and without case-estimate history**.

No TFM/TSFM model is fitted in Stage 0. A separate Stage 1 pre-registration and budget decision is required only if the Stage 0 signal gate passes.

### 3.5 Conditional Stage 1 (not yet authorised)

If Stage 0 passes, design one bounded Stage 1 test of a foundation-model prior or sequence model on the same SPLICE/SYNTHETIC claim-level regime, with rolling-origin claim/valuation clustering, sign/tail/mean guards, permutation controls and a new cost cap. TSFM sequence models remain conditional on sufficient sequence length and a classical/GBM baseline signal; no raw TFM replacement is proposed.

## 4. Closed routes and stop rule

Do not re-open:

- frozen macro cohort rules/repairs: R1 UNRESOLVED, R2 failed, R3 REFUTED, P2 REFUTED, P3 REFUTED, E2b REFUTED, #23 UNRESOLVED null;
- configuration cells (#22), paid-vs-incurred column, widening, row expansion (#25), speed, TabICL transfer;
- individual-claims Q1 file/protocol (REFUTED / No-go);
- Mack/ODP interval-scale route;
- Stage 1 TabPFN factor-prior route on existing public data;
- calendar/inflation prior route on public `clrd` (Stage 0 REFUTED / No-go);
- TSFM tests on the existing 6–10-point annual triangles or closed Q1 file.

**Stop rule:** no TFM/TSFM/GPU/API spend until the claim-level Stage 0 signal gate clears its pre-declared bar; if it fails, the programme stops with the frozen record and discovery findings.

## 5. Open unknowns

- Synthetic-to-real generalisation of SPLICE/SYNTHETIC and whether case-estimate signal transfers to real insurer claim data.
- Whether claim-level sequence lengths are sufficient for any TSFM after Stage 0.
- No verified public real claim-level case-estimate dataset; a data partner remains a separate human task.
- Public macro/calendar/inflation history available here is limited to 1988–1997; the calendar/inflation prior Stage 0 on that existing public panel is closed (REFUTED / No-go), and modern-period/real-time-vintage calendar work remains data-gated.

## 6. Stage 0 outcome — 21 December 2026

**Verdict: REFUTED / No-go.** The frozen SPLICE/SYNTHETIC claim-level Stage 0 is recorded in
[`claim-level-stage0-findings.md`](claim-level-stage0-findings.md), [`claim-level-stage0-audit.md`](claim-level-stage0-audit.md)
and [`claim-level-stage0-protocol.md`](claim-level-stage0-protocol.md) with results under
`results/claim-level-stage0/`.

- SPLICE primary: 31,250 transactions, 3,624 claims; 10 frozen year-end anchors; 7,473 claim-anchor rows
  from 2,876 unique claims; 12-month primary target; complete synthetic histories (no observed right-censoring).
- Stronger anchor baseline: **zero reserve**, median absolute error **13,434** (paid-to-date 18,055; latest
  OCL 21,880).
- Pre-registered `glm_ce` (Tweedie GLM with payment + case-estimate history): median absolute error
  **29,832** vs zero 13,434; paired Δ **+16,397**, two-way claim × valuation cluster 95% CI
  **[13,547, 20,194]** (worse) -> primary gate **FAIL**.
- Mean and currency-weighted guards passed; `gbm_ce` median 15,505 still worse than zero; aggregate
  portfolio results were well-centred but do not move the pre-registered claim-level gate.
- Case-estimate history adds descriptive signal vs payment-only models (`glm_ce` −9,435 median AE;
  `gbm_ce` −4,156), but not enough to beat zero reserve on the primary median metric.
- Clean protocol-compliant gate rerun at `1b047c9` after correcting implementation details to the
  frozen protocol; anchors, features, folds, models and gate were unchanged and the verdict stands.
- SYNTHETIC payment-only control matched SPLICE payment-only predictions; no TFM/TSFM/GPU/paid API was used.

**Route closed.** Do not re-tune the Stage 0 protocol, anchors, features or models; do not escalate to
TFM/TSFM/GPU/API spend on this evidence. The verdict is recorded as a closed negative gate; any future work
needs new data or a new pre-registered question.

## 7. Calendar/inflation prior Stage 0 outcome — 21 December 2026

**Verdict: REFUTED / No-go.** The owner-selected final public-data Stage 0 is recorded in
[`calendar-apc-stage0-findings.md`](calendar-apc-stage0-findings.md),
[`calendar-apc-stage0-audit.md`](calendar-apc-stage0-audit.md) and
[`calendar-apc-stage0-protocol.md`](calendar-apc-stage0-protocol.md), with results under
`results/calendar-apc-stage0/`.

- Public `clrd` broad sign-unfiltered panel: 1,742 units / 627 triangles / 314 companies;
  frozen 464 units / 257 triangles reported separately. Public FRED `CPIAUCSL` annual averages
  were used as an as-of calendar/inflation prior; current-vintage revisions are a declared
  limitation.
- Primary arm `infl_cl`: median AE 105.86% (CL 105.25%, zero 100.00%); mean AE 658.30% (CL
  666.10%); CWAE 70.78% (CL 69.58%); closer than CL 45.18% (company-cluster 95% CI 42.47–47.83%,
  bar 54.13%); closer than zero 46.10% (CI 43.26–48.91%); strict credibility 60.10%.
- Gate: only the shuffled-calendar control passed (paired median difference -0.49 pp, CI -0.69 to
  -0.30 pp); CL-improvement, strict-credibility non-inferiority and zero-reserve guards failed, as
  did the combined mean/currency guard (mean passed, currency-weighted error worsened). Frozen 464
  showed modest improvement over CL (58.62% closer, median 118.12% vs 121.26%) but still lost to
  zero and strict credibility; secondary only.
- No TFM/TSFM fit, GPU, paid API or spend was used; no raw data were committed. The
  calendar/inflation prior route is closed on existing public `clrd`; do not re-tune or build a
  TFM distillation on this evidence. Any future work needs new data or a new pre-registered question.

## 8. Proposed additional public-data testing map (not authorised)

A bounded completion map for the remaining public-data candidates — recorded-TFM-corrected GLM,
`clrd2025` read-only audit, optional synthetic structure lab, parked classical baseline and
public-data watchlist — is recorded in [`structure-discovery-plan.md`](structure-discovery-plan.md).
No track in that map is authorised or run.
