# Structure discovery and additional public-data testing — proposed map

**Status:** proposed planning note, 21 December 2026, branch `docs/structure-discovery-plan` based
on `main` commit `b5da05f` (PR #66 merged). **No track below is authorised or run.** This note
records the bounded structure/data scouting result and the proposed completion map so a future
session can start one track with the right gate and stop rule. No TFM/TSFM, GPU, paid API or spend
was used; no raw data were committed.

**Flow gate / lane:** docs chore for the plan; each future experiment is the research lane and
needs its own issue, frozen protocol and owner decision.

---

## 1. Current state

The negative record is on `main`:

- frozen 464-unit `clrd` macro study and repair routes (R1 UNRESOLVED, R2 failed, R3/P2/P3/E2b
  REFUTED, #23 UNRESOLVED null; configuration cells, paid column, widening, row expansion, speed,
  TabICL transfer closed);
- individual-claims Q1 pilot: REFUTED / No-go;
- Stage 1 TabPFN-3.5 factor prior: REFUTED / No-go;
- claim-level SPLICE/SYNTHETIC Stage 0: REFUTED / No-go (classical gate; no TFM fit);
- calendar/inflation prior Stage 0 on public `clrd`: REFUTED / No-go (classical gate; no TFM fit).

Current programme record: [`research-programme.md`](research-programme.md). The performance
record is TabPFN-3.5 local (`tabpfn==9.0.0`) only; no TabPFN-4, no TFM/TSFM fit outside the
recorded studies, no fine-tuning. The current stop rule remains: no new TFM/TSFM/GPU/API work
without a new pre-registered question, owner decision and a Stage 0 classical signal gate.

**Bottom line from structure/data scouting:** the remaining bottleneck is the public data
regime, not a missing foundation-model variant. No verified public real claim-level dataset with
case estimates and revisions, payment histories, reporting/settlement delays, censoring and
claim covariates was found. A future session must not re-tune closed routes or switch datasets in
search of a positive result.

---

## 2. Scouting record (bounded, 21 December 2026)

This was a bounded public-source search, not a systematic review. It inspected metadata/schema
only and downloaded no raw datasets. Sources checked:

| Lead | Finding | Decision |
|---|---|---|
| **Zenodo 18005906** — *On the use of case estimate and transactional payment data in neural networks for individual loss reserving* (Avanzi, Lambrianidis, Taylor, Wong; 2025; DOI `10.5281/zenodo.18005906`; CC-BY-4.0) | Five zip files (~0.88–1.04 GB each, total ~4.97 GB); code and simulated datasets generated from **SPLICE/SYNTHETIC** (`Generate Dataset.R`). Not real insurer claims. | Reject as a new real-data lead; same simulator family as the closed built-in claim-level Stage 0. |
| **Zenodo 23678937** — *Next-Concept Reserving: A Coarse-to-Fine Generator for Claims Development* (2026; CC-BY-4.0) | Working-paper PDF only; uses CAS Schedule P aggregate triangles. | Not a new claims dataset. |
| **Zenodo 24839510** — *Conformal Calibration for Aggregate Claims Reserving: code and results* (2026; MIT) | Code/results for CAS Loss Reserve Database plus Monte Carlo; aggregate data, conformal interval wrapper. | Not claim-level data; overlaps closed distribution/wrapper routes. |
| **Zenodo 22020127** — Malaysian motor inflation-adjusted Chain Ladder pipeline (2026; MIT) | Analysis code; no raw data files listed; aggregate market claims. | Not claim-level; overlaps closed calendar/inflation route. |
| **Zenodo 23894833** — Frequency–severity dependence diagnostics (2026; MIT) | Code plus aggregate S1 package; restricted insurer data not included. | Not real claim-level histories. |
| **Zenodo 20986896** — Scelo desktop workbench (2026; CC-BY-4.0) | Working-paper PDF only. | Not a dataset. |
| **LGPIF Wisconsin Property Fund** | Public policy-year aggregate frequency/severity data. | No claim payment history, case estimates or run-off triangle. |
| **GitHub individual-claims repositories** (e.g. Gabrielli; Avanzi et al.) | Generator code and synthetic data; real portfolios remain proprietary. | No real public claim-level history. |
| **Repository public-data audit** (see [`discovery-gi-domain-map.md`](discovery-gi-domain-map.md) §5) | `clrd`, `clrd2025`, CAS RFP synthetic files, SPLICE, SYNTHETIC, baggingReserve, cascsim, PRISM. | No verified public real claim-level case-estimate dataset. |

**Observation:** primary papers in individual claims reserving state that publicly available
individual claims data are difficult to find; real applications use proprietary insurer data or
synthetic simulators. This is an absence of evidence from a bounded search, not proof that no
public dataset exists.

---

## 3. Public-data inventory for the completion map

| Dataset | Size / structure | Claim-level case estimates? | Useful role |
|---|---|---|---|
| `clrd` frozen 464 / broad 1,742 | 257 frozen triangles / 627 broad triangles; annual 6–10 development ages; `IncurLoss`, paid, premium | No | Strongest public macro panel; existing studies closed; only the recorded-TFM-covariate test (Track A) remains untested. |
| `results/fleet/clrd-IncurLoss.jsonl` | 464 recorded units; Chain Ladder, direct TabPFN-3.5 prediction, anchors, outcomes | No | Input for Track A; no new TFM fit. |
| `clrd2025` | 71,650 rows, 768 groups, 658/768 full 10×10 rectangles; 7 usable triangles under the frozen rule; 0 scoreable frozen units; rectangular, not a drop-in | No | Track B read-only audit only; do not mix into frozen 464. |
| CAS 2025 RFP synthetic files | Public synthetic claim-detail files; file 5 tested as closed Q1 pilot | No; payment-only, closure-lump payments | Not a new lead; Q1 protocol closed. |
| SPLICE / SYNTHETIC built-in | Built-in 3,624 claims; SPLICE has case estimates/revisions; SYNTHETIC payment-only | Yes in SPLICE | Built-in Stage 0 closed; only a genuinely new generator/structure question could use it (Track C, with owner approval). |
| `baggingReserve` synthetic claims/payments | 73,705 claims × 15 cols; 100,614 payment rows; claim covariates, report/settlement delays, reopen/payment flags | No incurred case-estimate revision history | Best synthetic covariate/payment-sequence structure lab candidate (Track C). |
| `cascsim` | 10,030 claims; 135 open; one row per claim with covariates/dates | Partial snapshot; no payment sequence | Sanity check only; too small for main test. |
| `PRISM` | 34,244 claims; all closed; single payment; covariates and dates | No | Not suitable for RBNS/open-claim event histories. |
| `freMTPL` / other pricing portfolios | Policy-level frequency/severity | No | No reserving run-off history; not suitable. |

---

## 4. Proposed tracks

### Track A — Stage 0 GT: recorded-TFM-corrected GLM on frozen 464 (first)

**Status:** not run; needs owner ruling that using the recorded TFM output as a covariate is a
new route, not a re-tune of the closed frozen Delta/TFM arm.

- **Question / hypothesis:** a small pre-registered classical GLM with **Chain Ladder** as offset
  that uses the recorded TabPFN-3.5 direct correction and anchor-observable triangle features
  produces whole-triangle out-of-fold point estimates closer to the realised future than Chain
  Ladder and its controls.
- **Data:** `results/fleet/clrd-IncurLoss.jsonl` — 464 units / 257 triangles. No new data, no new
  TFM fit, no `clrd2025`.
- **Arms:** Chain Ladder exact; zero reserve; recorded uncalibrated direct TabPFN-3.5 (reference
  38.8% closer than CL); no-TFM-covariate GLM; shuffled-correction control; strict credibility
  reference. Preserve all 464 units; no filtering.
- **Folds:** deterministic 5-fold grouped by whole triangle; whole-company sensitivity. Features
  fixed before fitting: recorded TFM correction, non-positive-CL indicator, horizon, `n`, LOB,
  log premium/exposure, CL/premium ratio, training-row count; no post-outcome feature search.
- **Power/bar:** run a fresh read-only power audit from the frozen 464 structure. **Do not reuse
  the draft feasibility bar (45.4% confirmed / 41.1% refuted) without review:** it is below 50%
  on a closer-than-CL endpoint and does not prove improvement over Chain Ladder. Pre-register
  one primary paired endpoint with triangle-cluster bootstrap CI, a permutation/shuffled control
  and a mean/currency guard. Define `CONFIRMED` / `REFUTED` / `UNRESOLVED` before scoring.
- **Caveat:** the frozen 464 is positive-future selected; a positive result would be
  cohort-conditional, not broad sign-unfiltered evidence.
- **Cost:** local CPU, $0, under a few CPU-minutes.
- **Deliverables:** issue; audit/power JSON; frozen protocol; one script + results JSON; findings;
  update programme. If it fails, close recorded-TFM calibration; if it passes, return to owner
  before any new TFM work.

### Track B — `clrd2025` read-only panel audit (second)

**Status:** not run; audit only, no model fits.

- **Question:** can `clrd2025` yield a separate, leak-free, adequately powered run-off panel that
  is not mixed with the frozen 464?
- **Audit tasks:** load `chainladder==0.10.1` `clrd2025`; verify columns, origin/development
  dates, rectangular layout, duplicates, valuation slices, paid/incurred/premium fields, usable
  triangles/anchors, scoreable units and cluster/power structure. Check no overlap with frozen
  `clrd` period/cohort.
- **Pass/fail:** close with a written audit note if it cannot yield a non-overlapping panel with
  enough independent triangles/clusters and scoreable outcomes. If it passes, a separate owner
  decision and new pre-registration are required; do not use it to repeat the closed `clrd` TFM
  direct/factor-prior or calendar/inflation routes.
- **Cost:** local CPU minutes, $0; raw data not committed.

### Track C — Synthetic structure lab (third; only if A/B do not resolve the question)

**Status:** conditional; needs a new pre-registered question and owner approval. Do not re-run
the closed built-in SPLICE/SYNTHETIC Stage 0 protocol.

1. **Audit then choose ONE dataset/regime** (do not run both):
   - **baggingReserve:** 73,705 claims, 100,614 payment rows, covariates, report/settlement
     delays, reopen/payment flags; no case-estimate revisions. Tests a claim snapshot/payment-event
     representation.
   - **SPLICE generated portfolio:** case estimates/revisions, covariates, controllable
     complexity/periods; a new longer/larger/censored portfolio could test a new structure
     question distinct from the closed built-in Stage 0, but remains simulator-conditional.
   - **cascsim:** sanity check only (10,030 claims, 135 open, single snapshot).
2. **Audit:** as-of censoring and anchors, open claims/RBNS, event counts, sequence lengths,
   covariates, claim/accident/calendar cluster structure, usable sample and power; clean raw
   data outside repo; verify generator artefacts and leakage.
3. **Classical Stage 0 gate (CPU, $0, no TFM):** claim-level GLM/GBM or event-summary model versus
   paid/exposure/zero anchors on identical rolling-origin folds, strict as-of censoring,
   permutation control and pre-registered bar. Close if Stage 0 fails.
4. **Conditional Stage 1 (separate owner/budget decision):** one bounded foundation-model arm on
   the chosen representation (tabular snapshot or irregular event sequence) with fixed cost cap,
   same baselines, permutation control, mean/currency/coverage guards. Results are
   simulator-conditional and not real-world evidence.

**Cost:** Track C audit + Stage 0 are local CPU, $0; Stage 1 needs a new explicit cap and is not
authorised by this plan.

### Track D — Parked / optional

- **Classical hierarchical/pooled credibility or pattern-shrinkage baseline** on `clrd`: could
  strengthen the classical comparator, but it is not a foundation-model test. Do not run unless
  the owner separately wants it; avoid re-tuning closed R1 BF/CapeCod level, E2b/#23 embedding or
  closed distribution routes.
- **Public-data watchlist:** no-spend monitoring for a new real public claim-level dataset with
  case estimates/revisions, RBNS/IBNR, reporting/settlement delays, censoring and covariates.
  Any lead goes through a read-only schema/licence audit before a model fit.

---

## 5. Sequence, completion criteria and stop rules

1. **Track A** first (CPU, $0). If it fails, close recorded-TFM calibration. If it passes, owner
   decides whether the cohort-conditional signal justifies any next step.
2. **Track B** read-only audit next (CPU, $0). If it cannot produce a separate powered panel,
   close it and record the reason. If it passes, require a new owner-approved pre-registration
   for one genuinely new question; do not reopen closed routes.
3. **Track C** only if A and B do not close the remaining question and the owner approves a new
   synthetic structure question. Audit, then Stage 0 classical gate. If Stage 0 fails, close.
   If it passes, a separate owner decision is required before any TFM Stage 1.
4. **Finish:** after A/B/C outcomes, write a short completion report, update
   [`research-programme.md`](research-programme.md), close all used issues, and keep the
   negative record on `main`. No TFM/TSFM/GPU/API spend is authorised on existing public data
   without a new decision.

**Explicitly out of scope:** re-running closed `clrd` TFM/direct/factor-prior/calendar/inflation
routes; re-opening Q1; mixing `clrd2025` into the frozen 464; raw-data commits; paid API calls;
using `PostedReserve97`/`PostedReserves2007` as features; hidden feature/model search after
seeing outcomes.

---

## 6. Future-session checklist

- Read [`research-programme.md`](research-programme.md), `AGENTS.md`, `CODING_STANDARDS.md`,
  `docs/agents/research-workflow.md` and the relevant discovery note before editing.
- Create one issue per track; use the tracker vocabulary. New branch/worktree from `main`.
- **Research workflow:** audit first, freeze protocol before scoring, record command/revision/
  environment/artifact, then record verdict (`CONFIRMED`, `REFUTED`, `UNRESOLVED`, `UNTESTED`)
  and decision. Never move a bar after outcomes; close a failed route do not re-tune.
- **Verification for this repository:** `pytest -q tests/` (151 tests at this base),
  `python scripts/check_figures.py`; CI runs `pytest (3.11)` and `pytest (3.12)`; fresh-context
  review before merge; exact-head CI. (This repo's `scripts/check.sh` does not exist; do not copy
  the sibling repo's eight-check command.)
- No raw data or row-level predictions committed; temporary public data stays outside the repo
  and hashes/commands go in the audit JSON.
- Stop if a route fails: record the negative, add it to closed routes in the programme, and do
  not start the next track automatically without owner confirmation.
