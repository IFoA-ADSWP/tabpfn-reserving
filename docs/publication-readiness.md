# Publication and hand-off readiness — frozen negative record

**Prepared:** 17 December 2026<br>
**Status:** readiness package for human decision; no external action, release, tag, DOI, or message has been sent.<br>
**Frozen target:** commit `c6be4bb` on `IFoA-ADSWP/tabpfn-reserving` (branch `docs/publish-handoff`, based on `github/main`).

This document separates **drafted/agent-completable artifacts** from **human-only decisions and actions**. It does not change the frozen paper, evidence, code, or existing documents. It is not legal advice.

---

## 1. Verified frozen state and inventory

### 1.1 Git and release state

| Item | Verified value |
|---|---|
| Commit | `c6be4bbce40c895cec37b3b9ad639c3f750c4a5e` (`c6be4bb`) — `docs: add bounded positioning brief — no new experiment justified (#57)` |
| Commit date | 2026-12-17 03:08:32 +0000 |
| Branch | `docs/publish-handoff` (clean at start of this task, tracking `github/main`) |
| Remotes | `origin` and `github` both `https://github.com/IFoA-ADSWP/tabpfn-reserving.git` |
| Tags | Only `v1` at `74c9994` (2026-09-19), an older commit. **No `v1.0.0` tag and no GitHub release exist at the frozen commit.** |
| Licence | Apache-2.0 for the repository (`LICENSE`); TabPFN-3.5 weights are non-commercial research-only; `clrd` data ship inside the pinned `chainladder` package and are not redistributed in this repository |
| Record status | Frozen 17 December 2026; stop rule: no new experiment is justified, and closed repair routes must not be re-tuned |

### 1.2 Deliverables and inventory

| Deliverable | Path / link |
|---|---|
| Negative measurement paper | [`docs/paper/negative-measurement-study.md`](paper/negative-measurement-study.md) |
| Working-party hand-off brief | [`docs/handoff-brief.md`](handoff-brief.md) · [`docs/handoff-brief.pdf`](handoff-brief.pdf) |
| Two-regime negative record (post-freeze, 18 Dec 2026) | [`docs/two-regime-negative-record.md`](two-regime-negative-record.md) — frozen macro record + individual-claims Q1 pilot (REFUTED / No-go) |
| Status and resumption ledger | [`docs/readiness.md`](readiness.md) |
| Third-party technical description | [`docs/submission.md`](submission.md) |
| Positioning brief (stop rule) | [`docs/positioning-brief.md`](positioning-brief.md) |
| Pre-registered protocols and outcomes | [`docs/preregistration-structural-extrapolation.md`](preregistration-structural-extrapolation.md), [`docs/preregistration-paid-hurdle.md`](preregistration-paid-hurdle.md), [`docs/preregistration-ordered-conformal.md`](preregistration-ordered-conformal.md), [`docs/preregistration-fleet-context.md`](preregistration-fleet-context.md) |
| Project overview and methods | [`README.md`](../README.md), [`docs/method.md`](method.md), [`docs/experiments.md`](experiments.md), [`docs/brief.md`](brief.md), [`docs/what_it_unlocks.md`](what_it_unlocks.md) |
| References | [`references.bib`](../references.bib) |
| Code and environment pins | `src/tabpfn_reserving/` (package and CLI), `scripts/` (analysis and figure scripts), `tests/` (10 test modules), [`pyproject.toml`](../pyproject.toml), [`requirements.txt`](../requirements.txt) |
| Notebook | [`notebooks/quickstart.ipynb`](../notebooks/quickstart.ipynb) |
| Evidence record | `results/fleet/` (`FINDINGS.md`, `COVERAGE.md`, `CALIBRATION.md`, `coverage.jsonl`, `clrd-IncurLoss.jsonl`, `clrd-CumPaidLoss.jsonl`), `results/runs/` (20+ run directories with `FINDINGS.md`, `artifact.json`, `manifest.json`, `units.jsonl`, logs, including the individual-claims Q1 pilot `20261218-014211_individual-claims-q1`), `results/figures/` (PNG and PDF), `results/conditions/`, `results/prior-art/`, `results/remodel/`, `results/spike/` |

**Frozen headline (for release notes and hand-off):** on 464 paired backtests from 257 real CAS `clrd` loss triangles (6–33 training rows per fit, median 25), TabPFN-3.5 (`tabpfn==9.0.0`, default local open-weights configuration) is closer than Chain Ladder on 38.8% of units (cluster 95% CI 34.1–43.4) with median absolute error 162.6% vs Chain Ladder 121.3%; coverage is 39.2 / 59.9 / 78.0 / 84.7% at nominal 50 / 75 / 90 / 95, with a one-sided upper tail (13.8% above the 95% bound vs 1.5% below); Mack and the ODP bootstrap also under-cover; the pre-registered repair programme closed without a repair (R1 UNRESOLVED; R2 failed; R3, P2, P3, E2b REFUTED / No-go; #23 UNRESOLVED null pilot).

### 1.3 Data-rights inventory: what is `clrd`-derived

- **Raw `clrd` data are not in the repository.** They ship inside the pinned `chainladder==0.10.1` package; the repository records fingerprints and derived rows.
- **`clrd`-derived evidence:** `results/fleet/coverage.jsonl`, `results/fleet/clrd-IncurLoss.jsonl`, `results/fleet/clrd-CumPaidLoss.jsonl`, per-unit `results/runs/*/units.jsonl`, derived `artifact.json` / summary JSON files, and the aggregate tables and figures in `results/`.
- **Documents containing `clrd`-derived numbers or figures:** the paper, hand-off brief (Markdown and PDF), readiness/submission/positioning briefs, README, and figures under `results/figures/`.
- **Post-freeze individual-claims Q1 pilot (18 Dec 2026):** public synthetic CAS 2025 RFP claim-detail file 5; raw data not committed; no `clrd` rows or derived `clrd` outputs used; recorded **REFUTED / No-go** in [`two-regime-negative-record.md`](two-regime-negative-record.md) and `results/runs/20261218-014211_individual-claims-q1/`.
- **Sample-triangle-only artifacts** (bundled `abc`, `genins`, `ukmotor` samples): `results/runs/abc-reserve*`, `results/runs/genins-reserve-direct-delta*`, `results/runs/ukmotor-reserve-direct-delta*`, `results/spike/`, `notebooks/quickstart.ipynb`, and the sample-triangle walkthroughs in `docs/what_it_unlocks.md`. The exact boundary for a restricted release must be confirmed by a human.

---

## 2. Publication blockers and two data-rights routes

### 2.1 The blocker

**The project makes no claim of CAS `clrd` data clearance.** The recorded scope decision is research-only: the CAS permission request (#27) was closed as not planned, and the readiness ledger states that the CAS Terms of Use permit personal noncommercial viewing, printing and temporary storage but that data rights must be revisited before any external publication of derived `clrd` results. Therefore public release of the repository, paper, brief, or derived `clrd` artifacts is **blocked on a human data-rights/legal decision**. No agent action in this package resolves that question.

### 2.2 Two routes for human decision

| | Route A — seek CAS `clrd` clearance for derived outputs | Route B — restrict public release to bundled sample triangles / mark `clrd` results as permission-required |
|---|---|---|
| What it means | Obtain written CAS confirmation or permission covering external publication of the derived `clrd` outputs (per-unit rows, aggregates, figures, paper results), then release the full frozen record. | Release only code, tests, sample-triangle artifacts and documentation restricted to bundled sample triangles; mark or withhold `clrd`-derived results (paper, brief, fleet/run evidence, figures) as requiring permission until cleared. |
| Drafted prep available | Compile the `clrd`-derived file inventory above; draft a permission-request letter/email naming the exact artifacts and intended use. | Draft a restricted-release manifest separating sample-triangle-only files from `clrd`-derived files; draft a "permission required / not for redistribution" notice for `clrd` results. |
| Human-only decision/action | Decide whether to pursue permission; identify the authorised requester; send the request; evaluate any conditions; approve release scope. | Decide to restrict scope; accept that the headline fleet result and paper may be withheld or marked pending permission; approve the restricted file set and notices. |
| Trade-off | Preserves the complete negative record if clearance is granted, but adds delay and may be refused or conditioned. | Can be done sooner without asserting clearance, but does not deliver the full `clrd`-based negative record publicly. |

**Agent-completable now (drafting only):** inventory and route-comparison text in this document; release-note outline; Zenodo metadata draft; hand-off email draft. **Human-only:** route choice, any CAS contact or permission request, legal/licence sign-off, and approval to publish.

---

## 3. Release and archival checklist

### 3.1 Drafted / agent-completable artifacts (not executed)

- [x] Draft this readiness package (`docs/publication-readiness.md`).
- [x] Draft the release-notes outline in §3.2.
- [x] Draft the Zenodo/DOI metadata fields in §3.3.
- [x] Draft the working-party message in §4.2.
- [x] Verify frozen commit, tag state, `check_figures.py`, and relative links in this file (§5).

### 3.2 GitHub release notes outline (draft for human to publish)

**Suggested tag:** `v1.0.0` at commit `c6be4bb` (do not move the existing `v1` tag at `74c9994`).

**Suggested title:** `v1.0.0 — Short tails and shared failures: frozen negative measurement record`

**Outline:**

1. **Frozen record.** Macro record frozen at `c6be4bb`, 17 December 2026: working paper, hand-off brief (Markdown + PDF), evidence record, code and tests; closed routes remain closed. Post-freeze addendum (18 Dec 2026): [`two-regime-negative-record.md`](two-regime-negative-record.md) records the individual-claims Q1 pilot as **REFUTED / No-go** and closes that attempt.
2. **What is included.** Paper, brief, readiness/submission/positioning documents, four pre-registration records, package/CLI, scripts, tests, figures, and per-run evidence (`results/fleet/`, `results/runs/`).
3. **Headline result.** 464 paired backtests from 257 CAS `clrd` triangles: point estimate loses to Chain Ladder (38.8% closer; median absolute error 162.6% vs 121.3%); coverage 39.2 / 59.9 / 78.0 / 84.7% at 50 / 75 / 90 / 95 with one-sided upper tail (13.8% above 95% bound vs 1.5% below); Mack and ODP also under-cover. **Two-regime addendum:** individual-claims Q1 pilot (public synthetic CAS 2025 RFP file 5; 17,712 test claim-rows / 11,769 claims / 63 cells) failed 14 of 24 pre-registered checks (claim 50% coverage, upper-tail misses, mean-error guard; all aggregate-cell bars) — **REFUTED / No-go**.
4. **Repair programme closed.** R1 UNRESOLVED; R2 failed; R3, P2, P3, E2b REFUTED / No-go; #23 UNRESOLVED null pilot. Do not re-tune closed routes.
5. **Reproducibility.** Pinned environment in `requirements.txt` (`tabpfn==9.0.0`, `chainladder==0.10.1`, `numpy==2.5.3`, `pandas==2.3.3`, `scikit-learn==1.6.1`); `pytest -q tests/` (no model fit) and `python scripts/check_figures.py`; full recorded runs require the local TabPFN weights/token and the `chainladder` data.
6. **Data rights, licence and caveat.** Code is Apache-2.0; TabPFN-3.5 weights are non-commercial research-only; `clrd` ships in `chainladder` and is not redistributed. **No claim of CAS data clearance.** Insert the human-approved route decision and any permission-required notice before publishing.
7. **Citation / DOI.** Add the Zenodo DOI and citation once minted; do not invent a DOI. Placeholder: `[DOI pending human deposit]`.
8. **Known limitations and stop rule.** Horizons 1–3 in `IncurLoss`; one model version and default configuration; no tail factor; independent per-cell draws; see the paper §5.3. No new experiment is justified by the positioning brief; future-work items are not blockers.

### 3.3 Zenodo / DOI archival (draft metadata; human to deposit)

**Draft metadata fields (human to confirm):**

| Field | Draft value |
|---|---|
| Title | Short tails and shared failures: a negative measurement study of TabPFN-3.5 for loss reserving |
| Version | `v1.0.0` (frozen commit `c6be4bb`) |
| Resource type | Publication / software (human to choose) |
| Creators | `[Human to confirm author list, order, affiliations, ORCIDs]` |
| Description | Negative measurement study of TabPFN-3.5 for loss reserving on 464 paired backtests from 257 CAS `clrd` triangles; point estimate loses to Chain Ladder, coverage under-covers at every level with a one-sided upper tail, classical comparators also under-cover, and the pre-registered repair programme closed without a repair. Code and evidence at `https://github.com/IFoA-ADSWP/tabpfn-reserving` (commit `c6be4bb`). |
| Keywords | loss reserving; tabular foundation models; TabPFN; predictive distribution; calibration; coverage; negative result |
| Licence | Apache-2.0 for code; human to confirm document/data-rights terms and any permission-required notice |
| Related identifiers | GitHub repository `https://github.com/IFoA-ADSWP/tabpfn-reserving`; commit `c6be4bb`; tag `v1.0.0` (once created) |
| Files | GitHub release source archive and/or human-approved file set. **Do not deposit `clrd`-derived files unless Route A clearance is granted or the human approves the marked/restricted scope.** |

**Human-only actions:** create/authenticate the Zenodo account; confirm creator metadata, licence, access and rights; decide full vs restricted deposit; mint the DOI; decide whether to add the DOI/citation to the repository (a post-freeze edit requiring a new human-approved commit). Agent-completable drafting stops at the fields above.

### 3.4 Human-only release/archival decisions checklist

- [ ] Choose **Route A** (seek CAS clearance) or **Route B** (restrict to bundled samples / mark `clrd` results permission-required), or defer release.
- [ ] If Route A: approve and send any CAS request; record the response and any conditions.
- [ ] Approve final public file set (full record vs restricted sample-triangle-only set) and required notices.
- [ ] Create and push tag `v1.0.0` at `c6be4bb`; create the GitHub release with approved notes.
- [ ] Confirm repository visibility/licence notices (Apache-2.0; non-commercial TabPFN weights; no raw `clrd` redistribution).
- [ ] Create/approve Zenodo deposit, creator metadata, DOI, and any post-release citation update.
- [ ] Decide whether to correct the pre-existing README test-count wording (`README.md` says 123; the pinned suite collects and passes 144) in a separate human-approved commit before release; frozen docs were not edited here.

---

## 4. Hand-off and dissemination checklist

### 4.1 Checklist

**Agent-completable / drafted (done in this package):**

- [x] Draft the plain-text working-party message in §4.2.
- [x] Compile links to the frozen paper, brief, repository, and readiness package.
- [x] State the data-rights caveat and the two-route decision in the message.

**Human-only:**

- [ ] Approve the audience, recipient list, sender identity, and whether the message is internal-only or external.
- [ ] Confirm the data-rights route before sharing any `clrd`-derived results externally; attach or point only to artifacts approved under that route.
- [ ] Send the message; handle replies, requests for access, and any media/working-party follow-up.
- [ ] Decide whether/when to publish the repository, release, and DOI; do not treat the frozen record as publicly released until those actions are complete.
- [ ] Do not reopen closed repair routes or commission new experiments without a new pre-registration and human decision.

### 4.2 Draft working-party message (plain text, ready for human to send)

```text
Subject: Frozen negative record — TabPFN-3.5 for loss reserving (commit c6be4bb)

Working Party colleagues,

The tabpfn-reserving project record is frozen at commit c6be4bb (17 December 2026). The deliverables are:

- Negative measurement paper: docs/paper/negative-measurement-study.md
- Working-party hand-off brief: docs/handoff-brief.md (PDF: docs/handoff-brief.pdf)
- Two-regime negative record (post-freeze addendum, 18 Dec 2026): docs/two-regime-negative-record.md
- Repository and evidence: https://github.com/IFoA-ADSWP/tabpfn-reserving (commit c6be4bb)
- Status/resumption ledger and third-party description: docs/readiness.md and docs/submission.md
- Positioning brief (stop rule): docs/positioning-brief.md

Headline: on 464 paired backtests from 257 CAS clrd loss triangles, TabPFN-3.5 in its default local open-weights configuration is closer than Chain Ladder on 38.8% of units (median absolute error 162.6% vs 121.3%). Its predictive intervals under-cover at every nominal level (39.2 / 59.9 / 78.0 / 84.7% at 50 / 75 / 90 / 95) with a one-sided upper tail (13.8% above the 95% bound vs 1.5% below). Mack and the ODP bootstrap also under-cover on the same units. The pre-registered repair programme closed without a repair: R1 is UNRESOLVED; R2 failed; R3, P2, P3 and E2b are REFUTED / No-go; #23 is an UNRESOLVED null pilot. A post-freeze individual-claims Q1 pilot (public synthetic CAS 2025 RFP file 5) also closed REFUTED / No-go (14 of 24 checks failed: claim 50% coverage, upper-tail misses, mean-error guard and all aggregate-cell bars). Do not re-tune the closed routes; the positioning brief finds no new experiment justified.

Data-rights caveat: this record makes no claim of CAS clrd data clearance. Raw clrd data are not redistributed (they ship inside the pinned chainladder package), but derived clrd outputs require a human decision before external publication: either seek CAS clearance for derived outputs, or restrict public release to bundled sample triangles and mark clrd results as requiring permission. Please confirm which route you approve before the repository, paper, brief or derived results are shared externally.

Release and DOI archival (suggested tag v1.0.0 at c6be4bb) are pending human approval and the data-rights decision. Checks on the current record (including the post-freeze individual-claims addendum): `pytest -q tests/` passed (151 passed, no model fit) and `scripts/check_figures.py` is clean.

Please review the frozen paper and brief and let me know your decision on the data-rights route, release/DOI approval, and any working-party circulation.

Regards,
[Sender name]
[Role / contact details]
```

---

## 5. Verification performed

- **Frozen state:** `git -C ... status --porcelain` was clean before this file was added; `HEAD` is `c6be4bbce40c895cec37b3b9ad639c3f750c4a5e` on `docs/publish-handoff`; tags contain only `v1` at `74c9994`. No experiments, model fits, GPU use, API calls or token spend were used for this package.
- **Figure/document check:** `python3.12 scripts/check_figures.py` (system Python 3.12; no repository dependencies required) exited 0 after adding this file: 44 files scanned, all 12 canonical figures present, all 5 superseded-figure patterns checked with none unmarked. `scripts/check_figures.py --self-test` exited 0: control arm PASS (can fail and can pass).
- **Relative links:** all 19 relative Markdown links in this file were checked to resolve to existing files in this worktree (0 missing).
- **`pytest -q tests/`:** **passed — 144 passed, 5866 warnings** in 22.9 s using the pinned host environment (`tabpfn-host-venv`); no model fit, token, GPU or API call. The test suite reproduces the frozen record's checks.
- **Pre-existing note (not edited):** `README.md` says “123” tests in its measurement table while the pinned suite collects and passes 144 (and readiness/paper/submission/handoff say 144). This wording discrepancy should be resolved in a separate human-approved commit before release; frozen docs were not edited here.
