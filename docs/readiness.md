# Project status — where the work stands

> **Status:** updated 2026-12-15, after H0 (#32), R1 (#35), R2 (#24), R3 (#38) and the #23 embedding pilot.
>
> **Verdict now: the measurement work is complete for the negative paper; the remaining deliverable is the
> paper itself.** There is no hackathon submission to make (#1 closed as not planned) and no CAS permission
> request is being pursued for this research-only scope (#27 closed as not planned). The point estimate loses
> to Chain Ladder; the distribution under-covers one-sidedly; Mack and the ODP bootstrap also under-cover;
> and the pre-registered repair programme closed without fixing the distribution (R1 UNRESOLVED, R2 failed,
> R3 **REFUTED / No-go**, #23 null pilot). Do not re-tune the closed routes.

## 0. Resuming this project

Written so that a reader with no previous session context can pick it up.

**Read, in this order:** the top of [`../README.md`](../README.md) (what the project is and the current
position) → this page → [`../results/runs/20261215-212211_r3-ladder/FINDINGS.md`](../results/runs/20261215-212211_r3-ladder/FINDINGS.md)
(the final pre-registered result) → [`preregistration-structural-extrapolation.md`](preregistration-structural-extrapolation.md)
(the protocol and outcomes) → `gh issue list --repo IFoA-ADSWP/tabpfn-reserving` (the worklist).

**Confirm the environment before believing anything else.** The rules are four: nothing is true until
reproduced, the same command twice must give the same number, the baseline must reproduce the incumbent, and
no script issues a verdict it has no power to support.

```bash
cd ~/projects/tabpfn-reserving
.venv/bin/python -m pytest -q tests/       # 123 tests, seconds; NO token and NO model fit needed
.venv/bin/python scripts/check_figures.py  # no superseded figure unmarked
```

One real run and one reproduction of the core finding:

```bash
.venv/bin/python -m tabpfn_reserving abc --distribution
# expect: compounded point 12,844,223 | chain-ladder 5,277,760 | route "bar-bins"

.venv/bin/python scripts/depth_bias.py --triangles abc genins --targets delta --anchors-from 3
# expect: slope +0.0317 per step (se 0.0036), intercept ~+0.0001, 287 scored steps
```

The pre-registered R3 run record is committed at
`results/runs/20261215-212211_r3-ladder/` (main commit `b85be85`). It ran on one rented CUDA GPU with 8
parallel worker processes; the code default remains `device="cpu"` and the frozen 464-unit cohort is unchanged.

## 1. Scope decisions and constraints

| item | state |
|---|---|
| Hackathon submission | **Not pursued** — #1 closed as not planned; there is no entry to join or submit |
| CAS data request | **Not pursued** — #27 closed as not planned for the current research-only scope; no permission request is being sent |
| External-publication caveat | This page makes **no claim of CAS data clearance**. The CAS Terms of Use permit personal noncommercial viewing, printing and temporary storage; revisit data rights before any external publication of derived `clrd` results |
| Software licence | Apache-2.0 |
| Data | Ships inside the pinned `chainladder` package; no raw data is redistributed here |
| Model licence | TabPFN-3.5 weights are non-commercial, research-only |

## 2. Artefact status

- **Showcase:** working package and CLI; reserve distribution drawn from the model's own bar distribution;
  figures and a stored-output notebook; depth-bias diagnostic; 464-unit coverage comparison.
- **Creativity:** the reframing of a loss triangle as a prediction problem; the measured depth-bias mechanism;
  the one-sided tail finding; and the negative measurement result with a closed pre-registered repair
  programme.
- **Technical quality and reproducibility:** package, CLI, 123 tests, CI on 3.11/3.12, per-run records with
  commands/revisions/environments/fingerprints, and reproducibility checks. There is no lint/typecheck job in
  this repository's CI by design; `CODING_STANDARDS.md` says so explicitly.

## 3. Scientific position

1. **The point estimate loses.** Over 464 paired fleet evaluations across 257 triangles the model is closer
   than Chain Ladder on **38.8%** (triangle-cluster 95% CI [34.1, 43.4], binomial [34.4, 43.2]); median
   absolute error is **162.6%** against Chain Ladder's **121.3%**, and it moves the reserve by a median of
   142% of Chain Ladder's. The direct-horizon arm removed compounding but not the accuracy gap.
   → `results/fleet/FINDINGS.md`.
2. **The distribution is miscalibrated and one-sided at the tail.** Coverage is **39.2 / 59.9 / 78.0 /
   84.7%** at nominal 50/75/90/95 (z −4.4 to −6.1 cluster-robust; 464 units in 257 triangles, design effects
   1.08–1.20, ICC 0.06–0.28). Over all 464 units **13.8%** sit above the model's own 95% upper bound against
   a claimed 2.5%, while only **1.5%** sit below; the truth exceeds the sampled median in 67.7% of cases.
   → `results/fleet/COVERAGE.md`, `results/runs/20261214-223000_cluster-inference/FINDINGS.md`.
3. **Classical methods also under-cover.** On the identical 464 units Mack covers **74.6%** at nominal 90%
   and **79.3%** at 95%, ODP bootstrap **87.1%** / **90.9%**; this model's **78.0%** / **84.7%** sits
   between them. At 90/95 Mack's is the worst of the three, so the failures are shared rather than unique to
   this model. → `results/runs/20260919-three-method-coverage/FINDINGS.md`.
4. **The mechanism is measured.** Per-step bias is zero where the model has training rows and **+3.2% per
   step** (se 0.36%) where it extrapolates; intercept +0.0001 over 287 scored steps; the effect is hidden by a
   backtest anchored near the ultimate. → `results/runs/20260918-023600_depth-bias/FINDINGS.md`.
5. **The pre-registered repair programme closed without a repair:**
   - **H0 (#32) — CONFIRMED:** cluster-robust recount; conclusions unchanged.
   - **R1 exposure-anchored BF/CapeCod level (#35) — UNRESOLVED:** paired closer-than-BF 42.03% (cluster
     95% CI [37.32, 46.69]) crosses the 41.1% bar and the 38.8% baseline; median move off Chain Ladder rose
     to 305.5% (recorded 141.8%); median absolute error 288.1% vs BF 201.4% and Chain Ladder 121.3%; do not
     re-tune the level family.
   - **R2 bounded-support target (#24) — failed:** on 75 paired units 95% coverage 88.0% → 70.7% and
     upper-tail miss 12.0% → 29.3%; the reconstruction was negative on 72% of units; route closed.
   - **R3 threshold-ladder distribution (#38) — REFUTED / No-go:** ladder 90/95 coverage **79.5% / 84.3%**
     vs bar-bins **78.0% / 84.7%**; 95% upper miss **13.1%** vs 13.8% and 99% upper miss **9.3%** vs 6.2%;
     pinball and CRPS both worse; both falsifier conditions hit; **A4 closed for good; do not re-tune**.
   - **#23 embedding detector — UNRESOLVED null pilot:** 100 units in 58 triangles; miss 14.0%, above-95
     13.0%; AUCs 0.385–0.499; every cluster CI includes 0.5; permutation p 0.18–0.995; not scaled.
   → `results/runs/20261215-154500_r1-level/FINDINGS.md`,
   `results/runs/20260919-bounded-target/FINDINGS.md`,
   `results/runs/20261215-212211_r3-ladder/FINDINGS.md`,
   `results/runs/20260919-embedding-pilot/FINDINGS.md`, `preregistration-structural-extrapolation.md`.
6. **Known limitations and future work (not blockers for the paper):** independent per-cell draws miss
   correlation structure (#15); clean timing measurement is parked (#9); the fleet-as-context arm (#10), the
   regime map (#11), and the residual over-reserve mechanism (#17) are future work. Do not re-open R2, R3/A4
   or the R1 level family.

## 4. What is genuinely done

- Feasibility end to end, packaged: a triangle becomes a prediction problem, a reserve and its full
  distribution come from one model call; the package runs locally on CPU (or recorded CUDA GPU) with no API
  calls for the results.
- The distribution claim is verified rather than asserted: draws come from the model's own bar distribution,
  and Chain Ladder reproduces the CAS package to the pound under tests.
- The point-estimate failure, calibration failure, one-sided tail, depth-bias mechanism, and three-method
  comparison are all measured on committed units with cluster-robust inference and recorded artifacts.
- The pre-registered structural-extrapolation protocol is executed and recorded with verdicts; the closed
  routes are not silently re-scoped.
- Provenance: per-run manifests, commands, revisions, environments, logs, fingerprints, and draws; every
  figure regenerable from a committed command.

## 5. What is next

| step | state / action |
|---|---|
| **Land R3** | done — PR #39 squash-merged to `main` as `b85be85`; #38 closed with the finding recorded |
| **Update project story** | README, readiness, submission, experiments §7 and pre-registration outcomes updated in this documentation pass |
| **Negative measurement paper** | draft at [`paper/negative-measurement-study.md`](paper/negative-measurement-study.md): base fleet comparison, calibration vs Mack/ODP, one-sided tail, depth-bias mechanism, closed repair programme, evidence map and references; no new modelling run |
| **Hackathon / CAS gates** | closed as not planned (#1 and #27): no hackathon submission; no CAS permission request for the current research-only scope |
| **Future work (parked)** | #10 fleet-as-context, #11 regime map, #15 correlation structure, #17 residual over-reserve mechanism, #9 clean timing — optional, not prerequisites for the paper |

## 6. Scope notes

- No hackathon entry is being prepared or submitted (#1 closed).
- No CAS permission request is being sent (#27 closed). The ledger no longer asserts data clearance; if an
  external publication of derived CAS results is planned later, reopen that question first.
