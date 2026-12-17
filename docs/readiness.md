# Project status — where the work stands

> **Status:** updated 2026-12-17, after H0 (#32), R1 (#35), R2 (#24), R3 (#38), #23 embedding pilot,
> P2 paid-increment hurdle (#44), P3 ordered conformal (#45) and E2b fleet-as-context (#10).
>
> **Verdict now: the measurement work is complete for the negative paper; the remaining deliverable is the
> paper itself.** There is no hackathon submission to make (#1 closed as not planned) and no CAS permission
> request is being pursued for this research-only scope (#27 closed as not planned). The point estimate loses
> to Chain Ladder; the distribution under-covers one-sidedly; Mack and the ODP bootstrap also under-cover;
> and the pre-registered repair programme closed without fixing the distribution (R1 UNRESOLVED, R2 failed,
> R3 **REFUTED / No-go**, #23 null pilot, P2 paid-increment hurdle **REFUTED / No-go**, P3 ordered conformal
> **REFUTED / No-go** on width cap, E2b fleet-as-context **REFUTED / No-go** on blowups and broken R3
> guard). Do not re-tune the closed routes.

## 0. Resuming this project

Written so that a reader with no previous session context can pick it up.

**Read, in this order:** the top of [`../README.md`](../README.md) (what the project is and the current
position) → this page → [`../results/runs/20261215-212211_r3-ladder/FINDINGS.md`](../results/runs/20261215-212211_r3-ladder/FINDINGS.md)
and [`../results/runs/20261216-005328_paid-hurdle/FINDINGS.md`](../results/runs/20261216-005328_paid-hurdle/FINDINGS.md)
(the pre-registered results) → [`preregistration-structural-extrapolation.md`](preregistration-structural-extrapolation.md)
and [`preregistration-paid-hurdle.md`](preregistration-paid-hurdle.md) (the protocols and outcomes) →
`gh issue list --repo IFoA-ADSWP/tabpfn-reserving` (the worklist).

**Confirm the environment before believing anything else.** The rules are four: nothing is true until
reproduced, the same command twice must give the same number, the baseline must reproduce the incumbent, and
no script issues a verdict it has no power to support.

```bash
cd ~/projects/tabpfn-reserving
.venv/bin/python -m pytest -q tests/       # 144 tests, seconds; NO token and NO model fit needed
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
- **Technical quality and reproducibility:** package, CLI, 144 tests, CI on 3.11/3.12, per-run records with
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
   - **P2 paid-increment hurdle (#44) — REFUTED / No-go:** on the frozen 455 increment-complete units, 90/95
     coverage **79.3% / 85.7%** vs paired paid bar-bins **81.8% / 88.8%**; 95% tail miss flipped to lower
     11.9% / upper 2.4%; pinball and CRPS both worse (median pinball 195.8 vs 105.4, median CRPS 305,391 vs
     300), with extreme log1p severity draws dominating means; both falsifier conditions hit; **P2 closed, do
     not re-tune**.
   - **P3 ordered/cluster-blocked conformal (#45) — REFUTED / No-go on width cap:** held-out mean |gap|
     **3.22%** vs pre 10.44% (recorded widening 4.3%, recorded placebo 5.5%; permutation p=0.0010), 90/95
     coverage 92.4% / 98.7%, horizon-3 gap 14.5% → 5.2%; all coverage/depth bar checks pass, but median
     width exceeds the recorded-widening cap at 50%, 75% and 95% (7,307 vs 4,631 at 95%) → width-cap
     falsifier hit; **P3 closed, do not re-tune**.
   - **E2b fleet-as-context (#10) — REFUTED / No-go:** on the 464 units with up to 256 context rows,
     `same_lob` closer rate 50.0% vs self 38.8% (+11.2pp) and median error 126.5% vs 162.7%, but mean
     abs error blew up to 46,696% vs Chain Ladder 476.9% and the R3 context-only nulls beat the self-fit
     (45.7% / 43.8% closer rate) → guard broken; **E2b closed, do not re-tune**.
   → `results/runs/20261215-154500_r1-level/FINDINGS.md`,
   `results/runs/20260919-bounded-target/FINDINGS.md`,
   `results/runs/20261215-212211_r3-ladder/FINDINGS.md`,
   `results/runs/20260919-embedding-pilot/FINDINGS.md`, `preregistration-structural-extrapolation.md`,
   `results/runs/20261216-005328_paid-hurdle/FINDINGS.md`, `preregistration-paid-hurdle.md`,
   `results/runs/20261216-013917_ordered-conformal/FINDINGS.md`, `preregistration-ordered-conformal.md`,
   `results/runs/20261217-014601_fleet-context/FINDINGS.md`, `preregistration-fleet-context.md`.
6. **Known limitations and future work (not blockers for the paper):** independent per-cell draws miss
   correlation structure (#15); clean timing measurement is parked (#9); the regime map (#11), and the
   residual over-reserve mechanism (#17) are future work. Do not re-open R2, R3/A4, P2, P3, E2b/#10 or the
   R1 level family.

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

## 5. What is next — solution workstream

The negative paper is landed and stands as the record. The next workstream tries to **overcome the measured regression/zero-inflation failure** with new pre-registered protocols — not by re-running closed arms. Success means a protocol clears its pre-registered bar on the frozen cohort with shared folds, leakage guards and cluster inference; if none does, the negative record stands.

### 5.1 Current evidence guiding the order

A free read-only count on the frozen 464-unit cohort (per-cell incremental `CumPaidLoss`, same `regular_block()` window as `IncurLoss`) found:

- **Positive severity is available on every unit:** known positives min 1, median 21, max 36; units with ≥1/≥5/≥10 known positives = **464 / 460 / 430**; positive severity is heavy-tailed (known median 123, p90 2,087, p99 11,808).
- **The zero/positive classifier is sparse per unit:** known both positive and zero in **276/464** units (344/464 if negative increments count as non-positive); future zero rate **24.9%**, positive rate **70.6%**.
- **Negative increments exist:** **3.0%** known and **4.5%** future increments are negative, so a hurdle on “positive vs zero” is not literally valid without an explicit handling rule.
- **Completeness:** 460/464 have all future cells finite; **455/464** have every future increment computable; 9 units have partial future increments.

### 5.2 Priority order

| order | task | why / target | cost | state |
|---:|---|---|---|---|
| **1** | **P2a — free target-choice count** ([#43](https://github.com/IFoA-ADSWP/tabpfn-reserving/issues/43)) | done — `results/runs/20261215-233609_paid-hurdle-target-count/FINDINGS.md`; recommends per-cell incremental `CumPaidLoss` with event `>0` vs `≤0`, positive-severity stage; origin-level is the fallback | read-only; no tokens/GPU | **done**; target sign-off needed on #44 |
| **2** | **P2 — paid-development hurdle protocol** ([#44](https://github.com/IFoA-ADSWP/tabpfn-reserving/issues/44)) | approved at [`preregistration-paid-hurdle.md`](preregistration-paid-hurdle.md); executed and recorded at `results/runs/20261216-005328_paid-hurdle/FINDINGS.md`: per-cell incremental `CumPaidLoss`, event `>0` vs `<=0`, 455-unit sample, paired paid bar-bins baseline | local CPU approved, then pre-outcome GPU amendment (~$0.141 total across attempts) | **done — REFUTED / No-go**; close P2, do not re-tune |
| **3** | **P2 pilot** | completed 455/455 units on one RTX PRO 4000 GPU (8 workers, 10.8 min fitting); 90/95 coverage 79.3% / 85.7%, median pinball/CRPS worse than paid bar-bins; both falsifiers hit | local CPU cancelled; recorded GPU run ~$0.054 | **done**; P2 closed |
| **4** | **P3 — ordered / cluster-blocked conformal** ([#45](https://github.com/IFoA-ADSWP/tabpfn-reserving/issues/45)) | executed at [`preregistration-ordered-conformal.md`](preregistration-ordered-conformal.md), run record `results/runs/20261216-013917_ordered-conformal/FINDINGS.md`: gap 3.22% vs 10.44% pre, perm p=0.0010, horizon-3 gap 14.5%→5.2%; width cap failed at 50/75/95 (7,307 vs 4,631 at 95%) | local arithmetic ~1.5s; no model calls/tokens/GPU | **done — REFUTED / No-go** on width-cap falsifier; close P3, do not re-tune |
| **5** | **#10 — fleet-as-context (E2b)** ([#10](https://github.com/IFoA-ADSWP/tabpfn-reserving/issues/10)) | executed at [`preregistration-fleet-context.md`](preregistration-fleet-context.md), run record `results/runs/20261217-014601_fleet-context/FINDINGS.md`: 464 units × 7 arms, 256 context rows; closer +11.2pp, median error −20.5pp, but mean error 46,696% vs CL 476.9% and R3 nulls beat self-fit (45.7%/43.8% vs 38.8%) | one CUDA GPU, ~15 min fitting; recorded run ~$0.061 (~$0.67 total incl. failed attempts) | **done — REFUTED / No-go** (blowups + broken R3 guard); close #10, do not re-tune |
| **deferred** | **R7 — hosted Thinking-mode 232-unit pilot** ([#46](https://github.com/IFoA-ADSWP/tabpfn-reserving/issues/46)) | vendor-checkpoint diagnostic only; API-only quantiles, no full distribution; ~2.32M tokens for 232 units | tokens; no GPU | needs spend decision; not first |
| **parked** | **#11 regime map, #15 correlated draws, #17 mechanism, #9 timing, proper fine-tuning** | larger / longer-horizon routes; fine-tuning prior evidence only bounds small 3-pass runs | varied | not prerequisites for the next step |

### 5.3 What not to re-open

R1 exposure-anchored level (UNRESOLVED), R2 bounded target (failed), R3 threshold ladder / A4 (REFUTED / No-go), P2 paid-increment hurdle (REFUTED / No-go), P3 ordered conformal wrapper (REFUTED / No-go on width cap), E2b fleet-as-context (REFUTED / No-go; blowups/broken guard), #22 configuration cells, paid delta column, #25 row expansion, widening placebo, #23 embedding pilot, speed, and transfer of TabICL numbers. These are closed by recorded outcomes or are not evidence about TabPFN-3.5.

## 6. Scope notes

- No hackathon entry is being prepared or submitted (#1 closed).
- No CAS permission request is being sent (#27 closed). The ledger no longer asserts data clearance; if an
  external publication of derived CAS results is planned later, reopen that question first.
