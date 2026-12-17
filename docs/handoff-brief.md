# TabPFN-3.5 for loss reserving — working-party hand-off brief

**Record frozen:** 17 December 2026  
**Prepared for:** IFoA Actuarial Data Science Working Party — `tabpfn-reserving`  
**Deliverable:** [`paper/negative-measurement-study.md`](paper/negative-measurement-study.md) and the frozen repository evidence

## Bottom line

On **464 paired backtests from 257 real CAS `clrd` loss triangles**, TabPFN-3.5 (`tabpfn==9.0.0`, default local open-weights configuration) is **not fit for reserving use without independent coverage validation**: its point estimate loses to Chain Ladder and its predictive distribution under-covers at every level with a one-sided short upper tail. Every pre-registered repair route tested was closed without a repair. Do not re-tune the closed routes.

## Headline evidence

- **Point estimate:** closer than Chain Ladder on **38.8%** of 464 units (triangle-cluster 95% CI 34.1–43.4); median absolute error **162.6%** vs Chain Ladder **121.3%**.
- **Coverage (nominal 50 / 75 / 90 / 95):** **39.2 / 59.9 / 78.0 / 84.7%**; under-cover at every level.
- **One-sided tail:** **13.8%** of realised futures sit above the model's own 95% upper bound against nominal 2.5%; only **1.5%** sit below.
- **Classical comparators also under-cover:** on the same units Mack is **74.6% / 79.3%** at 90/95 and the ODP bootstrap **87.1% / 90.9%**; the failure is shared, and at 90/95 Mack is the worst of the three.
- **Mechanism:** per-depth bias is **+3.2% per step** (se 0.36%) where the model extrapolates; a backtest anchored near the ultimate hides it.

## Pre-registered repair programme — closed without a repair

- **R1 exposure-anchored BF/CapeCod level (#35): UNRESOLVED** at the power boundary. Paired closer-than-BF **42.03%** (cluster 95% CI 37.32–46.69); median move off Chain Ladder rose to 305.5%; median absolute error 288.1% vs BF 201.4% / Chain Ladder 121.3%.
- **R2 bounded-support target: failed / closed.** On 75 paired units, 95% coverage 88.0% → 70.7%; upper-tail miss 12.0% → 29.3%.
- **R3 threshold-ladder distribution (#38): REFUTED / No-go.** 464/464 units; 90/95 coverage 79.5% / 84.3% vs bar-bins 78.0% / 84.7%; upper-tail miss worse at 99% (9.3% vs 6.2%); pinball and CRPS worse. A4 closed.
- **P2 paid-increment hurdle (#44): REFUTED / No-go.** 455 increment-complete units; 90/95 coverage 79.3% / 85.7% vs paired paid bar-bins 81.8% / 88.8%; proper scores worse; means dominated by extreme log1p severity draws. Route closed.
- **P3 ordered/cluster-blocked conformal (#45): REFUTED / No-go on width cap.** Held-out mean absolute coverage gap **10.44% → 3.22%** (permutation p=0.0010), 90/95 coverage 79.2%/86.4% → 92.4%/98.7%; but median width exceeded the pre-stated recorded-widening cap at 50%, 75% and 95% (7,307 vs 4,631 at 95%). Route closed.
- **E2b fleet-as-context (#10): REFUTED / No-go.** 464 units × 7 arms, 256 context rows per fit under R1–R5 guards. Same-LOB context raised closer-than-CL from 38.8% to 50.0% and lowered median error from 162.7% to 126.5%, but mean absolute error blew up to **46,696%** vs Chain Ladder **476.9%**, and R3 context-only nulls beat the self-fit (**45.7% / 43.8%** vs 38.8%) → guard broken; the arm is not interpreted as a win. Route closed.
- **#23 embedding detector: UNRESOLVED null pilot.** 100 units/58 triangles; AUCs 0.385–0.499; every cluster CI includes 0.5; not scaled.

## What was tested and closed outside the structural programme

Configuration cells (#22), paid vs incurred column, widening (a placebo), more rows within the triangle (#25), and speed were tested and closed or falsified before the structural programme. They are reported with the paper and are not evidence for re-opening.

## Recommendation and hand-off

**Use the frozen repository and paper as the deliverable; do not spend more compute on this route.** The negative measurement, the depth-bias diagnostic and the one-sided tail result are the contribution.

- **Paper:** [`paper/negative-measurement-study.md`](paper/negative-measurement-study.md) — abstract, evidence map and references; revised 17 December 2026.
- **Status and resumption guide:** [`readiness.md`](readiness.md) and [`../README.md`](../README.md).
- **Third-party technical description:** [`submission.md`](submission.md).
- **Protocols and outcomes:** [`preregistration-structural-extrapolation.md`](preregistration-structural-extrapolation.md), [`preregistration-paid-hurdle.md`](preregistration-paid-hurdle.md), [`preregistration-ordered-conformal.md`](preregistration-ordered-conformal.md), [`preregistration-fleet-context.md`](preregistration-fleet-context.md).
- **Reproducibility gate:** `pytest -q tests/` (144 tests, no model fit), `python scripts/check_figures.py`; each recorded run has a `FINDINGS.md`, `artifact.json`, `manifest.json` and per-unit `units.jsonl` under `results/runs/`.

**Caveats for external use.** This is a research-only project: the CAS `clrd` data ship inside `chainladder`; this record makes **no claim of CAS data clearance** for external publication of derived results — revisit data rights before publishing derived `clrd` outputs. The scope is `IncurLoss` horizons 1–3, default open-weights TabPFN-3.5 without Thinking mode or fine-tuning; the footprint is a measured negative result, not a claim that foundation models cannot help reserving.

**Optional future work (not required for the frozen paper; no work started):** regime map (#11), joint/correlation structure for the tail (#15), residual over-reserve mechanism (#17), clean timing (#9), and a spend-gated hosted Thinking-mode diagnostic (#46). Any of these is a new decision/pre-registration, not a re-tuning of the closed routes.
