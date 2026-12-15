# Pre-registration — structural extrapolation repairs in loss reserving

**Status:** Executed 2026-12-14/15. Protocol retained as pre-registered; outcomes in §7. H0 **CONFIRMED**; R1 **UNRESOLVED**; R3 **REFUTED / No-go**.
**Ticket:** [#32](https://github.com/IFoA-ADSWP/tabpfn-reserving/issues/32) (H0), [#35](https://github.com/IFoA-ADSWP/tabpfn-reserving/issues/35) (R1), [#38](https://github.com/IFoA-ADSWP/tabpfn-reserving/issues/38) (R3).
**Companion plan:** `docs/plans/tfm-structural-extrapolation.md` in
[`IFoA-ADSWP/tabular-foundation-model`](https://github.com/IFoA-ADSWP/tabular-foundation-model).
**Audited source:** this repository at commit `275004e1b35658cce27cd3e0766e438bbd64262c`.

This note turns the paper-audit direction into a sequenced, pre-registerable protocol. It does NOT
re-run the closed routes: configuration/tuning, paid vs incurred column, bounded target (R2),
in-triangle row expansion, unconditional widening, or speed. It keeps the repository's existing
stopping rule and four-verdict vocabulary (`CONFIRMED`, `REFUTED`, `UNRESOLVED`, `UNTESTED`).

## 0. Cohort and inference correction

The 464 fleet coverage units are **464 paired evaluations across 257 unique triangles** (up to three
anchors per triangle), drawn from 639 usable triangles out of 775 containers scanned in `clrd`
`IncurLoss`, with the last three diagonals held out. Horizons: 177 one-step, 148 two-step, 139
three-step. The existing binomial standard errors (±2.3pp on the paired rate) treat the 464 units as
independent; any new analysis must report **triangle-level cluster bootstrap** intervals and keep the
original binomial numbers alongside for continuity.

**H0 — cluster-robust recount.** Freeze the 464-row unit list and its hash; reproduce the recorded
point estimates from `actual`, `direct` and `chainladder` primitives; report cluster-bootstrap 95%
CIs (10,000 resamples over the 257 triangles, seed 20261214) for coverage at 50/75/90/95 and the
closer-than-CL rate, with design effect/ICC. No model fit, no new draws. Falsifier: point estimates
fail to reproduce (instrument bug; stop), or clustering has no measurable effect and cluster
intervals are not wider. The depth-bias slope is quoted as recorded from two triangles; a cluster
bootstrap is not estimable there and will not be claimed.

**Decision:** if clustering widens intervals materially, correct the README/manuscript uncertainty
statements and use cluster-robust inference for H1/H2. If not, record why and keep binomial claims.

## 1. H1 — R1 exposure-anchored level

**Question.** Does re-anchoring the delta target to a Bornhuetter–Ferguson/CapeCod prior (premium ×
a-priori loss ratio × %developed) stop the model inventing a level where it should correct one?

**Why.** The measured failure is a level failure: per-step bias is zero where trained and +3.2%
(se 0.36%) per step where the model extrapolates; the fleet point estimate moves the reserve by a
median 141.8% of Chain Ladder's and is worse than Chain Ladder on 61.2% of evaluations. At registration, R1 was the
only untested lever the repository's stopping rule still covered (`docs/experiments.md` §6; see §7 for the outcome).

**Arms.** Keep the direct arm unchanged; replace the prior with premium × a-priori loss ratio ×
%developed. The paired null is **BF's own reserve on the same cells**, not Chain Ladder's.

**Primary endpoint.** Paired closer-than-baseline rate on the 464 units; baseline is the prior
itself. **Bar:** rate rises above the recorded noise floor of 38.8% ± 2.3pp (pairing against the
BF reserve, on the same units); median move off Chain Ladder falls from 141.8%. Report 90/95 coverage
as secondary, not as the primary claim. **Falsifier:** paired rate stays inside the 38.8% ± 2.3pp
band → drop the level-anchoring family, do not re-tune. **Cost:** ~0.85h point-only / ~1.7h with
draws, local CPU, no tokens.

**Inference.** Use triangle-level cluster bootstrap for the paired rate; the original ±2.3pp floor
stays the pre-registered bar, and both intervals are reported. A moved bar is a new ticket.

## 2. H2 — R3 threshold-ladder distribution

**Question.** Does rebuilding the predictive distribution from a ladder of survival-curve thresholds
fix the too-short upper tail before any widening?

**Why.** Coverage is 39.2/59.9/78.0/84.7% at nominal 50/75/90/95; 13.8% of units sit above the
model's own 95% upper bound against 1.5% below. The bucket grid is fixed on the prior and rescaled
to the training target's mean/sd; placing thresholds ourselves gives resolution where the tail is
read and lets coverage be checked level by level.

**Arms.** Predict `P(development exceeds threshold)` over a threshold ladder (nine rungs at the
model's own 95th-percentile scale), rebuild the distribution from the survival curve, and compare
with the recorded bar-bins route on the same 464 units.

**Primary endpoints.** 90/95 coverage and pinball/CRPS. **Bar:** 90/95 coverage lands within 2
binomial SE (≈2.2pp at n=464) of nominal before widening. **Falsifier:** 95% coverage stays ≤86%,
or pinball/CRPS is no better than bar-bins → A4 closed for good, do not re-tune. **Cost:** ≈6h CPU
for the nine-rung ladder, local, no tokens.

## 3. Later, gated arms (not this pre-registration)

- **H3 / R5 (#10)** — cross-triangle context with the five leakage rules in `docs/experiments.md`
  §2; only after H0–H2, mandatory `abc` replication cell (5,211,802).
- **#18** — depth/horizon repair; coordinate with its existing ticket rather than duplicate.
- **#23** — embedding-based OOD detector; ready-to-build, positive-capability claim.
- **#15** — joint correlation structure for the tail; p99 risk margin depends on it.
- **#11** — regime map and adoption rule.
- **R6** — two-stage level × shape (transfer; weaker evidence than R1).
- **R7** — Thinking mode (hosted, token-metered; documented grouped/time-ordered mode).

Ordered/clustered conformal is a **new registration**, not an edit to R3. If added after R3, it must
be pre-registered against R3's result under the same cluster bootstrap.

## 4. Frozen environment and artifact record

- Pins: `tabpfn==9.0.0`, `chainladder==0.10.1`, `numpy==2.5.3`, `pandas==2.3.3` (`requirements.txt`).
- Existing records: `results/fleet/coverage.jsonl`, `results/fleet/FINDINGS.md`,
  `results/fleet/COVERAGE.md`, `results/fleet/CALIBRATION.md`,
  `results/runs/20260918-023600_depth-bias/FINDINGS.md`,
  `results/runs/20260919-three-method-coverage/FINDINGS.md`, `results/remodel/FINDINGS.md`.
- Each protocol ticket must record the command, revision, environment, artifact path and verdict
  (`CONFIRMED` / `REFUTED` / `UNRESOLVED` / `UNTESTED`). A number without a command, revision and
  environment is not evidence.
- Licence/data boundary: TabPFN-3.5 weights are non-commercial, research-only. The CAS data-rights
  question was tracked in #27 and closed as not planned for this research-only scope (no CAS permission
  request is being pursued); do not assert external publication clearance without revisiting it. No
  deployment claim follows from this protocol.

## 5. What would change the recommendation

- **H0:** point estimates reproduce; cluster intervals widen materially → correct uncertainty
  statements and continue. If they do not widen, record that and keep the binomial read.
- **H1:** rate beats the noise floor and median move off CL falls → level repair is live; otherwise
  the exposure-anchored level family is dead.
- **H2:** coverage moves inside 2 SE and pinball/CRPS improves → distribution repair is live;
  otherwise #10/#18/#23 take priority.
- No repair moving the failure → negative structural-extrapolation result; move to exposure
  extrapolation or the #23 detector, not to another fine-tuning campaign.

## 6. Status

Executed 2026-12-14/15. H0 (#32) is **CONFIRMED**; R1 (#35) is **UNRESOLVED**; R3 (#38) is **REFUTED / No-go**.
The bars and falsifiers above are unchanged from the pre-registration; outcomes are in §7.

## 7. Outcomes (2026-12-15)

| arm | verdict | outcome | record |
|---|---|---|---|
| **H0 — cluster recount (#32)** | **CONFIRMED** | 464 units in 257 triangles; triangle-cluster bootstrap design effects 1.08–1.20, ICC 0.06–0.28; all point estimates reproduced and cluster intervals widen modestly without changing any conclusion | `results/runs/20261214-223000_cluster-inference/FINDINGS.md` |
| **R1 — exposure-anchored level (#35)** | **UNRESOLVED** | paired closer-than-BF **42.03%** (binomial 95% CI [37.53, 46.52]; cluster [37.32, 46.69]) sits just above the 41.1% bar but both intervals include it and the 38.8% baseline; median move off Chain Ladder rose to **305.5%** vs 141.8%; median \|error\| **288.1%** vs BF 201.4% and Chain Ladder 121.3%; secondary coverage 34.1/62.5/81.9/87.7% at 50/75/90/95; power boundary — do not re-tune the level family | `results/runs/20261215-154500_r1-level/FINDINGS.md` |
| **R3 — threshold-ladder distribution (#38)** | **REFUTED / No-go** | 464/464 units, 8 parallel workers on 1x RTX PRO 4000 (23.7 min); baseline reproduction matched 39.2/59.9/78.0/84.7%; ladder 90/95 coverage **79.5% / 84.3%** (bands [87.8, 92.2] and [92.8, 97.2]); 95% upper miss **13.1%** vs 13.8% and 99% upper miss **9.3%** vs 6.2%; pinball **+2.888e5** [+408, +7.747e5] and CRPS **+9.65e5** [+1193, +2.576e6] (ladder − bar-bins, cluster 95% CI); both falsifier conditions hit — **A4 closed for good; do not re-tune the ladder** | `results/runs/20261215-212211_r3-ladder/FINDINGS.md` |

R2 (#24, bounded-support target) was a previously closed route, not re-run here: it failed on 75 paired units
(95% coverage 88.0% → 70.7%; upper-tail miss 12.0% → 29.3%) and did not isolate support. Outside this
protocol, the #23 embedding pilot was also **UNRESOLVED** (100 units in 58 triangles; AUCs 0.385–0.499; all
cluster CIs include 0.5). No repair moved the distribution failure; the next deliverable is the negative
measurement paper, with #10/#11/#15/#17 left as future work rather than re-tuning these closed routes.
