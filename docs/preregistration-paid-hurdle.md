# Pre-registration — P2: per-cell paid-increment hurdle

**Status:** **Executed 2026-12-16 — REFUTED / No-go** (see §10). Approved protocol with a pre-outcome device
amendment (§9): the maintainer approved running the recorded experiment on one rented CUDA GPU instead of the
originally approved local CPU. The **target and binary event are fixed by maintainer decision**: per-cell
incremental `CumPaidLoss`, binary event `increment > 0` vs `increment <= 0`. The **bar and falsifier were
approved by the maintainer on 2026-12-16**; the run is recorded on #44 with no re-tuning after outcomes.
**Ticket:** [#44](https://github.com/IFoA-ADSWP/tabpfn-reserving/issues/44) (P2); depends on the landed P2a
count [#43](https://github.com/IFoA-ADSWP/tabpfn-reserving/issues/43) (`0945e95`, PR #48).

## 1. Question and hypothesis

**Question.** On the frozen cohort, does a two-stage hurdle on per-cell incremental paid amounts — a binary
classifier for `increment > 0` vs `increment <= 0` plus a positive-severity regressor for `increment > 0` —
produce a better-calibrated reserve distribution than the paired bar-bins paid-development baseline?

**Hypothesis.** The hurdle decomposition repairs the distributional failure that zero-shot Delta-arm
regression on `IncurLoss` could not: on the 455 increment-complete units of the frozen cohort, its reserve
distribution lands its 90/95 coverage near nominal before widening and improves pinball/CRPS over the paired
paid-development bar-bins baseline.

**Why this target.** P2a (#43) counted the frozen units on the same `regular_block()` window as `IncurLoss`:
per-cell known increments (12,225 finite; 84.3% positive, 12.7% zero, 3.0% negative) give positive labels on
all 464 units and both positive/non-positive classes on 344/464 units, more than origin-level rows
(314/464). Exact zero is not the only non-positive value; the positive/non-positive event is the honest
binary target.

**Closed-route check.** This is a new target/decomposition. It is not R1 (BF/CapeCod level prior), R2
(bounded share of incurred), R3 (threshold ladder), the paid **Delta** column (#24 was incurred bounded
target; R4 was the paid delta column), #25 row expansion, the widening placebo, #23 embeddings, or speed.
Do not re-tune the closed routes. TabICL hurdle numbers are not evidence about TabPFN-3.5.

## 2. Analysis sample and frozen cohort

- Frozen cohort: the 464 units in `results/fleet/coverage.jsonl`, sha256_16 `48ced99e64455752`, canonical
  cohort hash `caddb03d5f979b9f`.
- Load `CumPaidLoss` on the **same `regular_block()` window** as `IncurLoss`; never trim paid separately
  (that changes triangle size for 69 units).
- **Analysis sample: 455 units** with all future increments computable (both endpoints finite). Pre-declare
  and exclude these 9 partial-future units from all fits and scores, before any model is fitted:
  - `IncurLoss|k=7|GRNAME / LOB#8`
  - `IncurLoss|k=6|GRNAME / LOB#106`
  - `IncurLoss|k=7|GRNAME / LOB#141`
  - `IncurLoss|k=8|GRNAME / LOB#337`
  - `IncurLoss|k=4|GRNAME / LOB#390`
  - `IncurLoss|k=6|GRNAME / LOB#455`
  - `IncurLoss|k=4|GRNAME / LOB#460`
  - `IncurLoss|k=7|GRNAME / LOB#480`
  - `IncurLoss|k=6|GRNAME / LOB#622`
- Available finite training increments only; no imputation. P2a recorded 126 missing known transitions
  across the 464 units and 15 missing future transitions; the 455-unit sample removes the future missingness,
  training rows with a missing endpoint are skipped.

## 3. Target, features and model

### Target

For each origin `a <= anchor` and development transition `d >= 1`:

```text
increment[a,d] = CumPaidLoss[a,d] - CumPaidLoss[a,d-1]
binary label    = 1 if increment[a,d] > 0 else 0
positive label  = increment[a,d] if increment[a,d] > 0
```

**Negative-increment rule (fixed).** Negative increments stay in the non-positive class (`binary label = 0`);
do not clip or alter actual data. On reconstruction, a non-positive prediction contributes **zero**. This
models positive paid development only and cannot represent negative paid releases; that is an explicit
limitation and a pre-stated diagnostic (report the actual future negative-increment share).

### Features and training rows

- Use the recorded direct-arm anchor-time features at each target cell: `direct_features(tri, a, k', gf_k',
  d)` for training anchor `k'`, with the existing anchor-time leakage guard; features use only cells
  observable at `k'`.
- For an evaluation unit at anchor `k`: training anchors are `k' in range(2, max(3, k))`; for each origin
  `a <= k'` and each target cell age `d` with `k'-a < d <= k-a` (so the label cell is observed at the
  evaluation anchor but is strictly future relative to `k'`), emit a row when the two paid levels are finite.
  This reuses the direct arm's `known_until=anchor` clamp applied to per-cell increments.
- Prediction rows at anchor `k`: for every origin `a <= k` and future cell age `d = k-a+1 ... n-1-a`, emit
  one row per cell. All are finite in the 455-unit analysis sample.

### Model and fitting

- Model pin: **TabPFN-3.5**, `tabpfn==9.0.0`, local open weights, default inference configuration; no
  tuning, no Thinking mode, no fine-tuning, no API calls. Device: originally `device="cpu"`; amended before
  outcomes to one rented CUDA GPU (§9).
- Fit **one binary `TabPFNClassifier`** per unit on the per-cell training labels and **one positive-severity
  `TabPFNRegressor`** on the subset with `increment > 0`, using the same anchor-time features.
- **One-class fallback (fixed):** if a unit has only one class in its training labels, skip the classifier fit
  and use the smoothed positive probability `(n_pos + 0.5) / (n + 1)` for every query row. This is required
  for roughly 120 of 464 units under the positive/non-positive event. **Boundary case fixed before fitting:**
  if `n_pos == 0` under the anchor-clamped training rows, there are no positive severity labels to fit; skip
  the severity fit too and reconstruct positive severity as zero (recorded as `degenerate-zero`). A pre-fit
  read-only check of the 455 units found 128 one-class units (127 all-positive, 1 zero-positive:
  `IncurLoss|k=4|GRNAME / LOB#693`), consistent with the P2a estimate (~120/464), so the run continues.
- **Severity scale:** fit the positive-severity regressor on `log1p(amount)` and invert with `expm1` when
  sampling; amounts are heavy-tailed (known positive p99 11,808, max 85,334). The scale is fixed here before
  any result; no alternate transform is searched.
- **Sampling:** 300 draws per unit, draw seed 0 (`np.random.default_rng(0)` per unit); for each future cell,
  draw Bernoulli(`p_positive`) and, when positive, draw a positive severity from the regressor's bar
  distribution; set non-positive cells to zero; sum the sampled future cell increments over origins/cells to
  obtain the reserve sample. Cells are sampled independently (existing #15 limitation; do not change it in
  this protocol). Implementation order fixed before the run: one `default_rng(draw_seed)` per unit, severity
  draws first, then Bernoulli masks; severity is sampled from bar-bins draws and inverted with `expm1` and
  lower-bounded at 0.

## 4. Paired baseline and paired comparison

**Primary paired baseline.** Fit the recorded bar-bins `TabPFNRegressor` direct Delta arm on the **paid**
column, on the same 455 units/anchors/frozen window, 300 draws per unit, draw seed 0, target `"delta"`,
using the recorded harness. All 455 units are fitted with no additional minimum training-row filter beyond
at least one finite row; one included unit (`IncurLoss|k=4|GRNAME / LOB#657`) has 4 paid baseline training
rows and is kept (pre-outcome fix recorded in §9). This is a fresh paid coverage baseline (no paid coverage baseline exists on
disk); it is fitted alongside P2 on exactly the same units and realised paid futures. Record the baseline's
distribution route (`exact`/`bar-bins` expected) and verify it is `exact`/`bar-bins` on every unit before
analysis; if not, stop and report the harness issue rather than comparing a changed route.

**Secondary diagnostic.** Chain Ladder paid point reserve on the same cells is reported as a reference, not
used for distribution coverage.

**Scores.** For both arms, compute the empirical reserve distribution quantiles from the 300 draws and score
against the realised future paid reserve (sum over origins of `P[a,n-1-a] - P[a,anchor-a]` on the 455 units):
central coverage at 50/75/90/95, tail diagnostics at 95/99, mean pinball loss over the nine ladder levels
`[0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]`, and empirical CRPS. All inference uses
triangle-level cluster bootstrap (B = 10,000, seed 20261214) with binomial intervals alongside. Both arms
are paired on the identical units, anchors, cells and realised futures.

## 5. Approved bar and falsifier (maintainer sign-off 2026-12-16)

**Proposed primary endpoints.** Reserve-distribution coverage at 90% and 95%, and pinball/CRPS loss of the
hurdle versus the paired bar-bins paid baseline on the same 455 units.

**Proposed bar.** The bar is met if **both**:
1. 90% coverage is within ±2.2pp of nominal ([87.8, 92.2]) **and** 95% coverage is within ±2.2pp of nominal
   ([92.8, 97.2]) before widening; and
2. both pinball and CRPS are lower (better) than the paired bar-bins baseline, with the paired
   hurdle-minus-baseline cluster 95% CI entirely below zero.

**Proposed falsifier.** The hypothesis is refuted if **either**:
1. 95% coverage is ≤86%; or
2. pinball or CRPS is no better than the paired bar-bins baseline (paired difference ≥ 0 or its cluster 95%
   CI includes 0).

If neither bar nor falsifier is hit (borderline coverage or mixed scoring), record **UNRESOLVED** and do not
re-tune. No re-tuning of thresholds, severity scale, fallback or target after seeing outcomes; a moved bar is
a new ticket.

## 6. Analysis plan and decision rule

1. Validate frozen cohort and the 455-unit exclusion list; record hashes and unit ids before fitting.
2. Fit the paired paid bar-bins baseline and verify its route on every unit.
3. Fit the per-cell hurdle; record the rung/rung statuses, one-class fallback counts, missing-label counts,
   negative-increment diagnostics, and per-unit draws.
4. Compute coverage, tail diagnostics, pinball/CRPS, paired cluster bootstrap intervals, and the
   pre-registered verdict.
5. Record the run directory (`results/runs/<timestamp>_paid-hurdle/`) with command, revision, environment,
   manifest, per-unit `units.jsonl`, `FINDINGS.md`; link it from #44.

**Decision.** `CONFIRMED` → the paid-increment hurdle is a live distribution repair arm. `REFUTED` → close
the route without re-tuning. `UNRESOLVED` → report the power boundary; do not re-tune. No other experiment is
authorised by this protocol.

## 7. Cost

Originally local CPU only, no tokens or GPU; amended before outcomes (§9) to one rented CUDA GPU (~$0.3/hour
ceiling, expected under ~$0.25 for the short run), still with no hosted API tokens. Per unit: one classifier
+ one positive-severity regressor (two fits) plus one paid bar-bins baseline fit on 455 units; one-unit CPU
smoke took ~14.7 s and the partial CPU run reached 26/455 units before cancellation, consistent with roughly
1–3 h CPU sequential; the GPU run uses local CUDA workers and is expected to finish in well under an hour
including provisioning. No hosted API spend.

## 8. What would change the recommendation

- A confirmed bar would support a paid-increment hurdle as a distribution repair; a refuted bar closes P2
  without re-tuning. A missing baseline route or a broken frozen cohort refuses the run before fitting.
- If the one-class fallback count is materially different from the P2a estimate (~120/464), stop and report
  the discrepancy before fitting.
- This protocol does not authorise the deferred hosted Thinking-mode pilot (#46) or any other route.

## 9. Amendment — device change before outcomes (2026-12-16)

After the local CPU run had written 26/455 partial units (no paired analysis or outcome verdict had been
computed), the maintainer directed cancelling it and running on GPU. The partial CPU run was killed and its
partial directory discarded before any result analysis. This amendment changes **only the compute device**
from local CPU to one rented CUDA GPU (local open weights, same `tabpfn==9.0.0` TabPFN-3.5 model, same
default inference configuration, same 300 draws/seed 0, same paired baseline and same 90/95 bar and
falsifier). The 455-unit sample, exclusions, negative-increment rule, one-class fallback, `log1p` severity
scale and all endpoints remain unchanged; no outcome has been inspected. GPU spend is capped by a per-hour
offer ceiling and the rented instance is destroyed on completion.

**Second pre-outcome implementation fix (2026-12-16).** The first GPU attempt ran all 455 units in 6.9 min
but refused a verdict because one unit (`IncurLoss|k=4|GRNAME / LOB#657`) has 4 paid baseline training rows,
below the `MIN_TRAIN_ROWS=5` guard inherited from the R1/R3 scripts. This protocol specifies the same 455
units with no minimum-row exclusion; the 4-row paid `TabPFNRegressor` fit was verified to run and return the
required `exact` / `bar-bins` route, and the guard was lowered to 1 row. The refused partial run was not
analysed for a verdict and its artifact is not used; the rerun is the recorded experiment.

## 10. Outcome (2026-12-16)

**Recorded run:** `results/runs/20261216-005328_paid-hurdle/` (`FINDINGS.md`, `artifact.json`,
`manifest.json`, `units.jsonl`), commit `de00114`, one RTX PRO 4000 GPU, 8 workers, 455/455 units in 250
triangles, 0 errors; baseline route `exact`/`bar-bins` on 455/455; 300 draws/unit, seed 0; cluster bootstrap
B = 10,000, seed 20261214. Frozen cohort and recorded point-estimate reproduction gates passed; the 9
pre-declared partial-future units were excluded.

| endpoint | hurdle | paired paid bar-bins baseline |
|---|---|---|
| 50% coverage | 37.6% | 43.7% |
| 75% coverage | 60.9% | 65.3% |
| **90% coverage** (bar [87.8, 92.2]) | **79.3%** (outside) | 81.8% |
| **95% coverage** (bar [92.8, 97.2]) | **85.7%** (outside; ≤86% falsifier hit) | 88.8% |
| 99% coverage | 93.2% | 94.7% |
| 95% tail miss | lower 11.9%, upper 2.4% | lower 2.4%, upper 8.8% |
| 99% tail miss | lower 5.9%, upper 0.9% | lower 0.7%, upper 4.6% |
| pinball (mean / median) | 2.14e52 / **195.8** | 1836 / **105.4** |
| CRPS (mean / median) | 8.36e99 / **305,391** | 4751 / **300** |

- **Verdict: REFUTED / No-go.** Both falsifier conditions hold: hurdle 95% coverage is 85.7% (≤86%) and
  neither pinball nor CRPS is better than the paired paid bar-bins baseline (both paired mean differences
  >0 with cluster 95% CIs entirely above zero). The hurdle also fails both coverage bands.
- **Why it failed, measured:** the hurdle did not fix the baseline's distribution; it flipped the tail miss
  to over-reservation (lower-tail miss 11.9% vs upper 2.4% at nominal 95%). Extreme positive-severity draws
  from the log1p regressor dominate mean proper scores (179/455 units with CRPS > 1e10), while median
  pinball and CRPS are also worse than the baseline.
- **Pre-stated boundary diagnostics:** 128/455 units used the one-class fallback (127 all-positive plus the
  1 degenerate-zero unit `IncurLoss|k=4|GRNAME / LOB#693`); 327 units fitted the classifier; 4.5% of future
  paid increment cells were negative and remained in the non-positive/zero reconstruction class.
- **Decision:** P2 (paid-increment hurdle) is **closed; do not re-tune the hurdle, target, severity scale
  or fallback**. P3 (#45) and the deferred R7/#46 are not authorised by this protocol. Total P2 GPU spend
  (including two failed setup/record attempts) was ~$0.141; the recorded run cost ~$0.054.
