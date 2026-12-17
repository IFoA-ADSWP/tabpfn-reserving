# Pre-registration — E2b / #10: the fleet as context

**Status:** **Executed 2026-12-17 — REFUTED / No-go** (see §9). Approved protocol; the maintainer approved
the context construction, leakage rules, arms, bar and falsifier on 2026-12-16, and the gate tolerances in
§7–§8 before any fleet outcome was inspected. The frozen cohort, model pin and evaluation unit are unchanged.
**Ticket:** [#10](https://github.com/IFoA-ADSWP/tabpfn-reserving/issues/10) (E2b; cross-triangle context),
following the pre-registered E2b design in [`experiments.md`](experiments.md) §E2b and §5.4, and the closed
local routes R1/R2/R3, P2 (#44), P3 (#45) and #23.

## 1. Question and hypothesis

**Question.** On the frozen 464-unit fleet, does giving each fit in-context training transitions from
**other** triangles of the CAS Loss Reserve Database — subject to the R1–R5 leakage rules — make the
deviation from Chain Ladder learnable from many triangles instead of 6–33 rows, and improve the paired point
estimate over the in-run direct (`none`) arm and Chain Ladder?

**Hypothesis.** The direct arm's failure was an information-regime failure: a fit saw only one triangle's
6–33 training rows, so it could not learn when the Chain-Ladder-relative correction should depart from 1.
A context sample of other triangles' observed transitions (observable as of the target anchor) lets TabPFN-3.5
learn that correction across triangles. This is a **point-estimate** test; it does not reopen the failed
distribution routes.

**Closed-route check.** This is not R1 (exposure-anchored level), R2 (bounded support), R3 (threshold ladder),
P2 (paid-increment hurdle), P3 (ordered conformal interval wrapper), #22 configuration cells, #25 row
expansion, the widening placebo, #23 embeddings, or speed. The one factor varied is **whether context rows
from other triangles are supplied, and from which pool**. Everything else — anchors, target, features,
model, rows of T, scoring cells — is held fixed to the recorded direct arm.

## 2. Frozen cohort, data and context pool

- **Frozen cohort:** the 464 units / 257 triangles in `results/fleet/coverage.jsonl` (sha256_16
  `48ced99e64455752`; canonical cohort hash `caddb03d5f979b9f`), with paired primitives in
  `results/fleet/clrd-IncurLoss.jsonl` (sha256_16 `1804170a0e968ed0`). Validate with the existing
  `validate_cohort` / `reproduce_point_estimates` gates before any fit.
- **Context source:** the CAS Loss Reserve Database `clrd` bundled inside the pinned `chainladder==0.10.1`:
  775 containers (GRNAME × LOB); the **639 containers that load and `trim()` to a proper triangular block**
  form the context pool; the 6 LOBs are `othliab`, `comauto`, `ppauto`, `wkcomp`, `prodliab`, `medmal`
  (taken from `clrd.index["LOB"]`, not from the generic triangle name string). Each container is identified
  by its `clrd` row index `#i`; the GRNAME/LOB metadata is read from `clrd.index.iloc[i]`.
- **Units of T are unchanged:** for each frozen unit `(T, anchor k)` load T exactly as the recorded direct
  arm (`Triangle.load(sub, column="IncurLoss").trim()`), and use the same `direct_features` at anchor-time,
  the same `target="delta"` definition, the same `known_until=anchor` clamp and the same backtest targets.
  The recorded direct arm's training rows are `direct_training_rows(T, range(2, max(3, k)), target="delta",
  known_until=k)` (6–33 rows per fit).
- **Valuation date guard:** a cell `(a, d)` of a triangle has calendar valuation year
  `int(origin[a][:4]) + (ages[d] // 12)` (development ages in `clrd` are 12, 24, 36, … months); all cells on
  one diagonal share a calendar year. T's anchor date is the valuation year of cell `(0, k)`.

### Eligible context rows

For a context triangle `C` (other than T) and its own anchor `k_C ∈ range(2, C.n)`, origin `a <= k_C`, and
furthest target cell age `d > k_C - a` with finite base and target cells and a finite positive Chain-Ladder
factor from `C`'s anchor factors:

- features: `direct_features(C, a, k_C, gf_k_C, d)` — **same 10-column feature schema and order as T's rows**,
  computed from `C`'s cells observable at `C`'s anchor only; raw currency scale is not normalised and no new
  feature is introduced;
- target: the direct delta target `(C[a,d] / C[a,k_C-a]) / chainladder_factor(gf_k_C, k_C-a, d)`;
- rows whose base cell is non-positive, whose target is non-finite, or whose CL factor is non-positive are
  skipped exactly as the direct row builder skips them;
- one row per `(context triangle C, anchor k_C, origin a)` at the furthest eligible target age, mirroring
  `direct_training_rows` with T's anchor acting as the calendar ceiling instead of an integer diagonal.

### Leakage rules (the design, not a detail)

| rule | enforced rule |
|---|---|
| **R1** | No context row may come from T's own `clrd` container (`#i` is excluded from the pool for T). Other triangles, including other LOBs of the same GRNAME, are allowed. |
| **R2** | Every context transition's **target cell** must have valuation year **≤ T's anchor valuation year**; the context anchor is earlier than the target, so the whole transition is observable by T's anchor. |
| **R3** | **Cross-triangle null:** rerun each context arm with **T's own rows removed entirely** (context only). If a context-only null arm scores **better than the self-fit (`none`) arm** on the primary endpoint, the guard is broken: stop, report the guard failure, and do not interpret any arm as a result. |
| **R4** | **Shuffled-target placebo:** for each context arm, shuffle the context rows' targets within the sampled context rows of that fit (T's own rows unchanged), refit, and score on the same cells. The placebo must not match the real context arm's primary gain. |
| **R5** | **Assertion:** every context row records its triangle, context anchor, target age and valuation date; assert `valuation_date(context anchor) <= valuation_date(context target) <= valuation_date(T anchor)` and that all feature cells used are known at the context anchor. Any violation refuses the run. |

## 3. Arms, sampling and model

- **Context sample:** at most **256 eligible context rows per fit** (without replacement), sampled from the
  eligible pool for that unit and arm. If fewer than 256 are eligible, use all and record the pool count.
  The sample size is fixed before the run; there is no tuning over 64/128/256/512 or over context contents.
- **Sampling seed:** each unit's sample is drawn deterministically from
  `np.random.default_rng(int(sha256(unit.encode()).hexdigest()[:8], 16))`; the same unit seed is used for
  the same-LOB and random arms, and the R4 shuffle uses the same per-unit generator with a fixed second
  draw. No data-dependent filtering of context rows by target value, error, or outcome.
- **Arms (each on all 464 units unless a gate stops the run):**
  1. **`none`** — the direct delta arm refit in the same run, with T's own rows only (0 context rows); the
     paired baseline and harness check.
  2. **`same_lob`** — T's own rows plus up to 256 context rows from other triangles with the same `LOB` as T
     (from `clrd.index`), under R1/R2.
  3. **`random`** — T's own rows plus up to 256 context rows drawn from all other eligible triangles across
     all LOBs, under R1/R2.
  4. **`same_lob_null` / `random_null`** (R3) — the same context samples with **T's own training rows removed**,
     so every training row is cross-triangle.
  5. **`same_lob_shuffled` / `random_shuffled`** (R4) — the same context samples with context-row targets
     permuted within the fit, T's own rows unchanged.
- **Model and scoring:** TabPFN-3.5, `tabpfn==9.0.0`, local open weights, default inference configuration;
  one `TabPFNRegressor` fit per unit and arm on the same 10 `direct_features` columns; target `"delta"`;
  point reserve only (`draws=0`, `arm.reserve_direct(..., target="delta", targets=backtest)`). No
  fine-tuning, no Thinking mode, no API tokens. Proposed execution on one rented CUDA GPU (maintainer offered
  GPU availability; local open weights only); the device and package pins are recorded in the run manifest
  before interpretation. Local CPU may be used only if a pre-run smoke shows GPU unavailable, and the
  deviation is recorded before the run.
- **Mandatory replication cell:** in the same run, refit the direct delta arm on `abc` and require the
  recorded point reserve **5,211,802.46** within **0.1% relative tolerance** (amended pre-outcome 2026-12-16;
  see §7); if it does not match, stop before interpreting any fleet result.
- **Harness fidelity gate:** the in-run `none` arm's paired closer-than-Chain-Ladder rate and median
  absolute error on the 464 units must match the recorded direct arm's **38.8%** and **162.6%** within an
  absolute tolerance of **±0.2pp** on each (amended pre-outcome 2026-12-17; see §7); otherwise stop and
  report a harness issue.

## 4. Endpoints and bar (approved by maintainer 2026-12-16)

**Primary endpoint.** Paired **closer-than-Chain-Ladder rate** on the 464 units: for each unit, 1 when the
arm's point reserve is strictly closer to the realised future than Chain Ladder's, 0 otherwise (ties 0), as
recorded (38.8% direct baseline). The primary contrast is **`same_lob` minus `none`**, with `random` minus
`none` reported as the secondary contrast. All inference is paired on the same units, triangle-cluster
bootstrap (B = 10,000, seed 20261214, resampling whole triangles), binomial intervals alongside; the measured
closer-rate noise floor is **2.3pp** and the draw-noise floor on a median at 300 draws is **1.6%**.

**Secondary endpoints.** Paired median absolute percentage error against realised future (per unit
`100 * |reserve - actual| / max(|actual|, 0.01)`; report median difference vs `none` and Chain Ladder);
mean absolute percentage error vs Chain Ladder (blowup check); coverage is not an endpoint for this point
arm; horizon-1/2/3 breakdowns; context row counts, pool sizes and R1–R5 audit fields.

**Approved bar (CONFIRMED only if ALL hold):**

1. **Primary gain over self-fit:** `same_lob` paired closer-than-Chain-Ladder rate exceeds `none` by
   **> 2.3pp** (the recorded noise floor) with the paired triangle-cluster bootstrap 95% CI entirely above
   zero; the gate and all R1–R5 audits pass.
2. **Accuracy:** `same_lob`'s paired median absolute percentage error is lower than `none`'s on the same
   units (paired triangle-cluster 95% CI for the median difference entirely below zero).
3. **No Chain-Ladder blowups:** `same_lob`'s mean absolute percentage error against actual is no greater
   than Chain Ladder's mean absolute percentage error on the same 464 units (recorded reference ~476.9%).
4. **Context-specific signal:** the real `same_lob` arm's primary gain over `none` is greater than the
   `same_lob_shuffled` placebo's primary gain over `none` (paired cluster 95% CI for the difference in
   gains entirely above zero), and the mandatory `abc` replication cell and harness fidelity gate match.

**Approved falsifier (REFUTED if EITHER):**

1. **No gain or blowups:** `same_lob`'s paired closer-than-Chain-Ladder gain over `none` is **≤ 2.3pp**
   **or** its paired cluster 95% CI includes zero; **or** `same_lob`'s mean absolute percentage error
   exceeds Chain Ladder's; **or**
2. **Guard/placebo failure:** a context-only null arm (`same_lob_null` or `random_null`) scores **better
   than the `none` self-fit** on the primary endpoint, or the `same_lob_shuffled` / `random_shuffled`
   placebo matches or exceeds the real context arm's primary gain (paired cluster 95% CI for the gain
   difference includes zero or favours placebo).

If neither bar nor falsifier is hit (for example, a gain above 2.3pp with CI excluding zero but median error
not improved, or mixed `same_lob`/`random` results), record **UNRESOLVED** and report the intervals; do not
re-tune context size, LOB definition, feature set, seed, or bar. A moved bar is a new ticket.

## 5. Analysis plan

1. Validate the frozen cohort, recorded point estimates, hashes and the mandatory `abc` hyper-parameter-free
   replication before fitting; record all R5 audit assertions and per-unit context pool/sample counts.
2. Build context rows under R1/R2 for each unit and arm; generate deterministic 256-row samples; assert R5.
3. Fit the seven arms (none, same_lob, random, two cross-triangle nulls, two shuffled-target placebos) on the
   same 464 units and the same anchors/cells; record per-unit point reserves and fit failure reasons (never
   silently drop).
4. Score paired closer-than-CL rate, median and mean absolute percentage error, horizon breakdowns and
   paired triangle-cluster bootstrap intervals; verify the harness fidelity gate before interpreting.
5. Record the run directory under `results/runs/<timestamp>_fleet-context/` with command, revision,
   environment, manifest, per-unit `units.jsonl`, `FINDINGS.md`, assertions and verdict; link it from #10.

**Decision.** `CONFIRMED` → context rows make the Chain-Ladder deviation learnable; report the paired gain
and next step as a new ticket (distribution remains separately failed). `REFUTED` → close the fleet-as-context
route without re-tuning; the negative becomes definitive. `UNRESOLVED` → report the power boundary; do not
re-tune.

## 6. Cost and limitations

- Cost: build + 7 arms × 464 fits with 256 context rows; on one CUDA GPU expected roughly 15–60 min of
  fitting plus bootstraps, no hosted API tokens. One-unit smoke precedes the full run; maintainer sign-off
  was recorded on #10 on 2026-12-16. The model weights are local open weights (`tabpfn==9.0.0`), same as
  recorded runs.
- This tests **one context sample size** (256) and two pools (same LOB / random); no cross-triangle context
  for the distribution routes, no feature normalisation, no Thinking mode, no fine-tuning. Context rows are
  observational transitions only; R2 prevents future context, but cross-triangle transport of scale and
  reporting practice is a scientific limitation of the arm, not a leak.
- R3 is a guard, not a competing arm: a positive result from a context-only null would mean the guard is
  broken under the pre-registered stop rule and is not interpreted.
- `IncurLoss` only, same frozen columns/anchors as the recorded fleet; no paid-column or P2/P3 re-test.

## 7. Amendment — numerical tolerance on the `abc` replication gate (2026-12-16, pre-outcome)

Before any fleet unit was fitted, the GPU smoke passed (one unit, all seven arms, 27.6 s, 0.92 GB peak GPU
memory; R1/R2/R5 audits clean) but the exact-integer `abc` replication gate failed: the recorded direct `abc`
reserve is 5,211,802.46; the current local CPU (`torch 2.15`) gave 5,211,805.55 (0.00006% drift) and the GPU
(`torch 2.11+cu128`, RTX PRO 4000) gave 5,214,040.55 (0.043% drift). This is cross-environment numerical drift,
not a harness/code difference; no fleet unit outcome was inspected. The maintainer approved amending the
`abc` gate to **0.1% relative tolerance** (constant `ABC_REL_TOLERANCE = 0.001`, recorded in the artifact) while
leaving the primary endpoint, paired comparisons, bar and falsifier unchanged.

## 8. Amendment — tolerance on the harness-fidelity gate (2026-12-17, pre-outcome)

A full GPU run at commit `247fb3f` completed 464/464 units in 15.1 min with zero unit errors and clean
R1–R5 audits, but refused the verdict at the harness-fidelity gate: the in-run `none` arm reproduced the
recorded closer-than-Chain-Ladder rate (38.8%) but its median absolute error was 162.7% vs the recorded
162.6% (0.1pp GPU numerical drift). No context-arm result or verdict was inspected, and the refused partial
run's units are not used. The maintainer approved amending the harness-fidelity gate to **±0.2pp absolute**
on both recorded values (constant `FIDELITY_TOLERANCE_PP = 0.2`, recorded in the artifact), leaving the
primary endpoint, paired comparisons, bar and falsifier unchanged; a clean full run is being executed.

## 9. Outcome (2026-12-17)

**Recorded run:** `results/runs/20261217-014601_fleet-context/` (`FINDINGS.md`, `artifact.json`,
`manifest.json`, `run.log`, `units.jsonl`) at commit `8f3a506`, one RTX PRO 4000 GPU, 8 workers, 15.0 min
fitting; 464/464 units in 257 triangles, 0 errors, all seven arms present; R1–R5 audits clean. Gates:
`abc` replication 5,214,040.55 vs expected 5,211,802.46 (0.043% < 0.1% tolerance); harness fidelity
38.79% closer vs recorded 38.8% and 162.72% median error vs 162.6% (within ±0.2pp).

| endpoint | value |
|---|---|
| `same_lob` closer-than-CL rate (vs `none` 38.8%) | 50.0% (cluster CI 44.84–55.14); gain **+11.21pp** (CI [+5.36, +17.12]) |
| `random` closer-than-CL rate | 48.7% (CI 43.97–53.59); gain +9.91pp (CI [+4.18, +15.66]) |
| `same_lob` median abs error (vs `none` 162.7%) | 126.5%; paired diff −20.53pp (CI [−33.08, −7.28]) |
| `same_lob` mean abs error vs Chain Ladder 476.9% | **46,696.0%** (`random` 81,985.1%; `none` 4,646.9%) |
| **R3 guard:** `same_lob_null` / `random_null` closer rate vs self-fit 38.8% | **45.7% / 43.8%** — both beat self-fit, **guard broken** |
| R4 shuffled placebos | `same_lob_shuffled` 18.3%, `random_shuffled` 18.5% closer; mean errors 1.15M% / 2.30M% |
| falsifier hit | **True** (mean error worse than CL; R3 guard broken) |
| verdict / decision | **REFUTED / No-go** — close the fleet-as-context route without re-tuning |

Raw median/closer gains are recorded but not interpreted as a win: the pre-registered mean-error blowup
condition and R3 guard stop are hit. No re-tuning of context size, LOB, features, seed, bar or guard is
authorised; #10 is closed. Total #10 GPU spend ~$0.67 including earlier failed/superseded attempts; the
recorded run cost ~$0.061.
