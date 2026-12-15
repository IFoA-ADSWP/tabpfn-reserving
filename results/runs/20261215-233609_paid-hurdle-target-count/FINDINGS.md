# P2a (#43) — paid-development target-availability count — **READ ONLY, NO MODEL FIT**

**Question.** Which paid-development target and binary event should the P2 hurdle protocol use on the frozen 464-unit cohort? This is a target-availability count only: no model fitted, no API call, no GPU.

## Method

- Frozen cohort: `results/fleet/coverage.jsonl` — 464 units in 257 triangles, same anchors as the recorded fleet.
- Loaded `CumPaidLoss` from `clrd` on the **same `regular_block()` window** as `IncurLoss`; trimming paid separately changes triangle size for 69 units and is wrong for this cohort.
- Increments are development-to-development transitions `P[a,d] − P[a,d−1]` for `d ≥ 1`.
- Four views counted:
  - `cell_known`: increments with `a + d ≤ anchor` (observable at the anchor);
  - `cell_future`: future increments `d = anchor−a+1 … n−1−a` for origins `a ≤ anchor`;
  - `origin_future`: one future paid-development amount per origin, `P[a,n−1−a] − P[a,anchor−a]`;
  - `origin_train`: direct-arm origin rows, training anchor `k' ∈ range(2,max(3,anchor))`, origin `a ≤ k'`, amount `P[a,anchor−a] − P[a,k'−a]`, keeping the direct-arm base-cell eligibility (`base > 0`, finite).
- Script: `scripts/paid_hurdle_target_count.py`. Artifacts: `count.json`, `run.log`, `manifest.json` in this directory.

## Pooled counts

| view | cells | finite | missing | positive | zero | non-positive (≤0) | negative | positive severity median / p90 / p99 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cell_known` | 12,351 | 12,225 | 126 | 10,308 (**84.3%**) | 1,547 (12.7%) | 1,917 (15.7%) | 370 (3.0%) | 123 / 2,087 / 11,808 |
| `cell_future` | 6,610 | 6,595 | 15 | 4,653 (**70.6%**) | 1,645 (24.9%) | 1,942 (29.4%) | 297 (4.5%) | 89 / 1,472 / 8,994 |
| `origin_future` | 3,586 | 3,574 | 12 | 2,702 (**75.6%**) | 737 (20.6%) | 872 (24.4%) | 135 (3.8%) | 140 / 2,488 / 16,098 |
| `origin_train` | 10,959 | 10,868 | 91 | 9,232 (**84.9%**) | 1,300 (12.0%) | 1,636 (15.1%) | 336 (3.1%) | 188 / 3,407 / 25,334 |

Positive severity is heavy-tailed in every view; amounts span 1 to 201,104 currency units. All views have **negative increments** (3.0–4.5%), so exact zero is not the only non-positive value.

## Per-unit usability

| view | finite per unit min/median/max | positive per unit min/median/max | units pos≥1 / ≥5 / ≥10 | both pos & zero | both pos & non-positive | fully observed |
|---|---:|---:|---:|---:|---:|---:|
| `cell_known` | 8 / 28 / 36 | 1 / 21 / 36 | 464 / 460 / 430 | 276 | **344** | 406 / 464 |
| `cell_future` | 4 / 16 / 21 | 0 / 9 / 21 | 463 / 411 / 205 | 342 | **382** | 455 / 464 |
| `origin_future` | 4 / 8 / 9 | 0 / 6 / 9 | 463 / 350 / 0 | 280 | 319 | 455 / 464 |
| `origin_train` | 4 / 25 / 33 | 0 / 18 / 33 | 463 / 458 / 415 | 256 | 314 | 421 / 464 |

## Recommendation for P2 (requires maintainer sign-off before any model fit)

**Use per-cell incremental `CumPaidLoss`, with binary event `increment > 0` vs `increment <= 0`.**

- It has the most training rows and the most units with both classes: 12,225 finite known increments vs 10,868 origin-train rows; **344/464** units with both positive and non-positive known labels vs 314/464 origin-train; future both-class coverage **382/464** vs 319/464.
- The positive/non-positive event is more honest than exact zero because 3.0% of known and 4.5% of future increments are negative. It also gives a usable future class balance (70.6% positive / 29.4% non-positive) instead of only 24.9% exact-zero events.
- **Negative-increment rule:** keep negatives in the non-positive class; do not alter or clip the actual data. On reconstruction, predict zero for the non-positive class. This models positive paid development only and cannot represent negative paid releases; record that as an explicit limitation/diagnostic in the P2 protocol.
- **One-class fallback (pre-state):** when a unit's training labels have only one class, do not fit a classifier; use the smoothed positive probability `(n_pos + 0.5) / (n + 1)`. This is needed for roughly 120 of 464 units under the positive/non-positive binary target.
- **Missingness rule:** pre-declare the **455 units with all future increments computable** (both endpoints finite) as the analysis sample; exclude the 9 partial-future units before any fit. Use available finite training rows only; no imputation.
- **Severity stage:** positive severity is heavy-tailed; the P2 protocol must pre-specify its scale (for example `log1p(amount)` or an exposure/level feature) rather than choosing it after a result.

**Why not origin-level first?** It is viable and has the cleanest direct-arm feature reuse (455 future-complete units; 463/464 units with a positive future target; 458/464 with ≥5 positive training rows), but it has fewer future rows per unit (median 8 vs 16), fewer both-class units (314 vs 344 known; 319 vs 382 future), and two-thirds of its future origins are positive. If engineering reuse outweighs the statistical difference, origin-level is the fallback target — not a re-run of any closed route.

**Closed-route check.** Per-cell incremental paid with a positive/non-positive hurdle is a new target/decomposition. It is not R1 (BF/CapeCod level prior), R2 (bounded share of incurred), R3 (threshold ladder), the paid **delta** column, #25 row expansion, or the widening placebo.

## Provenance

- Run directory: `results/runs/20261215-233609_paid-hurdle-target-count/`
- Script: `scripts/paid_hurdle_target_count.py`
- Frozen inputs: `results/fleet/coverage.jsonl` (464 units); `clrd` via `chainladder==0.10.1`; no model fits; no tokens; no GPU.
- `manifest.json` records command, revision and environment; `count.json` records per-unit and per-anchor counts.
