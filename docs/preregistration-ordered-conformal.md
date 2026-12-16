# Pre-registration — P3: ordered / cluster-blocked conformal recalibration

**Status:** **Executed 2026-12-16 — REFUTED / No-go** (see §8). Approved protocol; the maintainer approved
the design, bar and falsifier on 2026-12-16. No model fit, API call, or GPU spend was involved; local CPU
arithmetic was sufficient (GPU was offered but unnecessary). No re-tuning after outcomes.
**Ticket:** [#45](https://github.com/IFoA-ADSWP/tabpfn-reserving/issues/45) (P3); builds on the recorded
coverage and calibration evidence (#8, #21, #32) and follows the closed P2 route (#44).

## 1. Question and hypothesis

**Question.** On the frozen 464-unit fleet, can a horizon-stratified, triangle-cluster-blocked conformal
recalibration of the **already-recorded 300-draw reserve intervals** move empirical 90/95 coverage toward
nominal better than the recorded widening placebo, without using new model fits or unbounded interval
inflation?

**Hypothesis.** Because the recorded miss is one-sided (upper tail too short, lower tail not) and varies by
development horizon, a conformal correction that is calibrated separately by horizon on a held-out half of
triangles, and that preserves whole-triangle clusters, improves held-out coverage at 90/95 beyond the
recorded coverage-matched widening placebo (4.3% mean gap vs 5.5% placebo in `CALIBRATION.md`) while
respecting a pre-stated width cap. This is an **interval-only wrapper**; it does not repair the point
estimate or the model.

**Closed-route check.** This is not a re-run of the widening placebo (#21) or a re-tune of R1, R2, R3/A4, P2,
#22 configuration cells, #25 row expansion, #23 embeddings, or speed. Plain global widening is already
recorded; the untested question is whether a conditional/ordered conformal correction that respects horizon
ordering and triangle clusters adds anything beyond widening.

## 2. Data and frozen cohort

- Primary data: `results/fleet/coverage.jsonl`, sha256_16 `48ced99e64455752`, canonical cohort hash
  `caddb03d5f979b9f`; paired fleet primitives in `results/fleet/clrd-IncurLoss.jsonl` (sha256_16
  `1804170a0e968ed0`) used for the existing `validate_cohort` / point-estimate reproduction gate.
- All **464 units / 257 triangles** are in scope. No model is fitted. Every unit carries the recorded
  empirical 300-draw interval bounds `[lo_p, hi_p]` for `p ∈ {50, 75, 90, 95}`, the realised future
  `actual`, and its triangle id and horizon `h ∈ {1,2,3}`.
- Verify before analysis: finite bounds, `lo_p <= hi_p` on every unit and level, `width = hi_p - lo_p > 0`
  (needed as the scale), stored `covered_p` flags agreeing with `actual` inside the bounds, horizon counts
  177/148/139, and triangle-cluster sizes 1/2/3 = 115/77/65. Refuse on any violation rather than repair.
- The point estimate is not used as a scale: 168/464 units have `point <= 0` and 210/464 have `median <= 0`.
  Every recorded interval width is strictly positive, so width is the pre-registered normalising scale.

## 3. Calibration design and frozen split

### Triangle-cluster-blocked split

- Sort the 257 unique triangle names lexicographically and permute them with
  `np.random.default_rng(20261216).permutation(257)`.
- The first **128 triangles** (228 units) are the **calibration** set; the remaining **129 triangles**
  (236 units) are the **evaluation** set. Whole triangles go to one side only, so no triangle contributes to
  both fitting and scoring.
- Pre-registered split checks: calibration horizons 88/76/64 and evaluation horizons 89/72/75 for
  horizons 1/2/3; sha256_16 of the newline-joined sorted calibration unit ids is `a8988dbf6f8bd437`;
  evaluation unit ids `1deff22dda07bb2a`. The split is fixed before any candidate or placebo score is
  computed; no repeated random splits and no choice among splits.

### Horizon-stratified conformal scores and bounds

For each unit `i`, nominal level `p ∈ {50,75,90,95}`, and scale `w_{i,p} = hi_{i,p} - lo_{i,p} > 0`:

```text
upper nonconformity score  u_{i,p} = (actual_i - hi_{i,p}) / w_{i,p}
lower nonconformity score  l_{i,p} = (lo_{i,p} - actual_i) / w_{i,p}
```

For each horizon `h ∈ {1,2,3}` and level `p`, using only calibration units at horizon `h`
(`n_{h}` = 88, 76 or 64 depending on h):

- central level `p` has tail target `tau_p = (1 - p/100) / 2`;
- let `k = ceil((n_h + 1) * (1 - tau_p))`; if `k > n_h`, refuse and report insufficient calibration mass
  rather than inventing a quantile;
- `q^+_{h,p}` is the `k`-th smallest upper score; `q^-_{h,p}` is the `k`-th smallest lower score;
- for an evaluation unit `j` at horizon `h`, the calibrated bounds are

```text
hi'_{j,p} = hi_{j,p} + q^+_{h,p} * w_{j,p}
lo'_{j,p} = lo_{j,p} - q^-_{h,p} * w_{j,p}
```

This is split conformal on signed normalised exceedance scores, applied per horizon and separately to
each bound, with a finite-sample quantile index. Signed scores allow tightening as well as widening (the
lower bound may tighten because the recorded lower tail is not the failing side). No clipping, isotonic
repair, cross-level nesting repair, or post-hoc adjustment is applied. If any evaluation bound is non-finite
or `lo'_{j,p} > hi'_{j,p}`, that is an invalid calibration result and is reported as such (not repaired).

### Permutation placebo control

- With seed `20261217`, for each of `B = 1,000` permutations: independently within each calibration horizon
  group shuffle the calibration `actual` values across calibration units (keeping the interval bounds and
  horizon fixed), recompute the identical `q^+_{h,p}, q^-_{h,p}` quantiles, apply those quantiles to the
  real evaluation units, and compute the evaluation mean absolute coverage gap.
- This preserves the calibration marginal outcome distribution within each horizon and breaks the
  unit-level pairing between interval score and outcome. Report the placebo mean, its 5th percentile, and
  the one-sided permutation p-value `p_perm = (1 + #{placebo gap <= observed gap}) / (B + 1)`.
- Also report the recorded #21 benchmark unchanged for comparison: coverage-matched widening held-out mean
  |gap| **4.3%** and its recorded placebo **5.5%** (from `results/fleet/CALIBRATION.md`; a different,
  non-cluster-blocked split, so it is a benchmark, not a paired test).

## 4. Endpoints and bar (approved by maintainer 2026-12-16)

**Primary endpoint.** Held-out mean absolute coverage gap over the four recorded levels:

```text
gap_pct = 100 * mean_{p in {50,75,90,95}} | empirical_coverage_p - p |   (evaluation units only)
```

Coverage at each level is the fraction of evaluation units with `actual` inside the (calibrated) interval.
Report pre-calibration and post-calibration values; the pre-registered bar and falsifier below use the
recorded 4.3% / 5.5% benchmarks rather than a hand-picked new threshold.

**Approved bar (CONFIRMED only if ALL hold):**

1. **Beats the widening benchmark and placebo:** held-out `gap_pct` **< 4.3%** (better than the recorded
   coverage-matched widening) **and** the one-sided permutation p-value is **< 0.05** (observed gap below the
   5th percentile of the 1,000 permutation placebo fits); this is also below the recorded 5.5% placebo.
2. **Primary levels move toward nominal:** held-out absolute coverage gaps at **both 90% and 95%** are
   strictly smaller than their pre-calibration values on the same evaluation units.
3. **Not concentrated in deep/high-horizon units:** for every horizon `h ∈ {1,2,3}`, the held-out mean
   absolute gap over 50/75/90/95 is no worse than its pre-calibration value, **and** the deepest horizon 3
   has strictly smaller absolute coverage gaps at both 90% and 95% than its pre-calibration values.
4. **Bounded width:** at every level `p`, the median calibrated interval width on evaluation units is no
   greater than the median width of the recorded coverage-matched widening applied to those same units
   (`s_lo,p * lo_p`, `s_hi,p * hi_p`, using `CALIBRATION.md` scales 50: 0.52/2.32, 75: 0.71/1.97,
   90: 0.92/2.38, 95: 0.94/2.68); every adjusted interval is finite with `lo' < hi'`.

**Approved falsifier (REFUTED if EITHER):**

1. **No better than placebo:** held-out `gap_pct` is **>= 5.5%** (the recorded widening placebo) **or**
   the one-sided permutation p-value is **>= 0.05** (not distinguishable from the permutation placebo
   distribution); or
2. **Width inflation:** the pre-stated width cap fails at any level `p` (median calibrated width exceeds the
   recorded-widening median width), including an invalid adjusted interval.

If neither the bar nor the falsifier is hit (for example mixed horizon/depth behaviour or a gain inside
the 2.3pp paired noise floor), record **UNRESOLVED** and report the intervals; do not re-tune the score,
split, quantile index, horizon strata, placebo, or width cap. A moved bar is a new ticket.

## 5. Analysis plan

1. Validate the frozen cohort, hashes, widths and split; record before any score computation.
2. Compute calibration quantiles by horizon and level; form evaluation bounds; check finiteness and
   `lo' < hi'`; record counts, quantiles and any refusal.
3. Compute held-out overall and horizon-stratified coverage at 50/75/90/95, mean absolute gaps, 95% tail
   misses (upper/lower), and median widths relative to pre-calibration and to the recorded widening width
   cap.
4. Run the 1,000-permutation placebo with the fixed seed; record its distribution and p-value.
5. Compute triangle-cluster bootstrap 95% CIs for held-out coverage and gap differences using the existing
   `cluster.py` primitives (B = 10,000, seed 20261214, resampling whole evaluation triangles), with
   binomial intervals alongside; report the 2.3pp paired noise floor as reference.
6. Record the run directory under `results/runs/<timestamp>_ordered-conformal/` with command, revision,
   environment, manifest, per-unit calibrated bounds/records, `FINDINGS.md`, and the pre-registered verdict
   and decision. Link it from #45.

**Decision.** `CONFIRMED` → ordered/cluster-blocked conformal is a live **interval-only** recalibration
wrapper (with its measured width cost; it does not make the point estimate competitive). `REFUTED` → close
the interval-only ordered-conformal route without re-tuning; the negative record stands. `UNRESOLVED` →
report the power boundary; do not re-tune.

## 6. What this does not fix; limitations

- Interval-only: it cannot repair the point estimate, the centre bias, the depth-bias mechanism, or the
  model's own distribution; it only moves recorded interval bounds.
- Only the four recorded bound levels are available (no raw 300-draw vectors on disk), so proper scores and
  tail risk beyond 95% cannot be recomputed from calibrated bounds; coverage gap and interval width are the
  pre-registered endpoints.
- One fixed triangle-cluster split (128/129) limits power; the permutation placebo and evaluation-unit
  cluster bootstrap quantify noise, but a second split would be a new ticket and is not searched here.
- Conformal finite-sample coverage is nominal under exchangeability; blocking whole triangles protects
  against within-triangle leakage, not against arbitrary temporal drift across the fleet. This limitation is
  recorded and is part of what the falsifier tests.
- No new model fits, no API tokens, no GPU: arithmetic only on recorded intervals.

## 7. Cost and authorisation

Local CPU arithmetic only; expected well under an hour (minutes of computation plus tests/record), no
tokens or GPU. Maintainer sign-off on the bar/falsifier was recorded on #45 on 2026-12-16; the run is
authorised as recorded.

## 8. Outcome (2026-12-16)

**Recorded run:** `results/runs/20261216-013917_ordered-conformal/` (`FINDINGS.md`, `artifact.json`,
`manifest.json`, `units.jsonl`, `run.log`) at commit `6a4ade4`, local CPU arithmetic (~1.5 s), no model
fits/tokens/GPU. Frozen 464-unit / 257-triangle cohort and point-estimate reproduction validated; split
calibration 228 units / 128 triangles, evaluation 236 units / 129 triangles (hashes matched).

| endpoint | pre-calibration | post-calibration | comparator |
|---|---:|---:|---|
| held-out mean absolute gap (50/75/90/95) | 10.44% | **3.22%** | recorded widening 4.3%; recorded placebo 5.5%; permutation placebo mean 10.15%, p05 8.62%, **p = 0.0010** |
| 90% coverage | 79.2% | **92.4%** (cluster CI 88.94–95.44) | band/bar |
| 95% coverage | 86.4% | **98.7%** (cluster CI 97.05–100.00) | band/bar |
| 95% tail miss upper / lower | 12.3% / 1.3% | 0.4% / 0.8% | — |
| horizon-3 mean gap | 14.5% | 5.2% | horizon-3 90/95 72.0%/81.3% → 96.0%/97.3% |
| paired gap difference (post − pre) | — | −7.22pp (cluster 95% CI [−12.66, −1.11]) | 2.3pp noise floor |

**Width cap (median eval width, post vs recorded-widening cap):** 50% 906.7 vs 754.4 (**fail**); 75%
1,563.6 vs 1,352.8 (**fail**); 90% 3,029.1 vs 3,039.9 (pass); 95% 7,307.2 vs 4,631.5 (**fail**). All
adjusted bounds were finite with `lo' < hi'`; no clipping or isotonic repair.

- **Verdict: REFUTED / No-go.** All coverage/depth bar checks pass, and the gap beats both the recorded
  widening benchmark and the permutation placebo, but the pre-registered **width-cap falsifier is hit** at
  three of four levels. No re-tuning of the score, split, horizon strata, placebo or width cap is
  authorised; P3 (ordered/cluster-blocked conformal wrapper) is closed.
