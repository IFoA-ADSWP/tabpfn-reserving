# Calendar/inflation prior Stage 0 — frozen protocol on the public clrd panel

**Status:** frozen protocol, 21 December 2026, branch `research/calendar-apc-stage0` based on
`main` commit `dbf25f9`; tracker issue `#65`. Committed **before** the calendar/inflation arm is
scored. CPU-only; no TFM/TSFM, no GPU, no paid API, no spend, no raw data committed and no frozen
record changed.

**Companion audit:** [`calendar-apc-stage0-audit.md`](calendar-apc-stage0-audit.md),
[`../results/calendar-apc-stage0/audit.json`](../results/calendar-apc-stage0/audit.json).

---

## 1. Question and hypothesis

**Question.** On the public CAS `clrd` sign-unfiltered panel, does a simple pre-registered classical
inflation-adjusted Chain Ladder that uses an as-of public CPI-U prior improve out-of-fold reserve
point accuracy over nominal Chain Ladder, zero reserve and strict metadata credibility without
worsening mean/currency-weighted error or losing to a shuffled-calendar control?

**Hypothesis (one falsifiable sentence).** On the broad sign-unfiltered panel (1,742 units / 627
triangles), an inflation-adjusted Chain Ladder using only annual CPI-U values available before the
anchor calendar year improves the paired closer-than-Chain-Ladder rate over nominal Chain Ladder
above the pre-registered bar, beats zero reserve, is non-inferior to strict metadata credibility,
does not worsen mean or currency-weighted error against nominal Chain Ladder, and beats its fixed
shuffled-calendar control on paired median absolute error.

**Falsifier.** Any gate condition in §8 fails: the closer-than-CL rate is below its bar or its
company-cluster 95% CI includes 50%, zero reserve is not beaten, mean/currency error worsens, or
the shuffled-calendar control matches or beats the true-calendar arm. The outcome is then
`REFUTED / No-go`; no re-tuning, no TFM/TSFM escalation and no new arm on this evidence.

---

## 2. Data and time convention

- **Panel:** the existing public `clrd` sign-unfiltered panel built by
  `scripts/discovery_error_atlas.py` (`build_broad_panel`), restricted to units with finite
  Chain Ladder point and positive `cl_total` (`1,742 units / 627 triangles / 314 companies`).
  Primary evaluation is this broad panel. The frozen 464-unit cohort (`464 units / 257 triangles
  / 174 companies`) is reported separately as secondary; it is not a second gate.
- **Target and baseline:** `IncurLoss` triangle target; nominal Chain Ladder reserve `cl` is the
  existing committed factor reserve on the same unit. `actual` is the realised future increment;
  there are no zero actuals on the broad panel (591 positive, 1,151 negative). Relative absolute
  error on unit `i` is `AE_i(a) = |prediction_i(a) - actual_i| / |actual_i|`; the zero-reserve
  prediction is 0. Currency-weighted absolute error is `sum(AE * |actual|) / sum(|actual|)` and
  matches the panel's existing definition. Reports use percentages.
- **Calendar convention:** each cell `(a,d)` has calendar year `origin_year[a] + d`; the anchor
  diagonal `a + d = anchor` has the same calendar year `C = origin_year[0] + anchor` for every
  origin on that diagonal (asserted for every unit). `clrd` valuation is 1997; the test is limited
  to the 1988–1997 public period.
- **No raw data:** `clrd` is read from the installed `chainladder==0.10.1` package; CPI is read
  from a temporary CSV; no raw data or row-level predictions are committed.

---

## 3. Frozen public macro prior

- **Series:** FRED `CPIAUCSL` (CPI-U all items, U.S. city average, SA, 1982-84=100), current-vintage
  CSV; audit records its SHA-256, row range and annual averages.
- **As-of rule at anchor calendar year `C`:**
  - Use actual annual-average CPI-U for calendar years `y <= C - 1` only.
  - Let `g = CPI[C-1] / CPI[C-2] - 1` (latest observed annual rate as of the anchor).
  - Forecast `P[C] = CPI[C-1] * (1+g)` and `P[y] = P[C] * (1+g)^(y-C)` for every later year
    `y >= C` needed by the triangle.
  - No CPI value for year `C` or later may enter a feature or forecast; `C-1` must exist in the
    CSV for every unit or the run is `UNTESTED`. The audit's current-vintage revision limitation
    is declared and carried into findings.

---

## 4. Primary arm — inflation-adjusted Chain Ladder (`infl_cl`)

For one triangle at anchor `k`, with known cells `a + d <= k`, `d0(a) = k - a`,
target ages `targets[a] = n - 1 - a` on the backtest diagonal, and projected price index `P`:

1. Convert observed cumulative `IncurLoss` to anchor-calendar-year dollars:
   `inc[a,d] = V[a,d] - V[a,d-1]` (with `V[a,-1] = 0`), then
   `R[a,d] = sum_{h=0..d} inc[a,h] * P[C] / P[origin_year[a] + h]` for all known cells.
2. Compute classical volume-weighted global age-to-age factors `gf_real` from `R` using the same
   `Triangle.global_factors` rule (carry the last finite factor forward) and project each origin's
   real cumulative value from `R[a, d0(a)]` to `targets[a]` using the same factor multiplication
   as `factor_reserve`.
3. Re-inflate **each future real increment** separately at its calendar year `y = origin_year[a]+d`:
   `nominal_future_increment = (Rhat[a,d] - Rhat[a,d-1]) * P[y] / P[C]`. Sum all future increments
   across `a <= k` and `d > d0(a)` to obtain the point reserve `infl_cl`.

This is a classical inflation-adjusted Chain Ladder, not a TFM, not a full APC model, and not a
re-tune of R1 BF/CapeCod or any closed distribution route. It is deterministic, with no fitted
hyperparameters and no training folds. A constant-price identity test with flat `P` must equal
nominal Chain Ladder within `1e-8` on every unit; failure is `UNTESTED`.

**Fixed shuffled-calendar control (`infl_cl_shuffled`).** Apply a fixed random permutation (seed
`20261221`) to the ten annual CPI-U growth rates for calendar years 1988–1997, rebuild a price
index from the actual 1987 CPI level with that permuted rate order, and run the identical
inflation-adjusted Chain Ladder algorithm. The permutation preserves the multiset of annual rates
and breaks their true calendar alignment.

---

## 5. Baselines and controls (same units)

- **Chain Ladder (`cl`)**: existing nominal factor reserve on the identical panel unit.
- **Zero reserve (`zero`)**: point 0 on the same units.
- **Strict metadata credibility (`cred_strict`)**: recompute the committed Stage 0 strict
  credibility baseline with `scripts/credibility_stage0_gate.py` functions (5-fold whole-triangle
  folds, seed `20261218`, `peer_min_count=5`, 50/50 shrinkage, anchor-calendar-year observability);
  report the whole-triangle result as the reference and whole-company folds as sensitivity. The
  recorded broad reference is 60.10% closer than CL (median AE 93.81%, mean 326.22%, CWAE 71.79%).
- **Mack / ODP bootstraps**: quoted from the committed
  `results/discovery/unfiltered_baseline_gate.json` as reference descriptions; no new Mack/ODP
  bootstrap is fitted in this Stage 0.
- **Shuffled-calendar control (`infl_cl_shuffled`)**: defined in §4, same units and arithmetic.
- No TFM/TSFM arm, no embedding, no fine-tuning, no new distribution/wrapper route is fitted.

---

## 6. Pre-run invariance and as-of checks (must pass before scoring)

The gate script must fail closed with an `UNTESTED` JSON (nonzero exit) if any check fails:

- Panel counts are 1,742 units / 627 triangles / 314 companies (broad) and 464 units / 257
  triangles / 174 companies (frozen); no zero actuals on either panel.
- CPI CSV has the expected two columns, the audit hash, finite annual averages for all years
  needed, and no anchor uses a CPI observation after `C-1`; assert the maximum actual-price year
  used in observed deflation is `<= C-1` and future years use only the forecast formula.
- For every unit, every anchor-diagonal cell has calendar year `C`, and targets end on the same
  backtest diagonal year.
- Flat-price self-test: setting `P[y] = 1` for all years makes `infl_cl` equal nominal CL within
  `1e-8` on every unit.
- All `infl_cl`, `infl_cl_shuffled`, baseline predictions and errors are finite; no silent
  missing/allocation allowance.
- The strict credibility baseline matches the committed reference point rates within rounding on
  the same panel folds; if not, record the discrepancy and mark the run `UNTESTED` (do not score a
  changed baseline).

---

## 7. Metrics and inference (fixed before scoring)

For each arm `a`, report on the broad panel (primary) and frozen 464 (secondary):

- `closer_than_cl(a) = mean_i[AE_i(a) < AE_i(cl)]` (ties are not wins).
- `closer_than_zero(a) = mean_i[AE_i(a) < AE_i(zero)]` (zero relative error = 1; a win means
  `AE_i(a) < 1`).
- median, mean and currency-weighted absolute relative error; and paired median absolute-error
  differences `Δmedian(a - b) = median_i(AE_i(a) - AE_i(b))`.
- **Company-cluster bootstrap** (resample companies with replacement, 2,000 resamples, seed
  `20261221`, all units in a company move together) is the primary interval for the broad-panel
  gate; **triangle-cluster bootstrap** (same seed/resamples) is the sensitivity interval. Report
  bootstrap 95% percentile intervals for every gate rate/difference.
- Additional descriptive: per-LOB and per-anchor summaries, paired closer-than-zero/CL
  differences, median/mean/CWAE differences, and frozen 464 consistency. No interval coverage is
  tested because `infl_cl` is a point arm; CRPS/pinball/coverage are not built and are not claims.
- **Noise-floor pre-registration:** broad company-cluster zero-vs-CL SE 1.473 pp, 80% MDE 4.13 pp
  (audit §3); frozen MDE 7.85 pp. Strict credibility recorded broad closer-than-CL reference
  60.10%.

---

## 8. Frozen gate and decision mapping

The primary endpoint is the broad-panel paired `closer_than_cl(infl_cl)` rate with company-cluster
bootstrap. **All five conditions must hold for `CONFIRMED`:**

1. **Chain Ladder improvement:** `closer_than_cl(infl_cl) >= 54.13%` (50% + 4.13 pp audit MDE) and
   the company-cluster bootstrap 95% CI lower bound is `> 50%`.
2. **Strict-credibility non-inferiority:** `closer_than_cl(infl_cl) >= 55.97%` (recorded strict
   credibility 60.10% minus the 4.13 pp MDE). This is the binding point bar.
3. **Zero-reserve improvement:** `closer_than_zero(infl_cl) > 50%` and the company-cluster
   bootstrap 95% CI lower bound is `> 50%` (equivalently broad median AE `< 100%`).
4. **Mean/currency guard:** broad `mean_AE(infl_cl) <= mean_AE(cl)` and
   `CWAE(infl_cl) <= CWAE(cl)` on the same units (recorded CL reference mean 666.10%, CWAE 69.58%).
5. **Shuffled-calendar control:** paired median absolute-error difference
   `median(AE_infl_cl - AE_infl_cl_shuffled) < 0` with company-cluster bootstrap 95% CI upper
   bound `< 0`.

**Decision mapping (frozen):**

- All five hold -> `CONFIRMED`: calendar/inflation prior clears Stage 0; only then may a **new,
  separately pre-registered** bounded Stage 1 consider TFM/TSFM distillation on macro series, with
  a new owner/budget decision. This protocol authorises no TFM/TSFM/GPU/API work.
- Any condition fails -> `REFUTED / No-go`: record the negative, close the calendar/inflation
  prior route on public `clrd`, do not re-tune the prior/bar/anchor, and do not start TFM work.
- Input/invariance check failure or missing public macro input -> `UNTESTED` with the reason
  recorded; do not score an invalid panel.

---

## 9. Execution, artifacts and provenance

- **Audit:** `scripts/calendar_apc_stage0_audit.py` -> `results/calendar-apc-stage0/audit.json`.
- **Gate:** `scripts/calendar_apc_stage0_gate.py` -> `results/calendar-apc-stage0/gate_results.json`,
  with findings in `docs/calendar-apc-stage0-findings.md`. Record command, git revision (clean),
  package versions, CPI hash, panel counts, assertion results, seeds, all metrics/CIs and
  limitations. No raw data or row-level artifacts are committed.
- **Seeds:** macro permutation / bootstrap / audit `20261221`; strict-credibility baseline
  reproduces the prior `20261218` seed. **Frozen:** arm, as-of macro rule, baselines, endpoints,
  bars, cluster bootstrap scheme and decision mapping. No post-outcome changes.
