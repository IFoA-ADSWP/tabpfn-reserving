# Two-regime negative record — TabPFN-3.5 for loss reserving

**Status:** post-freeze addendum, 18 December 2026. This note is **current** for the record and does not change the frozen 17 December 2026 macro paper, its evidence, or its closed repair routes. It records the second, individual-claims pilot and closes that attempt as a negative result.

## Bottom line

Across both tested regimes, the open-weights TabPFN-3.5 model (`tabpfn==9.0.0`, default local inference) did **not** produce a reserve distribution calibrated to the pre-registered bars:

1. **Macro loss triangles** — 464 paired backtests from 257 real CAS `clrd` triangles, with 6–33 training rows per fit (median 25): the point estimate loses to Chain Ladder, the predictive distribution under-covers at every nominal level with a one-sided upper tail, and the pre-registered repair programme closed without a repair.
2. **Individual-claims Q1 pilot** — public synthetic CAS 2025 RFP claim-detail file 5, 17,712 test claim-valuation rows from 11,769 unique claims across six rolling-origin folds: the claim-level distribution missed several pre-registered bars (50% coverage, upper-tail misses and mean-error guard) and the aggregate `(valuation, accident-year)` cell-level distribution failed every bar. Recorded **REFUTED / No-go**.

**Stop rule:** no further experiments on either tested regime; do not re-tune the closed macro routes or the claim-level Q1 protocol. No compute is authorised for further variants.

## Regime 1 — macro loss triangles (frozen 17 December 2026)

The frozen evidence is the working paper [`paper/negative-measurement-study.md`](paper/negative-measurement-study.md), the hand-off brief [`handoff-brief.md`](handoff-brief.md), and [`readiness.md`](readiness.md). All numbers below are quoted from those frozen sources.

| Measurement | Frozen result |
|---|---|
| Cohort | 464 paired backtests from 257 real CAS `clrd` triangles; `IncurLoss`; horizons 1–3; 6–33 training rows per fit, median 25 |
| Point estimate | Closer than Chain Ladder on **38.8%** of 464 units (triangle-cluster 95% CI 34.1–43.4); median absolute error **162.6%** vs Chain Ladder **121.3%** |
| Coverage (nominal 50 / 75 / 90 / 95) | **39.2 / 59.9 / 78.0 / 84.7%**; under-covers at every level |
| One-sided tail | **13.8%** of truths above the model's own 95% upper bound vs nominal 2.5%; only **1.5%** below |
| Classical comparators | Mack **74.6% / 79.3%** and ODP bootstrap **87.1% / 90.9%** at 90/95 on the same units; failure is shared |
| Mechanism | Per-depth bias **+3.2% per step** (se 0.36%) where the model extrapolates; a near-ultimate backtest hides it |
| Repair programme | **Closed without a repair:** R1 UNRESOLVED; R2 failed; R3 REFUTED; P2 REFUTED; P3 REFUTED on width cap; E2b/#10 REFUTED; #23 embedding detector UNRESOLVED null pilot |

Earlier configuration cells, paid-vs-incurred column, widening placebo, row expansion and speed were tested and closed or falsified; see [`handoff-brief.md`](handoff-brief.md). The positioning brief [`positioning-brief.md`](positioning-brief.md) found no closure-free new lever in the bounded primary-source search.

## Regime 2 — individual-claims Q1 pilot (run 18 December 2026)

**Question and protocol.** The signed-off protocol is [`preregistration-individual-claims-q1.md`](preregistration-individual-claims-q1.md) (§11 records the outcome); the read-only data audit is [`individual-claims-audit.md`](individual-claims-audit.md). The pilot tested whether TabPFN-3.5 could produce a calibrated predictive distribution for the deflated sum of payments over the next three calendar years (`H=3`) for claims open at a valuation date, using a new claim-level data regime.

- **Data:** public synthetic CAS 2025 RFP file `data_claim_detail_no_case_5_F_train.xlsx` (SHA-256 `13103fa9b6626d7bc9cf454589c0719d6fc153293f8ffd9d47e03b9e494febd0`): 69,279 claim-year rows, 35,530 claims. One file only; the five CAS files share claim identifiers/histories and are not independent replicates.
- **Folds:** validation V (2015, pipeline/leakage smoke only) plus test T1–T6 (valuation years 2016–2021) with a three-year embargo; pooled test set **17,712 claim rows**, **11,769 unique claims**, **63 aggregate `(v, Acc_Yr)` cells**.
- **Model:** TabPFN-3.5 local GPU (`tabpfn==9.0.0`), default inference configuration; context cap 8,000 training rows; 500 predictive draws per claim; fixed seed `20261218`; all output distributions used the model's own `bar-bins` route.
- **Baselines:** paid-to-date anchor, per-exposure mean anchor, Tweedie GLM and gradient-boosted tree at claim level; Chain Ladder/Mack/ODP bootstrap on the induced deflated paid triangle and the claim-level baselines at cell level.

| Level | Metric | TabPFN-3.5 | Stronger baseline | Result |
|---|---|---:|---:|---|
| Claim | coverage 50 / 75 / 90 / 95 / 99 | **0.230 / 0.783 / 0.884 / 0.921 / 0.964** | paid-to-date 0.589 / 0.684 / 0.781 / 0.849 / 0.910 | 50% outside ±5pp; 75/90/95/99 inside bands |
| Claim | 95% upper / lower tail miss | **7.95% / 0.00%** | 10.2% / 4.8% | upper > 5% cap; lower passes |
| Claim | CRPS / pinball | **2,291.9** / mixed | 2,403.1 / mixed | CRPS better; pinball check fails (worse at q05/q25/q50) |
| Claim | median 95% width | 8,816.8 | 8,696.0 | within 1.10× cap |
| Claim | aggregate mean | 44.84M predicted vs **57.84M actual** | 36.10M predicted | relative error 22.5% vs 10% cap -> mean-error guard fails |
| Cell | coverage 50 / 75 / 90 / 95 / 99 | **0.095 / 0.206 / 0.254 / 0.349 / 0.429** | tree 0.032 / 0.127 / 0.127 / 0.190 / 0.349 | 90/95 far below ±8pp pilot band |
| Cell | 95% upper / lower tail miss | **30.2% / 34.9%** | 28.6% / 52.4% | both > 10% cap |
| Cell | CRPS / median 95% width | **290,209 / 179,511** | tree 214,898 / 146,519 | CRPS and width caps fail |

**Verdict: REFUTED / No-go.** **10 of 24 pre-registered checks passed; 14 failed.** Failed checks: claim 50% coverage; claim upper-tail misses at 90/95/99; claim pinball; mean-error guard; and every aggregate-cell check (90/95 coverage, both 95% tail misses, CRPS, pinball, 95%/99% width caps). Claim-level 90/95 coverage was close to nominal and CRPS was lower than the weakest baseline anchor, but the distribution remained one-sided at the upper tail and failed the pre-registered 50% coverage, tail-miss, pinball and mean-error bars; aggregate cell calibration failed all bars.

**Execution and cost.** One rented RTX PRO 4000 Blackwell; all seven folds fitted in ~150 s; total script elapsed 1,219 s (mostly the 10,000-resample cluster bootstraps); estimated in-script spend **$0.0785** at $0.2319/hour, under the **$1.50** cap. No paid API calls; TabPFN-4 was not used (hosted-API-only at the time). The complete run record is [`results/runs/20261218-014211_individual-claims-q1/`](../results/runs/20261218-014211_individual-claims-q1/) (`artifact.json`, `manifest.json`, `FINDINGS.md`, `run.log`).

**What this does and does not establish.** It shows that TabPFN-3.5's default local predictive distribution failed the pre-registered calibration bars on one public synthetic payment-only claim-detail dataset as well as on the frozen macro triangles. The synthetic file has no case estimates or claim covariates beyond accident year, report lag and exposure; almost all payment occurs at closure; claim-level 90/95 coverage was close to nominal but one-sided. The result is not a proof that no foundation model can ever be calibrated for individual claims with richer real claim-level data (case estimates, settlement history, covariates). Those untested regimes are not authorised by this record and would require new data access, a new pre-registration and new owner/budget decisions.

## Publication status

- **Frozen macro record:** unchanged at `main` commit `8d9d9af` (paper, hand-off brief, evidence and closed routes).
- **Q1 pilot:** closed as **REFUTED / No-go**, with outcome recorded in [`preregistration-individual-claims-q1.md`](preregistration-individual-claims-q1.md) §11 and the run directory above.
- **External-release caveat:** the frozen macro record contains `clrd`-derived results and makes **no claim of CAS data clearance**; the data-rights route remains a human decision recorded in [`publication-readiness.md`](publication-readiness.md). The Q1 pilot uses the public synthetic CAS 2025 RFP file; raw data are not committed.
