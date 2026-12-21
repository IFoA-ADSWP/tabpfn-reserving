# Stage 1 — TabPFN-3.5 factor-prior test on the sign-unfiltered panel

**Status:** current experiment result, 18 December 2026, branch `research/tfm-prior-stage1` based on
`research/credibility-stage0` commit `e1e4084`. Five local TabPFN-3.5 fits on one rented GPU; no paid API.
Reproduce with:

```bash
python scripts/tfm_prior_stage1.py --device cuda --fold-kind triangle --out results/discovery/tfm_prior_stage1.json
```

Run record: `results/discovery/tfm_prior_stage1.json`, `results/discovery/tfm_prior_stage1_run.log`.

## Verdict: **REFUTED / No-go**

The TabPFN-3.5 factor prior does **not** beat the strict metadata credibility baseline on the sign-unfiltered
panel. It is significantly worse on the pre-declared point-accuracy endpoints, and its permuted control is
similar or slightly better than its unpermuted prediction. Close the TFM factor-prior route on the existing
public data.

## What was tested

- **Panel:** sign-unfiltered broad panel, **1,742 units / 627 triangles** (591 positive, 1,151 negative
  futures); 5-fold cross-fitting by **whole triangle**; frozen 464 not refit in Stage 1.
- **Training rows:** 10,223 factor observations total; each fold trained on ~8,072–8,303 observed positive
  age-to-age factor rows (triangle × anchor × development step), target `log(factor)`. Context cap 12,000
  (not reached).
- **Features (21):** anchor-observable triangle features only (`n`, anchor, horizon, log premium, log
  observed total, paid/loss ratios, negative-increment share, zero share, observed-share oldest/newest,
  anchor year, LOB dummies, step index, step fraction, anchor-minus-step). **No target factor value or
  factor-summary feature was included.** Missing values were median-imputed from the training fold.
- **Model:** `TabPFNRegressor` from local `tabpfn==9.0.0`, default inference, one fit per fold; held-out
  observed factors were shrunk 50/50 on the log scale toward the TFM-predicted log prior and projected with
  classical Chain Ladder arithmetic.
- **Controls on identical folds:** Chain Ladder, zero reserve, geometric/log-error CL, previous ungated
  metadata credibility, strict whole-triangle/as-of credibility (`cred_strict`), shuffled-metadata
  credibility, and a **shuffled-within-step permutation of the TFM prior**.
- **Primary endpoint:** point accuracy vs `cred_strict` (median absolute error and paired closer-than-CL
  rate, triangle-cluster bootstrap CIs). **Tail guard:** mean and currency-weighted absolute error.
- **Compute:** one RTX A5000 at $0.1881/h; script elapsed **104.8 s** (~$0.0055 in-script compute), fold fits
  4.8–58.5 s each (first fold includes model/cache setup). Well under the $1.50 cap; instance destroyed.

## Results (5-fold whole-triangle cross-fitting)

| Method | Median error | Mean error | Currency-weighted | Win vs CL | Win vs zero | Median 95% CI | Win-vs-CL 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chain Ladder | 105.2 % | 666.1 % | 69.6 % | 0.0 % | 46.2 % | 100.0–112.6 | — |
| Zero reserve | 100.0 % | **100.0 %** | 100.0 % | 52.5 % | 0.0 % | 100.0–100.0 | 49.6–55.2 |
| Geometric CL | 106.5 % | 661.5 % | 69.6 % | 49.1 % | 45.9 % | 100.0–115.1 | 46.1–52.1 |
| Ungated credibility | 93.2 % | 318.7 % | 70.2 % | 61.1 % | 54.5 % | 88.4–97.4 | 58.2–63.8 |
| **Strict credibility** | **93.8 %** | **326.2 %** | 71.8 % | **60.1 %** | **53.9 %** | **89.5–97.6** | **57.3–62.6** |
| Shuffled-metadata credibility | 98.1 % | 327.3 % | 53.3 % | 57.4 % | 50.9 % | 93.1–103.1 | 54.6–60.0 |
| **TabPFN-3.5 factor prior** | 102.5 % | 448.5 % | 51.9 % | 54.9 % | 48.6 % | 96.5–108.3 | 52.2–57.6 |
| Shuffled-within-step TFM prior | 102.0 % | 355.3 % | 66.1 % | 55.4 % | 49.2 % | 97.4–107.0 | 52.8–57.9 |

**Paired differences vs strict credibility (triangle-cluster bootstrap, 1,500 resamples):**

- Median absolute error: TFM is **+8.72 pp worse**; 95 % CI **+4.50 to +13.33 pp** (excludes 0).
- Closer-than-CL rate: TFM is **−5.17 pp worse**; 95 % CI **−8.26 to −2.05 pp** (excludes 0).

**Permutation control:** the shuffled-within-step TFM prior (median 102.0 %, win vs CL 55.4 %) is similar
or slightly better than the real TFM prior (102.5 %, 54.9 %), so the feature-specific TFM prediction adds no
signal over a generic factor-prior distribution.

**Secondary observation:** TFM has lower currency-weighted error (51.9 % vs 69.6 % CL / 71.8 % strict
credibility), but its mean error (448.5 %) is worse than strict credibility (326.2 %) and far worse than zero
reserve (100 %), and its primary median/win endpoints are worse. That secondary pattern does not satisfy the
pre-declared point-accuracy bar.

## Decision

- **Stage 0 (strict metadata credibility): PASS** — partial point signal over CL/zero on median and
  closer-than-CL rate, with mean/tail caveat.
- **Stage 1 (TFM factor prior): REFUTED / No-go** — worse than strict credibility on both primary endpoints,
  indistinguishable from the permutation control, and mean error still poor.
- **Stop rule:** close the TFM factor-prior / embedding-prior route on the existing public data. No further
  TFM, GPU, or API spend is justified absent new data (richer covariates/claim-level data) or a new
  pre-registered target. The Stage 0 classical credibility signal remains a descriptive discovery, not a
  deployable method.
