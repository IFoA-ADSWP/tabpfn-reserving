# Stage 0 — strict metadata credibility validation on the sign-unfiltered panel

**Status:** current CPU-only discovery gate, 18 December 2026, branch `research/credibility-stage0` based on
`research/unfiltered-baseline-gate` commit `dab700c`. No TFM was fitted, no GPU or paid API was used, and no
frozen file was modified. Reproduce with:

```bash
python scripts/credibility_stage0_gate.py
```

Outputs `results/discovery/credibility_stage0_gate.json` (20 s on the host CPU).

## What was tightened

The earlier metadata-only credibility control used all other triangle-anchor observations as peers. Stage 0
tightens it:

- 5-fold cross-fitting by **whole triangle** (primary) and by **whole company** (sensitivity);
- peer factors come only from **training-fold triangles**;
- peer factors must be **observable as of the target anchor calendar year** (`peer.anchor_year <= target.anchor_year`);
- peer hierarchy remains `(LOB, n, anchor)` -> `(LOB, anchor)` -> `(anchor)` with minimum 5 peers at each level;
- fixed 50/50 log-scale shrinkage of each observed estimable age-to-age factor toward the peer mean;
- a **shuffled-metadata permutation control** permutes peer LOB labels within each training fold and keeps the
  target's true LOB.

Panel: the sign-unfiltered broad panel (1,742 units / 627 triangles: 591 positive and 1,151 negative futures)
and the frozen 464 separately.

## Results

### Broad sign-unfiltered panel — 5-fold by whole triangle

| Method | Median error | Mean error | Currency-weighted | Win vs CL | Win vs zero | Median 95% CI | Win-vs-CL 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chain Ladder | 105.2 % | 666.1 % | 69.6 % | 0.0 % | 46.2 % | 100.0–112.6 | — |
| Zero reserve | 100.0 % | **100.0 %** | 100.0 % | 52.5 % | 0.0 % | 100.0–100.0 | 49.6–55.2 |
| Geometric CL | 106.5 % | 661.5 % | 69.6 % | 49.1 % | 45.9 % | 100.0–115.1 | 46.1–52.1 |
| **Strict credibility** | **93.8 %** | 326.2 % | 71.8 % | **60.1 %** | **53.9 %** | **89.5–97.6** | **57.3–62.6** |
| Shuffled-metadata control | 98.1 % | 327.3 % | 53.3 % | 57.4 % | 50.9 % | 93.1–103.1 | 54.6–60.0 |
| Previous ungated credibility | 93.2 % | 318.7 % | 70.2 % | 61.1 % | 54.5 % | 88.4–97.4 | 58.2–63.8 |

**Whole-company folds:** strict credibility median **95.7 %** (CI 91.3–99.9), win vs CL **60.0 %** (CI
57.1–62.7), win vs zero **52.9 %** (CI 50.1–55.8); shuffled-metadata median 98.6 % (CI 94.8–104.0).

### Frozen 464 — 5-fold by whole triangle

| Method | Median error | Mean error | Currency-weighted | Win vs CL | Win vs zero | Median 95% CI | Win-vs-CL 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chain Ladder | 121.3 % | 476.9 % | 139.1 % | 0.0 % | 39.0 % | 109.3–133.9 | — |
| Zero reserve | 100.0 % | **100.0 %** | **100.0 %** | 61.0 % | 0.0 % | 100.0–100.0 | 55.3–66.4 |
| Geometric CL | 138.8 % | 499.7 % | 152.5 % | 19.4 % | 33.0 % | 124.2–155.2 | 15.5–23.7 |
| **Strict credibility** | **104.6 %** | 274.3 % | 114.3 % | **62.3 %** | 46.8 % | 97.7–113.7 | **57.2–67.7** |
| Shuffled-metadata control | 112.2 % | 307.9 % | 117.0 % | 56.9 % | 41.8 % | 102.7–119.4 | 52.0–61.8 |
| Previous ungated credibility | 103.5 % | 276.6 % | 115.9 % | 65.1 % | 46.8 % | 97.5–111.3 | 59.7–70.5 |

**Whole-company folds:** strict credibility median **102.4 %** (CI 96.1–110.3), win vs CL **62.5 %** (CI
57.3–67.8), win vs zero **47.6 %** (CI 42.6–53.1); shuffled-metadata median 110.5 % (CI 101.4–119.1).

## Stage 0 decision

**Pass on the point-accuracy signal bar, with caveats.**

- On the broad panel (primary), strict credibility improves median error over Chain Ladder and over zero
  reserve with cluster CIs excluding both; the closer-than-CL rate is **60.1%** (CI 57.3–62.6%, excludes
  50%) under whole-triangle folds and **60.0%** (CI 57.1–62.7%) under whole-company folds. The
  shuffled-metadata control is weaker (median 98.1%, win vs CL 57.4%), so the metadata structure contributes.
- On the frozen 464 (secondary), strict credibility improves over Chain Ladder (win vs CL 62.3–62.5%, median
  104.6/102.4% vs 121.3%) but **does not beat zero reserve** on median/currency/mean (zero median 100%,
  mean 100%, currency 100%).
- On both panels **mean absolute error remains far worse than zero reserve** (broad 326% vs 100%; frozen 274%
  vs 100%), and broad currency-weighted error is slightly worse than Chain Ladder (71.8% vs 69.6%). The signal
  is a median/win-rate stabilisation of volatile factors, not a full dominance result.
- The previous ungated credibility and strict credibility are close (broad median 93.2% vs 93.8%; frozen
  103.5% vs 104.6%), so the main signal is not a peer-leakage artifact; the as-of/whole-fold controls leave it
  essentially intact.

## Next step

Stage 1 is now eligible under the stated rule: a bounded **TFM prior/covariate test on the same 1,742-unit
sign-unfiltered panel** vs strict credibility, zero reserve, Chain Ladder and permutation controls, with
point-accuracy primary endpoint and mean/currency tail guard. **It has not been run.** It needs an explicit
owner decision on model/cost; no TFM/GPU/API spend is authorised by this note.
