# P2 (#44) — per-cell paid-increment hurdle — **REFUTED**

## Registered result

| endpoint | value |
|---|---|
| 90% coverage (hurdle) | **79.3%** (pre-registered band [87.8, 92.2]%; within=False) |
| 95% coverage (hurdle) | **85.7%** (pre-registered band [92.8, 97.2]%; within=False) |
| pinball/CRPS better than paid bar-bins | pinball=False, CRPS=False |
| falsifier hit | **True** (95% ≤ 86%: True; scoring no better: True) |
| verdict / decision | **REFUTED** / **No-go** — P2 is refuted; close the route without re-tuning |

## Coverage (paired, same units/anchors/draws)

| arm | nominal | empirical | binomial 95% CI | cluster 95% CI | design effect |
|---|---|---|---|---|---|
| baseline | 50% | 43.7% | [39.18, 48.29] | [39.05, 48.46] | 1.064 |
| baseline | 75% | 65.3% | [60.90, 69.65] | [60.80, 69.44] | 0.974 |
| baseline | 90% | 81.8% | [78.21, 85.31] | [77.90, 85.45] | 1.125 |
| baseline | 95% | 88.8% | [85.89, 91.69] | [85.49, 91.88] | 1.202 |
| baseline | 99% | 94.7% | [92.67, 96.78] | [92.27, 96.86] | 1.250 |
| hurdle | 50% | 37.6% | [33.13, 42.03] | [33.12, 42.17] | 1.034 |
| hurdle | 75% | 60.9% | [56.39, 65.36] | [56.22, 65.53] | 1.091 |
| hurdle | 90% | 79.3% | [75.62, 83.06] | [75.27, 83.33] | 1.180 |
| hurdle | 95% | 85.7% | [82.50, 88.93] | [82.13, 89.12] | 1.145 |
| hurdle | 99% | 93.2% | [90.87, 95.50] | [90.61, 95.61] | 1.159 |

## Tail diagnostics (central interval tail misses)

| arm | nominal | nominal each tail | upper miss (cluster 95% CI) | lower miss (cluster 95% CI) |
|---|---|---|---|---|
| baseline | 95% | 2.5% | 8.8% [6.18, 11.61] | 2.4% [1.10, 3.88] |
| baseline | 99% | 0.5% | 4.6% [2.68, 6.78] | 0.7% [0.00, 1.52] |
| hurdle | 95% | 2.5% | 2.4% [0.88, 4.36] | 11.9% [8.80, 14.99] |
| hurdle | 99% | 0.5% | 0.9% [0.21, 1.81] | 5.9% [3.70, 8.32] |

## Proper scoring rules (lower is better; difference = hurdle − paid bar-bins)

| metric | baseline mean | hurdle mean | paired diff [cluster 95% CI] | hurdle better |
|---|---|---|---|---|
| pinball | 1836 | 2.141e+52 | +2.141e+52 [+6.667e+31, +6.437e+52] | no |
| crps | 4751 | 8.357e+99 | +8.357e+99 [+8.199e+72, +2.587e+100] | no |

## Diagnostics and limitations

- Future paid increments on the 455 units: 6494 cells; positive 4600 (70.8%), zero 1601 (24.7%), negative 293 (4.5%), non-positive 1894 (29.2%).
- **Limitation:** non-positive predictions reconstruct as zero; the hurdle cannot represent negative paid releases (4.5% of future cells).
- One-class fallback used on **128** units (degenerate-zero severity on **1**); classifier fitted on 327 units.
- Baseline route counts: `{'exact/bar-bins': 455}`; draws method counts: `{'bar-bins': 455}`; hurdle severity method counts: `{'bar-bins': 454, 'degenerate-zero': 1}`.
- Paid Chain Ladder reference on the same cells: mean reserve 7343 vs actual mean 6587; median abs error 26.4% (diagnostic only).

## Run record

| field | value |
|---|---|
| command | `.venv/bin/python scripts/paid_hurdle.py --device cuda --workers 8 --out-dir /workspace/tabpfn-reserving/results/runs/20261216-005328_paid-hurdle` |
| revision | `de00114410b7442c47706b2d1247b151706e6543` (branch `HEAD`, dirty=true) |
| environment | Python 3.12.3; `tabpfn==9.0.0`, `chainladder==0.10.1`, `numpy==2.5.3`, `pandas==2.3.3`, `scikit-learn==1.6.1`, `torch==2.11.0+cu128`; device=cuda; workers=8 |
| artifact | `artifact.json` |
| manifest | `manifest.json` |
| units | 455 paired units in 250 triangles; draws/unit 300 |
| exclusions | 9 pre-declared partial-future units excluded; 455/464 frozen units analysed |

## Interpretation and diagnostics

**Verdict: REFUTED / No-go.** Both pre-registered falsifier conditions are hit: hurdle 95% coverage is
85.7% (<= 86%), and both proper scores are worse than the paired paid bar-bins baseline (paired mean
differences > 0 with cluster 95% CIs entirely above zero). The barrier coverage bands and both scoring
"better" conditions also fail; no re-tuning is authorised.

- **Coverage:** 50/75/90/95/99 hurdle **37.6 / 60.9 / 79.3 / 85.7 / 93.2%** vs paired paid bar-bins
  **43.7 / 65.3 / 81.8 / 88.8 / 94.7%**. The hurdle is below the baseline at every level.
- **Tail miss flips side:** at 95% the hurdle misses **below** 11.9% of units (upper 2.4%) vs baseline
  lower 2.4% / upper 8.8%; at 99% hurdle lower 5.9% / upper 0.9% vs baseline lower 0.7% / upper 4.6%.
  The hurdle over-reserves (short lower tail) rather than repairing the baseline's short upper tail.
- **Proper scores:** the primary mean pinball/CRPS differences are dominated by extreme positive-severity
  draws from the log1p regressor: 179/455 units have empirical CRPS > 1e10 and 26/455 pinball > 1e10
  (hurdle mean pinball 2.14e52, mean CRPS 8.36e99). Even on the median unit the hurdle is worse:
  median pinball **195.8** vs baseline **105.4**; median CRPS **305,391** vs baseline **300**.
- **Fallbacks / routes:** one-class fallback on **128** units (127 all-positive plus 1 degenerate-zero
  severity unit, `IncurLoss|k=4|GRNAME / LOB#693`, as pre-stated); classifier fitted on 327 units.
  Baseline route was `exact` / `bar-bins` on **455/455** units; severity route `bar-bins` on 454 plus
  `degenerate-zero` on 1.
- **Negative increments:** 4.5% of future paid increment cells are negative (293/6,494); they stay in the
  non-positive class and reconstruct as zero. The hurdle cannot represent negative paid releases; this
  limitation was pre-declared and is not a repair of the issue.
- **Cost/provenance:** recorded GPU run used 1x RTX PRO 4000 (24.5 GB) at $0.216/hr, 8 workers, 10.8 min
  fitting (908.7 s instance wall including bootstrap); recorded-run cost ~$0.054. Including two failed
  setup/record attempts (~$0.039 and ~$0.048) and the cancelled local-CPU partial run (no cost), total P2
  GPU spend is ~$0.141. The `dirty=true` field reflects untracked runtime model cache and run files in the
  fresh remote clone; no tracked source edits were made past commit `de00114`.
