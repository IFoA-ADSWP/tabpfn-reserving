# H2 / R3 (#38) — threshold-ladder distribution rebuilt from the survival curve — **REFUTED**

## Registered result

| endpoint | value |
|---|---|
| 90% coverage (ladder) | **79.5%** (pre-registered band [87.8, 92.2]%; within=False) |
| 95% coverage (ladder) | **84.3%** (pre-registered band [92.8, 97.2]%; within=False) |
| pinball/CRPS better than bar-bins | pinball=False, CRPS=False, mixed=False |
| falsifier hit | **True** (95% ≤ 86%: True; scoring no better: True) |
| verdict / decision | **REFUTED** / **No-go** — A4 is closed for good; do not re-tune the ladder |

## Coverage (paired, same units/anchors/draws)

| arm | nominal | empirical | binomial 95% CI | cluster 95% CI | design effect |
|---|---|---|---|---|---|
| baseline | 50% | 39.2% | [34.78, 43.67] | [34.43, 43.92] | 1.141 |
| baseline | 75% | 59.9% | [55.45, 64.37] | [54.96, 64.81] | 1.200 |
| baseline | 90% | 78.0% | [74.25, 81.79] | [73.96, 81.86] | 1.080 |
| baseline | 95% | 84.7% | [81.42, 87.97] | [81.17, 88.00] | 1.086 |
| baseline | 99% | 93.5% | [91.30, 95.77] | [90.99, 95.88] | 1.200 |
| ladder | 50% | 41.6% | [37.11, 46.08] | [36.89, 46.24] | 1.101 |
| ladder | 75% | 65.1% | [60.75, 69.42] | [60.56, 69.42] | 1.043 |
| ladder | 90% | 79.5% | [75.85, 83.20] | [75.45, 83.30] | 1.137 |
| ladder | 95% | 84.3% | [80.95, 87.58] | [80.72, 87.58] | 1.061 |
| ladder | 99% | 88.8% | [85.92, 91.66] | [85.56, 91.67] | 1.128 |

## Tail diagnostics (central interval tail misses)

| arm | nominal | nominal each tail | upper miss (cluster 95% CI) | lower miss (cluster 95% CI) |
|---|---|---|---|---|
| baseline | 95% | 2.5% | 13.8% [10.60, 17.17] | 1.5% [0.43, 2.90] |
| baseline | 99% | 0.5% | 6.2% [3.94, 8.79] | 0.2% [0.00, 0.67] |
| ladder | 95% | 2.5% | 13.1% [10.02, 16.44] | 2.6% [1.14, 4.26] |
| ladder | 99% | 0.5% | 9.3% [6.57, 12.21] | 1.9% [0.67, 3.46] |

## Proper scoring rules (lower is better; difference = ladder − bar-bins)

| metric | bar-bins mean | ladder mean | paired diff [cluster 95% CI] | ladder better |
|---|---|---|---|---|
| pinball | 1.608e+04 | 3.049e+05 | +2.888e+05 [+408.1, +7.747e+05] | no |
| crps | 1.815e+04 | 9.832e+05 | +9.65e+05 [+1193, +2.576e+06] | no |

## Run record

| field | value |
|---|---|
| command | `.venv/bin/python scripts/ladder_distribution.py --device cuda --workers 8 --out-dir /workspace/tabpfn-reserving/results/runs/20261215-212211_r3-ladder` |
| revision | `3be2ec82965017efe0351258d7530e6a275a4a46` (branch `HEAD`, dirty=true) |
| environment | Python 3.12.3; `tabpfn==9.0.0`, `chainladder==0.10.1`, `numpy==2.5.3`, `pandas==2.3.3`, `scikit-learn==1.6.1`, `torch==2.11.0+cu128`; device=cuda; GPU(s) NVIDIA RTX PRO 4000 Blackwell; workers=8 |
| artifact | `artifact.json` |
| manifest | `manifest.json` |
| units | 464 paired units in 257 triangles; draws/unit 300 |
| baseline reproduction | matched=True; {50: 39.2, 75: 59.9, 90: 78.0, 95: 84.7} |
