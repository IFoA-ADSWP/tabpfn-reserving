# H1 / R1 (#35) — exposure-anchored level repair with a BF/CapeCod prior — **UNRESOLVED**

## Registered result

| endpoint | value |
|---|---|
| paired closer-than-BF rate | **42.0%** (binomial 95% CI [37.53, 46.52]; cluster 95% CI [37.32, 46.69]) |
| pre-registered bar | > 41.1% (recorded 38.8% ± 2.3pp); clears=True, falsifier_hit=False |
| median move off Chain Ladder | **305.5%** (recorded 141.8%; falls=False) |
| paired error difference vs BF | median +36.7pp, mean +4264.7pp |
| median abs error | arm 288.1% · BF 201.4% · CL 121.3% |
| verdict | **UNRESOLVED** |

## Secondary coverage (paired, same units/anchors)

| level | empirical | binomial 95% CI | cluster 95% CI | design effect |
|---|---|---|---|---|
| 50% | 34.1% | [29.74, 38.36] | [29.87, 38.30] | 0.972 |
| 75% | 62.5% | [58.09, 66.91] | [57.93, 66.81] | 1.031 |
| 90% | 81.9% | [78.39, 85.40] | [78.03, 85.44] | 1.097 |
| 95% | 87.7% | [84.73, 90.70] | [84.55, 90.73] | 1.055 |

## Run record

| field | value |
|---|---|
| command | `.venv/bin/python scripts/level_repair.py --out-dir results/runs/20261215-154500_r1-level` |
| revision | `c9d577c616f05437c6b9fcb3c987dc4e7875379b` in the sandbox run (`dirty=true` because results were untracked); landed equivalent code commit `1d13d3c` |
| environment | Python 3.12.2; `tabpfn==9.0.0`, `chainladder==0.10.1`, `numpy==2.5.3`, `pandas==2.3.3` |
| artifact | `level_repair.json` |
| manifest | `manifest.json` |
| units | 464 paired units in 257 triangles; draws/unit 300 |

## Interpretation

**Verdict: UNRESOLVED (power boundary; not CONFIRMED, not REFUTED).**

- The primary paired closer-than-BF rate is **42.03%**. Its point estimate sits 0.9pp above the
  pre-registered upper threshold of 41.1% (38.8% ± 2.3pp), but both intervals — binomial
  [37.53, 46.52] and triangle-cluster [37.32, 46.69] — include 41.1% and the recorded 38.8% baseline.
  The run cannot separate the arm from the baseline at this n.
- The secondary expectation failed: the median move off Chain Ladder **rose to 305.5%** from the
  recorded 141.8% (the BF baseline itself moves 201.9%). The arm's median absolute error is 288.1%
  against 201.4% for BF and 121.3% for Chain Ladder. This is not evidence that the level repair works.
- Secondary coverage is 34.1 / 62.5 / 81.9 / 87.7% at nominal 50 / 75 / 90 / 95%; the 95% level is
  higher than the recorded 84.7%, but coverage remains under nominal and this is not the primary bar.
- The pre-registered falsifier is not hit by the point-estimate rule (>41.1%), so the level family is
  not declared dead; per the issue decision, this is an **inconclusive/power-boundary** result and the
  arm should not be re-tuned.

Design notes: `mature_age=2` was used for the a-priori loss-ratio mature-origin cut (the issue did not
fix a threshold; the CapeCod formula is pinned to `chainladder.CapeCod` at `mature_age=0`). One
triangle (`#255`) has negative cumulative cells; training rows whose BF prior level was undefined were
skipped rather than given an invented level, while its anchor-evaluation priors were finite.
