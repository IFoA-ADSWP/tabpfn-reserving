# H1 / R1 (#35) — exposure-anchored level repair with a BF/CapeCod prior — **UNTESTED**

> **Status: UNTESTED.** This run record registers the design and pre-registered bar for H1 / R1; no model
> was fitted and no result is claimed. The registered 464-unit run has not been executed in this sandbox.

## Design (pre-registered)

- **Question.** Does re-anchoring the direct arm's delta target to a Bornhuetter-Ferguson/CapeCod prior
  stop the model inventing a level where it should make a correction?
- **Prior.** `premium × a-priori loss ratio × %developed`:
  - premium per origin from `EarnedPremDIR` (age-0 cell, anchor-observable);
  - a-priori loss ratio = CapeCod aggregate over the anchor's mature origins
    (`age = anchor - origin >= 2`), `sum(loss) / sum(premium × %developed)`;
  - `%developed = 1 / anchor factor(age -> ultimate)`, from the anchor's own volume-weighted factors.
- **Arms.** The direct arm, features, anchors and frozen 464 units are unchanged; only the delta target is
  re-anchored so a prediction of `1.0` reproduces the BF prior's reserve.
- **Paired null.** The BF prior's own reserve on the same cells, **not** Chain Ladder.
- **Primary endpoint.** Paired closer-than-BF rate over the frozen 464 units; bar: above the recorded
  noise floor **38.8% ± 2.3pp** (upper threshold 41.1%).
- **Secondary endpoints.** Median move off Chain Ladder (recorded 141.8%);
  90/95 coverage; paired error differences. Secondary, not primary.
- **Inference.** Triangle-level cluster bootstrap (B = 10000, seed 20261214, all units of
  each resampled triangle) with binomial intervals reported alongside for continuity.
- **Falsifier.** If the paired rate stays inside the 38.8% ± 2.3pp band, the
  exposure-anchored level family is dropped — do not re-tune.

## Frozen cohort (validated before recording)

```
units                     464
unique triangles          257
cluster sizes             {1: 115, 2: 77, 3: 65}
canonical cohort sha256   caddb03d5f979b9f
```

## Run record

| field | value |
|---|---|
| status | **UNTESTED** |
| command | `.venv/bin/python scripts/level_repair.py --register-only --out-dir results/runs/20261215-154500_r1-level` |
| registered run command | `.venv/bin/python scripts/level_repair.py --out-dir results/runs/20261215-154500_r1-level` |
| revision | `5a3ce73d540e86b4c2af7de7c8f3e3e5d36f11ce` (branch `sandbox`, dirty=true) |
| environment | Python 3.12.16; `tabpfn==9.0.0`, `chainladder==0.10.1`, `numpy==2.5.3`, `pandas==2.3.3` |
| run directory | `results/runs/20261215-154500_r1-level` |
| artifact | expected `level_repair.json` (status UNTESTED; no result) |
| manifest | `manifest.json` |

The real registered run writes its fitted result to the same directory (`--out-dir`), replacing the
UNTESTED artifact with the paired inference and the per-unit `units.jsonl`. Nothing in this record is a
result.
