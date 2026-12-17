# E2b / #10 — the fleet as context — **REFUTED**

## Registered result

| endpoint | value |
|---|---|
| primary: `same_lob` closer-than-CL gain over `none` | **+11.21pp** (cluster 95% CI [+5.36, +17.12]) |
| secondary: `random` closer-than-CL gain over `none` | +9.91pp (cluster 95% CI [+4.18, +15.66]) |
| `same_lob` median absolute error minus `none` | **-20.53pp** (cluster 95% CI [-33.08, -7.28]) |
| `same_lob` mean abs error vs Chain Ladder | 46696.0% vs 476.9% |
| `same_lob` primary gain over shuffled placebo | +31.68pp (cluster 95% CI [+25.78, +37.50]) |
| R3 guard broken | **True** (null same_lob beats self=True, null random beats self=True) |
| harness fidelity gate | **True** (observed 38.793103448275865% / 162.7% vs recorded 38.8% / 162.6%) |
| `abc` replication cell | **True** (5,214,040.55 vs expected 5,211,802.46; rel diff 0.0429%, tolerance 0.1%) |
| falsifier hit | **True** |
| verdict / decision | **REFUTED** / **No-go** — fleet-as-context route is closed without re-tuning; the negative becomes definitive |

## Arms on the 464 frozen units (point reserves; no draws)

| arm | closer-than-CL rate (cluster 95% CI) | median abs error | mean abs error |
|---|---|---|---|
| none | 38.8% [34.10, 43.37] | 162.7% | 4646.9% |
| same_lob | 50.0% [44.84, 55.14] | 126.5% | 46696.0% |
| random | 48.7% [43.97, 53.59] | 129.6% | 81985.1% |
| same_lob_null | 45.7% [40.59, 50.93] | 130.7% | 762811.2% |
| random_null | 43.8% [38.98, 48.79] | 140.2% | 109467.4% |
| same_lob_shuffled | 18.3% [14.44, 22.52] | 1185.6% | 1154978.2% |
| random_shuffled | 18.5% [14.85, 22.37] | 1863.9% | 2300324.2% |

## Horizon breakdown (closer rate / median abs error)

| horizon | n | none | same_lob | random |
|---|---|---|---|---|
| 1 | 177 | 35.6% / 168.3% | 43.5% / 152.9% | 40.1% / 216.9% |
| 2 | 148 | 41.9% / 134.7% | 55.4% / 119.0% | 52.0% / 116.5% |
| 3 | 139 | 39.6% / 173.8% | 52.5% / 105.8% | 56.1% / 116.7% |

## Bar checks

| condition | met |
|---|---|
| closer_gain_gt_2_3pp | True |
| closer_gain_ci_above_zero | True |
| median_error_ci_below_zero | True |
| mean_error_no_worse_than_cl | False |
| real_gain_beats_shuffled_placebo | True |
| guard_and_placebo_audit_ok | False |
| harness_fidelity | True |

## Falsifier checks

| condition | hit |
|---|---|
| closer_gain_le_2_3pp | False |
| closer_gain_ci_includes_zero | False |
| mean_error_worse_than_cl | True |
| r3_guard_broken | True |
| same_lob_placebo_matches_or_exceeds | False |

## Context audit (R1–R5)

- Units: 464 in 257 triangles; all seven arms present on every unit.
- Context sample cap: 256 rows per fit; deterministic per-unit seed from sha256(unit).
- R5 all passed: True; R1 exclusions recorded per unit; context target valuation years ≤ T anchor years.
- Same-LOB / random pool row counts (min/median/max): {'min': 276, 'median': 2525.0, 'max': 4813} / {'min': 3164, 'median': 11581.0, 'max': 15441}.
- Same-LOB / random used rows (min/median/max): {'min': 256, 'median': 256.0, 'max': 256} / {'min': 256, 'median': 256.0, 'max': 256}.

## Run record

| field | value |
|---|---|
| command | `.venv/bin/python scripts/fleet_context.py --device cuda --workers 8 --out-dir /workspace/tabpfn-reserving/results/runs/20261217-014601_fleet-context` |
| revision | `8f3a506c2d7be42ed9aae4f6591abcf3a9abd29a` (branch `HEAD`, dirty=true) |
| environment | Python 3.12.3; `tabpfn==9.0.0`, `chainladder==0.10.1`, `numpy==2.5.3`, `torch==2.11.0+cu128`; device=cuda; workers=8 |
| artifact | `artifact.json` |
| manifest | `manifest.json` |
| units | 464 paired units in 257 triangles; context cap 256; draws=0 (point arm only) |

## Interpretation and diagnostics

**Verdict: REFUTED / No-go.** Two pre-registered falsifier conditions are hit:

- **Mean-error blowups:** `same_lob` mean absolute percentage error is **46,696%** against Chain Ladder's
  **476.9%** (and `none`'s 4,646.9%); `random` is 81,985%. The context arms improved the median error and
  closer-than-CL rate but produced larger extreme misses, failing the "no Chain-Ladder blowups" bar.
- **R3 guard broken:** the pure cross-triangle null arms scored **better than the self-fit** on the primary
  closer-than-CL rate — `same_lob_null` **45.7%** (cluster CI 40.59–50.93) and `random_null` **43.8%**
  (38.98–48.79) vs `none` **38.8%** (34.10–43.37). Under the pre-registered R3 stop rule the guard is
  broken and the whole arm is not interpreted; the route is closed.

Raw primary contrasts (recorded for completeness, not interpreted as a win): `same_lob` minus `none`
closer-than-CL **+11.21pp** (cluster 95% CI [+5.36, +17.12]); median absolute error **−20.53pp**
(CI [−33.08, −7.28]); `random` closer gain +9.91pp (CI [+4.18, +15.66]). The shuffled-context-target
placebos collapsed (closer 18.3% / 18.5%, median errors 1,186% / 1,864%), so the R4 placebo distinction
held, but the guard failure and mean-error blowups close the route.

**Audit / gates:** 464/464 units, 0 errors, 257 triangles, all seven arms on every unit; R1/R2/R5 audits
clean (R5 all true; 256 context rows used on every fitting unit; same-LOB eligible pool 276–4,813 rows,
random pool 3,164–15,441). `abc` replication passed at 0.043% relative difference (amended tolerance 0.1%);
harness fidelity passed (38.79% closer vs recorded 38.8%; 162.72% median error vs 162.6%; amended ±0.2pp
tolerance). No re-tuning of context size, LOB, features, seed, bar or guard is authorised; #10 is closed.

**Provenance / cost:** commit `8f3a506`; one RTX PRO 4000 (24.5 GB), 8 workers, 15.0 min fitting
(artefact seconds 923.9; instance wall 1,085.3 s), recorded run cost ~$0.061. Two earlier GPU attempts
(~$0.019 smoke stop; ~$0.074 completed fit stopped by pre-amendment fidelity gate) and a launcher
watchdog/idle-billing failure (~$0.518) are also part of #10 GPU spend: **~$0.67 total**. The refused
earlier units are not used. `dirty=true` reflects untracked model cache/run files in the fresh clone; no
tracked source edits past commit `8f3a506`.
