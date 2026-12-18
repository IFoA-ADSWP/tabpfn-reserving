# Individual-claims Q1 pilot — FINDINGS
**Status:** COMPLETE  
**Verdict:** REFUTED  
**Decision:** No-go  
**Protocol:** `docs/preregistration-individual-claims-q1.md`  
**Data:** CAS 2025 RFP synthetic file 5, SHA-256 `13103fa9b6626d7bc9cf454589c0719d6fc153293f8ffd9d47e03b9e494febd0`
## Pooled test results (T1–T6 only; V is a pipeline smoke fold and excluded from bars)
### Claim level
| arm | n | cov50 | cov75 | cov90 | cov95 | cov99 | up95 | low95 | CRPS | width95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| exposure | 17712 | 0.349 | 0.572 | 0.767 | 0.871 | 0.916 | 0.105 | 0.025 | 2419.02 | 8461.10 |
| glm | 17712 | 0.312 | 0.527 | 0.686 | 0.771 | 0.843 | 0.094 | 0.135 | 2427.95 | 8719.32 |
| paid_to_date | 17712 | 0.589 | 0.684 | 0.781 | 0.849 | 0.910 | 0.102 | 0.048 | 2403.14 | 8696.01 |
| tabpfn | 17712 | 0.230 | 0.783 | 0.884 | 0.921 | 0.964 | 0.079 | 0.000 | 2291.86 | 8816.83 |
| tree | 17712 | 0.301 | 0.522 | 0.620 | 0.716 | 0.874 | 0.093 | 0.191 | 2516.83 | 8656.54 |
Stronger baseline: **paid_to_date**
### Aggregate (v, Acc_Yr) cell level
| arm | n | cov50 | cov75 | cov90 | cov95 | cov99 | up95 | low95 | CRPS | width95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| exposure | 63 | 0.095 | 0.111 | 0.190 | 0.190 | 0.254 | 0.429 | 0.381 | 379592.37 | 152021.02 |
| glm | 63 | 0.095 | 0.127 | 0.175 | 0.222 | 0.349 | 0.333 | 0.444 | 234308.94 | 151787.93 |
| paid_to_date | 63 | 0.048 | 0.079 | 0.095 | 0.095 | 0.159 | 0.413 | 0.492 | 430168.66 | 170724.29 |
| tabpfn | 63 | 0.095 | 0.206 | 0.254 | 0.349 | 0.429 | 0.302 | 0.349 | 290209.12 | 179510.87 |
| tree | 63 | 0.032 | 0.127 | 0.127 | 0.190 | 0.349 | 0.286 | 0.524 | 214897.54 | 146518.74 |
| triangle_cl | 63 | 0.175 | 0.190 | 0.238 | 0.254 | 0.254 | 0.000 | 0.746 | 1378751.18 | 182320.33 |
| triangle_mack | 63 | 0.175 | 0.190 | 0.238 | 0.254 | 0.254 | 0.000 | 0.746 | 1378751.18 | 182320.33 |
| triangle_odp | 63 | 0.175 | 0.238 | 0.286 | 0.286 | 0.286 | 0.000 | 0.714 | 1378217.60 | 326790.67 |
Stronger baseline: **tree**
## Pre-registered bars
Passed: **False** — verdict **REFUTED**
Failed checks: claim_cov50_within_5pp, claim_upper95_le_5pct, claim_upper90_le_7_5pct, claim_upper99_le_2pct, claim_pinball_le_comparator, mean_error_guard, agg_cov95_within_8pp, agg_cov90_within_8pp, agg_upper95_le_10pct, agg_lower95_le_10pct, agg_crps_le_comparator, agg_pinball_le_comparator, agg_width95_le_1_10x, agg_width99_le_1_25x
| check | pass |
|---|---|
| claim_cov90_within_3pp | True |
| claim_cov95_within_3pp | True |
| claim_cov50_within_5pp | False |
| claim_cov75_within_5pp | True |
| claim_cov99_within_5pp | True |
| claim_upper95_le_5pct | False |
| claim_lower95_le_5pct | True |
| claim_upper90_le_7_5pct | False |
| claim_lower90_le_7_5pct | True |
| claim_upper99_le_2pct | False |
| claim_lower99_le_2pct | True |
| claim_crps_le_comparator | True |
| claim_pinball_le_comparator | False |
| claim_width95_le_1_10x | True |
| claim_width99_le_1_25x | True |
| mean_error_guard | False |
| agg_cov95_within_8pp | False |
| agg_cov90_within_8pp | False |
| agg_upper95_le_10pct | False |
| agg_lower95_le_10pct | False |
| agg_crps_le_comparator | False |
| agg_pinball_le_comparator | False |
| agg_width95_le_1_10x | False |
| agg_width99_le_1_25x | False |
## Provenance
```json
{
  "run_id": "run_out",
  "command": "scripts/individual_claims_q1.py --data /workspace/data_claim_detail_no_case_5_F_train.xlsx --device cuda --out-dir /workspace/run_out --budget-cap-usd 1.50 --gpu-rate-usd-hour 0.2319 --max-gpu-hours 4",
  "git": {
    "revision": "e0ef9809b4ac2569794fa9ef3343e5d600f6edd4",
    "branch": "HEAD",
    "dirty": false
  },
  "environment": {
    "python": "3.12.3",
    "platform": "Linux-6.8.0-138-generic-x86_64-with-glibc2.39",
    "packages": {
      "tabpfn": "9.0.0",
      "chainladder": "0.10.1",
      "numpy": "2.5.3",
      "pandas": "2.3.3",
      "scikit-learn": "1.6.1",
      "torch": "2.11.0+cu128"
    },
    "device": {
      "device": "cuda",
      "torch": "2.11.0+cu128",
      "torch_cuda": "12.8",
      "cuda_available": true,
      "gpu_names": [
        "NVIDIA RTX PRO 4000 Blackwell"
      ]
    }
  },
  "timings": {
    "V": {
      "paid_to_date": 0.016266345977783203,
      "exposure": 0.19841241836547852,
      "glm": 0.23131465911865234,
      "tree": 0.3361515998840332,
      "tabpfn": 16.779165983200073,
      "triangle_baselines": 7.0976152420043945,
      "fold_total_s": 26.31520104408264
    },
    "T1": {
      "paid_to_date": 0.012154102325439453,
      "exposure": 0.29276037216186523,
      "glm": 0.02995610237121582,
      "tree": 0.46381449699401855,
      "tabpfn": 4.386985778808594,
      "triangle_baselines": 7.495529651641846,
      "fold_total_s": 14.561508178710938
    },
    "T2": {
      "paid_to_date": 0.012319803237915039,
      "exposure": 0.39981532096862793,
      "glm": 0.03500056266784668,
      "tree": 0.43305516242980957,
      "tabpfn": 4.918375253677368,
      "triangle_baselines": 8.64103627204895,
      "fold_total_s": 16.32587456703186
    },
    "T3": {
      "paid_to_date": 0.022560834884643555,
      "exposure": 0.5529699325561523,
      "glm": 0.04018664360046387,
      "tree": 0.5656840801239014,
      "tabpfn": 6.05424165725708,
      "triangle_baselines": 10.407512426376343,
      "fold_total_s": 19.80808448791504
    },
    "T4": {
      "paid_to_date": 0.015726804733276367,
      "exposure": 0.7090919017791748,
      "glm": 0.038336753845214844,
      "tree": 0.43588733673095703,
      "tabpfn": 5.9335408210754395,
      "triangle_baselines": 11.181124210357666,
      "fold_total_s": 20.422391414642334
    },
    "T5": {
      "paid_to_date": 0.014854669570922852,
      "exposure": 0.7782647609710693,
      "glm": 0.03198814392089844,
      "tree": 0.5353446006774902,
      "tabpfn": 5.9685657024383545,
      "triangle_baselines": 13.177412271499634,
      "fold_total_s": 22.676531314849854
    },
    "T6": {
      "paid_to_date": 0.0166015625,
      "exposure": 0.9447271823883057,
      "glm": 0.04005575180053711,
      "tree": 0.5206317901611328,
      "tabpfn": 5.918341636657715,
      "triangle_baselines": 14.59853219985962,
      "fold_total_s": 24.324870347976685
    }
  },
  "cost": {
    "estimated_usd_in_script": 0.07852576729063192,
    "gpu_rate_usd_hour": 0.2319,
    "budget_cap_usd": 1.5,
    "max_gpu_hours": 4.0,
    "note": "estimate excludes instance provisioning/model download; actual billed cost from provider."
  }
}
```
See `artifact.json` and `manifest.json` in this run directory for the full record.