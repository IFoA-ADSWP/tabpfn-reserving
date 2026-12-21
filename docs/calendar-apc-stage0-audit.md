# Calendar/inflation prior Stage 0 — public-data audit and power record

**Status:** read-only Stage 0 audit, 21 December 2026, branch `research/calendar-apc-stage0`
based on `main` commit `dbf25f9` (PR #64 merged). This audit does not fit or score the
calendar/inflation arm. No TFM/TSFM, GPU, paid API or spend was used; no raw data were committed
and no frozen record was changed.

**Flow gate / lane:** research lane — owner-selected final public-data Stage 0 on tracker issue
`#65`; new files only.

**Reproduce:**

```bash
# Public CPI-U CSV to a temporary directory (raw data outside the repository)
mkdir -p /tmp/calendar-apc-stage0
curl -sSL -o /tmp/calendar-apc-stage0/cpi_current.csv \
  'https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCSL'

# Audit (writes only the JSON summary; clrd is loaded from the pinned chainladder package)
python scripts/calendar_apc_stage0_audit.py \
  --cpi-csv /tmp/calendar-apc-stage0/cpi_current.csv \
  --out results/calendar-apc-stage0/audit.json
```

All numbers below are from `results/calendar-apc-stage0/audit.json` or the committed discovery
JSON named beside the value. The frozen protocol is in
[`calendar-apc-stage0-protocol.md`](calendar-apc-stage0-protocol.md).

---

## 1. Public inputs

- **Macro series:** FRED `CPIAUCSL` (CPI-U all items, U.S. city average, SA, 1982-84=100), CSV
  SHA-256 `4e5106a77e46ea483177288858343ee0d4d121dad1db846e6176d6ea50659080`; 959 monthly rows
  from `1947-01-01` to `2026-11-01`. Annual averages 1987–1998:
  113.62, 118.28, 123.94, 130.66, 136.17, 140.31, 144.48, 148.22, 152.38, 156.86, 160.53, 163.01.
- **Vintage limitation:** the FRED current-vintage CSV was retrieved; a historical vintage
  endpoint was not retrieved. The tested prior uses only years before the anchor calendar year,
  but historical revisions remain a declared approximation. This is a public-data test of the
  classical inflation prior, not a real-time vintage claim.
- **Triangle source:** `chainladder==0.10.1` bundled public `clrd` collection (CAS-derived public
  data; no CAS clearance claim; raw data not committed). The frozen 464-unit units file is
  `results/runs/20260919-three-method-coverage/per_unit.jsonl`.

## 2. Panel audit

| Panel | Units | Triangles | Companies | Positive actual | Negative actual | Anchor years | Triangle cluster mean/max | Company cluster mean/max |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| broad sign-unfiltered (primary) | 1,742 | 627 | 314 | 591 | 1,151 | 1989–1996 | 2.78 / 3 | 5.55 / 15 |
| frozen 464 (secondary) | 464 | 257 | 174 | 464 | 0 | 1992–1996 | 1.81 / 3 | 2.67 / 12 |

The broad panel has 6 LOBs (`comauto` 380, `medmal` 67, `othliab` 515, `ppauto` 359,
`prodliab` 130, `wkcomp` 291). Triangle sizes `n` are 3–10 (1,224 units at `n=10`); anchor
indices are 1–8. The frozen 464 panel has 383 units at `n=10` and 464 positive actuals.

## 3. Noise floor and power

Planning bootstrap used the committed zero-reserve arm versus Chain Ladder indicator on the same
units (2,000 whole-cluster resamples, seed `20261221`); no new arm was scored.

| Panel | Zero closer than CL | Company-cluster SE | Company-cluster 80% MDE | Triangle-cluster MDE | Use |
|---|---:|---:|---:|---:|---|
| broad sign-unfiltered | 52.53% | 1.473 pp | **4.13 pp** | 4.10 pp | primary bar: 50% + 4.13 pp = **54.13%** |
| frozen 464 | 60.99% | 2.800 pp | 7.85 pp | 7.74 pp | reported only; not a gate |

The broad panel has 1,742 units and 314 company clusters, so the company-cluster MDE is the
conservative planning noise floor. The exact primary bar and the strict-credibility non-inferiority
bar are fixed in the protocol.

## 4. Committed baseline reference (same panels)

From `results/discovery/unfiltered_baseline_gate.json` and
`results/discovery/credibility_stage0_gate.json` (no new fit in this audit):

| Panel / arm | Median AE | Mean AE | Currency-weighted AE | Closer than CL |
|---|---:|---:|---:|---:|
| broad — Chain Ladder | 105.25% | 666.10% | 69.58% | 0.00% |
| broad — zero reserve | 100.00% | 100.00% | 100.00% | 52.53% |
| broad — strict metadata credibility (triangle folds) | 93.81% | 326.22% | 71.79% | 60.10% |
| frozen — Chain Ladder | 121.26% | 476.87% | 139.08% | 0.00% |
| frozen — zero reserve | 100.00% | 100.00% | 100.00% | 60.99% |
| frozen — strict metadata credibility (triangle folds) | 104.63% | 274.28% | 114.28% | 62.28% |

Broad Mack/ODP point references (existing committed record): Mack point median 104.20%, mean
4,263.58%, CWAE 87.48%, closer than CL 38.85% (n=1,740); ODP median median 99.42%, mean 427.72%,
CWAE 68.37%, closer than CL 51.88% (n=1,623). They are reference descriptions; the Stage 0 gate is
the paired inflation-adjusted Chain Ladder test.

## 5. What this audit does and does not establish

- **Establishes:** public `clrd` panel counts and cluster structure; the CPI-U source, hash and
  annual values; the planning noise floor; and the committed baseline reference values.
- **Does not establish:** any inflation-prior accuracy, any TFM/TSFM effect, real-time vintage
  validity, coverage/width calibration, or validity outside the 1988–1997 `clrd` period. The test
  is a classical calendar/inflation prior Stage 0 only; a full APC model is not fitted.
