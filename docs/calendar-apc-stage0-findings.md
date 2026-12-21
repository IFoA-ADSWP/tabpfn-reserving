# Calendar/inflation prior Stage 0 — public clrd gate findings

**Status:** Stage 0 gate result, 21 December 2026, branch `research/calendar-apc-stage0`
based on `main` `dbf25f9` (PR #64 merged); tracker issue `#65`. Audit and frozen protocol were
committed first at `5a3c459`; the gate script was committed and the clean gate run recorded
revision `27e87e8` (`dirty: false`). CPU-only; no TFM/TSFM fit, no GPU, no paid API, no spend,
no raw data committed, and no frozen record changed.

**Verdict: REFUTED / No-go.** The pre-registered inflation-adjusted Chain Ladder arm (`infl_cl`)
did **not** clear the pre-registered Stage 0 signal bar on the broad sign-unfiltered public `clrd`
panel. It was closer than nominal Chain Ladder on only **45.18%** of units (company-cluster 95% CI
**42.47–47.83%**), below the 54.13% Chain-Ladder-improvement bar and the 55.97% strict-credibility
non-inferiority bar. It was also closer than zero reserve on only **46.10%** of units (CI
43.26–48.91%), and its currency-weighted error was slightly worse than nominal Chain Ladder. Only
the shuffled-calendar control condition passed. Per the frozen protocol, the calendar/inflation
prior route on public `clrd` is closed and no TFM/TSFM distillation is authorised.

**Audit and protocol:** [`calendar-apc-stage0-audit.md`](calendar-apc-stage0-audit.md),
[`calendar-apc-stage0-protocol.md`](calendar-apc-stage0-protocol.md). **Machine-readable result:**
[`../results/calendar-apc-stage0/gate_results.json`](../results/calendar-apc-stage0/gate_results.json).
**Command (CPI CSV and raw triangle data stay outside the repository):**

```bash
python scripts/calendar_apc_stage0_gate.py \
  --cpi-csv /tmp/calendar-apc-stage0/cpi_current.csv \
  --out results/calendar-apc-stage0/gate_results.json
```

Run provenance: protocol commit `5a3c459`; clean gate run revision `27e87e8` (`dirty: false`);
Python 3.12.2, numpy 2.5.3, pandas 2.3.3, scikit-learn 1.6.1, chainladder 0.10.1; wall time
53.6 s; CPI CSV SHA-256 `4e5106a77e46ea483177288858343ee0d4d121dad1db846e6176d6ea50659080`;
flat-price identity max relative difference `7.3e-16` (broad) and `7.0e-16` (frozen); maximum
actual CPI year used equals `anchor_year - 1`; strict credibility baseline recomputed at 60.10%
closer than CL, matching the committed reference. All predictions and report values are finite.

---

## 1. Gate conditions (frozen protocol, broad sign-unfiltered panel)

| Condition | Result | Observed |
|---|---|---|
| Chain Ladder improvement: closer-than-CL ≥ 54.13%, company-cluster CI lower > 50% | **FAIL** | 45.18%; company CI 42.47–47.83%; triangle CI 42.46–47.80% |
| Strict-credibility non-inferiority: closer-than-CL ≥ 55.97% | **FAIL** | 45.18% |
| Zero-reserve improvement: closer-than-zero > 50%, company-cluster CI lower > 50% | **FAIL** | 46.10%; company CI 43.26–48.91%; median AE 105.86% vs zero 100% |
| Mean/currency guard vs nominal CL | **FAIL** | mean 658.30% ≤ 666.10% (mean passes), CWAE 70.78% > 69.58% (currency fails) |
| Shuffled-calendar control: paired median(AE_infl − AE_shuffled) < 0, CI upper < 0 | **PASS** | paired median difference −0.49 pp; company CI −0.69 to −0.30 pp |

**Gate:** all five conditions are required; four failed. **Verdict: `REFUTED / No-go`.**

---

## 2. Broad sign-unfiltered panel — primary evaluation (1,742 units / 627 triangles)

| Arm | Median AE | Mean AE | Currency-weighted AE | Closer than CL | Closer than zero |
|---|---:|---:|---:|---:|---:|
| Chain Ladder (`cl`) | 105.25% | 666.10% | 69.58% | 0.00% | 46.21% |
| Zero reserve (`zero`) | 100.00% | 100.00% | 100.00% | 52.53% | 0.00% |
| **`infl_cl` (primary)** | 105.86% | 658.30% | 70.78% | **45.18%** | **46.10%** |
| `infl_cl_shuffled` (control) | 106.83% | 667.18% | 70.42% | 37.43% | 45.75% |
| Strict metadata credibility (`cred_strict`) | 93.81% | 326.22% | 71.79% | 60.10% | 53.90% |

Company-cluster bootstrap comparisons (2,000 resamples, seed `20261221`):

- `infl_cl − cl`: paired median AE difference **+0.35 pp** (95% CI **+0.09 to +0.61**; worse);
  mean difference is small/favourable (658.30% vs 666.10%) but CWAE is worse.
- `infl_cl − zero`: paired median AE difference **+5.86 pp** (CI +0.00 to +11.96; worse).
- `infl_cl − cred_strict`: paired median AE difference **+14.52 pp** (CI +10.70 to +18.69; worse).
- `infl_cl − infl_cl_shuffled`: paired median AE difference **−0.49 pp** (CI −0.69 to −0.30;
  the true calendar alignment is better than its permutation, but both are worse than CL and zero).
- Triangle-cluster sensitivity for the primary rate is 42.46–47.80%; it agrees in direction and
  significance with the company-cluster result.

There is no sign that the true inflation ordering rescues the arm: it slightly improves mean error
over CL (by about 8 percentage points of mean relative error) while worsening median, currency-
weighted error, and paired win rates; it loses to zero reserve on both median and win rate.

### 2.1 Descriptive LOB summary (broad panel)

| LOB | n | CL median AE | infl_cl median AE | infl_cl closer than CL | Strict credibility median AE | Strict credibility closer than CL |
|---|---:|---:|---:|---:|---:|---:|
| comauto | 380 | 107.9% | 108.3% | 43.9% | 100.2% | 61.3% |
| medmal | 67 | 100.9% | 100.9% | 50.7% | 95.5% | 56.7% |
| othliab | 515 | 100.0% | 100.0% | 48.0% | 85.8% | 59.8% |
| ppauto | 359 | 102.8% | 103.1% | 46.0% | 89.9% | 57.9% |
| prodliab | 130 | 128.5% | 129.7% | 43.1% | 122.3% | 60.8% |
| wkcomp | 291 | 119.1% | 119.2% | 40.5% | 90.5% | 62.2% |

Per-anchor-year summaries are in `gate_results.json`; `infl_cl` closer-than-CL rates range from
18.8% to 48.2% across the eight anchor years 1989–1996 and are below 50% in every anchor year. No
LOB or anchor-year subgroup is a rescue; they are descriptive only.

---

## 3. Frozen 464 secondary cohort (not a gate)

| Arm | Median AE | Mean AE | Currency-weighted AE | Closer than CL | Closer than zero |
|---|---:|---:|---:|---:|---:|
| Chain Ladder | 121.26% | 476.87% | 139.08% | 0.00% | 39.01% |
| Zero reserve | 100.00% | 100.00% | 100.00% | 60.99% | 0.00% |
| **`infl_cl`** | 118.12% | 470.92% | 138.85% | **58.62%** | 39.44% |
| `infl_cl_shuffled` | 120.38% | 483.54% | 141.16% | 41.59% | 39.01% |
| Strict credibility | 104.63% | 274.28% | 114.28% | 62.28% | 46.77% |

On the frozen positive-future cohort the inflation prior makes a modest improvement over nominal
CL (median 118.12% vs 121.26%; closer than CL 58.62%), which is directionally different from the
primary broad panel. It still loses to zero reserve and strict credibility there; because the
broad sign-unfiltered panel is the pre-registered primary and the frozen cohort is secondary, this
does not change the verdict. It does flag possible calendar/cohort sensitivity worth noting in
any future new-data question.

---

## 4. Caveats and scope

- **No full APC model was fitted.** Stage 0 tested the pre-registered classical inflation-indexed
  Chain Ladder prior first; age-period-cohort identification on single 10-year triangles remains
  unproven and was not claimed. A TFM/TSFM distillation was not authorised and was not run.
- **Current-vintage CPI approximation.** The public FRED `CPIAUCSL` CSV is current-vintage; a
  historical vintage endpoint was not retrieved. The run uses only years before the anchor and a
  constant latest-year YoY forecast after it, so no CPI from anchor year or later enters a unit,
  but revisions to historical CPI remain a declared limitation.
- **Short 1988–1997 public period.** The test is limited to public `clrd` valuation year 1997 and
  does not cover modern inflation regimes; no external validity to 2021–23 inflation or real
  insurer portfolios is claimed.
- **Aggregate data only.** `clrd` has no claim-level case estimates, covariates, or settlement
  histories; this is a classical aggregate prior, not a claim-level or TFM test.
- **Point accuracy only.** No distributional model, CRPS, pinball, coverage or width-cap test was
  built; no interval claim is made. Mack/ODP metrics in the audit are quoted from the committed
  discovery record, not refitted here.
- **Public-data caveat.** `clrd` is CAS-derived public data; no CAS data-clearance claim is made.
  No raw data or row-level predictions were committed.

---

## 5. Decision

**Calendar/inflation prior Stage 0: FAILED → REFUTED / No-go.** The pre-registered inflation
prior failed the primary broader-panel signal bar, zero-reserve improvement, strict-credibility
non-inferiority, and the currency-weighted guard; only its shuffled-control comparison passed.
The route is closed on existing public `clrd` data: do not re-tune the prior, bar, anchors or
features, and do not build a TFM/TSFM distillation on this evidence. Tracker issue `#65` carries
this experiment record; any future work needs new data or a new pre-registered question and owner
decision.
