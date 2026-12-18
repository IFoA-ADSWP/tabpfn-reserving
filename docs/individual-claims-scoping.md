# Individual-claims reserving extension — scoping brief

**Status:** literature and data scoping brief, 17 December 2026. Prepared on branch
`docs/individual-claims-scoping` from `main` at `c6be4bb`. This is a collation and feasibility note,
**not** a pre-registration: no model was fitted, no experiment was run, no GPU, API spend or external
contact was used, and the frozen paper, evidence, code and results are unchanged. The frozen macro
study remains closed; nothing here re-opens or re-tunes its repair routes.

**Bottom line:** a genuinely new individual-claims extension is **not yet a model-fit go**. Public
*synthetic* claim-level data and simulators exist and are credible for a methods study: the CAS
2025 research-RFP claim-detail files are downloadable now, and `SynthETIC` / `SPLICE` are maintained
CRAN simulators with documented schemas. No public *real* individual-claims development dataset was
found; the real datasets in the literature are proprietary. The next step is a **human data-access
and scope decision** (licence terms, synthetic-only versus real-data scope, owner, budget), followed
by a new pre-registration — not an experiment on the frozen 464-unit macro cohort.

## 1. Existing assets collated

### 1.1 The frozen macro result and what must not be re-tuned

The frozen record is the negative measurement study in
[`paper/negative-measurement-study.md`](paper/negative-measurement-study.md), summarised in the
[hand-off brief](handoff-brief.md), with status in [`readiness.md`](readiness.md) and the
no-new-experiment stop rule in the [positioning brief](positioning-brief.md). Figures below are quoted
from those files and from `results/`; none was recomputed for this brief.

| Item | Frozen result |
|---|---|
| Cohort | **464 paired backtests in 257 real CAS `clrd` loss triangles**; `IncurLoss`, last three diagonals held out; horizons 1–3; 6–33 training rows per fit, median 25 |
| Point estimate | Closer than Chain Ladder on **38.8%** of 464 units (triangle-cluster 95% CI 34.1–43.4); median \|error\| **162.6%** vs Chain Ladder **121.3%** |
| Coverage | **39.2 / 59.9 / 78.0 / 84.7%** at nominal 50 / 75 / 90 / 95; under-covers at every level |
| One-sided tail | **13.8%** of truths above the model's own 95% upper bound (nominal 2.5%) vs **1.5%** below |
| Classical comparators | Mack **74.6% / 79.3%** and ODP bootstrap **87.1% / 90.9%** at 90/95 on the same units; failure shared, Mack worst at 90/95 |
| Mechanism | Per-depth bias **+3.2% per step** (se 0.36%) where the model extrapolates; a near-ultimate backtest hides it |

**Closed and not to be re-tuned** (all with committed pre-registrations and run records): R1
exposure-anchored level **UNRESOLVED** (power boundary; do not re-tune the level family); R2
bounded-support target **failed**; R3 threshold-ladder distribution / A4 **REFUTED / No-go**; P2
paid-increment hurdle **REFUTED / No-go**; P3 ordered/cluster-blocked conformal **REFUTED / No-go**
on its width cap; E2b fleet-as-context **REFUTED / No-go** on blowups and broken R3 guard; #23
embedding detector **UNRESOLVED null pilot**; and earlier configuration cells, paid-vs-incurred
column, widening placebo, row expansion inside a triangle, speed, and TabICL transfer are closed or
not evidence. The positioning brief's conclusion stands: **no new experiment on the frozen 464-unit
cohort is justified**; an individual-claims study is a new data regime and needs its own data,
protocol and pre-registration.

### 1.2 Prior-art audit P1–P26

The full audit is [`results/prior-art/FINDINGS.md`](../results/prior-art/FINDINGS.md). Its entries map
as follows (P-numbers are the audit's identifiers):

| Group | Entries | What the audit established | Bearing on individual claims |
|---|---|---|---|
| Neural / ML aggregate reserving | **P1** Kuo (2019) DeepTriangle; **P2** Al-Mudafer et al. (2021/2022) mixture-density networks; **P3** Balona & Richman (2020); **P25** Avanzi et al. ensemble distributional | P1 is point-only (uncertainty out of scope); P2 scores quantiles/pinball and log score but reports no coverage; P3 selects classical techniques on point accuracy; P25 ensembles stochastic models on quantiles. | Different question (aggregate triangles), useful baseline/attribution; none supplies coverage evidence or claim-level data. |
| Foundation-model adjacent | **P4** Deprez et al. (2026) TabPFN insurance pricing (negative); **P5** conditional-density benchmark (PIT/90% coverage at n = 50–20,000); vendor material **P6–P8** | P4 is pricing, negative, and names reserving untested; P5 measures calibration/coverage for i.i.d. tabular density estimation, not reserving; the vendor's non-i.i.d. evidence starts at 100 rows. | Explains the frozen regime; does not test claim-level reserving and cannot be transferred as a claim-level result. |
| Practice, surveys, uncertainty | **P9** IFoA ML in Reserving; **P10** Taylor & McGuire (2023); **P11** Taylor (2019); **P12** Ben Taieb & Atiya (2016) | Practitioner ML reserving is point-first; P10 estimates error components and sweeps zero coverage/calibration words; P11 is a granular/ML survey; P12 is multi-step error accumulation. | Supports the coverage gap and the depth/recursion diagnosis; says nothing about individual-claim distribution calibration. |
| Ordered-data conformal and extremes | **P13** EnbPI; **P14** CQR; **P15** time-series conformal benchmark; **P16** copula conformal; **P17** relational conformal; **P18** gradient-boosted extreme-value tails | Methods exist for non-exchangeable/ordered intervals and POT/GP tails; not applied in the frozen record (P3 later closed). | Adaptable to claim/valuation-date dependence, but any use must be a new pre-registered protocol, not a re-tune of P3. |
| Pooling / credibility / architecture | **P19** penalized copula mixed models; **P20** credibility transformer and in-context successor | Borrowing strength across triangles/insurers, and credibility as an architectural prior. | Relevant if a claim-level model pools portfolios; E2b is closed on the frozen cohort, so this is a new data-regime question only. |
| Tabular FMs under scarcity / ordered data | **P21** L2C-TabPFN; **P22** Drift-Resilient TabPFN; **P23** context sampling on small TabPFN; **P24** TabPFN in data-limited MCI→AD | P21 flattens longitudinal panels to rows; P22 changes in-context learning under drift; P23 shows context is a design variable at small n; P24 sweeps N = 50–1,000 (result unverified). | P21 is the closest analogue of flattening a claim history; P23's context warning is directly relevant to claim-level context size; none is a reserving result. |
| Own record | **P26** frozen files (`results/fleet/`, `results/conditions/`, `results/remodel/`, `results/runs/`) | The measured negative and its diagnostics. | The evidence base to preserve, not to extend in place. |

The [positioning brief](positioning-brief.md) added verified primary sources after the audit
(Guo 2026; Cai et al. 2025; Van Oirbeek 2026 papers; Blier-Wong 2026; Xia et al. 2026; Nguyen et al.
2026; Hong 2025; Richman & Wüthrich 2026). They corroborate the diagnosis or point to a different
data regime; none opened a closure-free macro lever. Earlier research notes read for this brief
(`07-reserving-small-data-deep-dive-partial.md`, `09-reserving-next-directions.md`,
`14-after-r3-solution-scan.md`, in the deer-flow briefs context directory, read-only) are consistent:
the next substantive step requires either new data or a new data regime, not another macro arm.

### 1.3 Conditions review

[`results/conditions/FINDINGS.md`](../results/conditions/FINDINGS.md) checked the vendor's own
documentation against the frozen profile. Reusable findings:

- The fits saw **6–33 training rows, median 25** (no unit above 33) — below the vendor's non-i.i.d.
  benchmark scope of **100–1M rows**, which declares sub-100-row prediction out of scope.
- The vendor states **no minimum row floor** and does **not** exclude extrapolation; the negative is
  partly predicted by the **split type** (temporal/grouped splits expect parity with tuned
  conventional models, not a lead), not by a documented row floor.
- Distribution caution: bucket boundaries are fixed at training time and out-of-range inputs are not
  automatically flagged; the default quantile transform clips outside the training range. Those are
  conditions on the frozen model, not evidence about claim-level models.
- Guidance for the frozen regime was not followed (categorical identifier declaration; API-only
  Thinking mode for grouped/time-ordered rows; fine-tuning; extrapolating transform; check
  calibration on skewed targets). The individual-claims extension is a **new regime**, so these
  conditions must be re-checked for whatever model is proposed rather than assumed to transfer.

### 1.4 Reusable design conventions

These repository conventions carry over to a new pre-registered individual-claims study (the macro
files stay frozen):

- **Leakage and temporal splits.** In the macro harness every feature is restricted to
  `origin + development <= anchor`, and training labels are clamped with `known_until=anchor`; the
  assertion is printed with each result rather than assumed. For claim-level data the analogue is a
  hard **valuation-date cutoff** on every feature, transaction, case-estimate revision and report
  date; train/validation/test splits follow time (claim settlement or valuation date), never a
  random row or claim split that mixes future outcomes into training. Shared folds are mandatory for
  every arm; the null is computed on the same units and same realised future.
- **Cluster inference.** The 464 units sit in 257 triangles; the headline inference was recomputed
  with a triangle-cluster bootstrap (10,000 resamples; design effects 1.08–1.20; ICC 0.06–0.28) and
  reported beside binomial intervals. Claim-level data add **claim** and **calendar/accident-period**
  clustering; repeated claim-year rows must not be treated as independent. Report cluster-bootstrap
  CIs and the noise floor before comparing arms.
- **Pre-registration and verdicts.** A research ticket carries hypothesis, pre-registered bar with
  noise floor, falsifier, analysis plan, run record and verdict (`CONFIRMED`, `REFUTED`,
  `UNRESOLVED`, `UNTESTED`). A moved bar is a new ticket; a missed bar is recorded, not re-scoped.
  Engineering and research lanes stay separate; no post-outcome bar edits. See
  [`docs/agents/research-workflow.md`](agents/research-workflow.md) and
  [`experiments.md`](experiments.md).
- **Run records and reproducibility.** Every run writes command, git revision, package versions,
  dataset fingerprints, wall-clock, distribution route and errors under `results/runs/<run-id>/`
  with `FINDINGS.md`, `artifact.json`, `manifest.json` and per-unit data; defaults that produced
  recorded results are not changed; classical re-implementations are pinned to their reference
  package; the test suite needs no token and no model fit. Dataset changes are fingerprinted.
- **Evidence rules.** Every quoted number is regenerable by a committed command; a difference must
  clear the measured noise floor; a check must be able to fail; a claim carries an identifier and a
  verification status. Those rules are applied to this brief's citations below.

## 2. Individual-claims reserving literature

**Search and verification.** Identifiers were resolved at primary source on 17 December 2026 via the
arXiv API (`export.arxiv.org`), arXiv HTML/PDF full text, Crossref metadata, CRAN package pages and
source tarballs, the Zenodo API and GitHub API. Status labels: **verified** (read at source; details
below), **unverified** (not verified at source; not relied on), **corrected** (a statement narrowed or
corrected against its source). Full references are in `references.bib`. Sources without a persistent
identifier are confined to the non-evidence list in §2.3.

### 2.1 Primary sources verified for this brief

| Source | Identifier and status | What was verified at source | Bearing on the individual-claims extension |
|---|---|---|---|
| Richman & Wüthrich (2026), *From Chain-Ladder to Individual Claims Reserving* | `arXiv:2602.15385v2` — **verified** (full HTML read; existing bib key `richman2026individual`) | Restructures the chain-ladder prediction into multi-period factors and a one-shot individual ultimate-claim predictor; presents two small real examples (accident insurance with 66,639 reported claims on a 5×5 square; a liability dataset); notes that **publicly available individual claims data are difficult to find** and that individual claims data are censored, low-frequency time series; proposes neural-network individual reserving. | Anchor for the "individual claims as claim-level reserving" line; its real examples are proprietary and small; no coverage/calibration evaluation. |
| Richman & Wüthrich (2026), *One-Shot Individual Claims Reserving* | `arXiv:2603.11660v1` — **verified** (full HTML read; Crossref/arXiv metadata) | Continues the 2602.15385 framework: recursive one-shot ultimate forecast, RBNS algorithm, IBNR by difference; linear regression, FNN and transformer examples on the same small real datasets; reports point/reserve errors and RMSEP; provides code listings. | Shows the method is lightweight and claim-level, but still reports point/error summaries, not empirical interval coverage or tail calibration. |
| Calcetero Vanegas, Badescu & Lin (2024), *Claim reserving via inverse probability weighting: a micro-level Chain-Ladder method* | DOI [`10.1007/s13385-024-00395-3`](https://doi.org/10.1007/s13385-024-00395-3); `arXiv:2307.10808v3` — **verified** (full HTML read; Crossref metadata) | Frames reserving as population sampling and constructs an IPW micro-level chain-ladder estimator driven by individual policyholder/claim attributes; shows chain ladder is a special case. Real application: European automobile bodily-injury claims, Jan 2009–Dec 2012; reports ME/RMSE/MAE/MAPE over 24 monthly valuation dates and plots 95% confidence intervals; no empirical coverage-rate table or PIT calibration. | The main "IPW / individual-claims chain ladder" primary source; its real dataset is not public. It is a strong classical micro-level comparator candidate for a new study. |
| Bladt & Pittarello (2024), *Individual claims reserving using the Aalen–Johansen estimator* | DOI [`10.1017/asb.2024.28`](https://doi.org/10.1017/asb.2024.28); `arXiv:2311.07384v3` — **verified** (full HTML read; Crossref metadata) | Conditional Aalen–Johansen estimator with claim size as operational time in a multi-state model; explicitly treats right-censoring. Simulated study plus a real Danish non-life insurer portfolio; evaluates error incidence (EI), predicted variability and **CRPS** for model selection; reports no interval-coverage or calibration-rate table. Code URL given in the paper (`github.com/martinbladt/AalenJohansen`); the Danish dataset is stated **not publicly available**. | The primary survival-analysis/multi-state comparator; gives a proper-score precedent and handles censoring, but not a coverage audit. |
| Menvouta, Van Oirbeek & Verdonck (2026), *mCube: A multinomial micro-level reserving model* | DOI [`10.3934/jimo.2026097`](https://doi.org/10.3934/jimo.2026097); `arXiv:2212.00101` — **verified** (full HTML read; Crossref/AIMS metadata); metadata note: arXiv lists Jolien Ponnet as an additional author, while the published version lists three authors | Hybrid micro-level model: multinomial time process for IBNR/RBNS states plus spliced mixtures (including GPD tail) for payments. Real case study: 25,821 European bodily-injury claims (2006–2012), evaluated to 2018 with open claims; reports CRPS, interval score and **PICP** at 95% and 99% alongside point errors. In Table 15, mCube has PICP 0.57 (95%) and 0.60 (99%) on the RBNS subset; none of the three compared methods reaches nominal coverage (the paper says so explicitly). | The **only source read that reports explicit interval coverage** in individual-claims reserving, and its result is under-coverage — directly relevant to a calibration-first study, though on proprietary data and claim-level RBNS intervals rather than a public aggregate-reserve benchmark. |
| Chaoubi, Besse, Cossette & Côté (2023), *Micro-level reserving for general insurance claims using a long short-term memory network* | DOI [`10.1002/asmb.2750`](https://doi.org/10.1002/asmb.2750); `arXiv:2201.13267v1` — **verified** (full HTML read; Crossref metadata) | Discrete-time LSTM with two heads (payment/recovery indicator and non-zero amount), plus a generalized-Pareto adjustment for extreme payments. Simulated dataset of 998,807 claims (1994–2005) and a real Canadian insurer bodily-injury dataset (53,677 claimants, 41,916 claims, 2006–2010); compares reserve/ultimate ratios with chain ladder; code described as available from the authors on request; no coverage/PIT table. | The primary LSTM/micro-level deep-model baseline; real data proprietary; its two-stage zero/severity and EVT tail handling are directly relevant to zero/heavy-tailed risk. |
| Avanzi, Richman, Wong, Wüthrich & Xie (2026), *Reinforcement Learning for Micro-Level Claims Reserving* | `arXiv:2601.07637v1` — **verified** (full HTML read; arXiv API metadata) | Claim-level Markov decision process for sequential outstanding-claim liability updates; uses all observed trajectories including open claims, with rolling-settlement validation. Evaluated on 5 public CAS simulated claim-detail datasets and SPLICE-generated complexity-1/complexity-5 data; primary metrics are **relative OCL** (aggregate) and **RMSE** (claim-level), against chain ladder and a feed-forward network; no empirical reserve-distribution coverage or proper-score calibration. Notes there is no real publicly available transactional-level individual claims data. | Closest methodological relative in the RL direction; establishes the CAS/SPLICE public data route; its evaluation is point/OCL-focused, leaving distribution calibration open. |
| Avanzi, Lambrianidis, Taylor & Wong (2025; arXiv v2 2026), *On the use of case estimate and transactional payment data in neural networks for individual loss reserving* | `arXiv:2601.05274v2` — **verified** (full HTML read; arXiv API metadata) | Compares feed-forward vs recurrent networks with/without case-estimate histories for individual reserving; 50 SPLICE complexity-5 datasets (roughly 30,000 claims and 250,000 transactions each). Finds case estimates improve predictions substantially when covariates are limited, while recurrent memory adds only meagre improvement; metrics are reserve error, MALE, MSLE and comparison with case estimates (no coverage table). Code and data are public on Zenodo (CC-BY-4.0) and GitHub (GPL-3.0). | The primary case-estimate/transactional-payment neural study; supplies a reusable public-data precedent and an open licence precedent, but also a heavy-compute warning (50 datasets; ~450 tuning/training hours reported). |
| Avanzi, Taylor, Wang & Wong (2021), *SynthETIC: An individual insurance claim simulator with feature control* | DOI [`10.1016/j.insmatheco.2021.06.004`](https://doi.org/10.1016/j.insmatheco.2021.06.004); `arXiv:2008.05693v4` — **verified** (full HTML read; Crossref metadata) | Public open-source R simulator of occurrence, notification, claim size, partial payment count/size/timing, closure and inflation, with optional covariates; default parameters resemble an anonymous Auto Liability portfolio; output can be aggregated to accident/development periods (example: 40×40 quarterly triangle). | Public data generator for payment histories; no case estimates and must be censored/truncated by the researcher to create a valuation date. |
| Avanzi, Taylor & Wang (2023; online 2022), *SPLICE: A synthetic paid loss and incurred cost experience simulator* | DOI [`10.1017/S1748499522000057`](https://doi.org/10.1017/S1748499522000057); `arXiv:2109.04058v4` — **verified** (full HTML read; Crossref metadata) | Extends SynthETIC with case-estimate revisions in continuous time (major/minor revisions, payments, incurred, OCL, cumulative paid); outputs transaction-level histories and can aggregate to paid/incurred triangles; opens with the explicit scarcity of public real individual data. | Public generator for both payment and case-estimate histories; supports the Q2 case-estimate question; requires censoring/truncation by the researcher. |
| Delong, Lindholm & Wüthrich (2022), *Collective reserving using individual claims data* | DOI [`10.1080/03461238.2021.1921836`](https://doi.org/10.1080/03461238.2021.1921836) — **verified (bibliographic record via Crossref); full text not read here** | Scandinavian Actuarial Journal 2022(1):1–28; classical collective reserving using individual claims data (cited as a baseline by the RL paper). | Classical micro-level baseline lineage; cite for orientation only; no coverage claim drawn from it here. |
| Pigeon, Antonio & Denuit (2014), *Individual loss reserving using paid–incurred data* | DOI [`10.1016/j.insmatheco.2014.06.012`](https://doi.org/10.1016/j.insmatheco.2014.06.012) — **verified (bibliographic record via Crossref); full text not read here** | Insurance: Mathematics and Economics 58:121–131; classical individual paid–incurred reserving reference, cited by the case-estimate paper. | Establishes the paid–incurred individual baseline; not a coverage study in this review. |

**What the literature establishes — and what it does not.** Recent individual-claims work spans
micro-level chain-ladder/IPW, survival/multi-state (Aalen–Johansen), mCube, LSTM/RNN/FNN, one-shot
ultimate prediction, reinforcement learning and case-estimate/transactional models. They use
proprietary real portfolios (European auto bodily injury, Danish non-life, Allianz bodily injury,
Canadian auto bodily injury, small accident/liability portfolios) and/or synthetic data from SynthETIC,
SPLICE and related simulators. The usual evaluation is point accuracy (ME/MAE/RMSE/MAPE/sMAPE/relative
OCL), log error (MALE/MSLE), CRPS, quantile/pinball or interval score. **The only explicit interval
coverage result found in this pass is mCube's PICP table, where coverage is 0.57 at nominal 95% and
0.60 at nominal 99% for mCube on its proprietary RBNS subset, and none of the three methods reaches
nominal.** We found no source reporting a pre-registered, multi-level coverage, tail-asymmetry and
width-calibration audit of an aggregate reserve distribution on public individual-claims data. That
is a scoped finding from the sources read, not a claim that no such work exists.

### 2.2 Data and package citations with persistent identifiers

These are cited with identifiers in `references.bib` and used in §3:

- **SynthETIC CRAN package**, v1.1.2, GPL-3, DOI
  [`10.32614/CRAN.package.SynthETIC`](https://doi.org/10.32614/CRAN.package.SynthETIC)
  ([CRAN](https://cran.r-project.org/package=SynthETIC)); **verified** at CRAN metadata and package
  source.
- **SPLICE CRAN package**, v1.1.2, GPL-3, DOI
  [`10.32614/CRAN.package.SPLICE`](https://doi.org/10.32614/CRAN.package.SPLICE)
  ([CRAN](https://cran.r-project.org/package=SPLICE)); **verified** at CRAN metadata and package
  source.
- **cascsim CRAN package**, v0.4, GPL-3, DOI
  [`10.32614/CRAN.package.cascsim`](https://doi.org/10.32614/CRAN.package.cascsim); **verified** at
  CRAN metadata and package source; GitHub `casact/cascsim` is MPL-2.0 (GitHub API).
- **reserving-RNN data/code archive** (Avanzi et al. case-estimate study), Zenodo record 18005906,
  DOI [`10.5281/zenodo.18005906`](https://doi.org/10.5281/zenodo.18005906), **CC-BY-4.0**, open;
  **verified** via the Zenodo API and paper's data-availability statement.

### 2.3 Sources screened but not cited as evidence

Under the repository's citation rule, sources without a persistent identifier are not used as
evidence. The following were encountered and are recorded only as screening/data-access notes:

- **CAS RFP page, data files and accompanying background/dictionary/addendum** (no DOI): primary
  access documents for the CAS 2025 longitudinal case-study files, treated as a **data-access
  source** in §3 and not as literature evidence. The page is
  `https://www.casact.org/article/data-sets-now-available-research-rfp-forecasting-future-loss-payments-policies-sold-past`
  (dated 14 October 2025); the linked files and dictionary were inspected in this scoping pass.
- **IFoA Machine Learning in Reserving Working Party blog posts** on individual-claims neural
  networks on SPLICE data (e.g. "From Chain Ladder to Individual Mixture Density Networks on SPLICE
  Data"; "A Neural Network vs a Gradient Boosting Machines in Reserving") — practitioner blog
  demonstrations, no persistent identifier resolved here; not relied on.
- **Variance / CAS Forum practice items** surfaced in search (e.g. "A Comparison of Two Individual
  Tree-Based Loss Reserving Methods", Variance article 130025) — no DOI resolved in this pass; not
  used as evidence.
- **Vendor documentation and technical reports** already handled in
  [`results/conditions/FINDINGS.md`](../results/conditions/FINDINGS.md) and the frozen prior-art
  audit; not re-cited as new evidence here.

## 3. Data-regime feasibility

The question is not only "is there a file?" but whether a dataset has claim identifiers, payment
histories, censoring at a valuation date, licence terms that permit the work, and enough rows to
evaluate distribution calibration with claim/period clustering. Inspection below was read-only:
files were downloaded to a temporary directory, schemas and dimensions were read, and no model was
fitted and nothing was added to the repository.

| Candidate | Availability and licence (verified at source) | Schema / claim rows / features (verified) | Censoring, open claims and development histories | Unknowns / gate |
|---|---|---|---|---|
| **CAS 2025 RFP longitudinal claim-detail datasets** ("no case") | **Directly downloadable now** from the CAS RFP page: 5 files (`data_claim_detail_no_case_{2..6}_F_train`, four `.xlsx` and one `.csv`); the page says datasets are generated via simulation and describe an RFP; **no explicit licence or data-use statement for these files was found** on the page, addendum, background or dictionary. CAS Terms of Use state CAS is proprietary owner of website contents and grants no copyright/ownership interest, with open-access licences only for selected materials. | Every file has 12 columns: `Acc_Yr`, `Rpt_Yr_Lag`, `Exp_Cnt`, `claim_num`, `open_ind`, `Dev_Yr`, `Cal_Yr`, `Accum_Infl_Index_Mid`, `Incr_Payment_Infl`, `Acc_Incr_Payment_Infl`, `Acc_Incr_Payment_Defl`, `Incr_Payment_Defl`. Direct inspection: **64,178–69,279 claim-year rows** and **32,747–35,530 unique claims** per file; accident years 2009–2023; calendar years 2009–2024; annual records from report year through closure. `open_ind` distinguishes open/closed; payment increments/cumulatives are included inflated and deflated. **No case estimates** and no claim covariates beyond accident year, report lag, exposure count and inflation index. | Dictionary states records begin with report year and end at closure, open claims exist at 12/31/2024, and the file is censored at 12/31/2024; claims reported after 12/31/2024 are not present. For a backtest at an earlier valuation date, later rows/claims can be masked by `Cal_Yr`/`Rpt_Yr_Lag` to create RBNS and unreported/IBNR truth; supports payment and development histories. Example in one file: 35,530 claims, 2,202 closed, 33,328 open at final record, with 18,134 claims ever paying. | **Access is credible but licence/scope is unresolved.** Only `_train` files appear on the page; final test/score files are not evident, and the RFP deadline (Oct 2025) and completion date (June 2026) have passed. Whether the data may be retained, redistributed, or used to publish derived results after the RFP requires **human/legal confirmation**; do not commit raw files before clearance. Data are synthetic, not real insurer data. Scenario identities of the 5 files are not labelled on the page. |
| **SPLICE** (R package, v1.1.2, CRAN) | Public CRAN package, **GPL-3**, URL `github.com/agi-lab/SPLICE`; version 1.1.2 published 2024-02-04. Depends on SynthETIC (>= 1.0.0). | Built-in datasets: `test_incurred_dataset_noInf` and `_inflated`, **31,250 transaction rows** for **3,624 claims**, 9 fields: `claim_no`, `claim_size`, `txn_time`, `txn_delay`, `txn_type` (`Ma`, `Mi`, `P`, `PMa`, `PMi`), `incurred`, `OCL`, `cumpaid`, `multiplier`; continuous transaction times; default parameters mimic an auto bodily-injury portfolio; simulator supports complexity scenarios and user-modified parameters. | Simulates payments, major/minor case-estimate revisions and incurred histories; occurrence, notification, settlement and case-estimate trajectories are present. It generates **complete** histories, so the researcher must truncate at a chosen valuation date to create right-censoring/open-claim status; this is the intended way to back-test. | Code is GPL-3; **rights in generated synthetic output are not separately stated** (seek confirmation before redistributing a generated dataset). Large multi-dataset designs are compute-heavy (case-estimate paper used 50 datasets of ~30k claims/250k transactions; ~40 h to generate/process and ~450 h to tune/train). |
| **SynthETIC** (R package, v1.1.2, CRAN) | Public CRAN package, **GPL-3**, URL `github.com/agi-lab/SynthETIC`; published 2026-08-30 (current release); paper open source. | Built-in `test_claim_dataset`: **3,624 rows, 7 variables** (`claim_no`, `occurrence_period`, `occurrence_time`, `claim_size`, `notidel`, `setldel`, `no_payment`); `test_transaction_dataset`: **18,983 partial-payment rows, 12 variables** including payment time/period, payment size, inflated payment, inter-payment delay; optional covariates. Default: anonymous Auto Liability-like portfolio; module-by-module control. | Simulates occurrence, notification, closure, partial payment count/size/time and inflation; aggregatable to triangles. No case estimates. Like SPLICE, needs researcher-imposed valuation truncation for censoring; claims not yet notified at valuation are the IBNR part. | Generated-output licence not separately stated; no case-estimate history (use SPLICE); simulator parameters must be frozen and varied deliberately across scenarios to avoid scenario leakage. |
| **cascsim** (CAS Individual Claim Simulator, R package v0.4, CRAN) | Public CRAN package, **GPL-3**; GitHub `casact/cascsim` MPL-2.0; version 0.4 published 2020-01-13; repository last push 2022-11-09. | Built-in `claimdata`: **10,030 rows, 15 variables** from 2012–2016 simulated records: `ClaimID`, `LoB`, `Type`, `status`, `occurrenceDate`, `reportDate`, `incurredLoss`, `osRatio`, `settlementDate`, `Paid`, `totalLoss`, `Deductible`, `Limit`, `LAE`, `claimLiability`. Documentation describes simulation including open/reopened/IBNR/future claims and fitting distributions. | Sample is one **snapshot row per claim** (status, paid, incurred, settlement date), not a transaction-by-transaction payment history. Simulation functions can generate claim outcomes, but the sample schema is weaker for sequential payment/case-estimate modelling. | Old release (2020) and no built-in transaction-level payment history in the sample; useful as a secondary snapshot/aggregate claim-level check, not the first choice for development-history calibration. |
| **reserving-RNN Zenodo archive** (processed SPLICE/SynthETIC data) | Zenodo record **18005906**, DOI `10.5281/zenodo.18005906`, **open, CC-BY-4.0**; five zip files totalling roughly **5 GB**. GitHub `agi-lab/reserving-RNN` is GPL-3.0. | Dataset/code archive for the case-estimate/transactional paper; contains simulated SPLICE/SynthETIC datasets with payment and case-estimate histories (paper reports 50 complexity-5 datasets, ~30k claims and ~250k transactions each, plus simpler complexity-2 datasets). | Supports full transaction and case-estimate histories; generated with censoring/valuation splits as prepared in that paper; can be regenerated from SPLICE/SynthETIC. | Storage (~5 GB), preprocessing time and compute gate; licence is the clearest of the candidates; verifying exact file/schema contents requires downloading/extracting the archive (not done in this pass). |
| **Public real individual-claims development data** | **None identified in this pass.** The real datasets used by the papers above are proprietary or restricted: Bladt & Pittarello state their Danish insurer dataset is "not publicly available"; mCube's Allianz bodily-injury sample is a non-disclosed European insurer sample; Chaoubi et al.'s Canadian insurer data are proprietary; IPW uses a European insurer dataset; Richman & Wüthrich's small examples are not presented as public downloads. CAS `clrd`/Schedule P used in the frozen macro record are aggregate triangles, not claim-level histories. | — | — | A real-data study would need an insurer/academic partnership and data-use agreement; no such access exists in the repository or was sought here. The absence found is bounded by the sources searched, not a proof that no public real dataset exists. |

**Data-regime conclusion.** Three credible public synthetic routes exist: (i) CAS 2025 RFP files for
claim-level annual payment histories with ready-made censoring and open claims; (ii) SPLICE (and its
SynthETIC base) for generating matched payment-only and case-estimate histories with controlled
complexity; (iii) the Zenodo archive for a licensed, pre-processed SPLICE/SynthETIC benchmark.
The CAS files are the most directly usable for a first study but have the least clear licence and no
case estimates; SPLICE is the most complete schema but is a simulator requiring an explicit
censoring and compute design. **No public real claim-level dataset is available now.**

## 4. Design constraints and risks

1. **Right-censoring, open claims and run-off.** At a valuation date, an open claim has only its
   observed payment/case-estimate history; future payments, later revisions and settlement are
   hidden. Training on settled claims only creates selection bias toward quick/small claims (the RL
   paper raises exactly this); models must either use censored likelihood/masking, transaction-level
   targets, or explicitly model all open claims. Reported-but-not-settled (RBNS) and incurred-but-
   not-reported (IBNR) claims must be separated or handled by a declared aggregate component; claims
   reported after the valuation date are truth, never features. Zero-payment claims, closed-without-
   payment claims, reopenings and recoveries (where present) need explicit rules. The CAS files show
   large open-claim fractions and many open claims with payments; SynthETIC/SPLICE can produce zero
   and late claims; mCube/LSTM/RL papers show why censored, settled-only and reopened cases matter.
2. **Leakage from future development.** Every feature, case estimate, revision and report date must
   be no later than the valuation date. Claim-level splits by random claim ID leak settlement time
   and ultimate outcome; use temporal/rolling-origin or censored splits, shared folds and a
   printed/audited "as-of valuation" assertion. In simulation, freeze parameters, seeds and
   generation scripts; do not select training/test scenarios after seeing outcomes, and keep multiple
   independent simulated datasets rather than many correlated draws of one.
3. **Claim-cluster dependence.** Rows repeat per claim across years/transactions, multiple claimants
   can attach to one claim, and claims share accident-year and calendar shocks. Inference should
   cluster at the claim and at the accident/valuation-period level (multiway or block bootstrap as
   appropriate), with design effects reported; valuation dates are paired units, not independent
   observations. Aggregate reserve targets at one valuation date are a single portfolio sum and need
   multiple valuation dates/datasets or claim-level proper scores to estimate calibration.
4. **Zero, heavy-tailed and skewed payments.** Claim amounts and outstanding liabilities are
   zero-inflated and heavy-tailed; means are dominated by a few large claims (the frozen record's
   P2 already showed log1p severity extremes dominating means). Use log/robust summaries carefully
   (a log1p transform can distort the mean), consider GPD/POT tails or mixture severity (mCube,
   LSTM, Al-Mudafer), and never use percentage errors where truth can be zero without a declared
   rule. Report medians/trimmed and proper scores alongside means; keep tail diagnostics separate
   from centre accuracy.
5. **Temporal splits and comparator fairness.** Prefer rolling-origin/rolling-settlement validation:
   train on earlier accident/calendar periods, validate on later ones, reserve a final later period
   untouched; never random k-fold across time. Compare on the same portfolio, valuation dates,
   realised future and folds: aggregate triangle baselines (Chain Ladder, Mack, ODP bootstrap;
   Bornhuetter–Ferguson/CapeCod only if a premium/exposure input is defined — CAS files have
   `Exp_Cnt`, not premium, so a pure exposure-based BF is not directly available), classical
   micro-level baselines (IPW micro chain ladder, Aalen–Johansen, paid–incurred/case-estimate,
   simple claim-level GLM/tree, FNN/RNN/RL where affordable) and simple anchors (paid-to-date,
   latest case estimate used as a "model", per-exposure mean). Every baseline must be pinned or
   reproduces its own reference where possible.
6. **Metrics and calibration.** Report point accuracy at claim and aggregate levels (bias/MAE/
   RMSE/relative OCL, and a paired closer-than-baseline rate with a pre-declared noise floor), proper
   scores (CRPS and pinball at specified quantiles, interval score including width penalty), and
   distribution calibration (empirical coverage at 50/75/90/95/99, separate upper and lower tail-miss
   rates, PIT/rank histogram, median interval width and width relative to the point/benchmark).
   Cluster-bootstrap intervals; pre-state the noise floor and power. A coverage gain bought only by
   widening is not a result (the frozen P3/widening lesson).
7. **Compute and data-rights gates.** CAS files are modest (tens of thousands of claim-year rows per
   file; local CPU plausible); SynthETIC/SPLICE can generate small or large portfolios, and the
   case-estimate paper's 50-dataset design used about 450 hours of tuning/training, so compute must
   be costed before any run. No GPU, paid API, or tabular-foundation-model spend is authorised by
   this brief. No raw CAS data should be committed or published until licence/terms clearance; for
   simulators, commit generation scripts and seeds/fingerprints rather than large generated files
   where possible; pin package versions. Keep frozen macro evidence untouched.

## 5. Candidate pre-registered study shape

This section is a **menu of candidate protocols**, not a signed-off protocol. Bars, model scope,
owner and cost are placeholders for human decision. Every candidate must keep the frozen macro
study closed and must be pre-registered with a ticket following
[`docs/agents/research-workflow.md`](agents/research-workflow.md) before any outcome is scored.

### 5.1 Candidate Q1 — distribution calibration on public synthetic claim-level payment histories

- **Question.** On public synthetic claim-level payment histories with valuation-date censoring, can
  a claim-level model produce a predictive distribution of outstanding claim liability (OCL) that is
  calibrated at both claim and aggregate levels and competitive on proper scores against classical
  micro-level and aggregate triangle baselines?
- **Target definition (proposed).** At fixed valuation dates $v$ (e.g. calendar year ends in the
  CAS files), define each reported open claim's target as the sum of payments after $v$ until
  settlement (inflated or deflated currency fixed up front; primary likely deflated to remove
  inflation-index ambiguity). Define aggregate reserve as the sum over open reported claims in an
  accident-period/portfolio cell; define IBNR separately (reported after $v$ but accident year
  $\le v$) and either include it in a total-reserve secondary target or handle it with a declared
  baseline. Freeze a primary valuation date set and one primary currency definition before scoring.
- **Baselines (paired on identical units).** Aggregate Chain Ladder, Mack and ODP bootstrap on the
  induced triangle; classical micro-level IPW chain ladder and Aalen–Johansen (or a designated
  subset if implementation cost is high); a simple claim-level model (e.g. paid-to-date or latest
  case estimate as a model, plus a GLM/tree or FNN); and, if the study's subject is the foundation
  model, a TabPFN-3.5 claim-level arm on explicit as-of features. All baselines must run on the same
  claims, valuation dates and realised futures; the model representation (flattened claim rows vs
  transaction histories; how open claims are encoded) must be pre-specified and leakage-audited.
- **Metrics.** Primary: aggregate reserve distribution CRPS/pinball and empirical coverage at 90%
  and 95% with separate upper/lower tail misses; secondary: claim-level CRPS/pinball, PIT, interval
  width, point accuracy (relative OCL, MAE/RMSE, paired closer-than-baseline rate). Use
  claim/period block-bootstrap CIs.
- **Proposed bar and falsifier (illustrative placeholders; fix by power calculation).** Success
  requires 90% and 95% coverage within ±3 percentage points of nominal on held-out valuation
  dates/datasets under claim/period-cluster inference, each 95% tail miss no more than about 5%
  (nominal 2.5%), proper scores at least as good as the stronger classical comparator without a
  pre-declared width excess, and no aggregate mean-error blowup. Falsifier: 95% coverage ≤86% (or
  outside the pre-registered band), or proper scores worse than the comparator with no width
  advantage, or a one-sided 95% tail miss above the pre-declared cap, or mean/aggregate error
  exceeding the pre-declared guard — record **REFUTED / No-go** and do not re-tune. Do not use a
  coverage-only post-hoc widening as a success.
- **Data gate and unknowns.** Go only after (a) written confirmation of CAS RFP file terms or a
  decision to use SPLICE/SynthETIC (with generated-output terms confirmed); (b) a frozen data
  manifest with hashes and licensed storage; (c) a data-only schema/censoring audit and power count
  (valuation dates, open claims, claim clusters, payment zeros, tail size) completed without scoring
  an outcome; (d) owner sign-off. Unknowns: CAS licence/redistribution; whether CAS `_train` files
  are sufficient without test labels; exact usable number of independent valuation dates; compute
  for claim-level TabPFN fits versus classical baselines; whether a claim-level match to the frozen
  model's representation is meaningful.
- **Owner / cost placeholders.** Research lead: **TBD**; data steward/legal: **TBD**; protocol
  reviewer: **TBD**. Cost: **TBD** — local CPU for data audit and likely classical baselines; no
  GPU/API spend authorised; a costed estimate must be added before starting.

### 5.2 Candidate Q2 — case-estimate history versus payment-only history (conditional on SPLICE access)

- **Question.** Under the same temporal/censoring protocol, does adding case-estimate revision
  history to payment history improve claim-level and aggregate reserve distribution accuracy and
  calibration over payment-only histories?
- **Target and design (proposed).** Use SPLICE (and optionally the Zenodo CC-BY-4.0 archive) with
  matched complexity scenarios, generated with frozen seeds; compare payment-only versus
  payment-plus-case-estimate models (feed-forward/recurrent and, if in scope, a TabPFN arm) on the
  same generated datasets, valuation dates and realised futures; include case estimate itself as a
  naive model and classical chain-ladder/Mack/ODP as aggregate baselines.
- **Proposed bar and falsifier (illustrative placeholders).** Success: paired CRPS/pinball
  improvement over payment-only with cluster CI excluding zero, with classification of reserve
  distribution coverage/tail calibration not worse than payment-only; falsifier: paired improvement
  CI includes zero, or coverage/tail calibration degrades beyond the pre-declared margin. A
  point-only improvement does not satisfy a distributional success bar.
- **Data gate and unknowns.** Requires SPLICE code/terms and generated-output confirmation,
  compute/storage budget, and a decision on how many independent simulated datasets fit the budget;
  the Zenodo archive (~5 GB) license is clear (CC-BY-4.0) but download/preprocessing is untested
  here. Owner/cost: **TBD**. Unknown: achievable power per simulated dataset and whether heavy
  SPLICE preprocessing/model training is justified before Q1's data decision.

## 6. Go/no-go recommendation and exact next decisions

**Recommendation: conditional go to a human data-access and scope decision; no model-fit go yet.**
Credible public synthetic data are accessible now — CAS 2025 RFP claim-detail files, SynthETIC and
SPLICE — so the answer is **not** "no dataset exists". But **no public real individual-claims
development dataset was found**, CAS file licence/reuse terms are not explicit, SPLICE/SynthETIC
generated-output rights should be confirmed, and no owner, cost or pre-registered protocol is signed
off. The frozen macro cohort is not the place to run anything new.

**Exact decisions required before any further work:**

1. **Scope — synthetic-only or real-data?** Decide whether a methods benchmark on public simulated
   claim-level data is an acceptable extension. If a real insurer claim-level dataset is required,
   this is a **no-go** until a data-access partnership and data-use agreement exist.
2. **Data and licence sign-off.** A human owner/legal reviewer must confirm (i) whether the CAS RFP
   claim-detail files may be used, retained and used to publish derived results after the RFP (and
   whether any test/scoring files exist), or explicitly exclude them; (ii) whether SPLICE/SynthETIC
   generated outputs may be used and redistributed for the study; (iii) storage/hashing of any
   licensed data. Do not commit raw files before this decision.
3. **Owner and budget.** Assign a research lead, data steward/legal sign-off and protocol reviewer;
   set a local-CPU budget and confirm **no GPU/API/paid spend** is authorised until a separate
   decision. If Q2 or TabPFN claim-level training is wanted, cost it explicitly first.
4. **Protocol and model scope.** Choose Q1 (primary), Q2 (conditional), or neither; decide whether
   TabPFN-3.5 is a named arm and how claim histories/censoring are represented; freeze target,
   currency/deflating rule, valuation dates/datasets, baselines, metrics, cluster bootstrap and
   bar/falsifier in a new pre-registration after the data audit. If the bar cannot be powered, record
   **UNTESTED** rather than running an underpowered test.
5. **Data audit ticket.** Only if decisions 1–4 are affirmative: run a read-only schema/censoring/
   power audit (claim counts, open claims, payment zeros, tail sizes, valuation dates, claim/period
   clusters), produce a manifest with hashes, and then open the pre-registration and a separate
   compute ticket.

**If any of decisions 1–3 is unresolved: the extension is on hold / no-go.** The frozen negative
record remains the project's deliverable.

## 7. Verification record, search limits and provenance

- **Read at source (17 December 2026):** arXiv API metadata and HTML full text for `2602.15385`,
  `2603.11660`, `2307.10808`, `2311.07384`, `2212.00101`, `2201.13267`, `2601.07637`, `2601.05274`,
  `2008.05693`, `2109.04058`; Crossref metadata for all listed DOIs; CRAN package pages and source
  tarballs for SynthETIC 1.1.2, SPLICE 1.1.2 and cascsim 0.4; Zenodo API record 18005906; GitHub API
  metadata for `agi-lab/reserving-RNN` and `casact/cascsim`; the CAS RFP page and its linked data
  dictionary, background, addendum and five data files (downloaded to a temporary directory only for
  schema/dimension inspection).
- **Local repository assets read:** `AGENTS.md`, `README.md`, `docs/handoff-brief.md`,
  `docs/paper/negative-measurement-study.md`, `docs/positioning-brief.md`, `docs/readiness.md`,
  `results/prior-art/FINDINGS.md`, `results/conditions/FINDINGS.md`, `references.bib`; earlier notes
  in the read-only deer-flow briefs context (`07`, `09`, `14`) for orientation only.
- **Not done:** no model fit, no experiment, no GPU/API call, no external contact, no change to
  frozen paper/evidence/code; no raw external data committed. No claim in this brief relies on a
  source without a persistent identifier; the CAS RFP materials are recorded as a data-access
  source and in the non-evidence list in §2.3.
- **Limits.** This is a bounded collation, not a systematic review. Metadata/abstract-only entries
  are labelled as such in §2.1; real data availability is bounded by the sources searched; the CAS
  files' scenario meanings and licence terms are not stated on the public page and remain unknown
  pending human confirmation. Counts from the CAS files are direct read-only inspection results
  from this pass, not committed evidence or fitted results.

---

## Outcome update — 18 December 2026

The Q1 pilot was executed and recorded as **REFUTED / No-go**; the individual-claims attempt is closed. See [`preregistration-individual-claims-q1.md`](preregistration-individual-claims-q1.md) §11, the run record [`../results/runs/20261218-014211_individual-claims-q1/`](../results/runs/20261218-014211_individual-claims-q1/), and the two-regime note [`two-regime-negative-record.md`](two-regime-negative-record.md). Q2 (SPLICE case estimates) was not run.
