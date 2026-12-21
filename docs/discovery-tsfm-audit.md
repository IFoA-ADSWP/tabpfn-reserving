# Discovery TSFM audit — time-series foundation models for GI loss reserving

**Status:** current discovery note, 21 December 2026, branch `research/tsfm-audit` based on `main`
commit `1127c20`. This is research-only scoping: **no model was fitted, no GPU or paid API was used, no
spend was incurred, no raw data were committed, and no frozen file or recorded result was changed.** It
is not a pre-registration and does not reopen any closed route.

## 1. Executive bottom line

**No credible time-series-foundation-model (TSFM) lever was found for GI loss reserving at our data
regimes. No future pre-registered TSFM test is justified on the existing public `clrd` data or on the
closed individual-claims Q1 synthetic file, and no GPU or API spend is recommended.**

The reasons are structural, not a claim that TSFMs can never help reserving:

1. **Sequence-length mismatch.** Our annual triangles have 6–10 observed development periods per
   accident year and 6–33 training rows per fit (median 25; frozen 464 units in 257 CAS `clrd`
   triangles; [`handoff-brief.md`](handoff-brief.md), [`two-regime-negative-record.md`](two-regime-negative-record.md)).
   The TSFM families verified here are pretrained on long, mostly high-frequency series with contexts
   of 512–32,768 steps and patch sizes of 16–64. A 10-point annual development path is shorter than
   one patch in several families and is far outside the length distribution on which these models
   were pretrained. Zero-shot behaviour on such short series is untested for reserving.
2. **No empirical TSFM reserving evidence was found.** A bounded primary-source search (arXiv, OpenAlex,
   Crossref, Hugging Face, GitHub, web) found **no study measuring a TSFM on loss triangles, loss
   development, IBNR, Chain Ladder, Mack, ODP, Bornhuetter–Ferguson, CapeCod or claim-level reserving**.
   The only insurance-specific primary source is a review that *proposes* time-series foundation models
   for payment-flow forecasting and claim sequences without empirical reserving results
   (`blierwong2026foundation`, arXiv:2609.14576).
3. **The closest tested mechanism is already negative.** The earlier read-only discovery work closed the
   raw TabPFN replacement and all seven macro repair routes, closed the Q1 individual-claims pilot
   (REFUTED / No-go), and then closed the TabPFN factor-prior route on the mandatory sign-unfiltered
   panel (1,742 units / 627 triangles): the TFM factor prior was worse than strict metadata credibility
   on both primary endpoints and indistinguishable from its permutation control. A TSFM would be a
   different architecture over the same refuted mechanism and the same 6–10-point series; no primary
   source suggests it clears that bar.
4. **TSFM failure modes line up badly with reserving.** Primary 2026 evidence documents zero-shot blind
   spots on simple trends and leading indicators (`ghoroghchian2026foundations`), associational rather
   than interventional use of covariates (`bai2026associations`), poor transfer to low-signal domains
   (`upadhyay2026index`), no advantage over simple benchmarks on intermittent demand and long horizons
   (`ebrahim2026foundation`), and three-orders-of-magnitude cost differences when accuracy ties
   (`kohyarnejadfard2026cost`). Most TSFM quantile heads stop at 0.9 or 0.99, while our failure is a
   one-sided upper-tail miss (13.8% above the 95% bound against nominal 2.5%) and a per-depth
   extrapolation bias (+3.2% per step, se 0.36%). None of these is repaired by a longer-context
   general forecaster.
5. **Hard baselines remain hard.** On the sign-unfiltered panel, 1,151/1,742 (66.1%) realised futures
   are negative; on the frozen 464, Chain Ladder's point is non-positive on 223/464 (48.1%) and a
   constant zero reserve beats Chain Ladder on 61.0% of units. Strict metadata credibility shows partial
   point signal (broad-panel closer-than-CL 60.1%, triangle-cluster CI 57.3–62.6%) but still has mean
   error far worse than zero reserve. Any TSFM claim must beat zero reserve and strict credibility, not
   just Chain Ladder, and must be evaluated on the sign-unfiltered panel alongside the frozen 464.

**Recommendation:** keep the frozen negative record and all closed routes closed. Do not fit a TSFM, buy
GPU time, call a paid TSFM API, or open a pre-registration on the existing public data. Reopen only under
the conditions in §6: a DOI/arXiv-resolvable primary source showing near-nominal coverage on loss
triangles at roughly 6–50 rows with a mechanism not in the closed list, **or** new data rights and an
owned dataset enabling a genuinely new regime (real claim-level event sequences with case estimates and
covariates, or longer monthly/quarterly triangles with as-of macro covariates), after a zero-cost Stage 0
classical gate passes and a new pre-registration is signed off.

## 2. Scope, frozen context and search method

### 2.1 What is frozen and closed

The constraints read from [`handoff-brief.md`](handoff-brief.md),
[`two-regime-negative-record.md`](two-regime-negative-record.md), [`positioning-brief.md`](positioning-brief.md),
[`readiness.md`](readiness.md) and the earlier read-only discovery notes are:

- **Macro regime:** 464 paired backtests from 257 real CAS `clrd` triangles, `IncurLoss`, horizons 1–3,
  6–33 training rows per fit (median 25); TabPFN-3.5 (`tabpfn==9.0.0`, default local open-weights
  configuration). Closer than Chain Ladder on 38.8% (cluster 95% CI 34.1–43.4); median absolute error
  162.6% vs Chain Ladder 121.3%; coverage 39.2/59.9/78.0/84.7% at nominal 50/75/90/95%; 13.8% of truths
  above the model's 95% upper bound against 2.5% nominal, 1.5% below; depth bias +3.2% per step
  (se 0.36%) where extrapolating. Mack and ODP also under-cover (74.6/79.3% and 87.1/90.9% at 90/95).
- **Individual-claims Q1 regime:** public synthetic CAS 2025 RFP file 5, 17,712 test claim-valuation rows
  from 11,769 claims, six rolling-origin folds; **REFUTED / No-go** (10 of 24 pre-registered checks
  passed; aggregate `(valuation, accident-year)` cell distribution failed every bar). The file has no
  case estimates and no claim covariates beyond accident year, report lag and exposure.
- **Closed routes:** R1 exposure-anchored BF/CapeCod level; R2 bounded-support target; R3 threshold-ladder
  distribution; P2 paid-increment hurdle; P3 ordered/cluster-blocked conformal; E2b fleet-as-context;
  #23 embedding detector; configuration cells (#22); paid-vs-incurred column; widening placebo; row
  expansion (#25); speed; TabICL transfer; Q1. Do not re-tune these.
- **Mandatory future evaluation panel:** the sign-unfiltered broad panel (1,742 units / 627 triangles;
  591 positive and 1,151 negative realised futures) alongside the frozen 464. On the broad panel, zero
  reserve beats Chain Ladder on median/mean error; strict credibility is the partial point baseline; the
  interval-scale route was closed for lack of a level-consistent pass.
- **Earlier discovery findings used as inputs (read-only, not committed on this branch):** the
  mechanism scan (pooling/credibility, calendar/inflation, residual/pattern priors, TFM adaptation);
  the feasibility audit (639 usable `clrd` triangles, 413 size 10; no macro covariates; whole-triangle
  cross-fitting possible; paired closer-than-CL MDE about 6.6pp and noise floor 2.3pp on 464 units);
  the error atlas (CL≤0 regime carries 55.2% of summed relative error; feature associations flip sign
  between positive and negative futures); the unfiltered baseline gate (interval-scale route closed;
  metadata credibility partial); credibility Stage 0 (strict credibility passes point signal with
  mean-error caveat); and TFM-prior Stage 1 (TabPFN factor prior REFUTED / No-go on the sign-unfiltered
  panel). This note does not overturn or re-run any of them.

### 2.2 Search record, status labels and limits

**Bounded search, 21 December 2026.** Free sources only: arXiv abstract/HTML pages and arXiv API,
OpenAlex, Crossref (metadata lookups were rate-limited by HTTP 429; identifiers were resolved through
OpenAlex where Crossref was unavailable), Hugging Face model API and model cards, GitHub API and READMEs,
and web search for vendor primary pages. No paid API or model inference was used.

**Read-level labels used in the tables:**

- **full text** — arXiv HTML/PDF full text read at source;
- **abstract only** — identifier and abstract read at source, full text not read;
- **vendor primary** — official vendor blog/model card/README read at source; no peer-reviewed paper or
  DOI/arXiv identifier found in this bounded search (such items are recorded in this note but not added
  to `references.bib`, which follows the repository's identifier rule);
- **verified** — identifier resolves and the stated claim was read at the primary source;
- **unverified** — identifier/vendor mention exists but the primary claim was not reached;
- **corrected** — a claim needed narrowing to stay inside its source. No final source claim in this pass
  required `corrected`; vendor claims are labelled vendor-reported rather than corrected.

**What was searched.** arXiv abstract/HTML lookups for the model families and 2026 evaluation papers
listed in §3; arXiv API title searches for `Chronos-2`, `TimesFM`, `Moirai`, `TimeGPT`, `Timer-XL`,
`TiRex`, `Toto`, `Timer 3.0` and `time series foundation model`; OpenAlex bibliographic searches for
`loss reserving foundation model`, `claims reserving foundation model`, `loss reserving time series
foundation model`, `insurance claims reserving transformer time series`, `IBNR foundation model`,
`Chronos loss reserving`, `TimesFM insurance claims`, `time series foundation model actuarial reserving`;
Hugging Face/GitHub metadata for licences and weights; web searches for vendor primary pages and for
insurance-reserving TSFM evidence. Crossref bibliographic queries for reserving/TSFM combinations were
attempted but rate-limited; the OpenAlex and web searches returned no reserving-TSFM study. arXiv API
and Crossref rate limits (HTTP 429) were hit during the pass; the affected lookups were completed via
arXiv abstract/HTML pages, OpenAlex or model cards where reachable, and gaps are recorded in §7.

**Limits.** This is a bounded discovery audit, not a systematic review. No unpublished, non-indexed or
proprietary insurer evaluation can be ruled out; absence from this search is not proof of absence.
Vendor-reported benchmark ranks and costs were not independently reproduced. No model was fitted.

## 3. Verified TSFM sources

### 3.1 Core and current families

The table records, for each verified source: identifier and read level; licence/weights; training
data/scale; context/sequence-length capability; univariate vs multivariate and covariate/exogenous
support; output form; zero/negative-value handling; computation/inference notes; and whether any
insurance-reserving/loss-development evidence was found. **Insurance evidence is "none found" for every
row**; the separate paragraph after the table records the only insurance-specific source found.

| Family / version (primary source; status) | Licence / weights | Training data / scale | Context / sequence length | Uni / multi / covariates | Output form | Zero / negative handling | Cost / inference notes | Insurance / reserving evidence |
|---|---|---|---|---|---|---|---|---|
| **Chronos** — Ansari et al. (2024), arXiv [`2403.07815`](https://arxiv.org/abs/2403.07815)v3; **full text, verified** | Apache-2.0 weights and code (HF `amazon/chronos-t5-base`; GitHub `amazon-science/chronos-forecasting`) | Large collection of public time series plus Gaussian-process synthetic data (KernelSynth); T5 sizes 20M–710M | Context 512; prediction length 64; point-wise tokenisation | Univariate; no native exogenous covariates | Probabilistic by sampling token trajectories (quantiles from samples) | Mean scaling explicitly preserves zero values; signed values admissible; no non-negativity constraint documented | Autoregressive sampling; larger models slow (paper notes inference speed limitation); Chronos-Bolt variant is vendor-reported up to 250× faster and 20× more memory-efficient | None found |
| **Chronos-Bolt** — model card/GitHub only; **vendor primary, no separate paper found** | Apache-2.0 (HF `amazon/chronos-bolt-base`) | Vendor card: trained on nearly 100B observations (public + synthetic); 9M–205M | Context 2048; max prediction 64; patch-based direct multi-step | Univariate; no native covariates (external regressors only via wrapper) | Direct multi-step quantile forecasts | Not documented; signed input not excluded | Vendor: up to 250× faster / 20× less memory than original Chronos of same size | None found |
| **Chronos-2** — Ansari et al. (2025), arXiv [`2510.15821`](https://arxiv.org/abs/2510.15821)v1; extended arXiv [`2610.41956`](https://arxiv.org/abs/2610.41956)v1; **full text, verified** | Apache-2.0 (HF `amazon/chronos-2`; `autogluon/chronos-2`) | Public corpus (Chronos/GIFT-Eval subsets) plus large-scale synthetic multivariate data; 120M base and 28M small | Max context 8192 (pretrained 2048, post-trained 8192); max prediction 1024; patch-based | Univariate, multivariate and covariate-informed (past-only and known-future, real and categorical); group attention across series/covariates | Direct multi-step quantile forecasts; 21 quantiles 0.01–0.99 | Robust scaling; missing values handled (NaN/zeros); no non-negativity constraint documented; quantile head unconstrained | 300 series/s on one A10G GPU at context 2048/prediction 64; CPU inference feasible; extended paper: 100 series in under 1 s on a mid-range GPU | None found |
| **Chronos-3** — Amazon Science blog and HF model card, released December 2026 (HF card updated 6 Dec 2026); **vendor primary, no arXiv/DOI found** | Apache-2.0; five sizes 25M–1.5B (tiny/mini/small/base/large) | Public corpora (Chronos datasets, GIFT-Eval pretrain, BOOM, FreshRetailNet-50K, quito-corpus) plus synthetic text-event data | Max context 32,768; direct quantile output | Uni/multi/covariate-informed; optional natural-language steering via frozen Qwen3-Embedding-0.6B plus LLM translator; aggregate sum/max/min forecasts | 103 quantiles 0.001–0.999; point/aggregate forecasts | Not documented; signed values not excluded | Vendor: tiny runs on CPU, base/large require GPU; press coverage of the vendor launch reports <10 s per text-steered forecast and about $27 per 1,000 forecasts including a Bedrock translator (vendor-reported, not independently verified) | None found |
| **TimesFM** — Das et al. (2024), arXiv [`2310.10688`](https://arxiv.org/abs/2310.10688)v4; **full text, verified** | Code Apache-2.0; weights 1.0/2.0/2.5 Apache-2.0; **3.0 weights non-commercial** (TimesFM Non-Commercial License v1.0; commercial via Google Cloud/BigQuery) | Paper: O(100B) timepoints, 200M; 2.5 card: GIFT-Eval pretrain, Wikimedia pageviews, Google Trends, synthetic/augmented, 200M; 3.0: 330M, vendor reports >1T timepoints | 1.0: context 512; 2.5: up to 16k context, optional 30M quantile head up to 1k horizon; 3.0: 15,360 context, 9 deciles 0.1–0.9, non-autoregressive single pass | 1.0 univariate; 2.5 univariate with XReg covariates (added Oct 2025); 3.0 natively multivariate with past-only and past-future covariates | 1.0 point (quantile heads mentioned as possible); 2.5 point + 10 quantiles; 3.0 point/median + 9 deciles | 2.5 exposes `infer_is_positive=True` option (can enforce positive output); 3.0 sign handling not documented; no general signed-series claim | 3.0 vendor README: 666 series/s on Apple M4 Max at batch 32/context 512; BigQuery managed route; CPU/GPU local | None found |
| **Moirai** — Woo et al. (2024), arXiv [`2402.02592`](https://arxiv.org/abs/2402.02592)v2; **full text, verified** | Code Apache-2.0; **weights CC-BY-NC-4.0** (HF `Salesforce/moirai-*`) | LOTSA: over 27B observations across nine domains; 14M/91M/311M | Context up to about 5,000 (standard evaluation context 1,000); patch-based any-variate attention | Multivariate (any number of variates) and covariates over context+horizon | Mixture distribution (Student-t, log-normal, negative binomial, low-variance normal); sampling/quantiles | Mixture includes positive-support components (log-normal, negative binomial) and unbounded components (Student-t/normal); paper explicitly criticises intervals that can be negative on positive series; no hard constraint | Paper has computation-cost analysis; larger than Moirai 2.0 | None found |
| **Moirai-MoE** — Liu et al. (2024), arXiv [`2410.10469`](https://arxiv.org/abs/2410.10469)v1; **abstract only, verified identifier** | Weights CC-BY-NC-4.0 (HF `Salesforce/moirai-moe-1.0-R-base`) | Sparse mixture-of-experts variant; 39 datasets in evaluation (abstract) | Not verified beyond abstract | Multivariate/covariate capability not verified beyond abstract | Distributional (Moirai family) — not verified in full text | Not verified | Not verified | None found |
| **Moirai 2.0** — Liu et al. (2025), arXiv [`2511.11698`](https://arxiv.org/abs/2511.11698)v3; **full text, verified** | Code; **weights CC-BY-NC-4.0** (HF `Salesforce/moirai-2.0-R-small`) | 36M series, about 295B observations (GIFT-Eval pretrain/train, Chronos mixup, KernelSynth, internal Salesforce telemetry); 11.4M/87.1M/305M | Released small checkpoint config `max_seq_len=512`, patch 16, multi-token prediction; paper reports KV-cache speedups at longer contexts but the public small checkpoint is a 512-context model | Univariate; multivariate treated as independent univariate series; no cross-variate or exogenous covariates | Quantile forecasts (config levels 0.1–0.9) | No sign constraint documented; missing-value indicator added | Vendor/paper: twice as fast and 30× smaller than Moirai 1.0-Large; performance declines at longer horizons | None found |
| **TimeGPT-1** — Garza et al. (2023), arXiv [`2310.03589`](https://arxiv.org/abs/2310.03589)v3; **full text, verified** | **Proprietary API only**; no open weights found; paid service | Vendor claims over 100B data points across domains; data and architecture details not public | Context length not disclosed in paper | Target plus exogenous covariates over context+horizon (paper formulation) | Point forecast plus conformal prediction intervals | Paper does not document sign handling; Moirai paper quotes Nixtla creators acknowledging intervals can suggest negative values on positive series | API-only; paid; no local evaluation without spend; TimeGPT-2.1 vendor docs exist but no primary paper found (unverified) | None found |
| **Lag-Llama** — Rasul et al. (2023), arXiv [`2310.08278`](https://arxiv.org/abs/2310.08278)v3; **full text, verified** | Apache-2.0 (HF `time-series-foundation-models/Lag-Llama`; GitHub) | 27-dataset corpus across domains; comparison tables report about 200M parameters; context 32 consecutive plus lag features (search over 32–1024; requires context at least the maximum lag) | Univariate; lags/time features, no exogenous covariate conditioning | Probabilistic Student-t distribution head (sampled) | Student-t unbounded; no non-negativity constraint documented; zero values not specially documented | Autoregressive sampling (100 samples in evaluation); slower than Chronos-Bolt/TTM in comparisons | None found |
| **TinyTimeMixers (TTM) / Granite TTM** — Ekambaram et al. (2024), arXiv [`2401.03955`](https://arxiv.org/abs/2401.03955)v8; **full text, verified**; Granite-TTM-R3 card **vendor primary** | Paper licence CC-BY-NC-ND 4.0; enterprise Granite weights Apache-2.0 (`ibm-granite/granite-timeseries-ttm-r2`, `-r3`); research weights CC-BY-NC-SA-4.0 (`ibm/ttm-research-r2`) | Public time series; paper ~1B samples, variants 1M/4M/5M; r2 card ~700M samples, r2.1 ~1B; r3 card MoE 1–35M (Lite 1–18M) | Paper variants context 512/1024/1536; r2 card minutely-to-hourly (r2.1 daily/weekly); r3 card does not state context length | Zero-shot univariate channels; multivariate channel correlations and exogenous/control variables during fine-tuning (r3 card also advertises multivariate/exogenous) | Paper: point forecast (MSE) only; r3 card adds multi-quantile probabilistic head | No sign constraint documented; zero/negative handling not documented | CPU-friendly; r3 card vendor: ~7,500 samples/s GPU and ~180 samples/s CPU (Lite ~18,000/~800); strong cost profile | None found |
| **Sundial** — Liu et al. (2025), arXiv [`2502.00816`](https://arxiv.org/abs/2502.00816)v4; **full text, verified** | Paper licence CC-BY-NC-ND 4.0; HF model card `thuml/sundial-base-128m` declares Apache-2.0 (checked 21 Dec 2026); GitHub code Apache-2.0 | TimeBench, about 1T time points (mostly real plus synthetic); family includes 32M/128M (released base 128M) | Max context 2,880; patch 16; autoregressive patch generation | Univariate; no explicit covariate/multivariate support (paper limitation) | Generative flow-matching samples; point/quantiles/any statistic from samples | Continuous-valued flow matching; no non-negativity constraint documented; normalisation per variable | Vendor/card: zero-shot predictions within milliseconds; 50 sampling steps in base config; HF card calls it "Sundial (Timer 3.0)" | None found |
| **Timer** — Liu et al. (2024), arXiv [`2402.02368`](https://arxiv.org/abs/2402.02368)v3; **full text, verified**; HF `thuml/timer-base-84m` card | Apache-2.0 (HF `thuml/timer-base-84m`) | Paper: UTSD up to 1B time points, variants 3M–67M; HF card: released base 84M, 260B time points, univariate | Paper context up to 1,440; HF card context up to 2,880; patch 96 | Univariate; no covariates | Point forecast (generative next-token point output); paper notes probabilistic/long-context as future work | No sign constraint documented | 84M; CPU/GPU; HF card says univariate point forecasting | None found |
| **Timer-XL** — Liu et al. (2024), arXiv [`2410.04803`](https://arxiv.org/abs/2410.04803)v4; **full text, verified** | Code/weights listed in paper; `thuml/timer-base-84m` card links the family; Timer-XL checkpoint not independently verified (HF metadata 401) | Long-context extension of Timer; pre-training context increased 1,440→2,880 | Context up to 2,880; decoder-only long-context | Multivariate and covariate-informed (endogenous/exogenous) | Point forecast | No sign constraint documented | 84M class; long-context attention; paper reports efficiency analysis | None found |
| **Timer-S1** — Liu et al. (2026), arXiv [`2603.04791`](https://arxiv.org/abs/2603.04791)v1; **full text, verified** | Apache-2.0 (HF `bytedance-research/Timer-S1`) | 8.3B total / 0.75B activated MoE; TimeBench 1T time points | Context 11.5K; serial-token prediction; long-context post-training | Univariate; **no native exogenous covariates** (paper limitation) | Quantile forecasts (0.1–0.9) | No sign constraint documented | MoE activates 0.75B per token; designed to avoid rolling inference and error accumulation | None found |
| **Time-MoE** — Shi et al. (2024), arXiv [`2409.16040`](https://arxiv.org/abs/2409.16040)v4; **full text, verified** | Apache-2.0 (HF `Maple728/TimeMoE-50M`, `-200M`; 2B variant not verified) | Time-300B: 300B points, 9 domains; family up to 2.4B parameters | Max context 4,096 (evaluation context 512); flexible horizons | Univariate; no covariates | Point forecast (MSE); no probabilistic head in paper | No sign constraint documented | Sparse MoE; paper reports about 39% inference-cost reduction vs dense | None found |
| **MOMENT** — Goswami et al. (2024), arXiv [`2402.03885`](https://arxiv.org/abs/2402.03885)v3; **full text, verified** | MIT (HF `AutonLab/MOMENT-1-large`; GitHub) | Time-series Pile: 1.13B+ observations; 40M/125M/385M | Fixed context 512; patch-based encoder; forecasting via linear head | Univariate, channels treated independently; no native covariates | Point forecast via fine-tuned/linear-probed head; also reconstruction/imputation/classification/anomaly detection; no native probabilistic forecasting | No sign constraint documented; left-pads shorter series with zeros | Fine-tuning/linear probing; encoder; paper reports single-A6000 training per variant | None found |
| **Toto** — Cohen et al. (2025), arXiv [`2505.14766`](https://arxiv.org/abs/2505.14766)v1; **full text, verified** | Apache-2.0 (HF `Datadog/Toto-Open-Base-1.0`; GitHub) | 151M; mixture of observability data, open datasets and synthetic data; 4–10× larger corpus than leading TSFMs (paper) | Native context 4,096; patch 64 | Multivariate variates; no separate past/future exogenous covariate API documented in the primary report | Probabilistic Student-t mixture; samples | Student-t mixture unbounded; causal patch-based instance normalisation; no non-negativity constraint documented | 151M; decoder-only; BOOM observability benchmark introduced | None found |
| **Toto 2.0** — Khwaja et al. (2026), arXiv [`2605.20119`](https://arxiv.org/abs/2605.20119)v1; **full text, verified** | Apache-2.0; five open-weights sizes 4M/22M/313M/1B/2.5B | No public forecasting data in pretraining: Datadog internal observability metrics plus synthetic data; public data only in fine-tuning (45% of mix) | Context 2,048 on BOOM and 4,096 on GIFT-Eval; contiguous patch masking single-pass | Multivariate; exogenous covariate conditioning not documented in the report | Quantile head, 9 quantiles 0.1–0.9; point from median | Robust `arcsinh` input scaling explicitly preserves sign information near zero; output quantiles clamped to observed context min/max extended by 10⁴× anchor scale; no non-negativity constraint | 22M matches Toto 1.0 quality with 7× fewer parameters; faster long-horizon inference (paper) | None found |
| **TiRex** — Auer et al. (2025), arXiv [`2505.23719`](https://arxiv.org/abs/2505.23719)v1; **full text, verified** | NX-AI community licence (HF `NX-AI/TiRex`, `license: other`); GitHub NOASSERTION | 35M parameters; xLSTM; public corpus (Chronos data, synthetic GP, augmentations) | Context 2,048; patch 32; multi-patch inference | Univariate; no multivariate/covariate support (paper limitation) | Quantile predictions | No sign constraint documented | 35M; recurrent xLSTM; paper reports inference-speed/memory comparisons; not relied on here | None found |
| **TiRex-2** — Podest et al. (2026), arXiv [`2607.01204`](https://arxiv.org/abs/2607.01204)v2; **full text, verified** | Apache-2.0 (HF `NX-AI/TiRex-2`) | 38.4M active in univariate mode plus 44.1M in multivariate mode; pretrained on Chronos corpus (~30M series), synthetic GP (~15M), and synthetic multivariate coupling | Post-trained context 8,192, prediction horizon 512, patch 32; streaming constant per-patch cost; 99 quantile levels | Multivariate targets with past and future-known covariates; asymmetric group-attention variate mixer; target strictly causal | Quantile forecasts (99 levels) | `arcsinh` scaling preserves sign; binary-aware bypass for sparse binary covariates; output clamp on sinh argument ±20; no non-negativity constraint | Recurrent state allows streaming updates at constant computation/memory per patch; 38.4M active is small | None found |
| **TabPFN-TS** — Hoo et al. (2025), arXiv [`2501.02945`](https://arxiv.org/abs/2501.02945)v5; **full text, verified**; README v1.3.0 | Code Apache-2.0 (GitHub `PriorLabs/tabpfn-time-series`); TabPFN backbone weights via Prior Labs licence | TabPFN-v2 11M; pretrained on synthetic tabular data, **no time-series-specific pretraining**; v1.3.0 defaults to TabPFN-3.5 (same backbone family as the frozen model) | Forecasting as tabular regression: one row per time step with running index, calendar and seasonal features; context limited by TabPFN's tabular context; predicts full horizon in one non-autoregressive pass | Univariate target history plus known-future covariates; past-only dynamic and static covariates dropped in README; multivariate targets decomposed into independent univariate forecasts | Point plus probabilistic via TabPFN bar distribution (quantiles from discretised density) | No sign constraint documented; no explicit zero/negative handling | 11M backbone; single forward pass; paper lists extrapolation beyond conditioning range and inference time as limitations; CPU/GPU | None found |
| **Timestral** — Mistral AI, 15 Oct 2026, official news page and HF weights; **vendor primary, no arXiv/DOI technical report found** | Modified MIT; HF `mistralai/Timestral-5M/28M/123M/209M`; vendor reports an inference code repository (code licence not independently verified) | Synthetic-first two-stage training: large-scale synthetic pretraining at context 8,192, then mixed real/synthetic post-training at 4× context; majority synthetic (vendor) | Context 32,768; patch-based transformer with covariate-aware attention; 21 quantiles | Multivariate targets plus past-only and known-future covariates; targets causal, information flows covariates→targets | Probabilistic forecasts, 21 quantiles | No sign constraint documented | Vendor: CPU inference, 10 ms (5M) to 140 ms (209M) for one-day-ahead from three weeks of 15-minute data on 8 threads; on-prem/VPC/air-gapped | None found |
| **Saturn** — Maggioni et al. (2026), arXiv [`2612.23735`](https://arxiv.org/abs/2612.23735)v2; **full text, verified** | CC-BY-NC-SA 4.0 (paper); code `Forgis-Labs/Saturn` | Synthetic data only; 1M–20M parameters; state-representation/encoder for physical systems | Not a general-purpose long-horizon forecaster; representation/state objective | Multi-channel sensor windows; not a reserving forecaster | Representation/state; downstream readout; not a standard probabilistic forecast API | Not applicable | Small (1–20M); paper reports lower compute than Chronos-2/Timestral-209M on CAFE | None found |

**Vendor-only sources not added to `references.bib`.** Chronos-3 (Amazon Science blog and HF model card,
no arXiv/DOI found), TimesFM 2.5/3.0 vendor cards/README and Google Research blog (the TimesFM paper
covers 1.0; 3.0 has no peer-reviewed paper found, consistent with the statement in
`ebrahim2026foundation`), Timestral (Mistral news page; technical report not found), Granite-TTM-R3
(HF model card), and Chronos-Bolt (HF model card/GitHub; no separate paper found). These are recorded
as vendor primary sources and labelled as such; vendor benchmark/cost claims were not independently
reproduced.

**Insurance-reserving evidence.** No primary-source empirical study of a TSFM for loss reserving, loss
development, IBNR, Chain Ladder, Mack, ODP, Bornhuetter–Ferguson, CapeCod or claim-level reserving was
found in the bounded search. The only insurance-specific primary source found is
`blierwong2026foundation` (arXiv:2609.14576v1, full text read), a review that describes time-series
foundation models including Chronos and TimesFM, notes that forecasts of future claim payments could
help estimate reserves for reported claims, and discusses TimesFM-3 with claim counts/payment flows and
exposure/calendar covariates as a *potential* use. It reports no empirical reserving evaluation, no
coverage test, and no reserving benchmark. The earlier positioning brief already recorded that TabPFN
insurance pricing is negative (`deprez2026tabpfn`, arXiv:2605.22892) and names reserving untested; this
TSFM pass found no study filling that gap.

### 3.2 2026 evaluation and failure-mode sources

These sources were read to test whether any 2026 TSFM result changes the reserving picture. All were
read at source; read level is noted.

| Source (identifier; status) | What it establishes at source | Bearing on reserving |
|---|---|---|
| `ghoroghchian2026foundations` — arXiv [`2610.02058`](https://arxiv.org/abs/2610.02058)v1; **full text, verified** | SimpleTimeBench diagnostic: prominent multivariate TSFMs (Chronos-2, Moirai, Toto) frequently produce suboptimal zero-shot forecasts on monotonic trends, periodic signals and leading-indicator covariates; fine-tuning Chronos-2 improves one task but degrades others; failures persist in real sensor data where leading indicators are underused | Warns against assuming a TSFM will capture age-to-age trend/extrapolation or a leading calendar/inflation covariate at 6–10 points |
| `bai2026associations` — arXiv [`2610.31869`](https://arxiv.org/abs/2610.31869)v1; **full text, verified** | Preregistered causal audit: covariate-aware TSFMs (Chronos-2, TiRex-2, TabPFN-TS, TimesFM-2.5) answer associational rather than interventional queries; on confounded observational context they track the confounding-gap line; representation probes contain the true effect but forecasts ignore it; interventional post-training can reduce the gap | A TSFM conditioned on calendar/inflation covariates does not thereby provide a causal calendar-effect prior; supports classical prior tests and leakage/as-of controls |
| `upadhyay2026index` — arXiv [`2611.12141`](https://arxiv.org/abs/2611.12141)v1; **abstract only, verified identifier** | Preregistered evaluation on E-mini Nasdaq-100 and S&P 500 futures: five zero-shot models (Chronos-Bolt, Chronos-2, TimesFM 2.5, Moirai 2.0, TiRex) plus Kronos; on a blind set, 0 of 160 model-representation-horizon-market cells beat no-change; later retrospective hold-out 0 of 120; benchmark success does not carry to low-signal domains | Directly analogous to our low-signal, hard-to-beat baseline regime (zero reserve / Chain Ladder); benchmark ranks are not evidence of incremental reserving skill |
| `kohyarnejadfard2026cost` — arXiv [`2612.08361`](https://arxiv.org/abs/2612.08361)v1; **full text, verified** | Cost-aware benchmark of 17 models on licensed weekly retail series absent from pretraining corpora; at 4-week horizon Chronos-2, TimesFM-2.5, AutoARIMA and N-HiTS statistically indistinguishable in accuracy; costs span 2.3–3,404 compute-seconds per 1,000 series; Chronos-2 cheapest; contamination audit included | When accuracy ties, cost decides; a TSFM test needs a pre-stated compute cap; benchmark accuracy claims may be partly in-sample |
| `yang2026contamination` — arXiv [`2611.35071`](https://arxiv.org/abs/2611.35071)v1; **full text, verified** | Audits pretraining contamination: in-corpus Chronos rain gauges are not easier after difficulty adjustment; membership-associated gap below about 5.2–5.8% of token cross-entropy; planted copies become detectable after 8–80 exposures depending on checkpoint; TimesFM only family passing some near-duplicate tests | Benchmark scores may be contaminated; a reserving test must use contamination-resistant data (new/held-out triangles) and cannot rely on public leaderboard claims |
| `ebrahim2026foundation` — arXiv [`2610.00589`](https://arxiv.org/abs/2610.00589)v1; **full text, verified** | Simulation comparison of TimesFM-3 with classical methods on 7,200 series from nine known processes, pre-registered 12-step horizon: neither family dominates; TimesFM-3 worst-case error ≤1.31× best while every classical method is ≥2.2× somewhere; at 4+ seasonal cycles automatic ARIMA is 21–24% more accurate on seasonal ARIMA data; at steps 25–48 foundation models forecast a decline on a saturating process; intermittent demand shows no advantage over simple benchmarks; M4 monthly level with ranks 5–7 | No blanket TSFM superiority; on short horizons and intermittent/sparse series, simple classical benchmarks remain strong; relevant to claim-level sparse sequences and triangle rows |
| `berthelier2026covariate` — arXiv [`2605.12200`](https://arxiv.org/abs/2605.12200)v1; **full text, verified** | Controlled simple target-covariate experiments: TabPFN-TS captures simple covariate relationships better than Chronos-2, especially at short horizons; strong Chronos-2 benchmark performance does not automatically translate into optimal simple covariate-target modelling | A TSFM's covariate support is not evidence it uses a calendar/exposure covariate well at our scale; simple controls are required |
| `zhu2026mindthegap` — arXiv [`2612.10921`](https://arxiv.org/abs/2612.10921)v1; **full text, verified** | Isolates cross-variate in-context learning from within-variate extrapolation on five multivariate TSFMs: cross-variate skill varies by two orders of magnitude, no model is robust, brittleness to distribution shift/lags, and within-variate skill pre-empts cross-variate use; continued pretraining of Chronos-2 on synthetic data improves nowcasting by 7–40% relMAE | Cross-triangle/cross-series borrowing through group/variate attention is fragile and data-dependent; relevant to E2b-like pooling |
| `yeh2026irregular` — arXiv [`2612.29573`](https://arxiv.org/abs/2612.29573)v1; **abstract only, verified identifier** | Event-sequence interface (value + inter-event interval) lets frozen TSFMs forecast next-event value and timing on irregular series without regular-grid imputation; lower errors than regular-grid interfaces for five TSFMs on 85 Time-IMM series and competitive next-event timing on seven EasyTPP datasets | The one genuinely new mechanism for claim-level sequences: irregular event interface; but no insurance/reserving evidence, no case estimates, no calibration test at reserve level |
| `poludnyakov2026asktwice` — arXiv [`2612.23306`](https://arxiv.org/abs/2612.23306)v1; **full text, verified** | Frozen quantile forecasters produce marginals per step; AskTwice adapter queries the model twice (series and first differences) to estimate target correlation and sample paths; improves path maximum CRPS and TimesFM-3 path performance; notes negative predictions are not reliable | Per-step TSFM quantiles do not give a joint reserve distribution or path tail; an adapter is needed and is untested on triangles; negative predictions are explicitly flagged unreliable |
| `soni2026complexity` — arXiv [`2605.24381`](https://arxiv.org/abs/2605.24381)v1; **abstract only, verified identifier** | Pre-inference router between a foundation model and a specialist using history features; on M4 Daily a 1-of-4 vote improves over always-FM while sending 31.6% of series to the FM; savings appear once FM cost exceeds about 11× a specialist call | Cost-aware routing is a deployment concern; for our small cohort, a TSFM call is hard to justify when a classical specialist is cheaper and the baseline is strong |

## 4. Regime / capability map

**Reading the map.** "TSFM sequence length" is the length of a series a TSFM would see for one reserving
unit; "model context" is the pretrained context window from §3. A TSFM is not a drop-in for a triangle:
it expects a regularly sampled ordered series and (for multivariate/covariate models) aligned series
over the same time index. A triangle is a two-dimensional origin-by-development array with a
deterministic calendar-year index and a diagonal observation mask; mapping it to a series requires a
design choice (one series per accident year, one series per development age, a pooled panel, or a
flattened triangle). None of these choices has published reserving evidence.

| Regime | What a TSFM would receive | Sequence length vs model context | Covariate / data requirements | Can a TSFM work? What is untested or blocked? |
|---|---|---|---|---|
| **Annual 6–33-row triangles** (frozen 464 units / 257 `clrd` triangles; horizons 1–3; 6–33 rows per fit, median 25) | At most 6–10 observed annual cells per accident year; a 10×10 triangle has 55 observed cells on 10 diagonals; a per-origin series is 6–10 points | 6–10 points vs contexts 512–32,768 and patch sizes 16–64: shorter than one patch in several families; far below pretraining length distribution | Only triangle aggregates and premium (`EarnedPremDIR/Net`); no claim counts, case estimates, macro covariates or claim attributes; no external as-of series | **Cannot work as a direct replacement on current evidence**: frozen TabPFN replacement already loses to Chain Ladder and under-covers; TSFM zero-shot on 6–10 points is untested and out-of-distribution. Cross-triangle pooling through group/variate attention is E2b-like and closed. No new TSFM lever. |
| **10×10 `clrd` panels** (639 usable triangles, 413 size 10; 257 frozen; 627 broad; 6 LOBs) | A 10-point series per origin/age; a panel of 10×10 cells; multiple triangles could be treated as related series/variates | 10 points still far below 512+ context; patch-based models see one partial patch; panel size (hundreds of triangles) is not a long sequence | Premium/exposure available; no macro covariates, claim counts, case estimates or claim-level features; company/LOB identifiers exist but are not causal covariates | **No new lever on existing panel.** Pooled/hierarchical classical models are open as structured priors (Gisler–Wüthrich credibility; Shi intercompany; strict metadata credibility Stage 0), but a TSFM's cross-series attention is the closed E2b route in another architecture; #23 embedding detector null; Stage 1 TabPFN factor prior refuted. |
| **Longer / monthly / quarterly triangles** | 10 years quarterly = 40 periods; monthly = 120 periods; possibly multiple origins as variates or covariates | 40–120 points: closer to patch/context but still below 512; no public monthly/quarterly GI triangle dataset in hand; `clrd` is annual | Requires new monthly/quarterly triangle data, calendar/seasonality mapping, exposure/premium, and as-of external macro/inflation series for calendar effects; data rights and audit needed | **Untested and data-gated.** The only regime where TSFM sequence length is not absurdly short; seasonality/calendar effects are richer; but Taylor (2025) shows annual CL assumptions are not preserved under calendar-period aggregation, and no TSFM reserving evidence exists. Only a conditional future idea after new data rights and Stage 0 classical gate. |
| **Claim-level payment / case-estimate sequences** (Q1 synthetic file: 69,279 claim-year rows, 35,530 claims; 17,712 test rows/11,769 claims; no case estimates) | Per claim: irregular event sequence of payments and (if available) case-estimate updates; sparse, censored, often one payment at closure; event count and intervals vary | Typical claim histories are short/sparse; event-sequence interface can represent irregular timing, but context 512+ is still much longer than most claim histories; regular-grid TSFMs would need imputation | Q1 file lacks case estimates and covariates beyond accident year, report lag and exposure; real claim-level data need payment timestamps/amounts, case estimates, covariates, valuation dates, censoring/run-off outcomes and data rights; not the Q1 file | **Cannot use the closed Q1 file; data-gated for real data.** Q1 is REFUTED / No-go. The 2026 irregular-interface result (`yeh2026irregular`) is the only positive primary signal for event sequences, but no reserving evidence, no case estimates, no aggregate calibration test; `blierwong2026foundation` proposes claim-level sequences/text without empirical results. |
| **Sign-unfiltered negative development** (1,742 units / 627 triangles; 1,151 negative futures, 591 positive; CL≤0 on 223/464 frozen units) | Negative and positive increments/futures; sign flips in feature associations; zero reserve beats CL on 61.0% of frozen units | Sequence length unchanged; sign regime is a distributional challenge, not a length issue | Must include sign-unfiltered panel and zero-reserve baseline; no filtering of non-positive futures; mean/currency tail guard | **Untested; no structural barrier but no evidence.** Most TSFMs accept real-valued signed inputs (Toto 2.0 and TiRex-2 explicitly preserve sign in scaling; quantile heads are unconstrained), but pretraining/evaluation is mostly positive series; some options constrain positivity (TimesFM `infer_is_positive`, Toto 2.0 context-min/max clamp, Moirai positive-support mixture components). Any future test must evaluate on the 1,742-unit panel and frozen 464, with zero reserve and strict credibility; no TSFM result exists. |
| **One-sided upper tail** (frozen TabPFN 13.8% above 95% bound vs 2.5%; Mack/ODP also under-cover; identification papers say mean displacement, not variance law) | Per-step quantile grid from a TSFM; path/joint tail only if an adapter is added | Not a length issue | Need quantiles at 0.975/0.99 or path simulation; most models stop at 0.9 or 0.99; need width cap and upper/lower miss rates; tail beyond age 10 unobserved in `clrd` | **Cannot rely on TSFM for the one-sided tail.** Quantile grids are 0.1–0.9 (TimesFM-3, Toto 2.0, Timer-S1, Moirai 2.0), 0.01–0.99 (Chronos-2; 21 levels) or 0.001–0.999 (Chronos-3; 103 levels); no reserving calibration evidence; per-step marginals do not give path maxima (`poludnyakov2026asktwice`); closed distribution routes R2/R3/P2/P3/widening and unobservable tail beyond age 10 block a tail-prior claim. |
| **Depth bias** (frozen TabPFN +3.2% per step, se 0.36% where extrapolating; near-ultimate anchor hides it) | Multi-step forecast from the anchor to horizon 1–3 (production asks for 9); direct or autoregressive multi-step | Horizon 1–3 is short relative to TSFM horizons, but the triangle's development depth is 6–10 points | Need deep anchors, not only near-ultimate anchors; held-out diagonals; depth-bias slope as a pre-registered diagnostic | **No evidence a TSFM fixes depth bias.** Direct multi-step models (Chronos-2/3, TimesFM-3 CPM, Toto 2.0 CPM, TiRex-2) avoid recursive error but still extrapolate from 6–10 points; autoregressive models can compound error; Moirai 2.0 performance declines at longer horizons; RevIN/detrending can extrapolate trends. Untested on triangles; must test deep anchors. |
| **Calendar-year / inflation effects** (calendar year deterministic from origin+development; `clrd` has no macro covariates) | A univariate series with a deterministic time index; or a multivariate/covariate model conditioned on external as-of macro/inflation series | Calendar years per triangle ~10 (annual); monthly/quarterly longer; external macro series are short and as-of alignment is binding | Need external as-of inflation/macro/industry series and as-of proof; no future information; `PostedReserve97/2007` are post-outcome and cannot be used; new data rights for macro series | **Low plausibility for a TSFM-specific advantage.** Classical calendar priors exist (Riegel 2022/2026; De Felice & Moriconi 2023; Brydon & Verrall 2009; Taylor 2025); TSFM covariate use is associational, not interventional (`bai2026associations`), leading indicators are underused (`ghoroghchian2026foundations`), simple covariate-target relations are unreliable (`berthelier2026covariate`), and pretraining contamination is a risk (`yang2026contamination`). A simple classical prior must be tested first; TSFM distillation is data-gated and not justified now. |

### 4.1 Cross-cutting reading

- **TSFMs are long-context general forecasters; reserving triangles are short, structured, small-n
  panels.** The model families with the strongest benchmark claims have contexts of 512–32,768 and are
  trained on billions to trillions of points. Our 6–10-point annual paths and 6–33-row fits sit at the
  opposite end. A TSFM can accept a short series at inference, but accepting it is not evidence it
  forecasts it well; no primary source evaluates TSFM zero-shot forecasting on 6–10-point series with
  reserving structure.
- **The multivariate/covariate advance does not solve our covariate problem.** Chronos-2, Chronos-3,
  TimesFM-3, TiRex-2, Toto and Timestral can condition on related series and past/future covariates, but
  our public data have no macro covariates, claim counts, case estimates or claim attributes; the only
  macro covariate is premium/exposure. Using other triangles as related series is cross-triangle
  borrowing, which is E2b (closed) when done as raw context and refuted as a TabPFN factor prior in
  Stage 1. The 2026 causal audit and blind-spot papers show that covariate conditioning is fragile and
  associational, not a substitute for a classical prior with as-of alignment.
- **Sign-unfiltered negative development is a required stress test, not an afterthought.** Most TSFMs
  can represent signed values, but their pretraining corpora and benchmark evaluations are dominated by
  positive series; some have positive-output options or context clamps. Any future test must include the
  1,742-unit sign-unfiltered panel alongside the frozen 464 and must beat zero reserve and strict
  credibility, with a pre-stated mean/currency tail guard.
- **The tail and path problems are not solved by a quantile head.** Most TSFM quantile heads output
  0.1–0.9 or 0.01–0.99; our failure is a one-sided upper tail at 95% plus a mean-displacement depth
  bias. Per-step marginals do not give a path maximum or a joint reserve distribution; `poludnyakov2026asktwice`
  shows an adapter is needed and explicitly notes negative predictions are unreliable.
- **Cost and contamination matter.** Accuracy ties across leading models on a clean retail panel while
  costs span three orders of magnitude (`kohyarnejadfard2026cost`); public benchmark scores can be
  contaminated (`yang2026contamination`). For 464 small units, a TSFM call is not cheap relative to a
  classical calculation, and a public-data benchmark claim would not be evidence of reserving skill.

## 5. Candidate mechanisms and ranked conditional test ideas

### 5.1 Mechanisms considered and why none is a lever now

| Mechanism | Closest primary evidence | Why it is not a lever now |
|---|---|---|
| **Raw TSFM reserve replacement** | Frozen negative record; no TSFM reserving evidence; 2026 failure-mode literature | Closed by the frozen 464 result and no positive primary source; sequence-length mismatch; must not re-open. |
| **TSFM as prior for age-to-age factors / tail, shrunk to classical CL** | Classical credibility/pattern prior (Gisler & Wüthrich 2008; Shi 2017; Marais & Grove 2026; Grove & Marais 2026); TFM factor prior Stage 1 **REFUTED / No-go** on sign-unfiltered panel | The mechanism is the one already tested and refuted with TabPFN-3.5 (worse than strict credibility; permutation control similar/better). A TSFM is a different architecture over the same 6–10-point factor sequence and same features; no primary source shows it clears strict credibility. E2b-like raw context is closed; #23 embedding detector null. Only a new data regime (longer monthly/quarterly or new pooled panel) could justify a new pre-registered test, not a re-run on existing `clrd`. |
| **TSFM embeddings / similarity weights for classical credibility** | #23 embedding detector null pilot; E2b fleet-context REFUTED; general tabular embedding evidence (earlier mechanism scan) | Overlaps closed #23 and E2b; no full-cohort embeddings exist; TSFM embeddings from 6–10-point triangles are untested and likely proxy LOB/size. Not proposed. |
| **Calendar-year / inflation prior via TSFM covariates** | Riegel 2022/2026; De Felice & Moriconi 2023; Brydon & Verrall 2009; Taylor 2025; `bai2026associations`; `ghoroghchian2026foundations`; `berthelier2026covariate` | No as-of macro covariates in `clrd`; TSFM covariate use is associational and fragile; a simple classical prior must be tested first. Data-gated conditional idea only. |
| **Claim-level run-off sequence** | Q1 **REFUTED / No-go**; `richman2026individual`; `avanzi2025caseestimates`; `yeh2026irregular` (irregular event interface); `blierwong2026foundation` review | Q1 file lacks case estimates/covariates and is closed; real claim-level data with case estimates, payment histories, covariates and data rights are required. Only a data-gated conditional idea. |
| **Hybrid / gated residual with TSFM** | Classical residual/pattern literature (earlier mechanism scan); frozen direct TSFM residual signal negative | On existing data this would be a meta-learner over closed TFM arms or a new TSFM forward pass without evidence; no gate discrimination evidence; mean-error blowup risk. Not proposed. |
| **Dispersion / tail prior for Mack/ODP intervals** | Interval-scale gate closed (no level-consistent pass on both panels); R2/R3/P2/P3/widening closed; tail beyond age 10 unobserved in `clrd` | Closed distribution routes and unobservable tail; TSFM quantile grids do not reach extreme tail and per-step marginals lack path dependence. Not proposed. |
| **TSFM for longer monthly/quarterly triangles** | Taylor 2025 aggregation caveat; TSFM long-context capabilities; no monthly/quarterly GI data in hand | Genuinely untested new regime where sequence length is closer to model strengths, but needs new data rights/audit and Stage 0 classical gate; no empirical evidence yet. Conditional idea only. |

### 5.2 Ranked conditional ideas (none authorised now)

These are discovery-stage skeletons, not pre-registrations. Each is **conditional on new data rights or
new primary evidence**; none may be run on the existing public `clrd` or the closed Q1 file without a new
owner decision and a new pre-registration. Any future test must use the mandatory sign-unfiltered panel
(1,742 units / 627 triangles) alongside the frozen 464, triangle-cluster inference, zero reserve and
strict credibility baselines, and a pre-stated mean/currency tail guard.

**Rank 1 (conditional, data-gated) — Claim-level event-sequence TSFM as a prior/hybrid for micro-level
reserving.**

- **Mechanism.** Represent each claim's payment and case-estimate history as an irregular event sequence
  (value and inter-event interval, optionally case-estimate updates), use a frozen TSFM with an
  event-sequence interface to forecast remaining run-off, and combine it as a prior or hybrid feature
  with a classical micro-level/collective reserving model (or paid-to-date anchor). This is not a raw
  replacement and not the closed Q1 protocol.
- **Dataset requirements.** Real claim-level data with payment timestamps/amounts, case estimates,
  claim covariates, valuation dates, censoring and run-off outcomes; data rights/owner; no raw data
  commits; Q1 synthetic payment-only file is not eligible. Sequence lengths and event counts must be
  audited; aggregate to `(valuation, accident-year)` cells for cell-level calibration checks.
- **Stage 0 (zero-cost CPU, no TSFM fit).** Data audit (case estimates, payment history, zero/negative/
  recovery events, censoring, as-of alignment, claim/accident-year splits), classical micro-level and
  paid-to-date/Tweedie/GBM baselines, and a check that classical baselines leave headroom. If the data
  lack case estimates or covariates, or classical baselines are already adequate, close without a TSFM.
- **Stage 1 (pre-registered, bounded).** Rolling-origin folds with embargo; frozen TSFM event-sequence
  prior/hybrid vs classical micro-level baselines and paid-to-date anchor on the same folds; primary
  endpoint claim-level proper score/coverage and aggregate cell coverage/tail/mean-error guard;
  triangle/claim-cluster bootstrap; width cap; sign-unfiltered if negative payments exist.
- **First falsifier.** No improvement over the classical micro-level or paid-to-date baseline on the
  pre-registered primary endpoint, or calibration/tail/mean-error guard fails, or gain appears only via
  width; close and do not scale.

**Rank 2 (conditional, data-gated) — TSFM-derived calendar/inflation prior on longer monthly/quarterly
triangles.**

- **Mechanism.** Use a TSFM on as-of external macro/inflation series or as a covariate-aware forecaster
  to produce a low-dimensional prior for calendar-year factors in classical CL/ODP (following Riegel
  2022/2026 and De Felice & Moriconi 2023), keeping classical arithmetic and the classical prior as the
  primary comparison. Not a raw replacement; not a re-tune of R1 BF/CapeCod level.
- **Dataset requirements.** Longer monthly/quarterly triangles (for example 40–120 periods over 5–10
  years), as-of external inflation/macro/industry series, exposure/premium, accident/development/calendar
  mapping, data rights and leakage audit; `clrd` annual data alone are not eligible.
- **Stage 0 (zero-cost CPU, no TSFM fit).** Test whether a simple classical calendar/inflation prior
  improves held-out-diagonal score/tail over base CL/ODP with width and mean guards; verify as-of
  alignment and that no future calendar information enters; if the classical prior fails, close.
- **Stage 1 (pre-registered, bounded).** Compare TSFM-distilled prior vs no-TSFM classical calendar
  prior vs base CL/ODP on shared folds; require the TSFM variant to beat the no-TSFM prior by more than
  the pre-declared noise floor on the primary score, not merely to beat base; report calibration, width
  and mean/currency tail guard; check sign-unfiltered if relevant.
- **First falsifier.** TSFM prior does not beat the simple classical calendar prior, or improvement is
  only widening, or as-of/contamination check fails; close.

**Rank 3 (conditional, only with new longer/pooled data) — TSFM sequence prior for age-to-age factor
curves, shrunk to classical CL.**

- **Mechanism.** Treat each triangle's development-factor path as a short sequence and use a TSFM to
  produce a low-dimensional log-factor prior (or tail prior) shrunk toward classical CL. This is the
  sequence analogue of the refuted Stage 1 factor-prior mechanism; it is **not** a re-run of Stage 1 on
  existing `clrd`, not E2b raw context, and not an embedding detector. It is eligible only on a new
  longer monthly/quarterly or pooled panel where sequence length and covariates are materially
  different.
- **Dataset requirements.** New longer monthly/quarterly triangles or a new pooled panel with
  covariates, multiple rolling-origin anchors and held-out diagonals; whole-triangle/company folds;
  anchor-time observability; no `clrd2025` mixing without a separate audit; data rights.
- **Stage 0 (zero-cost CPU, no TSFM fit).** Establish classical strict credibility, metadata-only
  prior, geometric/reference-pattern shrinkage and zero reserve on the new panel; if the classical
  shrinkage prior does not show incremental signal, close before any TSFM fit. Confirm deep anchors
  and depth-bias slope are testable.
- **Stage 1 (pre-registered, bounded).** TSFM sequence prior with fixed shrinkage vs strict credibility,
  metadata-only prior, permutation-shuffled TSFM prior, geometric CL, zero reserve and CL on identical
  whole-triangle folds; primary endpoint paired closer-than-CL rate and median error with
  triangle-cluster CI; mean/currency tail guard; depth-bias slope as a secondary diagnostic; sign-
  unfiltered panel mandatory.
- **First falsifier.** No gain over strict credibility or classical prior on the primary endpoint, or
  permutation control equal/better, or depth-bias slope not reduced, or mean-error blowup; close.

**Not ranked / not proposed.** Re-running a TSFM factor prior, embedding detector, E2b-style group
context, raw TSFM replacement, dispersion/tail wrapper or Q1 claim-level protocol on the existing public
data would re-enter a closed or refuted route and is not proposed. A gated hybrid residual correction on
existing data is also not proposed: it would need new TSFM forward passes and would be a meta-learner
over closed arms without evidence of gate discrimination.

## 6. Recommendation and reopen conditions

**Recommendation: no-go for a future pre-registered TSFM test on the existing public data; no GPU, API
or paid spend; keep the frozen record and closed routes closed.** This is a scoping recommendation, not
a verdict on all TSFMs or all reserving data.

**What would reopen the question** (none is present today):

1. A primary-source, DOI/arXiv-resolvable publication demonstrating near-nominal interval coverage and
   useful point accuracy on loss triangles at roughly 6–50 rows per fit, with a TSFM or TSFM-hybrid
   mechanism not in the closed list and available at modest cost; **or**
2. New data rights and a costed, owned dataset enabling an in-scope regime the current public data
   cannot test: real claim-level event sequences with case estimates and covariates (not the closed Q1
   synthetic payment-only file), or longer monthly/quarterly triangles with as-of macro/inflation
   covariates; **and**
3. A new pre-registration and owner/budget decision, with a zero-cost Stage 0 classical gate passed
   before any TSFM fit.

**Mandatory design constraints for any future TSFM test** (if reopened): evaluate on both the frozen 464
and the sign-unfiltered 1,742-unit / 627-triangle panel; include zero reserve, strict metadata
credibility, classical CL/Mack/ODP and a permutation control on identical folds; use triangle/company
grouped folds and anchor-time observability; report triangle-cluster bootstrap CIs; pre-state a mean/
currency tail guard and width cap; test deep anchors and the depth-bias slope, not only near-ultimate
anchors; check as-of leakage and pretraining contamination; cap compute/spend; do not commit raw data or
row-level artefacts; do not re-tune any closed route.

## 7. Limitations and what was not reached

- **Bounded search.** This is not a systematic review; no unpublished, non-indexed or proprietary
  insurer evaluation can be ruled out. No insurance-reserving TSFM empirical study was found; absence
  from this bounded search is not proof of absence.
- **No model fits.** No TSFM was run; all capability statements are from primary papers/model cards or
  abstracts, and vendor-reported benchmark ranks/costs were not independently reproduced.
- **Vendor-primary sources.** Chronos-3, TimesFM 2.5/3.0 cards/README/blog, Timestral, Granite-TTM-R3
  and Chronos-Bolt lack a peer-reviewed paper or DOI/arXiv identifier found in this pass; they are
  recorded as vendor primary sources, not as peer-reviewed evidence, and are not added to
  `references.bib` under the repository's identifier rule. TimesFM-3 has no peer-reviewed paper as of
  the 2026 simulation study (`ebrahim2026foundation`); Timestral's technical report was not found.
- **Abstract-only items.** Moirai-MoE, the index-futures preregistered evaluation, the irregular
  time-series interface paper, and the Complexity Router were read at abstract level only and are
  labelled accordingly; they are used for orientation, not for detailed capability claims.
- **Rate limits.** arXiv API and Crossref returned HTTP 429 during the pass; identifiers were resolved
  via arXiv abstract/HTML pages, OpenAlex, Hugging Face and GitHub where reachable. No claim relies on
  an unreached source.
- **No claim-level or monthly/quarterly GI data.** The Q1 synthetic file is closed and lacks case
  estimates/covariates; no public monthly/quarterly GI triangle dataset was identified in hand; both
  conditional ideas in §5.2 are data-gated and not authorised.
- **Data-rights caveat.** Derived `clrd` outputs share the frozen record's caveat: this note makes no
  claim of CAS data clearance for external publication of derived `clrd` results; no raw data are
  committed here.

## 8. Reference keys added to `references.bib`

Existing keys reused from the frozen record: `blierwong2026foundation`, `deprez2026tabpfn`,
`vanoirbeek2026paidtriangles`, `vanoirbeek2026conditional`, `richman2026individual`,
`avanzi2025caseestimates`, `taylor2023modelerror`, `guo2026hyperparameters`, `cai2025multivariate`.

New verified entries appended to [`../references.bib`](../references.bib), deduplicated by DOI/arXiv
identifier:

- **TSFM families:** `ansari2024chronos`, `ansari2025chronos2`, `ansari2026chronos2ext`,
  `das2024timesfm`, `woo2024moirai`, `liu2024moiraimoe`, `liu2025moirai2`, `garza2023timegpt`,
  `rasul2023lagllama`, `ekambaram2024ttm`, `liu2025sundial`, `liu2024timer`, `liu2024timerxl`,
  `liu2026timers1`, `shi2024timemoe`, `goswami2024moment`, `cohen2025toto`, `khwaja2026toto2`,
  `auer2025tirex`, `podest2026tirex2`, `hoo2025tabpfnts`, `maggioni2026saturn`.
- **2026 evaluation/failure-mode sources:** `ghoroghchian2026foundations`, `bai2026associations`,
  `upadhyay2026index`, `kohyarnejadfard2026cost`, `yeh2026irregular`, `poludnyakov2026asktwice`,
  `yang2026contamination`, `ebrahim2026foundation`, `berthelier2026covariate`, `zhu2026mindthegap`,
  `soni2026complexity`.
- **Classical reserving mechanisms cited in the map:** `gisler2008credibility`, `shi2017intercompany`,
  `riegel2022incremental`, `riegel2026calendarprior`, `defelice2023inflation`, `brydon2009calendar`,
  `taylor2025aggregation`, `hiabu2017granular`, `marais2026supervising`, `grove2026multiplicative`.

Vendor-primary sources without a DOI/arXiv identifier (Chronos-3, TimesFM 2.5/3.0 cards/README/blog,
Timestral, Granite-TTM-R3, Chronos-Bolt) are recorded with URLs in §3.1 but are not added to
`references.bib`; they are labelled vendor primary and not treated as peer-reviewed evidence.

## 9. Provenance

- This note: `docs/discovery-tsfm-audit.md`. Literature discovery and mapping only — no model fit, no
  GPU, no API token/spend, no result recomputed, no raw data committed, no frozen file changed.
- All external claims are from the cited abstracts/full texts/model cards read on 21 December 2026
  through the routes recorded in §2; identifiers were resolved through arXiv, OpenAlex, Hugging Face,
  GitHub and official vendor pages. Items that could not be reached or lack a DOI/arXiv identifier are
  segregated in §3.1 and §7 and are not used as peer-reviewed evidence.
- Conditional ideas and falsifiers in §5.2 are discovery-stage criteria for a future pre-registration,
  not pre-registered bars and not a verdict on any experiment.
