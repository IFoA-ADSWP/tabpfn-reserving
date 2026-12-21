# Discovery mechanism scan — tabular foundation models that inform classical reserving

**Status:** discovery scan, 18 December 2026. **Research lane, reading and mapping only:** no model was fitted,
no experiment was run, no GPU, paid API or spend was used, and no recorded result or closed route was changed.
Written on branch `research/mechanism-scan` against frozen `main` commit `1127c20` (macro record frozen
17 December 2026; individual-claims Q1 pilot closed 18 December 2026).

**Question.** The frozen record answers "can a zero-shot tabular foundation model replace the reserving
distribution?" with no. This note asks a different question for one future pre-registered study: **where can a
tabular foundation model (TFM) or tabular learning model add information to a classical reserving method —
Chain Ladder (CL), Mack, ODP bootstrap, Bornhuetter–Ferguson (BF) or Cape Cod — instead of replacing it?**
It is a discovery scan to guide one study, not a pre-registration and not a decision to spend. It does not
reopen any closed route. Context read: [`handoff-brief.md`](handoff-brief.md),
[`paper/negative-measurement-study.md`](paper/negative-measurement-study.md),
[`positioning-brief.md`](positioning-brief.md), [`two-regime-negative-record.md`](two-regime-negative-record.md),
[`../results/prior-art/FINDINGS.md`](../results/prior-art/FINDINGS.md),
[`../results/conditions/FINDINGS.md`](../results/conditions/FINDINGS.md), and
[`../references.bib`](../references.bib).

## 0. Bottom line

1. **No source found in this bounded scan demonstrates a TFM improving classical reserving on loss triangles at
   6–33 rows per fit.** The 2025–2026 primary literature on TFMs in insurance is either adjacent pricing work
   with a negative comparison ([`deprez2026tabpfn`](../references.bib)) or maps TFM adaptation, embeddings and
   richer-data directions without a reserving-coverage test ([`blierwong2026foundation`](../references.bib)).
   That is an absence of evidence in a bounded search, not proof that no study exists.
2. **The classical non-replacement mechanisms are real and publicly supported.** Primary sources exist for
   borrowing strength across triangles/companies and credibility shrinkage, exposure/premium priors, calendar-year
   and inflation adjustments, residual/pattern corrections, and embedding/similarity weighting and TFM
   adaptation in general tabular settings. Most of these mechanisms sit on the *classical* side: they use
   extra information to improve a classical estimator rather than asking a TFM to produce a reserve.
3. **At 6–33 rows per triangle the plausible open levers are structured priors that keep the classical model as
   the likelihood/extrapolation engine, not another TFM cell-prediction arm.** The most credible candidate is a
   TFM-embedding **similarity-weighted credibility prior for classical age-to-age factors** (Candidate 1),
   because pooling/credibility is supported across companies, functional similarity has a published reserving
   precedent, and TFM fine-tuning has been shown to sharpen in-context similarity weighting. It must still beat
   simple LOB/size credibility and permuted embedding weights.
4. **Closed routes are excluded.** Direct TFM reserve replacement (macro and Q1 pilot), R1 exposure-anchored
   level, R2 bounded target, R3 threshold ladder, P2 paid-increment hurdle, P3 ordered conformal, E2b
   fleet-as-context, #23 embedding detector, configuration cells, paid-vs-incurred column, widening, row
   expansion, speed and TabICL transfer are not candidate levers.
5. **Explicit recommendation.** Make **Candidate 1** the one future pre-registered study. Keep Candidate 2 as
   the classical/reference-pattern control and fallback. Do not spend on Candidate 5 (tail/dispersion prior) or
   fine-tuning until new data/tail evidence exists; treat claim-level covariate distillation as **data-gated**,
   not authorised by the frozen record.

## 1. What is already closed by the frozen record

Quoted from [`handoff-brief.md`](handoff-brief.md), [`paper/negative-measurement-study.md`](paper/negative-measurement-study.md),
[`readiness.md`](readiness.md) and [`two-regime-negative-record.md`](two-regime-negative-record.md); no number
was recomputed here.

| Closed route | Frozen outcome | Why it is not a candidate in this scan |
|---|---|---|
| Zero-shot TFM direct reserve (macro) | Point estimate closer than CL on 38.8% of 464; under-coverage at 50/75/90/95 with one-sided upper-tail miss (13.8% above 95% bound vs 1.5% below) | Closed negative measurement; this scan keeps the classical model and asks what information a TFM can add to it |
| Individual-claims Q1 pilot | REFUTED / No-go: 14 of 24 pre-registered checks failed on synthetic payment-only claim file | Closed on its dataset; not a route to re-tune |
| R1 — exposure-anchored BF/CapeCod level (#35) | UNRESOLVED at the power boundary; level family not to be re-tuned | Any candidate that becomes another BF/CapeCod level prior is a re-tune, not a new mechanism |
| R2 — bounded-support target (#24) | Failed / closed | Distribution support repair closed |
| R3 — threshold-ladder distribution (#38) | REFUTED / No-go; A4 closed | Distribution construction closed |
| P2 — paid-increment hurdle (#44) | REFUTED / No-go | Paid-increment distribution route closed |
| P3 — ordered / cluster-blocked conformal (#45) | REFUTED / No-go on width cap | Interval-wrapper route closed |
| E2b — fleet as context (#10) | REFUTED / No-go: closer rate rose to 50.0% but mean error blew up and the R3 context-only nulls beat self-fit | **TFM in-context rows from other triangles are closed**; structured classical pooling/credibility is a different mechanism, not a re-run of E2b |
| #23 — embedding detector | UNRESOLVED null pilot (AUC 0.385–0.499; not scaled) | Embeddings as a missed-unit classifier were not supported; embedding similarity as a classical prior weight is untested |
| Configuration cells (#22), paid-vs-incurred column, widening (placebo), row expansion (#25), speed, TabICL transfer | Closed / falsified earlier | Not re-opened here |

The positioning brief answered "is there a new lever that replaces the frozen model?" with no under its stop
rule. This note is narrower and different: it maps mechanisms that **retain** the classical model and asks which
ones could inform it. It does not overturn the frozen record; it identifies one candidate for a new
pre-registration under a new question.

## 2. Search record and verification rule

**Bounded search, 18 December 2026.** Free sources only: arXiv API and arXiv abstract/HTML pages, Crossref,
OpenAlex and Semantic Scholar metadata/abstracts, publisher/PMC full text where open (e.g. PMC9119846 for
Riegel 2022; MDPI pages; ScienceDirect/SSRN abstract snippets as recorded).

**Status definitions used in the tables.**

- **verified** — the identifier resolves at source and the stated claim was read in the primary abstract or
  full text (schema/metadata-only records are marked as such or left out of the evidence table).
- **unverified** — identifier/title exists, but the abstract/full text or the empirical claim was not reached.
- **corrected** — a source statement needed narrowing to stay inside its source. No final evidence claim
  required `corrected` in this pass; narrowing from abstract to full text is stated in the row.

**What was searched (not exhaustive; all queries recorded so a reviewer can repeat them).**

- arXiv API and abs pages: `"loss reserving"`, `"claims reserving"`, `reserving AND machine learning`,
  `reserving AND gradient boosting`, `reserving AND XGBoost`, `IBNR AND machine learning`, `"chain ladder"` with
  `machine learning`, `boosting`, `inflation`, `calendar`; `"loss reserving"` with `hierarchical`,
  `credibility`, `covariate`; `"Bornhuetter-Ferguson"`; `"Cape Cod" AND reserving`; `"foundation model"` with
  `reserving`, `insurance`, `actuarial`; `TabPFN` with `insurance`, `reserving`, `fine-tuning`, `embedding`,
  `in-context`, `credit`, `actuarial`; `"tabular foundation model"` with `fine-tuning`, `domain adaptation`;
  plus identifier lookups for the specific arXiv records in §3.
- Crossref bibliographic queries: loss reserving inflation/calendar effects; exposure/premium covariates;
  hierarchical credibility/pooling; intercompany/multiple triangles; gradient boosting/machine learning
  reserving; residual/bias correction chain ladder; TabPFN/tabular foundation models/insurance reserving;
  fine-tuning tabular foundation models; TabArena; exact-title lookups for the DOIs in §3.
- OpenAlex/Semantic Scholar lookups for DOIs/titles; web search for abstracts where publisher metadata was
  sparse (e.g. Riegel 2022 via PMC; Saluz et al. presentation).

**Limits.** This is a bounded discovery scan, not a systematic review. Later arXiv API batches hit HTTP 429
rate limits; the affected items are listed in §6 rather than silently treated as absent. No unpublished,
non-indexed or proprietary insurer study can be ruled out. No claim of "first" or "no one has done this" is
made beyond the exact bounded search.

## 3. Verified primary sources

All identifiers below were resolved at source; the bib keys are the new entries appended to
[`../references.bib`](../references.bib). Existing prior-art keys reused elsewhere in this note are listed in §7.

### 3.1 Pooling across triangles/companies, hierarchical and credibility mechanisms

| Source | Identifier / status | Mechanism and evidence at source | Data regime and relation to frozen record |
|---|---|---|---|
| Gisler & Wüthrich (2008), *Credibility for the Chain Ladder Reserving Method* | DOI [`10.2143/AST.38.2.2033354`](https://doi.org/10.2143/AST.38.2.2033354) — **verified** (abstract; Crossref/OpenAlex metadata); key `gisler2008credibility` | Bayesian chain-ladder framework combining a specific triangle with collective/industry information; derives Bayesian and credibility estimators; non-informative priors recover classical CL, while MSEP differs from the literature | Macro triangle + collective triangle; designed for thin individual data, so structurally relevant to 6–33-row triangles; **open** credibility source |
| Bühlmann, De Felice, Gisler, Moriconi & Wüthrich (2009), *Recursive Credibility Formula for Chain Ladder Factors and the Claims Development Result* | DOI [`10.2143/AST.39.1.2038065`](https://doi.org/10.2143/AST.39.1.2038065) — **verified** (abstract); key `buhlmann2009recursive` | Recursive credibility formulas for one-year claims development result in the Bayes chain-ladder model; factor and CDR uncertainty adjusted by credibility recursion | Macro triangle/collective; **open** credibility-shrinkage source; does not test a learning model |
| Shi (2017; online 2015), *A Multivariate Analysis of Intercompany Loss Triangles* | DOI [`10.1111/jori.12102`](https://doi.org/10.1111/jori.12102) — **verified** (abstract; OpenAlex/Crossref metadata); key `shi2017intercompany` | Bayesian hierarchical model for intercompany triangles; copula regression joins multiple lines per insurer and hierarchical parameters pool information across insurers; NAIC portfolio shows improved prediction via borrowing strength within and between insurers on training/holdout | Multi-insurer triangle panel (NAIC Schedule P); macro but needs a pool of insurers; strongest direct precedent for cross-insurer pooling; **open** |
| Shi (2013), *A Copula Regression for Modeling Multivariate Loss Triangles and Quantifying Reserving Variability* | DOI [`10.1017/asb.2013.23`](https://doi.org/10.1017/asb.2013.23) — **verified** (abstract; OpenAlex/Crossref metadata); key `shi2013copula` | Elliptical-copula regression across dependent lines of business captures dependence including common calendar-year effects; parametric bootstrap separates model, process and estimation error | Multi-LoB triangles per insurer; **open** for calendar dependence/covariance structure |
| Nieto-Barajas & Targino (2019), *Modelling dependence within and across run-off triangles for claims reserving* | arXiv [`1911.12405`](https://arxiv.org/abs/1911.12405) — **verified** (abstract); key `nietobarajas2019dependence` | Latent autoregressive dependence along development within a triangle; hierarchical priors borrow strength across triangles from different lines of business or companies; Bayesian inference | Multiple macro triangles; no empirical holdout benchmark in abstract; **open** pooling prior |
| Cai, Abdallah & Jeganathan (2025), *Penalized Copula Mixed Models for Intercompany Loss Reserving and Risk Capital* | arXiv [`2509.05426`](https://arxiv.org/abs/2509.05426) (`v2`; also SSRN DOI `10.2139/ssrn.7071773`) — **verified** (full arXiv abstract); key `cai2025penalizedcopula` | Mixed-effects marginal models plus company-specific copula dependence; L1 penalty on fixed effects stabilises tail estimation where observations are limited; two-stage estimation and modified bootstrap; Schedule P results report more stable unpaid-loss decomposition, lower predictive variability than silo/fixed-effect copula benchmarks and lower risk capital | Multi-company macro panel; strongly matches the "thin tail cells" problem; **open** pooling/shrinkage mechanism |
| Charpentier, Guo & Ludkovski (2025), *Functional Analysis of Loss-development Patterns in P&C Insurance* | arXiv [`2510.27204`](https://arxiv.org/abs/2510.27204) — **verified** (abstract); key `charpentier2025functional` | Functional data analysis of 3300+ workers' compensation incremental loss-ratio curves over 24 accident years (NAIC Schedule P); functional depth measures similarity/anomalies by company covariates; PLS on PCA scores completes partially developed curves; functional bootstrap gives joint future-lag uncertainty; probabilistic scores better than CL and predictive intervals reported | Large pooled curve panel; supports functional similarity/pooling; **open** similarity mechanism, but needs a larger pool than 6–33 rows of one triangle and does not use a TFM |

### 3.2 Exposure/premium covariates, calendar-year effects and inflation

| Source | Identifier / status | Mechanism and evidence at source | Data regime and relation to frozen record |
|---|---|---|---|
| Saluz, Bühlmann, Gisler & Moriconi (2015), *Bornhuetter-Ferguson Reserving Method with Repricing* | DOI [`10.2139/ssrn.2697167`](https://doi.org/10.2139/ssrn.2697167) — **verified** (author ICA presentation and SSRN metadata; full paper not read); key `saluz2015repricing` | BF with repricing: a priori expected ultimate `μ_i = p_i θ_0` uses earned premium `p_i` and expected loss ratio; credibility blend of `C_{i,I-i}/β_{I-i}` and `p_i θ_0`; Cape Cod appears as a special case; studies BF/repricing in a credibility framework | Macro triangle + earned premium; directly relevant to exposure/premium prior; **open** prior source; must not collapse into a re-tune of R1 BF/CapeCod level |
| Verrall (2004), *A Bayesian Generalized Linear Model for the Bornhuetter-Ferguson Method of Claims Reserving* | DOI [`10.1080/10920277.2004.10596152`](https://doi.org/10.1080/10920277.2004.10596152) — **verified** (abstract; OpenAlex/Crossref metadata); key `verrall2004bayesianbf` | Bayesian parametric GLM formulation of BF; prior information on row parameters; connects BF to credibility/Bayesian estimators | Macro triangle + prior information; **open** prior/covariate framework |
| Riegel (2022), *An incremental loss ratio method using prior information on calendar year effects* | DOI [`10.1007/s13385-022-00315-3`](https://doi.org/10.1007/s13385-022-00315-3) — **verified** (full text via [PMC9119846](https://pmc.ncbi.nlm.nih.gov/articles/PMC9119846/) and abstract); key `riegel2022incremental` | Additive/incremental loss ratio model with volume measures `v_i` and calendar-year factors `F_q`; external market knowledge enters as prior moments `E(F_q)=f_q`, `Var(F_q)=τ_q²`; derives MSEP and numerical example; volume premium/exposure enters through `E(S_{i,k})=v_i μ_k` | Macro triangle + volumes + calendar prior; **open** exposure/calendar mechanism; requires as-of external calendar information |
| Wahl, Lindholm & Verrall (2019), *The collective reserving model* | DOI [`10.1016/j.insmatheco.2019.04.003`](https://doi.org/10.1016/j.insmatheco.2019.04.003) — **verified** (ScienceDirect abstract); key `wahl2019collective` | Collective micro reserving model with Poisson processes and multiple payments per claim; GLM and double-chain-ladder estimators consistent in an exposure measure; chain ladder recovered asymptotically as a large-exposure approximation | Micro/collective model or macro approximation; exposure measure is central; **open** baseline/consistency mechanism, not a TFM lever |
| Riegel (2026), *A chain ladder method using prior information on calendar year effects* | DOI [`10.1017/asb.2026.10114`](https://doi.org/10.1017/asb.2026.10114) — **verified** (abstract; OpenAlex/Crossref metadata); key `riegel2026calendarprior` | Extends log-normal Mack chain ladder with external information on relative impact of calendar-year effects; EM estimation and standard errors; illustrated on industry data with pronounced calendar-year effects | Macro triangle + external calendar-year prior; **open** calendar-prior correction; needs an as-of external signal |
| De Felice & Moriconi (2023), *Stochastic Chain-Ladder Reserving with Modeled General Inflation* | DOI [`10.3390/risks11120221`](https://doi.org/10.3390/risks11120221) — **verified** (abstract; Crossref metadata); key `defelice2023inflation` | Incorporates explicit general/economic inflation into stochastic ODP chain-ladder and one-year SCR; compares an actuarial approach with a market approach combining claims and interest-rate models | Macro triangle + inflation/market model; **open** inflation mechanism; needs external macro data and assumptions |
| Brydon & Verrall (2009), *Calendar Year Effects, Claims Inflation and the Chain-Ladder Technique* | DOI [`10.1017/S1748499500000749`](https://doi.org/10.1017/S1748499500000749) — **verified** (abstract; OpenAlex/Crossref metadata); key `brydon2009calendar` | Age-period-cohort over-dispersed Poisson experiments show CL has fundamental difficulties under calendar-year effects; recommends examining data and caution in solvency calculations | Macro triangle; **corroborating** diagnostic mechanism, not a repair with a learning model |
| Martínez Miranda, Nielsen, Verrall & Wüthrich (2013), *Double chain ladder, claims development inflation and zero-claims* | DOI [`10.1080/03461238.2013.823459`](https://doi.org/10.1080/03461238.2013.823459) — **verified** (abstract; OpenAlex/Crossref metadata); key `martinezmiranda2013double` | Double-chain-ladder decomposition of CL into claim counts with reporting delay and mean severity; incorporates prior knowledge on zero-claims per underwriting year and claim-development/severity relation | Macro triangle + prior knowledge; **open** prior-information mechanism; illustrates claims-development inflation |
| Taylor (2025), *Chain Ladder Under Aggregation of Calendar Periods* | DOI [`10.3390/risks13110215`](https://doi.org/10.3390/risks13110215) — **verified** (abstract; OpenAlex/Crossref metadata); key `taylor2025aggregation` | Studies whether annual CL assumptions survive when the same data are represented at quarterly frequency; covers Tweedie and Mack CL; finds assumptions are not generally preserved under calendar-period aggregation | Macro triangle, aggregation design; **corroborating** warning about calendar period and row-effect specification |
| Hiabu (2017), *On the relationship between classical chain ladder and granular reserving* | DOI [`10.1080/03461238.2016.1240709`](https://doi.org/10.1080/03461238.2016.1240709) — **verified** (abstract; OpenAlex/Crossref metadata); key `hiabu2017granular` | CL development factors correspond to a histogram estimator of a continuous-time hazard; CL has systematic bias when the row-effect distribution differs across aggregation levels; smooth kernel development factors improve estimation, with an accepted-manuscript note that covariates can be added to the hazard | Macro or granular claims; **open** residual/aggregation-bias mechanism; covariate extension is claim-level/granular |
| Marais & Grove (2026), *Supervising the Chain Ladder* | arXiv [`2609.16552`](https://arxiv.org/abs/2609.16552) — **verified** (abstract); key `marais2026supervising` | Treats CL pattern selection as supervised learning: interpretable penalties/hyperparameters on the CL loss, decay/power data weights, reference-pattern penalty and Whittaker–Henderson smoothing; convex single linear solve; held-out calendar-diagonal validation; worked example on one Schedule P triangle | Macro single-triangle demonstration; **open** pattern-prior/penalty mechanism; not yet multi-triangle or TFM evidence |
| Grove & Marais (2026), *A Multiplicative Loss Function for Chain Ladder* | arXiv [`2609.16561`](https://arxiv.org/abs/2609.16561) — **verified** (abstract); key `grove2026multiplicative` | Volume-weighted squared log-error loss is minimised by the volume-weighted geometric average of individual development ratios; out-of-sample study of **362 Schedule P company-line datasets** supports improved predictive accuracy and reduced slight over-prediction bias vs the usual volume-weighted average | Macro, large Schedule P benchmark; **open** estimator/loss correction; directly relevant to the recorded over-reservation bias but not a TFM |
| Taylor (2026), *A unification of models related to the chain ladder* | arXiv [`2612.14162`](https://arxiv.org/abs/2612.14162) — **verified** (abstract); key `taylor2026unification` | Three-parameter super-model whose parameter selections generate CL, BF, Cape Cod and other derivatives | Macro theory; **open framing** for prior/anchor structure; no empirical test in abstract |
| Avanzi, Lavender, Taylor & Wong (2023a), *On the impact of outliers in loss reserving* | DOI [`10.1007/s13385-023-00356-2`](https://doi.org/10.1007/s13385-023-00356-2) — **verified** (abstract; OpenAlex/Crossref metadata); key `avanzi2023outliers` | Derives impact functions for Mack and BF: incremental claim influence varies widely across a triangle; CL can be shifted by a single outlier; extends to lognormal quantiles | Macro triangle; **open diagnostic/guard** for any residual correction; not a learning model |
| Avanzi, Lavender, Taylor & Wong (2023b), *Detection and treatment of outliers for multivariate robust loss reserving* | DOI [`10.1017/S1748499523000155`](https://doi.org/10.1017/S1748499523000155) — **verified** (abstract; OpenAlex/Crossref metadata); key `avanzi2023robustoutliers` | Two robust bivariate CL techniques based on adjusted outlyingness and bagdistance to detect/treat outliers in past claims data | Macro triangle; **open** robust-residual mechanism; no TFM |

### 3.3 Gradient-boosted/tabular learning in reserving and tabular benchmarks

| Source | Identifier / status | Mechanism and evidence at source | Data regime and relation to frozen record |
|---|---|---|---|
| Duval & Pigeon (2019), *Individual Loss Reserving Using a Gradient Boosting-Based Approach* | DOI [`10.3390/risks7030079`](https://doi.org/10.3390/risks7030079) — **verified** (abstract and full-text key details); key `duval2019gradient` | Combines XGBoost with Mack or GLM in an individual-claims framework using claim payments and policyholder characteristics; 67,203 claims from 60,075 policies (2004–2016); reports high predictive power and stability vs aggregate baselines | Claim-level with rich covariates (large relative to 6–33 macro rows); **open** covariate/feature mechanism, but **not** testable on macro `clrd` triangles without claim data |
| Crèvecoeur, Robben & Antonio (2022), *A hierarchical reserving model for reported non-life insurance claims* | DOI [`10.1016/j.insmatheco.2022.02.005`](https://doi.org/10.1016/j.insmatheco.2022.02.005); arXiv [`1910.12692`](https://arxiv.org/abs/1910.12692) — **verified** (arXiv abstract; published metadata via OpenAlex/Crossref); key `crevecoeur2022hierarchical` | Modular event-layer likelihood integrating claim history and claim-specific covariates; each event layer can be GLM or gradient boosting; runs from aggregate CL as a special case and supports data-driven aggregate-vs-individual choice; simulation robustness study | Claim-level covariates/history; **open** but data-gated; not a 6–33-row macro triangle method |
| Hiabu, Hofman & Pittarello (2023; v3 2025), *A machine learning approach based on survival analysis for IBNR frequencies in non-life reserving* | arXiv [`2312.14549`](https://arxiv.org/abs/2312.14549) — **verified** (abstract); key `hiabu2023survival` | Estimates development factors via a hazard in reversed development time from reporting delay and claim features; Cox proportional hazards vs feed-forward neural network vs XGBoost; simulation and real-data application; coherence across granularities | Claim-level reporting-delay data; **open** covariate/feature mechanism, data-gated |
| Erickson et al. (2025), *TabArena: A Living Benchmark for Machine Learning on Tabular Data* | arXiv [`2506.16791`](https://arxiv.org/abs/2506.16791); DOI [`10.52202/085713-0519`](https://doi.org/10.52202/085713-0519) — **verified** (abstract; OpenAlex/Crossref metadata); key `tabarena2025` | Living tabular benchmark over curated datasets; gradient-boosted trees remain strong on practical datasets; deep learning catches up with tuning/ensembling; TFMs especially strong on smaller datasets; cross-model ensembles are state of the art | General tabular benchmarks, not reserving; **benchmark context**: model-family advantage is data- and tuning-dependent |

### 3.4 TFM fine-tuning, domain adaptation, embeddings and 2025–2026 insurance/foundation-model work

| Source | Identifier / status | Mechanism and evidence at source | Data regime and relation to frozen record |
|---|---|---|---|
| Rubachev, Kotelnikov, Kartashev & Babenko (2025), *On Finetuning Tabular Foundation Models* | arXiv [`2506.08982`](https://arxiv.org/abs/2506.08982) — **verified** (abstract); key `rubachev2025finetuning` | Full fine-tuning of TabPFNv2 aligns query-representation/key-representation dot products with target similarity and sharpens weighting of relevant in-context examples; gains on i.i.d. academic splits, but less stable on datasets with gradual temporal shifts and rich features where prior methods remain better | General tabular; **open mechanism** for similarity weighting; warns temporal-shift instability; no reserving test |
| Tanna, Seth, Bouadi & Sankarapu (2026), *Exploring Fine-Tuning for Tabular Foundation Models* | arXiv [`2601.09654`](https://arxiv.org/abs/2601.09654); DOI [`10.1145/3774904.3792923`](https://doi.org/10.1145/3774904.3792923) — **verified** (arXiv abstract; Crossref/OpenAlex metadata); key `tanna2026finetuning` | Comprehensive fine-tuning study across TALENT/OpenML-CC18/TabZilla: zero-shot TFMs already strong; benefits highly model/data-dependent; meta-learning/PEFT moderate gains under specific conditions; full supervised fine-tuning often reduces accuracy or calibration quality | General tabular; **caution/negative** for naive fine-tuning; not reserving and mostly classification |
| Kim, Jo & Chae (2026), *Parameter-Efficient Distributionally Robust Adaptation of Tabular Foundation Models under Subpopulation Shift* | arXiv [`2610.01143`](https://arxiv.org/abs/2610.01143) — **verified** (abstract); key `kim2026drtfm` | DR-TFM fine-tunes or adds a query-scaling network under distributionally robust objectives, updating 0.016% of TabPFN-3 parameters; improves worst-group accuracy on five tabular benchmarks and ACS Income without true group labels | General tabular classification; **open domain-adaptation mechanism**; not regression/reserving or interval calibration |
| Koloski, Jiang, Pollak & Škrlj (2026), *KnowsTFM: Towards Knowledge-Grounded Tabular Foundation Models* | arXiv [`2606.30258`](https://arxiv.org/abs/2606.30258) — **verified** (abstract); key `koloski2026knowstfm` | Knowledge-informed fine-tuning injects relational/knowledge-graph structural priors into feature-to-feature attention; gains on domain-specific biomedical/cross-domain tasks depend on model scale; matched controls attribute much of nanoscale gains to sparsity of the prior | General/domain-specific tabular; **open mechanism** for injecting domain structure; not reserving |
| Zhang, Zhong, Zhu, Huang et al. (2026), *TabPFN beyond Tabular Data: Calibration and Accuracy on Multimodal Embeddings* | arXiv [`2607.11007`](https://arxiv.org/abs/2607.11007) — **verified** (abstract); key `zhang2026embeddings` | Evaluates TabPFN as a zero-gradient classification head on frozen image/text/audio embeddings over 22,820 episodes; best mean rank on NLL and ECE among nine heads; calibration benefit broad, accuracy advantage conditional on moderate-to-high shots (`k >= 50`) and low dimension (`d <= 32`) and diminishes with scarce labels/high dimension; persists after backbone adaptation | Multimodal embedding classification, not regression/reserving; **open embedding mechanism** with explicit data-regime limits (scarcity/high dimension erode advantage) |
| Tajjar, Pfefferle, Purucker & Hutter (2026), *Towards Pretraining Text Encoders for TabPFN* | arXiv [`2606.04876`](https://arxiv.org/abs/2606.04876) — **verified** (abstract); key `tajjar2026textadapter` | Freezes sentence encoder and TabPFN and trains a lightweight text-to-TFM token adapter, avoiding PCA compression of text embeddings; targets text-cell tabular data | Requires text features (claim narratives); **open data-gated** direction; not macro triangles |

## 4. Mechanism map: what is open, what is closed, and what data regime it needs

| Mechanism | Evidence at source | Data regime it needs | Plausible at 6–33 rows per triangle? | Record status |
|---|---|---|---|---|
| **Pooling across triangles/companies** | Shi 2017 intercompany hierarchical; Cai 2025 penalized copula mixed; Nieto-Barajas 2019 hierarchical priors; Gisler & Wüthrich 2008 | Pool of many triangles/companies observable at the anchor; macro panel (`clrd` has 257 frozen triangles / 639 usable) | **Yes as a structured prior**, not as raw in-context rows: each triangle supplies ~25 rows, the peer pool supplies the prior; anchor-time leakage and heterogeneity are binding | **Open** as classical/hierarchical pooling; **closed** only as TFM in-context fleet rows (E2b) |
| **Hierarchical / credibility shrinkage** | Gisler & Wüthrich 2008; Bühlmann et al. 2009; Shi 2017; Cai 2025 (L1 tail stabilisation) | Aggregate triangles + collective information; designed for scarce individual data | **Yes** if applied to low-dimensional quantities (factor pattern, dispersion, level); needs a credible shrinkage target and holdout guard | **Open** as factor/pattern or parameter shrinkage; R1 level family remains closed to re-tuning |
| **Exposure / premium covariates** | Saluz et al. 2015 BF repricing with earned premium; Verrall 2004 Bayesian GLM BF; Riegel 2022 volume `v_i` + loss ratio; Wahl et al. 2019 exposure-consistent collective model | Aggregate triangle + earned premium/exposure (present in `clrd`) and as-of prior; claim-level if richer covariates | **Moderate at macro level** if exposure is a volume/prior in a classical model; **not** a new TFM signal at 6–33 rows unless cross-triangle prior is learned; avoid re-tuning R1 BF/CapeCod level | **Open** as covariate/volume/prior mechanism; **closed** as R1 exposure-anchored level re-tune |
| **Calendar / inflation effects** | Riegel 2022, 2026 calendar-year priors; Brydon & Verrall 2009; Martínez Miranda et al. 2013; De Felice & Moriconi 2023; Shi 2013 common calendar dependence; Taylor 2025 aggregation | Macro triangle + external calendar-year/inflation/industry information observable as of anchor; more calendar years/longer triangles help | **Moderate for classical calendar prior** on pooled/industry data; **low for TFM feature distillation**; single triangle has only ~10 calendar years and external macro series are small | **Open** as calendar/inflation prior correction; not tested in the frozen record |
| **Embeddings / similarity weighting** | Rubachev 2025 (fine-tuning aligns query-key similarity weighting); Zhang et al. 2026 (embedding-head calibration, regime-limited); Charpentier et al. 2025 functional-depth similarity; Siu 2025 title only (not relied on); existing WeightedPFN `xia2026weighted` requires new pretrained weights | Triangle/curve embeddings plus a peer pool; or claim-level embeddings with many labeled examples | **Moderate low–moderate** only as weights for classical pooling/credibility, not as a reserve predictor; risk that embeddings merely proxy LOB/size | **Open** as prior-weight mechanism; **closed** as #23 missed-unit detector and E2b TFM context |
| **Residual / prior correction** | Hiabu 2017 aggregation/hazard bias; Marais & Grove 2026 supervised pattern penalties; Grove & Marais 2026 multiplicative loss/geometric factor; Riegel 2022/2026 prior corrections; Avanzi et al. 2023a,b outlier impact/robustness; Duval & Pigeon 2019 claim-level XGBoost+GLM/Mack | Macro rolling-origin triangles (held-out diagonals) for pattern/loss corrections; claim-level for covariate residual models | **Yes at macro level** for low-dimensional estimator/pattern/reference corrections (Grove & Marais 362 datasets; Marais & Grove one triangle); **low** for a TFM residual model fitted inside 6–33 rows; claim-level residual model needs claim data | **Open** as pattern/estimator/prior correction; must not become R2 bounded target or P2 hurdle re-tune |
| **TFM fine-tuning / domain adaptation** | Rubachev 2025; Tanna 2026 (full SFT often hurts accuracy/calibration); Kim 2026 DR-TFM; Koloski 2026 KnowsTFM; Tajjar 2026 text adapter | GPU/training budget; labeled datasets; temporal-shift stability needs validation | **Not at 6–33 rows per triangle**: gains are model/data-dependent, temporal shifts are less stable, and no reserving small-n evidence exists; requires new spend/pre-registration and new data for domain adaptation | **Open methodologically but not authorised/not first**; fine-tuning pilot is parked, not a closed outcome route |
| **Gradient-boosted / tabular benchmarks** | Duval & Pigeon 2019; Crèvecoeur 2022; Hiabu et al. 2023; existing Guo 2026; existing BeyondArena 2026 (sub-100 rows out of scope); existing CDE benchmark 2026 (n=50–20,000; calibration drifts); TabArena 2025 | Claim-level rich data or large tabular panels; macro benchmark needs enough rows and honest temporal/grouped splits | **Not at 6–33 rows** as a direct predictor; claim-level mechanisms have published support at thousands of claims; macro evidence is mainly estimator/classical or point-accuracy neural nets | **Open** claim-level/data-gated; direct TFM reserve replacement is **closed** |
| **Dispersion / tail prior** | Gisler & Wüthrich 2008/ Bühlmann 2009 credibility MSEP; De Felice 2023/Riegel 2026 calendar risk; existing Lhaut & Lopez 2026 GP tail (`arXiv:2606.14268`); existing Van Oirbeek 2026 identification limits | Long-tail data beyond the observed triangle; many triangles for dispersion pooling; external tail factors | **Low at 6–33 rows on 10×10 `clrd`**: no tail beyond longest observed age; pooling dispersion across triangles is possible but closely overlaps closed distribution routes | **High-risk open**, lower priority; must not re-tune R2/R3/P2/P3/widening or calibration/conformal wrappers |
| **Claim-level covariate distillation / hierarchical reserving** | Duval & Pigeon 2019; Crèvecoeur 2022; Hiabu et al. 2023; existing Blier-Wong 2026; existing Richman & Wüthrich 2026 individual claims | Real claim-level data with covariates/case estimates/payment history (and optionally text/images) plus data rights | **No on the frozen macro triangles**; **yes on rich claim-level data**, but the Q1 synthetic payment-only file is closed and has no richer covariates | **Data-gated**: new data rights/owner/pre-registration needed; not one study on the frozen cohorts |

**The small-n conclusion.** At 6–33 rows per triangle, a TFM cannot reliably learn the development pattern
from the triangle itself — that is the measured depth-bias/extrapolation failure and the reason #25 row
expansion did not move the tail. What can plausibly work at this scale is **not** another TFM prediction of
reserve cells, but a **low-dimensional prior, weight or correction** estimated primarily from pooled
triangles/industry information and shrunk toward the classical estimator. Everything that is genuinely
claim-level (covariate distillation, hierarchical event layers, reporting-delay models, text/narrative
features) requires claim-level data that the frozen record does not authorise and the public synthetic Q1
file cannot supply with covariates.

## 5. Candidate research ideas (ranked)

Ranked by (published mechanism support × fit to 6–33-row regime × distinctness from closed routes) ÷ data
and compute cost. Each entry names the first falsifier **before** any run; the one future pre-registered study
would select only one primary endpoint and bar.

### Candidate 1 (recommended) — TFM-embedding credibility weights for classical age-to-age factors

**Idea.** Keep the classical ODP/Mack arithmetic and its extrapolation. For each triangle T at an anchor,
build the leave-one-out peer pool of triangles observable by that anchor (same portfolio, line-of-business
and maturity strata; anchor-time observability enforced). Represent each triangle/development-profile with
TFM embeddings (or a frozen embedding summary) and compute similarity weights over peers. Map weights into an
empirical-Bayes/credibility shrinkage of T's age-to-age factors toward the weighted peer pattern; keep the
reserve and intervals from the classical model with the shrunk factors. This is **embedding credibility
weights**, not a TFM reserve and not E2b context rows.

**Why open and grounded.** Gisler & Wüthrich (2008), Bühlmann et al. (2009), Shi (2017) and Cai et al. (2025)
establish credibility/hierarchical borrowing strength for macro reserving; Charpentier et al. (2025) show
functional similarity/pooling across 3300+ curves with better probabilistic scores than CL; Rubachev et al.
(2025) show TFM fine-tuning improves query-key target-similarity weighting (in general tabular data); Zhang
et al. (2026) show a TFM embedding head can be well calibrated in defined regimes. E2b showed cross-triangle
information had raw signal (closer-than-CL rose from 38.8% to 50.0%) but raw rows caused mean-error blowups and
a broken null guard — which argues for structured, shrunk peer weights rather than raw TFM context.

**Data requirement.** Pooled `clrd` triangles (639 usable; 257 in the frozen 464-unit cohort) plus their
observed cells, lines/companies and anchors; no new data download. Peer weights must respect anchor-time
observability and exclude T itself; embedding extraction/fits cost should be priced in the pre-registration
(local/CPU where possible, no paid API). Must retain the frozen cohort's triangle-cluster inference.

**First falsifier.** Pre-register one primary endpoint on the frozen paired cohort (or a pre-declared held-out
diagonal set) such as paired absolute log-error / interval score or closer-than-CL rate with triangle-cluster
95% CI and the recorded noise floor. Compare against **two controls on the same units**: (i) simple
LOB/size/uniform empirical-Bayes credibility shrinkage, and (ii) a permutation control preserving peer-pool
size but shuffling embedding-to-triangle assignment. **Falsifier:** if the embedding-weighted credibility
prior does not beat both controls by more than the pre-declared noise floor (paired CI excluding zero) and/or
fails a pre-stated mean-error blowup guard, embedding similarity adds no reserving signal; close and do not
scale. Secondary guard: if only the level/exposure-anchor changes help while the factor-pattern shrinkage does
not, that is an R1-family effect and the route is rejected, not re-tuned.

**Plausibility at 6–33 rows.** Moderate: the prior comes from the peer pool, not from fitting a large model
inside one triangle; but the effective peer pool after anchor-time restriction may be small and embeddings may
mostly proxy LOB/size. The permutation and metadata controls are designed to detect exactly that.

### Candidate 2 — TFM/ML-supervised reference prior and shrinkage for the CL pattern (prior for age-to-age factors)

**Idea.** Treat the age-to-age factor pattern as a regularised supervised problem (Marais & Grove 2026; Grove
& Marais 2026): use a reference-pattern penalty with recency/volume weights and held-out calendar-diagonal
validation; use a TFM/tabular model only to supply a low-dimensional prior/reference pattern or penalty
hyperparameter from triangle-level covariates/embeddings, heavily shrunk to the classical pattern (or use the
geometric/log-error loss as the classical baseline). Validate on deep anchors, not only near-ultimate anchors.

**Why open and grounded.** Hiabu (2017) shows CL is a histogram hazard estimator with systematic aggregation
bias; Marais & Grove (2026) formalise supervised pattern penalties and held-out diagonal validation; Grove &
Marais (2026) find geometric volume-weighted factors improve accuracy and reduce slight over-prediction bias
across 362 Schedule P company-line datasets; Taylor (2026) unifies CL/BF/CapeCod anchors. This is a **prior
for age-to-age factors**, not a re-tune of the closed R1 level family.

**Data requirement.** Pooled `clrd` triangles with multiple rolling-origin anchors and held-out diagonals;
ideally deeper development histories than the frozen 1–3-step fleet to test the measured +3.2%/step depth
bias. CPU-only if a simple prior/reference-pattern form is used; no new data required for the `clrd` version.
Schedule P external data would need a separate data decision.

**First falsifier.** On pre-registered rolling-origin held-out diagonals, compare (a) TFM-informed reference
prior + shrinkage, (b) simple global/LOB reference pattern shrinkage (no TFM), (c) geometric/log-error CL, and
(d) raw CL. **Falsifier:** if (a) does not beat (b) by more than the pre-declared paired noise floor on the
primary out-of-sample score, the TFM prior adds nothing beyond classical pattern shrinkage; if neither (a) nor
(b)/(c) beats raw CL on held-out diagonals and reduces the positive depth-overprediction slope, close the
pattern-shrinkage route. Any claimed gain must not be produced only by near-ultimate anchors (the recorded
anchoring trap).

**Plausibility at 6–33 rows.** Moderate for the classical geometric/reference shrinkage (Grove & Marais
evidence is across triangles and uses 10×10 macro triangles); low–moderate for the TFM prior component until
it beats the simple reference pattern. This is the natural control built into Candidate 1's programme.

### Candidate 3 — Calendar-year / exposure prior correction with TFM feature distillation (covariates/feature distillation)

**Idea.** Fit classical ODP/Mack and add a low-dimensional, shrunk prior for calendar-year factors/residuals
from external as-of information (industry-year effects, public inflation indices, exposure/premium volumes)
following Riegel (2022, 2026), De Felice & Moriconi (2023) and Saluz et al. (2015); use a TFM only to distil a
small number of covariate interactions/feature weights into the prior, never to predict the reserve directly.
Evaluate on held-out calendar diagonals using only information observable at the anchor.

**Why open and grounded.** Calendar-year effects and inflation distort CL (Brydon & Verrall 2009; Martínez
Miranda et al. 2013; Taylor 2025); prior moments on calendar-year factors improve classical MSEP formulas
(Riegel 2022, 2026); exposure/premium enters BF/credibility (Saluz et al. 2015; Verrall 2004) and the
collective model (Wahl et al. 2019). This is **residual/prior correction + covariates/feature distillation**,
not the closed R1 BF/CapeCod level re-tune or P2 paid hurdle.

**Data requirement.** Pooled `clrd` triangles with earned premium (`EarnedPremium` in the bundled package
data), calendar periods and as-of industry-year aggregates; optionally a public inflation index (free data,
must be declared before the run). Individual triangle alone has ~10 calendar years; needs the panel and
strict as-of alignment. Claim-level covariate distillation requires richer claim data and is data-gated.

**First falsifier.** Compare classical CL/ODP + calendar/exposure prior vs (i) base CL/ODP, (ii) the same
classical prior without TFM-distilled features, and (iii) a TFM-distilled prior. **Falsifier:** if the
classical calendar/exposure prior does not improve held-out score/tail behaviour over base CL/ODP, close the
prior mechanism; if the TFM-distilled variant does not beat the no-TFM classical prior by the pre-declared
noise floor, the TFM feature-distillation claim is closed and only the classical mechanism may be reported.
Guard: no future calendar information may enter features; do not re-use the R1 level target.

**Plausibility at 6–33 rows.** Low for the TFM distillation component; moderate for the classical
calendar/exposure prior on a pooled panel (needs industry-year pooling and shrinkage). Likely best as a
classical manuscript or a later arm, not the first TFM test.

### Candidate 4 — Gated residual correction / gated stacking with classical base

**Idea.** Keep CL/Mack/ODP as the base; allow a TFM or tabular residual model to predict only a small
multiplicative residual correction to classical factors/linear predictor, gated by pre-registered observables
(maturity, triangle size, LOB, embedding distance) and shrunk toward zero when the gate is low. This is a
gated residual correction rather than a TFM reserve replacement; a static blend or ungated residual is not the
claim.

**Why open and grounded.** Duval & Pigeon (2019) combine XGBoost with Mack/GLM at claim level; Hiabu (2017)
exposes systematic bias in the classical hazard estimator; Avanzi et al. (2023a,b) show residual/outlier
sensitivity and robust alternatives; Rubachev et al. (2025) support learned similarity weighting. It must be
distinguished from E2b (no cross-triangle context rows), closed direct TFM predictions, and closed distribution
wrappers.

**Data requirement.** Pooled macro triangles with leave-one-triangle-out training for the residual model/gate
(or claim-level data for the richer version). On 6–33 rows per triangle alone, expected low signal; could use
the recorded TFM residuals only as a diagnostic, not a new closed-route re-run.

**First falsifier.** Nested held-out triangle split: gate+correction must beat (i) static classical base,
(ii) ungated correction, and (iii) a metadata-only gate on the pre-registered out-of-sample score/coverage,
without violating a pre-stated mean-error blowup guard or width cap. **Falsifier:** if gate discrimination vs
permutation is no better than chance or the correction fails the mean-error/width guard, close; do not turn
the gate into a meta-learner blend of already-closed TFM arms.

**Plausibility at 6–33 rows.** Low; higher only with pooled/claim-level residual training. Ranked below
Candidates 1–2 because it risks being a meta-learner and because the direct TFM residual signal was negative.

### Candidate 5 (lowest) — Dispersion / tail prior for classical Mack/ODP intervals

**Idea.** Pool residual dispersion/tail parameters across triangles (credibility/hierarchical model) and/or
use a TFM scalar prior from triangle features/embeddings to inform Mack/ODP-bootstrap dispersion/tail
uncertainty; evaluate realised coverage and tail miss on held-out triangles with a pre-stated width cap. It is
**not** a conformal wrapper, threshold ladder, widening recipe or new predictive-distribution family.

**Why open and grounded.** Credibility MSEP recursions (Gisler & Wüthrich 2008; Bühlmann et al. 2009),
calendar-risk effects (Riegel 2026; De Felice & Moriconi 2023) and outlier influence (Avanzi et al. 2023a,b)
all support uncertainty/dispersion modelling; existing prior-art verified Lhaut & Lopez (2026) (`arXiv:2606.14268`)
supports covariate-dependent GP tail estimation. Identification results already in the record
([`vanoirbeek2026paidtriangles`], [`vanoirbeek2026conditional`]) warn that amount-only variance changes cannot
repair a displaced predictive centre.

**Data requirement.** Longer development/tail histories than `clrd` 10×10 provides, plus many triangles for
dispersion pooling. The frozen 464-unit cohort has no tail beyond the longest observed age, so this cannot be
properly tested there without new tail data; claim-level tail data is data-gated.

**First falsifier.** On held-out longer-development triangles, require 90/95 empirical coverage improvement
above the pre-declared noise margin, reduction of upper-tail miss, and median width within the pre-stated cap
vs Mack/ODP baseline; TFM dispersion prior must beat a simple triangle-feature/constant dispersion model by
more than the noise floor. **Falsifier:** if coverage improves only via width, or TFM prior does not beat the
simple dispersion baseline, close. High overlap risk with closed R3/P3/widening/calibration routes; do not
re-tune any of them.

**Plausibility at 6–33 rows.** Low on the frozen cohort; only at larger/longer data. Not the first study.

### Not ranked — data-gated claim-level covariate distillation / hierarchical reserving

Duval & Pigeon (2019), Crèvecoeur et al. (2022), Hiabu et al. (2023), and existing Blier-Wong (2026) /
Richman & Wüthrich (2026) make the strongest published case for ML/tabular methods adding claim-level
covariates, reporting-delay structure and hierarchical event layers. That is a real mechanism — but it needs
real claim-level data with covariates/case estimates/text and data-rights decisions; the Q1 pilot used a public
synthetic payment-only file and closed REFUTED / No-go on that regime. It is not a next study on the frozen
`clrd` triangles and does not authorise a new data request by itself.

## 6. Honest negatives, unproven claims and what was not reached

**What remains unproven.**

- **No TFM-on-triangles positive evidence was found.** The bounded search found no primary source measuring a
  TFM's incremental value inside a classical reserving method at 6–33 rows per triangle. The existing insurance
  TFM evaluation is negative on pricing ([`deprez2026tabpfn`](../references.bib)), and our macro + Q1 negative
  record remains the nearest reserving measurement. Absence from this search is not proof of absence.
- **The candidate mechanisms are hypotheses, not findings.** Credibility pooling across triangles works in
  classical literature (Shi 2017; Cai 2025; Gisler & Wüthrich 2008); functional similarity works on 3300+
  curves (Charpentier 2025); geometric factors improve 362 Schedule P datasets (Grove & Marais 2026) — but
  none of these is a TFM result and none has been tested on our frozen cohort.
- **TFM embedding similarity may be mostly metadata.** Rubachev et al. (2025) show fine-tuning sharpens
  similarity weighting in general tabular data and Zhang et al. (2026) show embedding-head calibration
  advantages that shrink with scarce labels/high dimension; neither shows a reserving signal. The LOB/size
  metadata and permutation controls are load-bearing.
- **Fine-tuning is not a free upgrade.** Tanna et al. (2026) report full supervised fine-tuning often reduces
  accuracy or calibration; Rubachev et al. (2025) find temporal-shift instability; Kim et al. (2026) is
  classification worst-group accuracy. There is no small-n reserving fine-tuning evidence, and the internal
  fine-tuning pilot is parked (not an outcome-closed route, but no spend is authorised).
- **Identification and tail limits remain.** Existing record sources
  ([`vanoirbeek2026paidtriangles`], [`vanoirbeek2026conditional`]) report that a single paid triangle identifies
  limited components and that one-sided displacement is not repaired by changing an amount-only variance law;
  calendar/aggregation caveats (Brydon & Verrall 2009; Taylor 2025) mean any calendar prior needs external
  as-of information. These are reasons to keep the classical model and test low-dimensional priors, not reasons
  to re-open closed distribution wrappers.
- **Cross-triangle leakage and blowups are the main failure modes.** E2b showed raw cross-triangle context
  gave a raw signal but mean-error blowups and a broken context-only null; any Candidate 1/2/4 design must
  keep leave-one-triangle-out, anchor-time observability and a permutation/metadata control from the first
  line, and the frozen record makes no CAS data-clearance claim for external publication of `clrd`-derived
  results.

**Unverified or metadata-only items (not used as evidence).**

- Siu (2025), *Threshold Autoregressive Nearest-Neighbour Models for Claims Reserving*, DOI
  [`10.1016/j.ecosta.2022.03.006`](https://doi.org/10.1016/j.ecosta.2022.03.006) — **unverified**: title,
  venue and DOI resolved via Crossref/OpenAlex; abstract/full text not reached in this pass, so no mechanism
  claim is made.
- Ang & Lee (2022), *Hierarchical Bayesian Gaussian process regression model for loss reserving using
  combinations of squared exponential kernels*, DOI [`10.1016/j.insmatheco.2022.03.008`](https://doi.org/10.1016/j.insmatheco.2022.03.008)
  — **unverified**: bibliographic metadata resolved; abstract/full text not reached; not relied on.
- *LSTM-Based Detection of Structural Breaks in Property Insurance Loss Reserving: A Climate-Informed
  Approach*, arXiv [`2606.11463`](https://arxiv.org/abs/2606.11463) — identifier resolves to a white-paper
  research programme with hypothesised 15–20% improvements and no completed empirical validation reached;
  **unverified** as evidence.
- `arXiv:2509.08122` (credibility transformer / in-context similar instances) was marked verified in the
  prior-art audit ([`../results/prior-art/FINDINGS.md`](../results/prior-art/FINDINGS.md)) but was not re-read
  in this pass; it is not newly relied on here.

**Screened web/practitioner items without a DOI/arXiv identifier (not evidence).**

- Guszcza (2008), *Hierarchical Growth Curve Models for Loss Reserving*, CAS Forum — PDF found via search;
  no persistent identifier, not cited as evidence.
- Shi & Hartman (2014), *Credibility in Loss Reserving*, CAS Forum — no persistent identifier, not cited.
- Morris (2016), *Hierarchical Compartmental Models for Loss Reserving*, CAS E-Forum — no persistent
  identifier, not cited.
- CAS working party initial-expected-loss-ratio / BF practice notes — practitioner context only, no
  identifier, not cited.
- SCOR Foundation *Triangle-Free Reserving* project page (2025–2028) — project description only, no
  identifier, not cited.
- Blog/vendor pages (e.g. Prior Labs recipe pages, The Actuary / Actuary.info summaries, R-bloggers
  `mlreserve` post) — not primary evidence; vendor documentation already recorded in
  [`../results/conditions/FINDINGS.md`](../results/conditions/FINDINGS.md) was not re-read for this scan.

## 7. Reference keys added to `references.bib`

Existing keys reused from the frozen record/bib: `deprez2026tabpfn`, `blierwong2026foundation`,
`xia2026weighted`, `guo2026hyperparameters`, `beyondarena`, `cde2026benchmark`, `vanoirbeek2026paidtriangles`,
`vanoirbeek2026conditional`, `taylor2023modelerror`, `cai2025multivariate`.

New verified entries appended to [`../references.bib`](../references.bib), deduplicated by DOI/arXiv identifier:
`gisler2008credibility`, `buhlmann2009recursive`, `shi2017intercompany`, `shi2013copula`,
`nietobarajas2019dependence`, `cai2025penalizedcopula`, `saluz2015repricing`, `verrall2004bayesianbf`,
`riegel2022incremental`, `wahl2019collective`, `riegel2026calendarprior`, `defelice2023inflation`,
`brydon2009calendar`, `martinezmiranda2013double`, `taylor2025aggregation`, `hiabu2017granular`,
`marais2026supervising`, `grove2026multiplicative`, `taylor2026unification`, `charpentier2025functional`,
`duval2019gradient`, `crevecoeur2022hierarchical`, `hiabu2023survival`, `avanzi2023outliers`,
`avanzi2023robustoutliers`, `tabarena2025`, `rubachev2025finetuning`, `tanna2026finetuning`, `kim2026drtfm`,
`zhang2026embeddings`, `tajjar2026textadapter`, `koloski2026knowstfm`.

## 8. Provenance

- This note: `docs/discovery-mechanism-scan.md`. Literature discovery and mapping only — no model fit, no GPU,
  no API token/spend, no result recomputed, no closed route changed.
- All external claims are from the cited abstracts/full text read on 18 December 2026 through the routes
  recorded in §2; identifiers were resolved through arXiv, Crossref and/or OpenAlex. Items that could not be
  reached or lack a DOI/arXiv identifier are segregated in §6 and are not used as evidence.
- Candidate bars and falsifiers in §5 are proposed discovery-stage criteria for a future pre-registration, not
  pre-registered bars and not a verdict on any experiment.
