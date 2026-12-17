# Project description

*A description of what this project does, detailed enough for a third-party developer to follow it.
Everything here is verifiable from the repository. (The filename is historical; there is no hackathon
submission.)* **Project record frozen 17 December 2026.**

## What it is

**Loss reserving as a prediction problem.** A loss triangle is the actuarial object nobody treats as tabular:
accident periods down the side, development periods across the top, and a lower half that is unknown — and
that unknown region *is* the reserve. Current practice does not model it: it is arithmetic on selected
development factors, with uncertainty added afterwards by an analytical formula (Mack) or by simulation (the
ODP bootstrap).

This project reframes every cell of the lower triangle as a **supervised target**, with features restricted to
what a valuation date could actually have known, and hands the whole triangle to **TabPFN-3.5** — which returns
the complete predictive distribution of the reserve in a single forward pass, on a CPU, with no tuning and no
API calls. The comparison is against the Casualty Actuarial Society's own `chainladder` package: Chain Ladder,
Mack's method, and the ODP bootstrap.

Built with TabPFN-3.5 (`tabpfn` 9.0.0).

## What a third-party developer can run

```bash
git clone https://github.com/IFoA-ADSWP/tabpfn-reserving && cd tabpfn-reserving
python -m venv .venv && . .venv/bin/activate && pip install -e .
export TABPFN_TOKEN=...                        # a Prior Labs token; the first run downloads the 3.5 weights

python -m tabpfn_reserving abc --distribution   # reserve + its distribution + a figure + a run record
python -m tabpfn_reserving abc --direct         # the same, without the recursion (see below)
python -m tabpfn_reserving abc --backtest       # scored against what actually developed
pytest -q tests/                                # 144 tests, ~10-30 s, no token and no model fit needed
```

Data ships inside the pinned `chainladder` package — the CAS Loss Reserve Database is 775 real triangles, so
nothing is downloaded and nothing is vendored. Every run writes a record: the command, the git revision,
package versions, a fingerprint of the matrix it used, wall-clock, the distribution route, any errors, and the
draws themselves.

## What it found

The repository is organised around one rule: a number is not a result until it reproduces, and the baseline
must reproduce the incumbent before any comparison means anything.

- **The arithmetic is verified, not asserted.** The hand-written Chain Ladder reproduces the CAS package's own
  `ibnr` **to the pound** — ratio 1.000 on three triangles, and per column on a two-column sample.
- **The distribution is real.** `output_type="full"` returns the model's own bar distribution (bin edges and
  weights); draws are taken from it by inverse-CDF sampling. An earlier version interpolated a 15-level
  quantile grid, which clamped the tail — the 99th percentile was understated by **62%**.
- **The point estimate is not competitive, and the repository says so first.** Over **464 paired evaluations**
  across 639 real triangles, the model was closer than Chain Ladder on **38.8%** of them (triangle-cluster
  95% CI [34.1, 43.4], binomial [34.4, 43.2]), with a median error
  of 162.6% against the incumbent's 121.3%, while moving the reserve by a median of 142% of Chain Ladder's.
  It loses at every horizon measured.
- **Why it fails is measured, and that is the most useful thing here.** Predicting a triangle is recursive —
  predict a step, feed your own answer back, repeat. Scoring every step against *how deep into the projection
  it sits* shows the model is **unbiased where it has training examples and biased +3.2% per step (se 0.36%)
  where it extrapolates**, compounding to ×1.33 over nine steps against a measured ×1.67. Deleting the
  recursion removed the compounding entirely: the same model, features and settings went from +66.8% to −1.2%
  on `abc`.
- **A trap worth more than the number.** Anchored at the last three valuation dates, the deepest measurable
  step is two development periods and that bias reads **−0.0018 (se 0.0030)** — flat, and the effect looks
  absent. Anchored nine years back, the same triangle reads **+0.0190 (se 0.0016)**. A backtest that ends near
  the ultimate cannot see what production does, and it reports a flat line while doing so.
- **Calibration is poor, and it is measured rather than assumed.** Over 464 fleet evaluations the intervals
  under-cover at **every** nominal level — 39.2% at 50, 59.9% at 75, 78.0% at 90, 84.7% at 95, at z between
  −4.4 and −6.1 using the triangle-cluster bootstrap SE (or −4.8 to −6.6 under the independent binomial SE;
  the 464 units sit in 257 triangles) — and not because they are narrow (the median 90% interval is 4.55
  times the point estimate). Whole-triangle resampling (B = 10,000, seed 20261214) widens every interval
  modestly (design effects 1.08–1.20, ICC 0.06–0.28) and changes no conclusion.
  The actual future exceeds the sampled median in **67.7%** of cases, so this is a systematic low centring, the
  same failure the point estimate shows from the other side. `results/fleet/COVERAGE.md`,
  `results/runs/20261214-223000_cluster-inference/FINDINGS.md`.
- **And it is not only this model — which was the entry's largest open question.** Mack's method and the ODP
  bootstrap were measured on the **identical** 464 units. All three under-cover, and at the levels a risk margin
  is actually read **Mack's is the worst of the three**: 74.6% at nominal 90% and 79.3% at nominal 95%, against
  the model's 78.0% and 84.7%, with the bootstrap best at 87.1% and 90.9% while still outside 2 SE at three of
  four levels. The failures are shared rather than distinctive — at 95%, of the 71 units the model misses, Mack
  also misses 37. So the honest comparative claim is the reverse of the one the entry feared it might have to
  make: this model's intervals are miscalibrated *like the standard method's*, and at the levels that matter
  they are less miscalibrated than Mack's. `results/runs/20260919-three-method-coverage/FINDINGS.md`.
  **Attributed, in `results/prior-art/FINDINGS.md`:** the neural-reserving literature scores distributions but
  does not measure their interval *coverage*. The mixture-density line's own metrics are the quantile (pinball)
  score at 75% and 95% and a log score, and its risk margins are compared against the simulator's empirical
  margins by eye, not against realised outcomes, so no coverage rate is reported in it; the working party's own
  uncertainty paper estimates error components as coefficients of variation and reports no coverage either
  (`results/prior-art/FINDINGS.md` §1.2a). No source we could find evaluates a foundation model on loss
  triangles — so this measurement is the entry's own. What is **not** ours is the mechanism behind the one-sided
  miss (the bucket grid fixed on the pretraining prior and rescaled to the training target's mean and sd is the
  vendor's own documented behaviour) or the general result that a tabular foundation model's distribution is
  well calibrated at small n and drifts at larger n, which has been published for i.i.d. tabular regression from
  n = 50 upward (`arXiv:2603.26611`).
- **The failure is one-sided, and we know the mechanism.** Over all **464** units, **13.8%** have their truth above
  the model's own 95% upper bound against a nominal 2.5%, while only **1.5%** fall below. The mechanism is
  documented *and* verified in the installed code: the regression distribution is a bucket grid **fixed on the
  pretraining prior**, rescaled at inference to the training target's mean and standard deviation — so what you
  predict sets the grid's shape. A free arithmetic check confirms the direction: the truth leaves the range of
  training labels the fit was shown on **21.1% of units** (5.3% of cells), one-sided upward.
  `results/fleet/CALIBRATION.md`, `results/runs/20260919-target-support/`, and the figure
  `results/figures/tail_asymmetry.png`.
- **Three explanations were tested and closed, not argued away.** It is not the **column** (paid 36.2% against
  incurred 38.2%, paired −1.9% inside a 2.3pp floor), not the **configuration** (the vendor's two documented
  changes move the *centre* and never the tail), and not the **target's unit** (amounts, ratios, a
  Chain-Ladder-relative delta and recursive stepping all fail). `results/runs/20260919-column-comparison/`,
  `results/runs/20260919-config-cells/`.
- **The pre-registered repair programme closed without a repair.** Seven routes were tested with bars fixed
  before the runs: **R1** exposure-anchored BF/CapeCod level repair (#35) is **UNRESOLVED** — paired
  closer-than-BF 42.0% (binomial 95% CI [37.53, 46.52]; cluster [37.32, 46.69]); median move off Chain Ladder
  rose to 305.5% and median absolute error was 288.1% vs BF 201.4% and Chain Ladder 121.3%. **R2** bounded
  target failed: 95% coverage 88.0% → 70.7% and upper-tail miss 12.0% → 29.3% on 75 paired units. **R3**
  threshold-ladder distribution (#38) is **REFUTED / No-go**: 90/95 coverage 79.5% / 84.3% against bar-bins
  78.0% / 84.7%, upper-tail miss 13.1% at 95% and 9.3% at 99% (baseline 13.8% / 6.2%), pinball and CRPS worse;
  A4 is closed and the ladder is not to be re-tuned. The **#23** embedding detector was an **UNRESOLVED null
  pilot** (100 units, AUCs 0.385–0.499, all cluster CIs include 0.5). **P2** per-cell paid-increment hurdle
  (#44) is **REFUTED / No-go**: on 455 increment-complete units, 90/95 coverage 79.3% / 85.7% vs paired paid
  bar-bins 81.8% / 88.8%; median pinball 195.8 vs 105.4 and median CRPS 305,391 vs 300 (means dominated by
  extreme log1p severity draws); both falsifier conditions hit, and the route is closed. **P3** ordered /
  cluster-blocked conformal recalibration (#45) is **REFUTED / No-go** on its width cap: held-out mean
  coverage gap fell from 10.44% to 3.22% (recorded widening 4.3%, permutation placebo p=0.0010), 90/95
  coverage reached 92.4%/98.7%, and horizon-3 gap fell from 14.5% to 5.2%, but median interval width
  exceeded the pre-stated recorded-widening cap at 50/75/95 (7,307 vs 4,631 at 95%); the width-cap falsifier
  hit and the route is closed. **E2b** fleet-as-context (#10) is **REFUTED / No-go**: up to 256 transition
  rows from other triangles raised closer-than-CL to 50.0% vs 38.8% and lowered median error to 126.5% vs
  162.7%, but mean absolute error blew up to 46,696% vs Chain Ladder 476.9% and the R3 context-only nulls
  beat the self-fit (45.7% / 43.8% vs 38.8%) → guard broken; the route is closed without interpretation as a
  win. Full record: `docs/preregistration-structural-extrapolation.md`, `docs/preregistration-paid-hurdle.md`,
  `docs/preregistration-ordered-conformal.md`, `docs/preregistration-fleet-context.md`,
  `results/runs/20261215-212211_r3-ladder/FINDINGS.md`,
  `results/runs/20261216-005328_paid-hurdle/FINDINGS.md`,
  `results/runs/20261216-013917_ordered-conformal/FINDINGS.md`,
  `results/runs/20261217-014601_fleet-context/FINDINGS.md`.
- **Where this regime sits relative to the evidence.** A fit sees **6–33 training rows** (median 25) — below the
  floor of *both* benchmarks the vendor's claims rest on: BeyondArena excludes sub-100 rows and TabArena leaves
  sub-500 for future work — and the vendor's documentation states **no row floor**. So this is a regime their
  evidence does not reach rather than one their evidence refutes; and their own report expects *parity with tuned
  conventional models* on temporal and grouped splits, which is the shape we measured.
  `results/conditions/FINDINGS.md`.
- **No speed claim.** The classical methods are faster: Mack **0.13 s** and the ODP bootstrap **0.38 s** per
  triangle against the model's ~13 s, i.e. 25–35× the other way. A pre-registered bar asked for the speed win and
  is recorded as **falsified** rather than re-scoped. `results/runs/20260919-pricing/pricing.md`.
- **Determinism and noise are stated.** The same command twice gives the same reserve to the pound; the point
  estimate does not depend on the seed; the draw noise floor is ~1.6% on the median at 300 draws.

## What it does not do

Stated because a judge should not have to find out:

- No tail factor: the reserve stops at the longest development age observed in the triangle.
- No correlation between cells, so the joint distribution is missing the correlation a triangle actually has.
- The fleet measures horizons 1–3. A 10×10 triangle has exactly one unknown diagonal, so single-triangle
  validation cannot reach the nine steps production asks for; that gap is documented rather than papered over.
- 136 of the 775 fleet containers are not proper triangles (companies with short histories, or gaps) and are
  refused visibly rather than silently reduced.

## Why it is worth reading

Not because the model wins — it does not. Because the project answers *when a tabular foundation model should
not be trusted on a sequential actuarial problem*, with a diagnostic anyone can re-run on their own triangle
in one command, a clean zero intercept that shows the measurement works, and the false-negative trap that
nearly hid it. The pre-registered repair routes were tested and closed without fixing the distribution: that
negative measurement, and the honest accounting of where the model fails, is the contribution.

## Running it on your own triangle

The CLI reads a bundled sample by name or **your own cumulative triangle as a wide CSV** — origins down the
rows, development ages across the columns, blanks for the cells not yet observed:

```
origin,12,24,36,48
2019,100000,150000,175000,180000
2020,110000,160000,172000,
2021,120000,158000,,
2022,130000,,,
```

Then:

```
python -m tabpfn_reserving path/to/yours.csv --distribution
```

The loader is deliberately strict, and the strictness is the useful part: the triangle must be **square** (a
rectangle has no lower triangle to predict), the values must be **cumulative** (a row that decreases is an
*incremental* triangle, which its owner must accumulate explicitly rather than the loader silently doing it),
and the observed cells must form the **staircase** a valuation date produces — origin `i` observed through age
`n-1-i` and no further. All three are refused with a message naming which, because every one of those repairs
would be a different model wearing the same name. The staircase check is not pedantry: a file that is one
square short loads fine and then makes the reserve arithmetic read past the observed cells and return a silent
`nan`. `NA`, `nan` and `-` are read as blanks, so a spreadsheet export works as it stands.

One caveat before trusting a number from your own file: this model was measured on triangles of **6–33
origins**, with the **last three diagonals held out**, and it was measured failing on the point estimate. A
production run on a long triangle is outside the regime the results below describe.

## Repository map

| path | what |
|---|---|
| `src/tabpfn_reserving/` | the package: `triangle.py` (cells, factors, CAS baselines), `arm.py` (the recursive and direct arms, distribution sampling), `cli.py` |
| `docs/method.md` | the method and the **pre-registered** success criteria, written before any result existed |
| `docs/what_it_unlocks.md` | the practitioner's page: what a reserving actuary can and cannot use this for |
| `docs/paper/negative-measurement-study.md` | the negative measurement paper, with evidence map and references |
| `docs/handoff-brief.md` / `docs/handoff-brief.pdf` | two-page working-party hand-off brief (Markdown source and PDF export) |
| `docs/readiness.md` | the live gap ledger, with a resumption protocol for a cold reader |
| `results/fleet/FINDINGS.md` | 464 paired fleet evaluations and the negative verdict |
| `results/runs/20260918-023600_depth-bias/FINDINGS.md` | the depth-bias measurement |
| `results/runs/direct-arm.md` | the arm that removed the compounding, and its own limits |
| `results/conditions/FINDINGS.md` | the conditions check: where our regime sits against the vendor's own documented envelope |
| `results/prior-art/FINDINGS.md` | E11: the prior art in ML reserving, the novelty check on our own two findings, and the ranked list of borrowable methods with pre-registered falsifiers — including what must be **attributed** rather than claimed |
| `results/remodel/FINDINGS.md` | the reformulation pass: what to change about the problem, ranked, with pre-registered expectations |
| `results/runs/20260919-column-comparison/FINDINGS.md` | R4: the failure is not column-specific (paid vs incurred, paired) |
| `results/runs/20260919-config-cells/FINDINGS.md` | #22: the vendor's two documented configuration changes move the centre, never the tail |
| `results/runs/20260919-pricing/pricing.md` | the classical methods are faster; a pre-registered speed bar, falsified |
| `docs/experiments.md` §5–§7 | the stage-2 programme, the consolidated strategy, and the closing repair-programme outcomes |
| `docs/preregistration-structural-extrapolation.md` | the pre-registered H0/R1/R3 protocol and its recorded outcomes |
| `results/runs/20261215-212211_r3-ladder/FINDINGS.md` | R3 threshold-ladder result: REFUTED / No-go |
| `docs/preregistration-paid-hurdle.md` | the pre-registered P2 paid-increment hurdle protocol and its recorded outcome |
| `results/runs/20261216-005328_paid-hurdle/FINDINGS.md` | P2 paid-increment hurdle result: REFUTED / No-go |
| `docs/preregistration-ordered-conformal.md` | the pre-registered P3 ordered/cluster-blocked conformal protocol and its recorded outcome |
| `results/runs/20261216-013917_ordered-conformal/FINDINGS.md` | P3 ordered conformal result: REFUTED / No-go on width cap |
| `docs/preregistration-fleet-context.md` | the pre-registered E2b/#10 fleet-as-context protocol, amendments and recorded outcome |
| `results/runs/20261217-014601_fleet-context/FINDINGS.md` | E2b fleet-as-context result: REFUTED / No-go (blowups + broken R3 guard) |
| `scripts/check_figures.py` | a mechanical check that no superseded figure appears unmarked in these documents, with its own control arm |
| `tests/` | 144 tests: the CAS contract, the reserve conventions, leakage, the sampler, the fleet guards, the paid-hurdle/conformal/fleet-context arithmetic and verdict gates, the document figures |
