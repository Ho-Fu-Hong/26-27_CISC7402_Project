# Numerical audit and handoff

**Scope.** The checked text is [the evidence summary](../../docs/RESULTS.md), the [five earlier figure blocks](../report_checks/figures/captions.tex) and [three supplementary blocks](figures/supplement.tex). The repository contains the proposal and supporting evidence. The team manuscript, authorship, references, contribution statement, AI disclosure and final page count still need a submission review. This audit covers empirical quantities and methods. It does not certify the literature claims in the proposal.

[64 groups of checks](claims.csv) · [Source files and digests](audit.json) · [Onset replay](onset_replay.csv) · [Proposal coverage](COVERAGE.md) · [Optional methods insert](appendix_note.tex)

## The three comparisons most likely to be confused

| Comparator for lower RMS at 279 | LeNet errors in 7,500 returns | Difference from 456 | Meaning |
|---|---:|---:|---|
| Exact expected uniform retention | 684.5 | 228.5 expected | Primary reduction of 3.05 percentage points (95% paired interval 2.49–3.62) |
| One fixed random pick from each pair | 661 | 205 observed | 400 improvements and 195 regressions |
| Lower Hal at 281 | 562 | 106 observed | 265 improvements and 159 regressions |

The fractional reference is exact for these candidate pairs. It averages both candidates' error indicators within each pair. Hal and RMS are compared at 781 denoiser calls per return. The two-candidate hindsight oracle would still make 81 errors. It sees both completed images. The [prefix bounds](BOUNDS.md) address a different question using different trajectories.

The original secondary RMS minus Hal interval was 0.72–2.09 points under LeNet with bootstrap seed 849003. The new descriptive replay gives 0.73–2.11 using the independently fixed seed 941015. Both resample the same 2,500 seed-pair indices within digit with the three DDPMs together. Use the [original locked estimates](../mnist_equal_budget/effects.csv) for the prospective study. The different final digits reflect Monte Carlo variation across 10,000-draw bootstrap runs.

## What was checked

| Section | Check and evidence | Interpretation |
|---|---|---|
| Gaussian | Rebuilt the schedule crossing from the mixture variance, recomputed the one-sided binomial threshold with nine comparisons, identified steps 60 and 70, summed [per-run counts](../gmm_pilot/commitment/per_seed.csv) and checked all twelve paired AUROCs. | The stored inputs are run-level summaries. No new paths were generated. The reference, first crossing, persistence and Hal onset are separate. |
| MNIST timing | The [population-divisor calculation](../speciation/mnist_train.json) gives λ = 20.44006. The [sample-divisor reproduction](../mnist_reproduction/seed33/reference.json) gives 20.44043. Multiplication by 55,000/54,999 reconciles them. Both yield DDPM index 385 and reverse step 115. | The crossing refers to pooled training covariance. It imposes no classifier-specific onset. The historical implementation at `f8e801d` uses the sample divisor. |
| MNIST replication | Checked the original historical wrong-digit onset against `f8e801d:results/proposal/onsets.csv`. Recomputed the local seed-33 reproduction, A/B/C and three matched generators with four outcomes each. All 320 grid AUROCs, 16 pointwise intervals, simultaneous widths and detections agree. | The two 201 results share a seed schedule. They count as reproducibility evidence. The separate fresh panels test new generation seeds. |
| Endpoints and probes | Verified 9,000 image labels against final digit predictions, confidence and fragmentation floors. Recounted the [enriched reading](../mnist_visual_audit/readings.csv). Recomputed the LeNet AUROCs of fixed-step probe, preview and target-versus-margin scores. | The probe learns from labels. Preview classification requires an external model. The enriched AI sample cannot estimate population prevalence. |
| Continuations | Enumerated all 120 distinct sibling pairs per parent for disagreement. Recomputed original-label AUROC, half-panel correlations and the paired step contrast. For the new calculation, checked all 60 model-step-judge-digit panels by enumerating the 19,900 distinct parent pairs per digit and both possible held-out labels. | Independent parents are the sampling units. Sixteen outcomes from a single state do not create 16 independent parents. All three steps use one trained generator. The two bounds have separate sampling errors. |
| MNIST utility | Matched the validation lock, prefix and suffix hashes and chronology. Rebuilt the validation winner and the three controls above. Recomputed all 30 local pixel distances from pairwise square sums, excluding same-pool comparisons. | Error rates use every return. The joint resampling preserves repeated generation seeds across DDPMs. The interval is conditional on these trained models. |
| CIFAR-10 transfer | Recomputed all six validation counts. Rebuilt policies on disjoint seeds, joined 640 AI labels and Airbench96 outputs and used whole octets for paired intervals. The direct effect is 235 matches versus 248 expected in 320 pairs. | Lower RMS reduced matches by 4.06 points. Higher RMS at 201 is secondary. Each octet contributes four pairs, two quartets or one octet. |
| CIFAR-10 learned policy | Checked held-out pool choices, validation reuse, class support, AI and Airbench96 counts, limits, augmentation, ablation selections and cross-pool distances. Only airplane and deer had at least five visual matches and five misses. | The 94 versus 90 comparison has a paired interval of −1 to 9 points. Removing airplanes leaves 1.11 points. The flip continuation had one gain in 120 and a lower bound of zero. Neither passed the positive-lower-limit rule. |
| Older EDM | The [ten-class totals](edm_counts.csv) match the [local AI comparison file](edm_source.json). The audit sums each class separately and checks the paired count identity. | Aggregate verification only. This is a distinct AI validation study. Human recognition remains unmeasured by these rows. |
| Figures | Verified eight unique LaTeX labels and image references, balanced delimiters, plot dimensions and PNG replay. The bundle checks every file hash, page markers and the referenced PDFs. | The optional insert and captions need compilation with the team template. The local offline TeX engine lacked its resource bundle. No packages were installed. |

The previous [joint sensitivity analysis](../report_checks/sensitivity.csv) is an intentionally conservative, unstandardized four-contrast check. The common radius is 5.00 points. Every joint interval includes zero. This family was assembled after the original tests and does not change the locked primary endpoints. None of the AI-label intervals includes reader uncertainty.

## Replay without model weights

Run in PowerShell at the repository root. All new stages operate on tracked observations using CPU. Use the existing environment. The [earlier replay](../report_checks/README.md#cpu-replay) separately validates the portable notebook and earlier diagnostics.

```powershell
. .\env.ps1
python -m scripts.final_checks.replay
python -m unittest discover -s tests
```

The replay first runs small fixtures and then checks the outputs. It creates `results/final_checks/local/eight_figures.pdf` and `results/final_checks/local/report_evidence.zip` for local use. The ZIP has individual PDF and PNG plots, caption blocks, a methods insert, the numerical ledger, instructions and content hashes. No raw ballots or answer keys are included. The PDF pages are plots, independent of a LaTeX engine.

For a single stage run `python -m scripts.final_checks.NAME check` with `NAME` equal to `opposite`, `ceiling`, `pooling`, `cases`, `figures`, `onsets` or `audit`. Run `python -m scripts.final_checks.bundle build` to regenerate the local packet. The audit compares the reviewed file hashes as well as numeric checks. A text edit therefore requires review before updating the record.

**Portability.** The [early Hal ranks](hal_history.csv.gz) contain the original held-out panel and A/B/C, identified by cohort numbers 0–3. The [matched ranks](signal_ranks.csv.gz) cover all three fitted models. Ties are preserved. The independent AUROC replay uses binary searches on ordered successes for each failure. It draws 500 matched bootstrap samples within digit and outcome with seed 7402, takes the 95th percentile of the maximum grid deviation and requires two adjacent lower limits above 0.5. All panels have full digit support. The first valid grid time is 26 for ten-estimate Hal.

When the original archives are present, the scripts also re-extract ranks and pixels, check local EDM aggregates and verify the 90-image packet hash. A clean checkout uses the tracked ranks, display pixels, distance tables and class summaries. It cannot re-verify absent raw files. The human packet remains separate. No human ratings are inferred.
