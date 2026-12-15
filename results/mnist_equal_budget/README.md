# A prospective test at 781 denoiser evaluations

The [earlier preview study](../mnist_robustness/README.md) compared policies with different costs. Here a separate validation split selects a single policy across three fitted generators. Both choices and RNG states are saved before completing either candidate. The [protocol](protocol.json) fixes the split, tie-breaking, selection rule and primary contrast.

## Same budget, different decision times

For two candidates, a decision after step s with k extra queries per candidate costs 2s + 2k + (500 − s) = 500 + s + 2k per retained image. A query counts one example and one condition, regardless of batching. The budget equals the cost of checking ten classes at the prior step 201. Cheaper checks can wait longer.

| Lower risk wins | Reverse step | DDPM index | Extra queries per candidate | Total |
|---|---:|---:|---:|---:|
| Ten-estimate Hal | 281 | 219 | 0 | 781 |
| Conditional versus null RMS | 279 | 221 | 1 | 781 |
| Target denoising error | 273 | 227 | 4 | 781 |
| Target minus best rival error | 201 | 299 | 40 | 781 |

All policies are training-free at selection time. The target-only rule asks the DDPM to predict known noise on its own clean preview, using only the requested digit. The margin rule also queries the other nine digits on the same corruptions. Both follow the same [corruption design](../mnist_robustness/preview_protocol.json). The judges are used to score completed images. They supply no preview features or per-pair decisions.

The study logs every candidate. Complete archive collection costs 2 × (500 + 1 + 4 + 40) = 1,090 denoiser evaluations per pair. The shared run computes all scores and finishes both suffixes for counterfactual evaluation. The 781-call costs are policy accounting. We make no wall-clock speed claim. A single unselected image costs 500 calls. Uniform retention at the matched budget can ignore all scores.

## Locked choice

On seeds 841000–841999, each fitted model supplied 500 pairs. The [validation decisions](validation_choices.csv) and [LeNet labels](validation_outcomes.csv) yield 105 errors for Hal, **81 for RMS**, 88 for target error and 104 for the rival margin out of 1,500 outputs each. The [validation lock](selected.json) therefore retains the candidate with the smaller conditional versus null RMS at step 279 for every generator. A separate reconstruction from the CSV files confirmed the choice before collecting any confirmation paths.

The primary endpoint is the absolute reduction in wrong-digit risk against the exact uniform expectation under LeNet. Each seed pair contributes its mean difference across the three generators. Bootstrap these independent pair indices within requested digit, retaining all generators together, for 10,000 draws. The 95% percentile interval must lie above zero. All other policies and the ResNet endpoint are descriptive. No switching after validation.

## Confirmation on disjoint seeds

**The selected policy passed.** The validation decision was committed in `f784c98`. All [confirmation choices](confirmation_choices.csv) for seeds 843000–847999 were pushed in `7cf858c` before running any confirmation suffix. The [prefix log](prefix.json) records the decision table at 03:59:02 on December 13, 2026. The [completion log](complete.json) records the suffix start at 03:59:59 local time. The choice hash matches in both stages.

![Validation choice and matched confirmation estimates](comparison.png)

There were 2,500 distinct seed pairs, reused across the three fitted models for 7,500 returns per policy. The [15,000 final labels](confirmation_outcomes.csv) yield an exact expected count of 684.5 LeNet errors under a uniform choice, or 9.13%. The locked policy made 456 errors (6.08%), a reduction of **3.05 percentage points** (95% interval 2.49–3.62). Uncertainty covers generation pairs conditional on these fitted models. It does not measure variation over other training runs.

| Policy | LeNet wrong | Reduction in points (95% interval) | ResNet wrong | Reduction in points (95% interval) |
|---|---:|---:|---:|---:|
| Hal | 562 | 1.63 (1.07–2.21) | 603 | 1.61 (1.03–2.21) |
| **RMS** | **456** | **3.05 (2.49–3.62)** | **514** | **2.80 (2.21–3.40)** |
| Target error | 520 | 2.19 (1.60–2.77) | 567 | 2.09 (1.49–2.71) |
| Rival margin | 539 | 1.94 (1.37–2.51) | 554 | 2.27 (1.70–2.83) |

Each row uses its judge's uniform expectation (724 errors for ResNet). In the paired secondary comparison against Hal, RMS reduced LeNet errors by 1.41 points (0.72–2.09). The policies differ in both score and checkpoint. The comparison concerns the complete decision rule under this budget. No correction was made for multiple secondary comparisons.

| Generator | RMS LeNet wrong | Expected uniform wrong | Gains vs seeded random | Losses | Net saved |
|---|---:|---:|---:|---:|---:|
| 33 | 145 | 224 | 132 | 59 | 73 |
| 43 | 148 | 227.5 | 132 | 64 | 68 |
| 53 | 163 | 233 | 136 | 72 | 64 |
| All | 456 | 684.5 | 400 | 195 | 205 |

One fixed random draw made 661 LeNet errors. Gains switch its wrong choice to a correct one. Losses reverse this change. The net count of 205 belongs to this realized control. The primary uniform expectation averages over both possible choices per pair. Under ResNet the same seeded policy made 692 errors, with 404 gains and 226 losses for RMS. Even a selector with access to final labels would make 81 LeNet errors and 95 ResNet errors where both candidates failed. See [all paired estimates](effects.csv).

## Exploratory check of digit mix and image variation

After confirmation we examined [all 30 model-by-digit cells](per_digit.csv) for the locked RMS policy. Each cell has 250 returns. The observed wrong-digit reduction against uniform expectation was positive in every cell under both judges. Averaging the three models, LeNet reductions ranged from 1.67 points for digits 0 and 6 to 6.80 for digit 9. These are descriptive observations without cellwise significance claims.

The selected images also showed less pixel variation. The mean squared distance between two returns from different pools of the same digit and generator fell in 28 of 30 cells. The average relative change across cells was −3.13%. The largest average decrease was for digit 7 (−8.53%). This statistic mixes changes in style, stroke position and mistakes. It cannot establish loss of semantic diversity or rule out mode collapse.

For the exact uniform reference, take twice the sample variance of the pool means plus twice the average population variance within pools, averaged over pixels. A retained image is a singleton pool. Use clamped floating-point images in [−1, 1], including mistakes. The CPU command `python -m scripts.mnist_retention_audit` verifies the local final archives and regenerates the table. The tests recompute each error count from tracked data and verify the distance identity by exhaustive enumeration on a fixture.

## Audit and replay

Smoke seeds 840000–840099 are excluded from formal results. The first smoke comparison used different CUDA forward batch sizes, yielding a maximum absolute target error difference of 0.00001203. Matching the reference forward shape passed the original numerical tolerance without relaxing it. All 100 saved-prefix continuations reproduced uninterrupted final images exactly. The tests also verify that duplicating a generator cannot narrow the interval.

Use the [matched training setup](../mnist_robustness/README.md) and its local checkpoints and evaluation logs. In a separate copy, start the new budget output folder with only the frozen plan. Keep the original study intact. GPU stages refuse to replace completed outputs. Each stage takes the shared GPU lock. Each pair consists of consecutive seeds in the same digit, with each seed owning its own CUDA RNG. All three models reuse each seed pair.

```powershell
. .\env.ps1
python -u -m scripts.mnist_budget smoke
python -m unittest discover -s tests -p test_mnist_budget.py -v
python -u -m scripts.mnist_budget validation
python -u -m scripts.mnist_budget prefix
python -u -m scripts.mnist_budget complete
python -m scripts.mnist_budget_report
python -m scripts.plot_mnist_budget
```

For an audit in the published checkout, use only the final two commands and `python -m unittest discover -s tests`. The confirmation prefix and suffix stages took 568.12 and 378.53 seconds on the laptop GPU, respectively. Timings cover the actual archive workload.

The choice files contain risk values and a pick for each policy, with 0 denoting candidate A and 1 denoting B. The output files contain requested and predicted digits. The analysis rebuilds the pair assignments, verifies both hashes and recomputes all decisions from these CSVs. Images, RNG states and checkpoint binaries are local. The retained CSVs suffice for the policy analysis without any GPU or original images.
