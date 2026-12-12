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

## Audit and replay

Smoke seeds 840000–840099 are excluded from formal results. The first smoke comparison used different CUDA forward batch sizes, yielding a maximum absolute target error difference of 0.00001203. Matching the reference forward shape passed the original numerical tolerance without relaxing it. All 100 saved-prefix continuations reproduced uninterrupted final images exactly. The tests also verify that duplicating a generator cannot narrow the interval.

Use the [matched training setup](../mnist_robustness/README.md) and its local checkpoints. Keep both projects' published outputs separate from new runs. Preserve the protocol files. GPU stages refuse to replace completed outputs. Each stage takes the shared GPU lock. Each pair consists of consecutive seeds in the same digit, with each seed owning its own CUDA RNG. All three models reuse each seed pair.

```powershell
. .\env.ps1
python -u -m scripts.mnist_budget smoke
python -m unittest discover -s tests -p test_mnist_budget.py -v
python -u -m scripts.mnist_budget validation
python -u -m scripts.mnist_budget prefix
python -u -m scripts.mnist_budget complete
python -m scripts.mnist_budget_report
```

The choice files contain risk values and a pick for each policy, with 0 denoting candidate A and 1 denoting B. The output files contain requested and predicted digits. The analysis rebuilds the pair assignments, verifies both hashes and recomputes all decisions from these CSVs. Images, RNG states and checkpoint binaries are local. The retained CSVs suffice for the policy analysis without any GPU or original images.
