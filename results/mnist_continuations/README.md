# How much of a mistake is still random?

With a fixed MNIST generator, two independent completions of the same state disagreed on correctness **14.91%** of the time at reverse step 115 and **7.60%** at 279 under LeNet-5. The paired drop was **7.30 percentage points** (95% interval 6.56–8.11). Later states narrow the range of outcomes. Even at the point used for [RMS selection](../mnist_equal_budget/README.md), changing future noise can change a success to a failure.

![Disagreement under fresh noise and ranking of original outcomes](continuations.png)

## What was held fixed?

The [plan](protocol.json) was committed in `ebc0ae3` before sampling. Use the frozen seed-33 DDPM and both [matched judges](../mnist_robustness/README.md). Start 2,000 new parent trajectories at seeds 851000–852999 with 200 per requested digit. At each checkpoint, save the reverse transition mean before adding fresh noise. The next noise draw and all subsequent draws are independent for each continuation. Each of the 2,000 parents therefore gives one original completion and 16 siblings at each of three checkpoints, for **96,000 additional completions**. The original label never enters its own estimated risk.

The checkpoints represent the pooled covariance reference (115), the fixed Hal comparison (201) and the validation-selected RMS decision (279). They correspond to DDPM indices 385, 299 and 221. This study tests these three points only. It does not estimate a new onset.

| Reverse step | LeNet disagreement (95% interval) | ResNet disagreement (95% interval) | LeNet remaining variance | ResNet remaining variance |
|---|---:|---:|---:|---:|
| 115 | 14.91% (14.30–15.55) | 15.25% (14.63–15.87) | 91.75% | 91.79% |
| 201 | 11.50% (10.81–12.20) | 11.81% (11.13–12.49) | 72.32% | 73.81% |
| 279 | 7.60% (6.97–8.24) | 7.99% (7.33–8.64) | 46.42% | 48.49% |

If m of K siblings fail, the fraction of distinct sibling pairs with different binary outcomes is 2m(K−m)/(K(K−1)). Its expectation given a prefix with failure probability p is 2p(1−p). For the denominator, compare independent outputs from two different parents requesting the same digit, averaging all cross-parent sibling pairs. Average each quantity equally across digits, then divide. The ratio estimates the fraction of within-digit binary outcome variance attributable to future noise. It is a variance ratio, separate from the probability that two completions disagree.

All intervals resample 200 whole parents per digit with replacement, keeping checkpoints and sibling panels together (5,000 draws, seed 889001). The unit of replication is a parent. The estimates condition on one training run. Under ResNet the paired drop was 7.26 points (6.48–8.05).

## How reliable is a small cloning panel?

Evaluate the risk estimated from the siblings against the original completion on the same parent. Each of the ten digits carried both outcomes. LeNet labeled 192 originals wrong and ResNet labeled 214 wrong.

| Step | Hal AUROC | RMS AUROC | First 8 | Last 8 | All 16 | Rank correlation between halves |
|---|---:|---:|---:|---:|---:|---:|
| 115 | 0.534 | 0.523 | 0.633 | 0.647 | 0.672 | 0.335 |
| 201 | 0.584 | 0.635 | 0.785 | 0.782 | 0.822 | 0.603 |
| 279 | 0.629 | 0.702 | 0.904 | 0.886 | 0.922 | 0.728 |

The table uses LeNet and macro averages within digits. The last column is Spearman correlation of independent eight-sibling risk estimates on the same parents. At 115, the two halves gave zero risk to 1,131 and 1,139 of 2,000 parents. The tie-heavy rankings were weakly correlated. These measurements show why eight continuations can be noisy. They cannot establish the cause of a particular historical onset discrepancy. A finite clone fraction has no guaranteed upper-bound property.

At 279 the 16-sibling estimate needs 16 × 221 = 3,536 further conditional evaluations per parent after sharing the current prediction. RMS requires one null query. The accuracy comparison uses different costs, whereas the [retention study](../mnist_equal_budget/README.md) fixes cost. The [full estimates](evaluation_summary.json) include intervals, per-digit support and both judges' rankings. The [decision table](evaluation.csv) stores each ordered vector of sibling predictions as a digit string. Preserve leading zeros.

## Reproduction

The [smoke run](smoke.json) used separate seeds 850000–850099 and four siblings per checkpoint. The original images matched the uninterrupted sampler exactly. The formal [GPU log](evaluation.json) records 2,717.08 seconds and 822 MiB peak reserved memory. The same project lock covers both GPU stages. The stream key is explicit in the plan. Float images and transition means are in local hash-checked archives.

For new sampling, use the original seed-33 weights, the local ResNet-18 checkpoint and the frozen validation decision. In a separate project copy, start this output directory with just the protocol. For CPU verification of the existing results, start at the evaluation report command and keep the tracked files intact.

```powershell
. .\env.ps1
python -u -m scripts.mnist_continuations smoke
python -m scripts.mnist_continuations_report smoke
python -u -m scripts.mnist_continuations evaluation
python -m scripts.mnist_continuations_report evaluation
python -m scripts.plot_mnist_continuations
python -m unittest discover -s tests -p test_continuations.py -v
```
