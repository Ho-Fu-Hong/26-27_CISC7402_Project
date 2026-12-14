# Proposal and presentation coverage

This audit separates the [two-page proposal](../../proposal_2page.tex) from the [expanded design](../../proposal_sec4-5.tex). It follows the three presentation questions recorded in the [December 12 audit](../mnist_reproduction/report_gap_audit.md). The evidence includes negative and partial results. This is a research checklist for the report, separate from a review of the final typeset submission.

## Main commitments

| Question or commitment | Evidence now | Permitted conclusion and remaining limitation |
|---|---|---|
| Train a class-conditional stochastic DDPM and define bad samples by rejection | [Seed-33 protocol](../mnist_reproduction/README.md), [labels](../mnist_reproduction/seed33/labels.csv), [matched generators](../mnist_robustness/README.md) | Covered. The reproduction used 1,000 fitting and 1,000 held-out generated paths. On the latter LeNet rejected 186, predicted the wrong digit for 93, and flagged 88 correct predictions as fragmented. Rejection includes wrong digits and low target confidence. Keep the narrower wrong-digit endpoint explicit throughout later work. Counts can overlap. |
| Evaluate three internal signals during sampling | [All 500 reverse steps](../mnist_reproduction/seed33/curves.csv), [fixed grid](../mnist_robustness/grid.csv) | Covered on the original run. Ten-estimate Hal first exists at step 10, with 491 defined times. Condition strength and perturbation have 500. The replication grid contains 21 steps, with Hal undefined at step 1. The negative condition score had the wrong direction for wrong digits. The positive direction was [checked separately](../mnist_reproduction/fresh/README.md). |
| RQ1. Compare with per-step supervised predictions within digit | [Original paired AUROC](../mnist_reproduction/seed33/paired_auc.csv), [three-model comparisons](../mnist_robustness/estimates.csv) | Logistic predictions cover all 500 original steps. The follow-up fits logistic models at 21 times and an MLP at 201. At 201 the LeNet wrong-digit Hal minus logistic difference was +0.1126 in the reproduction. The three-model follow-up did not establish universal superiority. A fitted probe is a comparator with its own estimation error. The preview classifier is external. |
| Compare with a cloning ceiling | [Eleven checkpoints](../mnist_reproduction/seed33/protocol.json), [three higher-replication checkpoints](../mnist_continuations/README.md), [bounds](BOUNDS.md) | The original comparisons use the same 400 parents and eight continuations at each of 11 times. The new calculation brackets the best ranking under independent stochastic futures at three times on 2,000 parents. The finite clone score alone cannot establish a ceiling. No exact optimum or precise transition time is identified. |
| RQ2. Link warning times to speciation | [Train-only covariance](../speciation/mnist_train.json), [onsets](../mnist_reproduction/seed33/onsets.csv), [size sensitivity](../mnist_robustness/panels.csv), [Gaussian comparison](../gmm_pilot/commitment/README.md) | Mixed evidence. MNIST λ ≈ 20.4401 gives DDPM index 385, reverse step 115. The reproduced Hal wrong-digit onset was 201. The larger matched panels gave 151 under LeNet and 126 under ResNet. A pooled covariance crossing, a grid detection and commitment along a path have different definitions. No equivalence margin for “near” was fixed. |
| Wrong-class onset near a sharp jump, detail errors late | [Original onsets](../mnist_reproduction/seed33/onsets.csv), [replication grid](../mnist_robustness/grid.csv) | A sharp rise at 115 is unresolved. On the reproduction Hal first detected fragmentation at 325 versus wrong digits at 201. Weak condition and the probe detected fragmentation at 26 and 76. The proxy is conditional on a correct predicted digit. Avoid a general statement that all visible defects arise late. |
| Training-free signals approach probe performance | [Paired estimates by seed](../mnist_robustness/estimates.csv) | Competitive at 201 on the chosen features. There was no preset equivalence test. A comparable probe score cannot establish exhaustion of the information in the state. At 279 even the lower endpoint from independent futures exceeds the RMS rank estimate on matching parents. |

## Presentation follow-through

1. **Replication.** The two original 201 results share a generation seed schedule. Three fresh cohorts yielded 176, 250 and 250. Three fitted generators on larger matched panels provided a separate robustness check. Keep the two sources of variation separate.
2. **Which method warns first?** The [three-outcome table](../mnist_reproduction/report_gap_audit.md#evidence-that-can-go-directly-into-the-report) contains all original methods. The clone grid and number of parents differ from the main grid. Use fixed-step comparisons on matched observations to discuss ranking quality.
3. **Does selection help?** The first Hal-versus-random test was inconclusive. At [781 calls](../mnist_equal_budget/effects.csv), Hal retained 562 errors versus an expected 684.5 under a uniform choice. Validation selected RMS and the locked comparison reduced errors to 456. The [opposite-pick table](README.md) describes where those two scores made different decisions. The prespecified comparison remains RMS versus uniform.

## Expanded design

- **Gaussian control and theory.** The [analytic and learned systems](../gmm_pilot/README.md) and [commitment replay](../gmm_pilot/commitment/README.md) separate a covariance reference from a posterior confidence crossing and persistence. The learned model can reach the gap. Persistence uses future observations. A statement about guaranteed per-trajectory commitment would exceed this evidence.
- **Probe coverage.** The logistic curve covers the main requirement. The MLP was computed at a single checkpoint in the matched study. A full time series of MLPs and a guarantee that supervised probes bound all training-free scores are unsupported.
- **Within versus pooled.** The new table below covers all archived training-free grid values on four endpoints, with three models. Full 500-step Spearman curves for every supervised method and cloning panel remain outside this check.
- **Top one of N and oracle.** The [two-way study](../mnist_equal_budget/README.md) provides four equal-cost policies and the [offline hindsight count](../mnist_equal_budget/effects.csv) of 81 LeNet errors when both candidates failed. A hindsight choice sees completed images. The Bayes limit in [BOUNDS.md](BOUNDS.md) uses only the prefix distribution. The [color extension](../cifar_rms/README.md) compares pools of two, four and eight using a different outcome. There is no complete cost frontier on one common dataset.
- **Optional text-to-image study.** Stable Diffusion 1.5, object counting, cross-attention and ImageReward were conditional extensions. The [CIFAR-10 tests](../cifar_probe/README.md) address transfer to color. They provide no text-to-image evidence. The two independent human reviews for the current 45k reference remain outstanding.
- **Submission.** Before submission, confirm the team contributions, document AI assistance and check the ICLR template and nine-page body against the compiled manuscript. These checks require the actual report. No new data collection is needed for the core claims above.

## Why conditioning matters

The long design predicted smaller within-condition correlations. On the matched MNIST data the direction depends on the signal and judge. At step 201, RMS outranked Hal for **each** of three generators and two judges under macro within-digit wrong-digit AUROC. Pooling the ten digits reversed that ordering in all six comparisons. The six results share observations. They are descriptive, with small margins in some cells.

The following entries are equal averages over three model-specific estimates. For rank correlation, the target is negative final probability of the requested digit under the indicated judge. For AUROC, failure is the wrong predicted digit. “Same, weighted” weights each digit by the number of error–success pairs available. “Cross” uses pairs with different requested digits. The primary metric weights the ten within-digit AUROCs equally.

| Judge | Score | Macro AUROC | Same, weighted | Cross | Pooled AUROC | Within Spearman | Pooled Spearman |
|---|---|---:|---:|---:|---:|---:|---:|
| LeNet | Hal | 0.614 | 0.596 | 0.626 | 0.623 | 0.151 | 0.140 |
| LeNet | RMS | 0.644 | 0.611 | 0.599 | 0.600 | 0.217 | 0.161 |
| LeNet | Perturbation | 0.600 | 0.577 | 0.608 | 0.605 | 0.126 | 0.135 |
| ResNet | Hal | 0.616 | 0.593 | 0.627 | 0.623 | 0.145 | 0.179 |
| ResNet | RMS | 0.638 | 0.602 | 0.597 | 0.598 | 0.191 | 0.155 |
| ResNet | Perturbation | 0.610 | 0.582 | 0.619 | 0.615 | 0.134 | 0.178 |

Direct enumeration found that **90.22–90.31%** of pooled error–success comparisons involved different requested digits. For seed 33 under LeNet, 656,240 of 727,244 pairs crossed digits. Pooled AUROC is the corresponding weighted average of the same-digit and cross-digit AUROCs. Changes in weighting **within** digits also matter, for instance on seed 53 where weighting alone reverses RMS versus Hal. A large number of cross-digit pairs offers little guidance when the user's request is fixed.

Across the entire archived grid, pooled Spearman for positive RMS exceeded its within-digit counterpart in only 1 of 63 model–step combinations for LeNet and 0 of 63 for ResNet. The same comparison for Hal was 10/60 and 52/60. The grid points share paths. These counts are a description of curves and cannot be analyzed as independent trials. Weak condition reverses RMS. The separate binary-label Spearman columns should be distinguished from confidence correlations.

[All 996 rows](pooling.csv) · [Pair enumeration](composition.csv) · [Source hashes](pooling.json) · [Portable dense ranks](signal_ranks.csv.gz)

Each row of the gzip file contains the generator seed, generation seed and integer ranks within a generator and checkpoint. Dense ranks retain ties. Re-ranking within each requested digit gives midranks for Spearman and AUROC. Join these rows to the [existing labels](../mnist_robustness/step201.csv). The checker compares all 996 macro AUROCs with the original grid and verifies step-201 confidence correlations. With all three local evaluation archives present it checks their digests and re-extracts the ranks. No probe was refitted.

```powershell
. .\env.ps1
python -m scripts.final_checks.pooling smoke
python -m scripts.final_checks.pooling check
```
