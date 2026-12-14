# Final checks on frozen evidence

[Numerical audit and replay](AUDIT.md) · [Analysis plan](plan.json) · [Report summary](../../docs/RESULTS.md) · [Earlier diagnostics](../report_checks/README.md)

These checks reuse the observations frozen on December 14. Prior aggregate results were known when the [plan](plan.json) was saved. All comparisons here are descriptive. No new training, labels, tuning or test-set access occurred. The earlier prospective contrast and the pending human ballots retain their original status.

## When does selecting a different image matter?

Keep the lower score on each consecutive pair within the requested digit. The two rows for each judge use disjoint seed panels. At step 201 Hal costs 701 model calls and RMS costs 703. At 781 calls the two policies stop scoring at steps 281 and 279 respectively. In either panel the policies see exactly the same two candidates. "Both" in the middle columns refers only to pairs with **different** picks.

| Setting | Judge | Different picks / returns | Both correct | Both wrong | Only RMS correct | Only Hal correct | Net fewer errors with RMS | Reduction in pp (95% interval) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Step 201 | LeNet | 1,754 / 4,500 | 1,450 | 12 | 149 | 143 | 6 | 0.13 (−0.82, 1.09) |
| Step 201 | ResNet | 1,754 / 4,500 | 1,450 | 14 | 138 | 152 | −14 | −0.31 (−1.27, 0.64) |
| 781 calls | LeNet | 2,682 / 7,500 | 2,228 | 30 | 265 | 159 | 106 | 1.41 (0.73, 2.11) |
| 781 calls | ResNet | 2,682 / 7,500 | 2,185 | 36 | 275 | 186 | 89 | 1.19 (0.51, 1.89) |

At equal cost only 424 of 2,682 disagreements changed LeNet correctness. The policies shared 267 errors on identical picks. Hal made 267 + 30 + 265 = 562 errors and RMS made 267 + 30 + 159 = 456. The net savings by DDPM seed (33, 43, 53) were 40, 42 and 24. Both judges favored RMS on 180 pairs and Hal on 107. They chose opposite winners on six. On 299 only one judge saw a difference. These outcomes measure classifier agreement with the request. They cannot identify what a person would recognize.

The step-201 net by model was 13, 2 and −9 under LeNet. The panels differ in generation seeds and decision times, so the contrast across panels cannot isolate the effect of waiting. Hal measures temporal fluctuation in clean estimates. RMS measures sensitivity to removing the condition at one state. Either can favor a candidate that ultimately fails. The equal-cost head-to-head comparison is secondary to the [locked RMS versus uniform study](../mnist_equal_budget/README.md).

**Detail failures.** At 201 the reduction in LeNet rejections was 33 (six wrong digits and 27 low-confidence correct digits). The separate correct-but-fragmented endpoint dropped by 56. A wrong digit cannot count as fragmented by definition. As a post hoc guard, among the 1,450 disagreements where both predictions were correct, Hal retained 168 flagged images and RMS 121 (146 improvements, 99 regressions). These conditioned counts describe a subset and cannot be used to choose at runtime. Fragmentation and low confidence can overlap.

[Full counts](opposite.csv) · [Model and digit cells](opposite_detail.csv) · [Hashes, judge overlap and conditional check](opposite.json)

Intervals use all returns as the denominator. The 10,000 percentile draws resample whole seed pairs within digit, sharing indices across policies, judges and three fitted models (seed 941015). There are 1,500 or 2,500 distinct pair indices, respectively. The intervals are pointwise, conditional on those models, with no multiplicity adjustment.

### Replay the comparisons

From the project root in PowerShell, use `check` with tracked files. Each `save` command in the manifests is for a new output directory with the plan present. It refuses to replace existing records.

```powershell
. .\env.ps1
python -m scripts.final_checks.opposite smoke
python -m scripts.final_checks.opposite check
```

## What can be predicted before the future noise is drawn?

At reverse steps 115, 201 and 279 the [within-digit calculation](BOUNDS.md) estimates lower and upper endpoints for optimal LeNet wrong-digit AUROC of 0.680–0.834, 0.843–0.922 and 0.935–0.972. These endpoints have separate sampling errors. A split of 15 scoring and one held-out sibling gives the lower estimate. A noisy absolute difference gives the upper estimate. At 279 RMS scored 0.699 on the same sibling outcomes. The gap suggests useful information remains beyond this cheap statistic, conditional on one trained model. The independent continuations cost far more than RMS. The [original 16-sibling score](../mnist_continuations/README.md) remains a separate comparison.

## Does the choice of evaluation change the answer?

The [proposal checklist](COVERAGE.md) traces the research questions and optional extensions. On the step-201 matched panels, positive RMS ranked wrong digits above Hal by macro within-digit AUROC in all six model–judge combinations. Pooling digits reversed the ordering in all six. The [pair decomposition](composition.csv) shows how different the comparisons are. Over 90% of pooled pairs cross requested digits.

## Which mistakes survive selection?

![Four pairs with different retained images and both judge predictions](figures/06_examples.png)

One example per LeNet outcome group, sampled before any pixel inspection by taking the minimum SHA-256 digest of the ASCII string `941017:model:seed_a` within that group. Pair counts refer to all target digits in the group. The specific target shown belongs to the sampled pair. The groups have very different frequencies, so the four columns cannot estimate prevalence.

In the second column, LeNet reads the RMS pick as 7 and ResNet as 8. In the last column LeNet calls the Hal pick a 2 and ResNet calls it a 3. Only LeNet defines the four columns. These cases illustrate the limits of treating an evaluator as ground truth. No human digit labels were collected.

[Seeds, full hashes and both predictions](cases.csv) · [Display pixels](case_pixels.csv) · [Source verification](cases.json)

The plots below use **different** samples. The first uses 2,000 parents with 16 independent continuations at each checkpoint. The second uses 3,000 completed paths per generator and the existing grid of 21 times.

![Attainable ranking and two-way gain on the continuation sample](figures/07_bounds.png)

![Within and pooled LeNet metrics over reverse time](figures/08_pooling.png)

[LaTeX figure blocks](figures/supplement.tex) · [Figure hashes](figures.json)

```powershell
. .\env.ps1
python -m scripts.final_checks.cases smoke
python -m scripts.final_checks.cases check
python -m scripts.final_checks.figures smoke
python -m scripts.final_checks.figures check
```

The case replay reselects all examples from the full logged trial and verifies the eight display arrays. With all three original local archives, it also re-extracts the images after checking all 15,000 seed, digit and prediction records. Display rounds the original clamped floats to 8-bit grayscale. The figure replay emits local PDFs and compares rendered pixels with the tracked PNGs in the project environment.
