# Can a diffusion model recognize its own bad generations?

**For some predefined failures, the model can rank risk before the image is finished.** On MNIST this extends to a policy that selects one of two candidates using the denoiser alone. The estimated warning time depends on what counts as a failure, the judge and the amount of evidence available.

## What the experiments measure

A reverse step counts from the noisy end of sampling. At step s, the denoiser sees DDPM index T − s. Hal averages the pixelwise variance of its ten most recent clean estimates, including the current estimate. Condition RMS measures the root mean squared difference between conditional and null noise predictions on the same state. Both scores are available during sampling. The MNIST comparisons treat higher Hal and higher positive RMS as higher risk. The original weak-condition hypothesis used the opposite sign for RMS. The change of direction was motivated by earlier data and [validated separately](../results/mnist_reproduction/fresh/README.md).

For MNIST, the original proposal used classifier rejection. In the [reproduction](../results/mnist_reproduction/seed33/labels.csv), LeNet-5 rejected 186 of 1,000 held-out generations, including 93 wrong digits. The later policy experiments target the narrower wrong-digit outcome. Compute AUROC within each requested digit, then average over eligible digits. An AUROC of 0.60 means the score correctly orders about six in ten failure–success comparisons, with half credit for ties. The first of two adjacent simultaneous lower bounds above 0.50 defines a detected onset on a grid. A pointwise interval at a fixed step answers a separate question.

## 1. Does the warning align with mode separation?

In the [symmetric Gaussian mixture](../results/gmm_pilot/commitment/README.md), the leading covariance eigenvalue gives a reference at step 48 of 100. By then 41,310 of 60,000 learned paths had crossed 90% mode confidence at least once. Only 23,274 had started an uninterrupted stretch of confidence on their final side. A gap outcome falls in the central rectangle |x| < 0.5 and |y| < 1. At step 60, when Hal first qualified, 24 of 936 eventual gap paths had settled, compared with 42,365 of 59,064 other paths. Persistence requires the future path. It helps explain timing but cannot drive a prospective warning.

![Confidence and gap prediction on the Gaussian trajectories](../results/gmm_pilot/commitment/paths.png)

At the same step, proximity to the known decision boundary ranked gap outcomes better than Hal in all twelve learned runs. The median AUROCs were 0.7831 and 0.6843. The boundary is known in this toy problem. Its predictive value limits claims that variance alone reveals a special failure mechanism. The [Gaussian warning rule](../results/gmm_pilot/warning_protocol.md) requires at least 11 of 12 runs to exceed 0.60 AUROC at both neighboring grid points, with adjustment across the nine pairs. The MNIST rule instead uses simultaneous bands within each score and outcome.

## 2. Which warning replicates?

Two [original executions](../results/mnist_reproduction/report_gap_audit.md) shared the generation seed schedule and first detected a Hal wrong-digit warning at 201 of 500. With the same trained weights and three [new panels](../results/mnist_reproduction/fresh/README.md) of 1,000 images each, the first detections were 176, 250 and 250. All three fixed-step intervals at 201 cleared chance.

The [training-seed check](../results/mnist_robustness/README.md) used 3,000 shared evaluation seeds for each of three DDPMs. At 201, Hal AUROC ranged from 0.595 to 0.631 with LeNet-5 and 0.607 to 0.624 with ResNet-18. All six pointwise intervals cleared chance. With larger panels the first qualifying checkpoint was 151 for LeNet-5 and 126 for ResNet-18 on each model. Both estimates are later than the [pooled covariance reference](../results/speciation/mnist_train.json) at 115. Keeping the generated images fixed and changing the judge moved the detected onset by one grid interval. An [independent replay](../results/final_checks/onset_replay.csv) reproduced the grid decisions and pointwise limits.

![Matched within-digit rankings and model comparisons](../results/mnist_robustness/ranking.png)

Fragmentation, defined using disconnected foreground on correctly recognized digits, had later Hal onsets of 226, 201 and 226. Other scores and the original results prevent a universal claim about detail failures. Neither a logistic nor a small nonlinear probe consistently surpassed Hal. LeNet applied to the current preview ranked failures especially well, but it requires an external classifier. The model's own target denoising error at 201 outperformed the rival margin under LeNet in all three runs. These secondary comparisons share samples.

The two judges disagreed on many individual failures even with similar aggregate rates. In a [masked AI reading](../results/mnist_visual_audit/README.md), 30 of 60 deliberately sampled disagreements were unreadable. Among 30 shared errors, 19 were read as a different digit. This small enriched sample cannot estimate human accuracy.

**Why hold the digit fixed?** At 201 the mean of the three LeNet within-digit AUROCs was 0.644 for positive RMS and 0.614 for Hal. Pooling digits within each generator gave 0.600 and 0.623. The ordering reversed in all six generator–judge combinations. Over 90% of the pooled comparisons crossed requested digits. The [pair breakdown](../results/final_checks/COVERAGE.md#why-conditioning-matters) also separates the effect of weighting the digits differently.

## 3. What can still change after the warning?

In a [separate continuation experiment](../results/mnist_continuations/README.md), 2,000 new trajectories of the seed-33 model each branched into 16 independent completions at each of three steps. The original path was excluded from the estimated risk. When two continuations start from the same state, how often does LeNet label one correct and the other wrong?

| Reverse step | Same-state disagreement | AUROC of the 16-continuation risk | Rank correlation of two eight-continuation estimates |
|---|---:|---:|---:|
| 115 | 14.91% | 0.672 | 0.335 |
| 201 | 11.50% | 0.822 | 0.603 |
| 279 | 7.60% | 0.922 | 0.728 |

The paired decrease from 115 to 279 was 7.30 percentage points (95% interval 6.56–8.11). This leaves two sources of uncertainty. The future trajectory remains random, and a small number of continuations gives a noisy estimate of the underlying risk. At step 279, estimating risk this way takes another 3,536 conditional evaluations per parent. The comparison with Hal and RMS measures information available with additional sampling.

![Continuation variability and finite risk rankings](../results/mnist_continuations/continuations.png)

**How much could a prefix reveal?** A [retrospective calculation](../results/final_checks/BOUNDS.md) uses fresh sibling outcomes as labels and excludes the original path. At 279 the estimated lower and upper endpoints for optimal within-digit LeNet AUROC were 0.935 and 0.972. RMS scored 0.699 on those same sibling outcomes. The lower estimate uses 15 siblings to score and one to evaluate. The upper estimate uses the absolute difference between noisy risk estimates. Each endpoint has its own sampling uncertainty. These estimates condition on a single fitted generator and independent stochastic futures. The three checkpoints cannot locate a sharp transition.

## 4. Does an early decision improve what we keep?

The first [step-201 Hal trial](../results/mnist_reproduction/fresh/README.md) saved six mistakes over one seeded random choice in 1,500 pairs. Its primary interval included zero. The later [matched panel](../results/mnist_robustness/README.md) used an exact uniform expectation as its prespecified control, removing the random draw's own noise. Hal reduced LeNet errors by 1.17–1.80 percentage points across the three models. The different control and seeds matter when comparing the conclusions.

The [equal-budget trial](../results/mnist_equal_budget/README.md) let cheaper scores wait longer. A policy compares two paths after s denoising steps, spends k additional calls on each and finishes one. Its cost is 500 + s + 2k. All four policies cost 781 evaluations per returned image. Completing both paths and scoring every policy for this audit cost 1,090 evaluations per pair. An ordinary single draw costs 500.

![Equal-budget policy selection and confirmation](../results/mnist_equal_budget/comparison.png)

Separate validation selected lower RMS at 279. All decisions were recorded before completing the held-out candidates. The 2,500 shared seed pairs yield 7,500 returns across three generators. The paired analysis resamples each seed pair with all three models together within digit.

- **Primary result.** LeNet-5 expected uniform error was 9.13%. RMS made 456 mistakes (6.08%), a reduction of **3.05 percentage points** (95% interval 2.49–3.62).
- **Realized comparison.** Against one seeded random draw, the policy corrected 400 mistakes and introduced 195, saving 205 in total. Hal at 281 made 562 mistakes. Against Hal, RMS corrected 265 and introduced 159, saving 106. Only 424 of [2,682 opposite picks](../results/final_checks/README.md) changed LeNet correctness.
- **Sensitivity.** ResNet-18 gave a 2.80-point reduction against uniform expectation (2.21–3.40). Each model-by-digit cell showed a positive observed change for both judges. Within-cell mean squared pixel distance fell by 3.13% on average in a [post hoc check](../results/mnist_equal_budget/per_digit.csv). This measure combines changes in strokes, styles and errors.

These results concern lower classifier-defined error under a fixed two-candidate budget. They do not demonstrate faster generation, better human ratings, or a causal effect of changing guidance strength.

## 5. Does the same selection rule transfer to CIFAR-10?

In a [separate RGB experiment](../results/cifar_rms/README.md), a local class-conditional DDPM was continued for 10,000 updates to 45,000. With CFG 5.5, lower RMS at 279 reduced AI visual matches by **4.06 percentage points** relative to uniform retention (95% paired interval −6.72 to −1.25). The direct transfer hypothesis failed. The earlier MNIST experiment used a different sampler configuration and classifier-defined endpoint.

Higher RMS at 201 was chosen separately on validation. It gave 259/320, 134/160 and 69/80 clear target matches when keeping one of two, four and eight candidates, respectively. The eight-versus-four difference was 2.50 points (−2.50 to 7.50). These secondary results use one masked AI reviewer. Across all 640 new candidates, Airbench96 matched 627 requested labels and the AI matched 496. Human validation of this model remains pending.

![Pool-size comparison and class-specific disagreement](../results/cifar_rms/cifar_rms.png)

## 6. Can learned RGB features beat the validation-selected rule?

In the [separate follow-up](../results/cifar_probe/README.md), the frozen 45k denoiser supplied step-201 internal features. A pairwise logistic probe used 400 fresh AI-labelled training candidates and the earlier 160-image validation subset. On 100 fresh four-way pools the learned method yielded 94 visual matches versus 90 for higher RMS. There were six gains and two losses. The paired interval for the four-point difference included zero (−1 to 9). Only two classes supported within-class AUC. Airbench96 matched 97 versus 98 of the selected targets.

Separately, 6,000 additional updates with horizontal flips improved one of 120 matched seeds and regressed on none. Both comparisons fell short of the prespecified criteria. A single AI reader supplied the visual labels. The pending human review remains a separate audit of the 45k reference.

## Scope and provenance

The [December 14 checks](../results/report_checks/README.md) decompose the RGB result on identical pairs. Keeping the lower RMS and moving from 279 to 201 increased masked AI matches by two. Reversing the direction at 201 added 22 more. The direction differs under LeNet on MNIST at both steps. Multiple aspects of the experiments changed, so these data cannot identify the cause. Dropping airplanes reduced the four-way probe gain from 4.00 to 1.11 percentage points. The corresponding full-resolution pixel dispersion was 0.61% below the uniform baseline. These checks reuse earlier outcomes.

The [four-contrast sensitivity analysis](../results/report_checks/sensitivity.csv) uses a common, unstandardized simultaneous half-width of 5.00 percentage points. All four joint intervals include zero. This post hoc family addresses a different question from the original study-specific primary tests. All RGB intervals condition on the observed AI labels and omit reader variability.

The [portable CPU notebook](../notebooks/diffusion_evidence.ipynb) replays the earlier evidence and all nine RGB ablations. The final retrospective checks have separate [replay commands and numerical audit](../results/final_checks/AUDIT.md). See the [original figure captions](../results/report_checks/figures/captions.tex), [additional figure captions](../results/final_checks/figures/supplement.tex) and [proposal checklist](../results/final_checks/COVERAGE.md).

In the [earlier CIFAR-10 EDM study](../results/cifar10_pilot/README.md#december-12-ten-class-results), a single AI reviewer recognized the target in 31 first draws and 35 selected draws across 40 ten-class validation pools (five gains, one loss). Airbench96 matched 40 in both arms. That study used a different generator and scoring procedure.

The linked protocols, scripts and tables record the inputs to each result. AI assistance in this follow-up covered design, coding, running local experiments, the masked visual audit, statistical checks, figures and drafting this summary. The final submission still needs the team's verified contribution statement and an account of AI use across all project stages.
