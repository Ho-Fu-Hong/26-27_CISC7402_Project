# Generalization across training seeds and judges

**Causal Hal predicts some wrong digits across three trained generators and two classifiers.** With 3,000 fresh paths per generator, the first qualifying grid point was 151 for LeNet-5 and 126 for ResNet-18 in each run. Changing the classifier moves the estimated onset even though the images and Hal values are identical. The sample size and seed panel also differ from the [previous 1,000-path cohorts](../mnist_reproduction/fresh/README.md). Earlier detection here does not imply that retraining caused a shift in the underlying dynamics.

## Fixed-step results

Within-digit wrong-digit AUROC at reverse step 201, with pointwise 95% intervals for Hal. Each cell compares failures and successes within the requested digit before taking the unweighted mean over all ten digits.

| DDPM seed | LeNet failures | Hal, LeNet endpoint | ResNet failures | Hal, ResNet endpoint | Both wrong |
|---|---:|---:|---:|---:|---:|
| 33 | 266 | 0.631 (0.600–0.663) | 276 | 0.617 (0.578–0.658) | 177 |
| 43 | 265 | 0.615 (0.579–0.650) | 267 | 0.624 (0.584–0.663) | 172 |
| 53 | 284 | 0.595 (0.554–0.635) | 275 | 0.607 (0.566–0.647) | 190 |

The judges agreed on the exact digit for 2,766, 2,775 and 2,783 of 3,000 samples respectively. Their similar error rates mask substantial disagreement on which outputs fail. Each digit contained 4–59 errors per 300 images across the six model and judge combinations. See [agreement counts](analysis.json) and [support per digit](digits.csv).

| DDPM seed | Positive RMS | Perturbation | Logistic | MLP | LeNet preview | LeNet preview vs ResNet labels |
|---|---:|---:|---:|---:|---:|---:|
| 33 | 0.686 | 0.594 | 0.619 | 0.596 | 0.840 | 0.815 |
| 43 | 0.635 | 0.602 | 0.533 | 0.584 | 0.875 | 0.825 |
| 53 | 0.611 | 0.605 | 0.595 | 0.580 | 0.858 | 0.848 |

The first five columns of scores use LeNet labels. Reversing the proposal's weak-condition sign continues to help, but the paired interval for positive RMS minus Hal excludes zero only for seed 33 with either judge. The probes show no consistent advantage over Hal. The LeNet preview is an **external** reference that also performs well against the second judge. It cannot establish that the denoiser has access to this classification signal on its own. Within-digit Spearman correlations with negative LeNet target probability ranged from 0.140 to 0.162 for Hal and 0.184 to 0.234 for RMS. The [full estimates](estimates.csv) include paired differences, Spearman, onset and interval width. See also [individual scores](step201.csv).

## Onset depends on the endpoint

| DDPM seed | Hal wrong | Hal reject | Hal fragment | Positive RMS wrong | Logistic wrong |
|---|---:|---:|---:|---:|---:|
| 33 | 151 | 151 | 226 | 126 | 176 |
| 43 | 151 | 126 | 201 | 151 | 300 |
| 53 | 151 | 126 | 226 | 176 | 201 |

These are LeNet-based grid estimates. Hal detected fragmented strokes later in all three runs. The original weak-condition score for fragmentation met the rule at step 1 on seed 33 only. This prevents a general claim that detail failures are always detectable later. Rejection includes low target confidence and wrong digits. Fragmentation requires the predicted digit to be correct and the off-component area to exceed the original digit-specific floor. Do not sum these overlapping counts. See [all time points](grid.csv).

### Exploratory sensitivity to panel size

After seeing the consistent full-panel onsets, we split each evaluation panel into its three consecutive blocks of 1,000 seeds. Each contains 100 samples per digit. The columns below follow the same order, starting at 834000, 835000 and 836000.

| DDPM seed | LeNet onsets by block | ResNet onsets by block |
|---|---|---|
| 33 | 151, 176, 176 | None, 201, 176 |
| 43 | 151, 226, 226 | 151, 226, 176 |
| 53 | 151, 226, 201 | 226, 325, 176 |

The simultaneous half-widths span 0.0835–0.1072 for these smaller blocks versus 0.0585–0.0634 for the full panels. In the first block for seed 33, nine digits qualified under ResNet. Its pointwise AUROC interval at 201 still cleared chance but the simultaneous rule found no onset. This [sensitivity check](panels.csv) reuses the exact same trajectories. The results illustrate how sampling variation and interval width affect detection. No settings were changed.

## Two-candidate retention

At step 201 the Hal policy reduced errors relative to both the exact uniform expectation and one fixed random draw on this new panel. Each generator used the same 1,500 within-digit pairs. Intervals below resample pairs and condition on each fitted generator. They do not quantify variation over future training seeds.

| DDPM seed | Hal wrong | Expected uniform wrong | Reduction in percentage points (95% interval) | Seeded random wrong | Gains / losses | Net saved |
|---|---:|---:|---:|---:|---:|---:|
| 33 | 111 | 133 | 1.47 (0.47–2.47) | 136 | 72 / 47 | 25 |
| 43 | 115 | 132.5 | 1.17 (0.13–2.20) | 139 | 69 / 45 | 24 |
| 53 | 115 | 142 | 1.80 (0.77–2.87) | 147 | 81 / 49 | 32 |

These counts use LeNet. Under ResNet the reductions against uniform expectation were 1.47, 1.57 and 1.50 points. The earlier inconclusive result on other generation seeds still stands. The comparisons here were frozen before generating these new evaluation paths. Replaying both 201-step prefixes and one 299-step suffix costs 701 conditional calls per return for Hal. RMS adds two null calls. An unselected sample costs 500. The offline evaluation completed both paths and collected additional measurements. These are simulated policy budgets, not timed speedups. See [all selection results](policy.csv).

## Frozen design

The [protocol](protocol.json) was committed before evaluation. All models share the same real MNIST split, diffusion schedule, weight averaging and stochastic sampler. The proposal's seed-33 generator and LeNet-5 stay frozen. Seeds 43 and 53 change generator initialization, training batches, condition dropout and diffusion noise. Using spaced seeds avoids overlapping epoch shuffle seeds. These are three fitted models. Generation seeds repeat across them for paired comparison, so we report models separately.

| Component | Training | Selection |
|---|---|---|
| [Baseline DDPM](../mnist_reproduction/seed33/ddpm_training.json) | Seed 33, 5,000 updates | Original EMA |
| [DDPM 43](ddpm_43.json), [DDPM 53](ddpm_53.json) | Random initialization, base 32, 5,000 updates each, Adam 0.0002, batch 64 | Final EMA after fixed budget |
| [LeNet-5](../mnist_reproduction/seed33/judge_training.json) | Original seed 33 | Original frozen judge |
| [ResNet-18](resnet18.json) | Seed 73, Adam 0.001, batch 128, five epochs | Best fixed-split validation accuracy, earliest tie. Epoch 5 scored 98.96%, verified after restoration. No real test set accessed here. |

Both classifiers use the same MNIST training split. Agreement measures sensitivity to the classifier architecture, without providing human labels. Model outputs are evaluated on clamped float images before quantization. The new judge passed the predefined 97% validation gate. New training used the project GPU lock and peaked at 1,318 MiB reserved. The existing seed-33 inputs and split are hash checked. Numeric records include per-run commands, versions, seeds, checkpoint hashes, durations and peak memory. Large new checkpoints and complete trajectory archives remain local.

## Measures and inference

- The primary score is causal Hal at step 201 (DDPM index 299). The ten unclipped clean estimates include the current one. Two auxiliary perturbations of scale 0.05 measure sensitivity. Positive RMS is the separate, previously validated direction for condition strength. Negative RMS preserves the original hypothesis. The external preview score uses negative LeNet target probability on the clamped clean estimate.
- Fit a standardized logistic probe at each of the same 21 grid points on pooled 64-dimensional bottleneck features. At 201 also train a one-hidden-layer MLP with 32 units for 40 fixed epochs. Fit both to **LeNet wrong digits** on the separate fitting paths. Use unchanged predictions for the ResNet label check. Use the original per-digit validation floors for LeNet rejection and fragmentation. Only training-free signals are compared for those two outcomes.
- For each label and generator, compute within-digit AUROC with ties receiving half credit. Average only over digits with both outcomes. Resample positive and negative rows separately within each digit (500 paired draws). The pointwise intervals use the 2.5% and 97.5% quantiles. A simultaneous band for one curve uses the 95th percentile of maximum absolute grid deviation. The first of two adjacent lower bounds strictly above 0.5 gives a detected onset. The MLP has only one point. Its onset is undefined. Within-digit Spearman uses negative final target confidence, so positive association means increased risk.
- For selection, pair consecutive seeds within each requested digit at step 201. The new primary comparison uses the exact expected error under uniform retention to remove the random choice noise seen previously. The original fresh-seed study keeps its separate seeded-random primary comparison. Retain seeded random as a sensitivity check here. Positive differences denote fewer mistakes relative to the stated control. Use 10,000 bootstrap resamples of entire pairs within digit. Report each generator independently.
- The training-free [preview comparison](preview_protocol.json) was specified separately before generating the evaluation seeds. The auxiliary class-error code comes from the team's seed-0 experiment. The post-hoc control uses final images and has no early selection role.

## Additional controls

![Rankings across models, judges and signals](ranking.png)

The [100-path replay smoke](preview_smoke.json) passed. In the full replay, both checkpoints matched archived Hal, RMS and external preview scores exactly on every path. These are **supplementary** comparisons on the same 9,000 outputs.

| DDPM seed | Target error at 201 | Rival margin at 201 | Target error at 300 | Rival margin at 300 | Final-image diagnostic |
|---|---:|---:|---:|---:|---:|
| 33 | 0.721 | 0.635 | 0.707 | 0.732 | 0.596 |
| 43 | 0.671 | 0.600 | 0.672 | 0.639 | 0.585 |
| 53 | 0.660 | 0.608 | 0.679 | 0.675 | 0.570 |

These are within-digit LeNet wrong-digit AUROCs. Target error alone ranked failures better than subtracting the best competing error at 201. Each paired 95% interval for margin minus target excluded zero under LeNet. Under ResNet this held for seeds 33 and 43 only. At 300 all six such intervals included zero. These pointwise comparisons have no family-wide correction. The most plausible alternative matched the final wrong LeNet digit in 57/266, 77/265 and 80/284 cases at 201, rising to 98/266, 109/265 and 123/284 at 300. See [paired contrasts](preview_auc.csv), [per-image scores](preview_scores.csv) and [policy counts](preview_policy.csv).

![Selection policies at their respective evaluation budgets](retention.png)

At 300, the margin reduced the LeNet error rate by 2.57–4.53 percentage points relative to uniform retention. This gives up more of the denoising budget and uses more scoring calls than Hal at 201. Comparisons across rows here do not establish relative performance at equal compute.

The [preview plan](preview_protocol.json) uses the team's class-error routine from `f8e801d`. At steps 201 and 300 it scores the denoiser's own clamped, 8-bit clean preview. All ten class labels see identical noise for each of two draws at DDPM indices 100 and 250. The risk margin equals target noise MSE minus the lowest competing MSE. A positive margin means another digit explains the preview better by this criterion. The external LeNet control consumes the floating-point preview. Neither classifier contributes to the internal margin.

The separate post-hoc diagnostic uses the completed floating-point output, one Gaussian noise vector shared across indices 150 down to 100 inclusive and a 51-estimate variance window. This implements the project's local sanity check. It uses no early selection budget. Do not interpret it as a future-blind predictor or as a reproduction of a published numerical result.

## Reproduction

Run in a separate clean project copy with the existing MNIST data, virtual environment, tracked seed-33 weights and fixed split. Start the new `results/mnist_robustness/` output folder with both frozen plans, `protocol.json` and `preview_protocol.json`. Preserve the published outputs in the original checkout. The GPU commands refuse to overwrite runs. A new run may differ numerically across GPU environments.

```powershell
. .\env.ps1
python -u -m scripts.mnist_robustness smoke
python -u -m scripts.mnist_robustness judge
python -u -m scripts.mnist_robustness 43
python -u -m scripts.mnist_robustness 53
python -u -m scripts.mnist_robustness_sample 33 smoke
foreach ($phase in @('fit','evaluation')) {
    foreach ($modelSeed in @(33,43,53)) {
        python -u -m scripts.mnist_robustness_sample $modelSeed $phase
        if ($LASTEXITCODE) { throw "Sampling failed." }
    }
}
python -m scripts.mnist_robustness_report --smoke
python -m scripts.mnist_robustness_report
python -m scripts.mnist_onset_panels --smoke
python -m scripts.mnist_onset_panels
python -u -m scripts.mnist_preview_check smoke
foreach ($modelSeed in @(33,43,53)) {
    python -u -m scripts.mnist_preview_check $modelSeed
    if ($LASTEXITCODE) { throw "Preview check failed." }
}
python -m scripts.mnist_preview_report
python -m scripts.plot_mnist_robustness
python -m unittest discover -s tests
```

The [training smoke](smoke_resnet18.json) included checkpoint restoration and [three DDPM updates](smoke_ddpm_93.json). The [sampling smoke](seed33_smoke.json) used 100 paths. Recording scores left all 100 floating-point final images unchanged. Each model receives the same 2,000 fitting seeds 831000–832999 and 3,000 held-out seeds 834000–836999. Each digit receives 200 and 300 paths, respectively. The per-trajectory CUDA RNG stream drives initialization and stochastic updates. Perturbations use a separate CUDA stream seeded by the first generation seed in each 100-path batch plus 839000.
