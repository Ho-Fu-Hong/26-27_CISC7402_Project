# Generalization across training seeds and judges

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

The [preview plan](preview_protocol.json) uses the team's class-error routine from `f8e801d`. At steps 201 and 300 it scores the denoiser's own clamped, 8-bit clean preview. All ten class labels see identical noise for each of two draws at DDPM indices 100 and 250. The risk margin equals target noise MSE minus the lowest competing MSE. A positive margin means another digit explains the preview better by this criterion. The external LeNet control consumes the floating-point preview. Neither classifier contributes to the internal margin.

The separate post-hoc diagnostic uses the completed floating-point output, one Gaussian noise vector shared across indices 150 down to 100 inclusive and a 51-estimate variance window. This implements the project's local sanity check. It uses no early selection budget. Do not interpret it as a future-blind predictor or as a reproduction of a published numerical result.

## Reproduction

Run in a clean project checkout with the existing MNIST data, virtual environment, tracked seed-33 weights and fixed split. Use an empty `results/mnist_robustness/` output folder with the frozen `protocol.json` in place. Preserve the published outputs elsewhere in the project. The GPU commands refuse to overwrite runs. A new run may differ numerically across GPU environments.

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
python -u -m scripts.mnist_preview_check smoke
foreach ($modelSeed in @(33,43,53)) {
    python -u -m scripts.mnist_preview_check $modelSeed
    if ($LASTEXITCODE) { throw "Preview check failed." }
}
python -m scripts.mnist_preview_report
```

The [training smoke](smoke_resnet18.json) included checkpoint restoration and [three DDPM updates](smoke_ddpm_93.json). The [sampling smoke](seed33_smoke.json) used 100 paths. Recording scores left all 100 floating-point final images unchanged. Each model receives the same 2,000 fitting seeds 831000–832999 and 3,000 held-out seeds 834000–836999. Each digit receives 200 and 300 paths, respectively. The per-trajectory CUDA RNG stream drives initialization and stochastic updates. Perturbations use a separate CUDA stream seeded by the first generation seed in each 100-path batch plus 839000.
