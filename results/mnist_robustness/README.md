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
```

The [training smoke](smoke_resnet18.json) included checkpoint restoration and [three DDPM updates](smoke_ddpm_93.json). The [sampling smoke](seed33_smoke.json) used 100 paths. Recording scores left all 100 floating-point final images unchanged. Each model receives the same 2,000 fitting seeds 831000–832999 and 3,000 held-out seeds 834000–836999. Each digit receives 200 and 300 paths, respectively. The per-trajectory CUDA RNG stream drives initialization and stochastic updates. Perturbations use a separate CUDA stream seeded by the first generation seed in each 100-path batch plus 839000.
