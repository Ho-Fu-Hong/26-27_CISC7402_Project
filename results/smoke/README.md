# Smoke test log

Purpose: check that every part of the pipeline runs and measure how long each part takes.
The models are deliberately undertrained and only 8 samples are drawn, so none of these
numbers are experimental results.

## Command

```powershell
. .\env.ps1
python -m scripts.smoke_test
```

Defaults: seed 0, judge LeNet-5 for 200 steps, DDPM for 300 steps (batch 128, base 64 channels,
T = 500), classes 0 and 7 with 4 seeds each, 2 clones at the middle checkpoint, tau = 0.9.
Environment: Python 3.10.10, torch 2.5.1+cu121, NVIDIA GeForce RTX 3070 Laptop GPU.

## Runs

| Started | Change | Judge val acc | DDPM s/step | Sampling (8 samples) | Bad | Note |
|---|---|---|---|---|---|---|
| 2026-11-18T18:03:14 | first run | 0.935 | 0.0763 | 3.1 s | 8/8 | Samples were noise: EMA weights stayed close to the random init after 300 steps |
| 2026-11-18T18:04:48 | EMA warmup added | 0.935 | 0.0760 | 3.1 s | 4/8 | Digit-like samples; every metric path returns values |

`summary.json` and `samples.png` hold the second run (the first run's files were overwritten).

## Checked
- Fixed split written to `data/splits/mnist_split.json` (55000 train / 5000 validation).
- Signals recorded at 50 checkpoints (t = 490, 480, ..., 0): Hal, condition strength, perturbation
  sensitivity, 128-d bottleneck features, and the judge's probability on x0-hat.
- Cloning from the recorded x_t at t = 240 runs (2 clones in 2.2 s).
- `results/GPU.lock` is created during the run and removed afterwards.

## LeNet-5 monitor check

On 2026-11-24, a CPU fixture used seed 0 with 16 synthetic training images and 8 synthetic
validation images. The check invoked the classifier CLI with
`--name lenet5 --epochs 2 --batch-size 8 --validation-only` and fixture output paths.
Both epoch lines flushed to the console. The JSON saved both metric rows, and the
notebook cells drew the matching loss and accuracy curves. The final weights matched
the same fixture without the progress callback.
The fixture log and chart were saved under `.cache/lenet5_monitor_smoke/`.
