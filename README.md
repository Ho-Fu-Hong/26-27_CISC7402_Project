# Can a diffusion model recognize its own bad generations?

Course project for CISC 7402 (direction 3.1.2). For a fixed condition, only the random seed varies;
the question is whether signals computed inside the model early in the reverse process predict
whether the final sample will fail.

## Experiment results

Start with the [results summary and figures](docs/RESULTS.md). In a prospective two-candidate
test, the validation-selected RMS rule reduced LeNet-5 error from an expected 9.13% under
uniform retention to 6.08%. The 95% paired interval for the reduction was 2.49–3.62
percentage points, conditional on three fitted generators.

For a CPU walkthrough, open the [portable notebook](notebooks/diffusion_evidence.ipynb) in
Colab or Jupyter and run all cells. It includes numerical observations, refits the small
RGB probes and recomputes the main estimates without a private repository connection.
The [follow-up analysis](results/report_checks/README.md) covers score direction,
feature removal, diversity and sensitivity to the choice of classes.
The [final checks](results/final_checks/README.md) analyze opposing selections,
attainable ranking and the effect of pooling requested digits. See the
[proposal checklist](results/final_checks/COVERAGE.md) and [numerical audit](results/final_checks/AUDIT.md).

| Study | Evidence in this branch |
|---|---|
| 2D Gaussian mixture | [Analytic and learned samplers](results/gmm_pilot/README.md), [warning rule](results/gmm_pilot/warning_protocol.md) and [timing comparison](results/gmm_pilot/speciation/comparison.png) |
| Gaussian path dynamics | [First and persistent mode confidence](results/gmm_pilot/commitment/README.md) and [boundary control](results/gmm_pilot/commitment/paths.png) |
| MNIST reproduction | [Seed-33 setup and checkpoints](results/mnist_reproduction/README.md) and [onsets by outcome](results/mnist_reproduction/seed33/onsets.csv) |
| MNIST on new generation seeds | [Three cohorts, paired selection and condition strength](results/mnist_reproduction/fresh/README.md), [figure](results/mnist_reproduction/fresh/fresh_mnist.png) and [individual decisions](results/mnist_reproduction/fresh/selection_pairs.csv) |
| Training seeds, judges and previews | [Matched experiments](results/mnist_robustness/README.md), [rankings](results/mnist_robustness/ranking.png) and [masked AI audit](results/mnist_visual_audit/README.md) |
| Stochastic continuations | [Remaining outcome variance](results/mnist_continuations/README.md) and [finite-panel rankings](results/mnist_continuations/continuations.png) |
| Equal-budget retention | [Validation and prospective confirmation](results/mnist_equal_budget/README.md), [policy comparison](results/mnist_equal_budget/comparison.png) and [effects by digit](results/mnist_equal_budget/per_digit.csv) |
| CIFAR-10 extension | [Sampling and recognizability results](results/cifar10_pilot/README.md) and [ten-class protocol](results/cifar10_pilot/quality_protocol_ten_class.json). Human review packets and individual exports stay local. |
| CIFAR-10 RMS transfer | [45k local DDPM, paired visual outcomes and candidate counts](results/cifar_rms/README.md), [figure](results/cifar_rms/cifar_rms.png) and [per-class effects](results/cifar_rms/per_class.csv) |
| CIFAR-10 early probe | [Bottleneck ranking and a separate 51k training check](results/cifar_probe/README.md), [paired changes](results/cifar_probe/paired_changes.png) and [CPU replay](scripts/cifar_probe_report.py) |

The earlier fresh MNIST cohorts share the same trained weights. Hal predicted wrong digits in all three
cohorts. The primary paired interval for the improvement from selecting the lower-Hal candidate
included zero. Its [paired estimates](results/mnist_reproduction/fresh/selection.json) use one
seeded random draw and a different generation panel from the prospective confirmation.

After setup, run the checks below from the project root. They use the tracked tables and
synthetic fixtures without GPU sampling, local trajectory archives or human review exports.

```powershell
. .\env.ps1
python -m unittest discover -s tests -v
```

## Layout

| Path | Content |
|---|---|
| `src/config.py` | Paths, seeds, default hyperparameters |
| `src/data.py` | MNIST loading and the fixed train/validation split (`data/splits/`) |
| `src/models.py` | Judge classifiers (LeNet-5, ResNet-18) and the class-conditional U-Net |
| `src/diffusion.py` | DDPM with condition dropout; stochastic sampler that records per-step signals |
| `src/signals.py` | Training-free signals: x0-hat variance (Hal), condition strength, perturbation sensitivity |
| `src/metrics.py` | Within-condition AUC and Spearman, removal/retention at a threshold |
| `src/train.py` | Training loops |
| `scripts/smoke_test.py` | Tiny end-to-end run used before any long run |
| `results/` | Run logs (command, seed, outputs) |
| `docs/` | Progress notes and the project guide |

## Setup (PowerShell, Windows)

```powershell
python -m venv .venv
. .\env.ps1
python -m pip install -r requirements.txt
```

`env.ps1` activates `.venv` and keeps pip, torch and matplotlib caches under `.cache/`.

## Smoke test

```powershell
. .\env.ps1
python -m scripts.smoke_test
```

Writes `results/smoke/summary.json` and `results/smoke/samples.png`. The smoke test uses
deliberately undertrained models; its numbers only show that the pipeline runs and how long
each part takes.

## LeNet-5 training progress

```powershell
. .\env.ps1
python -m scripts.train_classifier --name lenet5 --epochs 5 --validation-only
```

PowerShell shows mean training loss and validation accuracy after every epoch. After the run,
open [the LeNet-5 notebook](notebooks/lenet5_training.ipynb) with a Python notebook kernel
that has Matplotlib. The notebook plots the epoch history from
`results/classifiers/lenet5_seed0.json`. This command evaluates the validation split.

## First MNIST validation run

After training the judge and the DDPM, pass the actual checkpoint paths. For example:

```powershell
. .\env.ps1
python -m scripts.mnist_validation --judge checkpoints/lenet5_seed0.pt --ddpm checkpoints/ddpm_base64_steps30000_seed0.pt
```

To use the proposal run's shared weights, place its `judge.pt`, `ddpm.pt`, and matching
`protocol.json` in `checkpoints/proposal/`. The runner uses the proposal's fixed linear
beta schedule and reads the number of timesteps and model width from the protocol.

```powershell
. .\env.ps1
python -m scripts.mnist_validation --judge checkpoints/proposal/judge.pt --ddpm checkpoints/proposal/ddpm.pt --proposal-protocol checkpoints/proposal/protocol.json
```

The pilot uses a fixed validation seed and one batch of eight samples per digit. It starts with
wrong-digit labels. Add `--tau` only to try a confidence cutoff on generated validation samples.
Reuse the same DDPM, device and batch size when comparing judge classifiers. Use
`--judge-name resnet18` with a ResNet-18 checkpoint. CUDA runs use deterministic
arithmetic with the fixed pilot seeds on the same software and hardware.

Each run creates a separate local directory in `results/mnist_validation/`:

- `summary.json` records the inputs, seeds, class counts and per-step within-class metrics. A
  missing AUC appears as `null` when no digit has both good and bad scored samples.
- `within_class_auc.png` shows early checkpoints with usable within-class AUC. It marks the
  covariance reference when the checkpoint uses the matching DDPM schedule and shows how many
  digits contribute to the plotted points.
- `blind_audit.png` presents up to 40 images with IDs only. Label the visible digit or mark the
  image illegible before looking at the judge labels.
- `samples.npz` stores images, final judge scores, per-step scores and bottleneck features.
  ID `A001` corresponds to the first entry of `audit_indices`, a row index into the sample arrays.

For a cloning check, add `--clone-step 380 --clones 8` to the validation command.
Pick a recorded positive DDPM step. The pilot repeats up to four original states per digit
with fresh noise and reports the fraction that fail. The original completion supplies the label.
Find the clone counts in `samples.npz` and the paired AUC comparisons in `summary.json` under
`cloning`. Each pair uses the same eligible originals. A finite number of repeats gives a
sampled reference whose precision depends on the number of repeats.

### Per-step logistic probe

Reuse the generated validation run and generate a separate fitting archive with the same DDPM
and judge checkpoints. Add `--split probe-train` to the sampling command and leave out cloning
options. For example, given run folders named `probe_train` and `pilot`:

```powershell
python -m scripts.mnist_probe --train results/mnist_validation/probe_train --validation results/mnist_validation/pilot
```

The fitting and validation modes use separate configured seed ranges. The probe applies the
validation run's failure rule to both sets. It fits a logistic model and a feature scaler on
the fitting archive at each recorded step, then reports scores on the validation rows only.
The report includes matched AUC comparisons with the existing signals and any saved cloning
reference. Steps with a single fitting outcome have no probe score.

## Conventions

- Time uses the DDPM index: larger `t` means more noise.
- Main experiments use the stochastic (ancestral) sampler, which the cloning ceiling needs.
- Thresholds and hyperparameters are chosen on the validation split only.
- Only one run uses the GPU at a time (`results/GPU.lock`).
