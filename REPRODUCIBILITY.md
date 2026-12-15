# Reproduction guide

[Overview](README.md) · [Research history](EXPERIMENT_HISTORY.md) · [Source revisions](CONTRIBUTIONS.md)

## 1. Read the saved evidence

From the root of a clean checkout, use Python 3.10 or later. No environment installation, credentials, GPU or network are needed for this check once the files are present.

```console
python -m scripts.check_submission
```

The script checks the stored Gaussian and Hal warning times, recomputes wrong-digit counts and pair choices from the archived decisions and labels, and checks the extra dataset panels. The MNIST policy check expects 456 errors versus 684.5 expected under uniform choice. The fractional count averages both possible picks for each pair. For CIFAR-10 the corresponding comparison counts **matches**, so higher is better.

For the pixel diagnostic, use the [30-row CSV](results/mnist_equal_budget/per_digit.csv). Confirmation seeds 843000–847999 are shared across the three generators. For each generator and digit, compute `100 × (retained_msd / expected_msd − 1)` and average the signed changes equally. The result is −3.13%. The distances are saved summaries. Regenerating them requires the local raw images.

## 2. Run the CPU tests and analysis

The root environment was tested on Windows with Python 3.10. The [requirements](requirements.txt) pin the lab's CUDA-enabled PyTorch build. The checks below run on CPU. With an existing environment, skip environment creation and dependency installation.

```powershell
python -m venv .venv
. .\env.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m scripts.airplane_report check
python -m scripts.final_checks.replay
```

The replay runs small fixtures before checking the full tables. It verifies 64 groups of claims, caption sources, stored hashes, figure layouts and the earlier eight-figure packet. Rendering can depend on fonts and library versions. The packet is an analysis artifact with its own numbering. It predates the separate airplane experiment and the final manuscript. See [audit scope](results/final_checks/AUDIT.md).

## 3. Inspect or regenerate experiments

| Study | Starting point | Additional inputs for regeneration |
| --- | --- | --- |
| Gaussian mixture | [Training and schedules](results/gmm_pilot/README.md) · [warning rule](results/gmm_pilot/warning_protocol.md) | Synthetic data and recorded seeds |
| Original MNIST | [Source](experiments/original_mnist/) · [protocol](results/proposal/protocol.json) | MNIST download and local model training |
| MNIST reproduction | [Run procedure](results/mnist_reproduction/README.md) · [fresh cohorts](results/mnist_reproduction/fresh/README.md) | The refit checkpoints are included. Generation needs CUDA and the archived source. |
| Repeated continuations and selection | [Multiple fits](results/mnist_robustness/README.md) · [continuations](results/mnist_continuations/README.md) · [matched budget](results/mnist_equal_budget/README.md) | Additional fitted weights and full trajectory archives are local. |
| Cross-dataset studies | [Dataset controls](experiments/cross_dataset/) | Datasets and the corresponding judges |
| CIFAR-10 | [Early guidance](experiments/cifar10_cfg/) · [selection](results/cifar_rms/README.md) · [airplanes](results/airplane/README.md) | Local EMA checkpoints, judge weights and CIFAR-10 training data |

The main launchers that validate historical source hashes require a full Git checkout with the original commits available. A ZIP download is sufficient for the table checks. To prepare the two pinned source locations for those launchers, use a fresh checkout and run the following from its root.

```powershell
New-Item -ItemType Directory -Force .cache | Out-Null
git archive --format=zip --output=.cache/mnist.zip f8e801d scripts src data/splits
Expand-Archive .cache/mnist.zip .cache/mnist-reproduction-f8e801d
git archive --format=zip --output=.cache/rgb.zip 30f3988 src
Expand-Archive .cache/rgb.zip .cache/cifar10-30f3988
```

Historical commands describe the original machines. The settings and software versions are in the corresponding run records. The `experiments/` subdirectories have separate Python modules and working roots. Run each historical entry point from its own directory in a disposable copy. Protect existing outputs, keep long GPU runs sequential, and use the provided smoke modes first. The included tables can be audited without retraining.
