# MNIST proposal reproduction

The [fresh-seed follow-up](fresh/README.md) uses the frozen checkpoints from this run. It tests replication across generation seeds, matched two-candidate retention and a separate hypothesis about condition strength.

The December 8 run starts from random weights and uses the teammate's implementation at commit `f8e801d`. A local snapshot contains the original `scripts`, `src`, and fixed MNIST split. Its split hash matches the split on `max-branch`. The snapshot uses the existing project MNIST download, virtual environment, and shared GPU lock.

## Protocol

- Seed 33 for training and the published generation seed sequence.
- LeNet-5 for five epochs, with the checkpoint selected by validation accuracy. The source script reports real test accuracy after checkpoint selection.
- Base-32 conditional DDPM with 5,000 optimizer updates, batch size 64, and a stochastic 500-step reverse schedule.
- 2,000 generated trajectories, split evenly between probe fitting and held-out evaluation. The score definitions, bootstrap rule, and checkpoints come from the pinned source.
- The cloning protocol uses 40 held-out parents per digit, eight continuations, and eleven checkpoints. The full settings are recorded in `seed33/protocol.json`.

## Execution

The source snapshot was created from the project root with `git archive --format=zip --output=.cache/mnist-reproduction-f8e801d.zip f8e801d scripts src data/splits` and expanded to `.cache/mnist-reproduction-f8e801d/`. The following wrapper was saved as `run_original.py` in that snapshot. It redirects only the MNIST data path and the GPU lock and requires CUDA.

```python
import os
from pathlib import Path

import torch
from scripts import proposal
from src import data, utils

root = Path(os.environ["CISC7402_REPRO_ROOT"])
data.RAW_DIR = root / "data" / "raw"
utils.GPU_LOCK = root / "results" / "GPU.lock"
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable in the project environment.")
print(f"CUDA: {torch.cuda.get_device_name(0)}", flush=True)
with utils.gpu_lock("MNIST proposal reproduction"):
    proposal.main()
```

Run from the project root in PowerShell after creating the named output directories. Use a new output directory to rerun from random initialization. The original runner resumes completed stages when the protocol matches and the output directory already contains checkpoints.

```powershell
. .\env.ps1
$env:CISC7402_REPRO_ROOT = (Get-Location).Path
$runRoot = Join-Path $env:CISC7402_REPRO_ROOT 'results\mnist_reproduction'
$sourceDir = Join-Path $env:CISC7402_REPRO_ROOT '.cache\mnist-reproduction-f8e801d'
Push-Location -LiteralPath $sourceDir
try {
    python -u -m run_original --smoke --out "$runRoot\smoke" 2>&1 | Tee-Object -FilePath "$runRoot\smoke\console.log"
    if ($LASTEXITCODE -ne 0) { throw 'Smoke test failed.' }
    python -u -m run_original --out "$runRoot\seed33" 2>&1 | Tee-Object -FilePath "$runRoot\seed33\console.log"
    if ($LASTEXITCODE -ne 0) { throw 'Reproduction failed.' }
} finally { Pop-Location }
```

The CUDA smoke test completed training, 40 sample trajectories, cloning continuations, and the report. It used a 12-step schedule and smaller undertrained models. The formal run starts fresh in `seed33/`.

The run uses Python 3.10.10 with PyTorch 2.5.1+cu121 and CUDA 12.1 on an RTX 3070 Laptop GPU. `seed33/console.log` records progress. `seed33/training_progress.png` plots validation accuracy and logged DDPM mini-batch loss.

## Training results

| Model | Completed | Measured training time | Result |
| --- | ---: | ---: | --- |
| LeNet-5 | 5 epochs, 2,145 updates | 54.12 s | Best validation accuracy 98.38% at epoch 4 |
| Conditional DDPM | 5,000 updates | 124.89 s | Logged mini-batch loss 0.1298 at update 100 and 0.0346 at update 5,000 |

The reproduced checkpoints are available as [LeNet-5 (`judge.pt`)](seed33/judge.pt) and [DDPM (`ddpm.pt`)](seed33/ddpm.pt), with the matching [protocol](seed33/protocol.json). Their SHA-256 hashes are `0480cdda969db60822a408896fa4f974f7216160e7719d8d4dbb85f26d775d1c` and `157c9968dbebe044b7c5471f9d00e73a1890c06c6d559fd1eb09f02eef08de4f`, respectively. The training logs are `seed33/judge_training.json` and `seed33/ddpm_training.json`.

## Wrong-digit Hal result

| Quantity | Published run (`f8e801d`) | Local reproduction |
| --- | ---: | ---: |
| Held-out LeNet-5 wrong-digit labels | 96 / 1,000 | 93 / 1,000 |
| Hal within-digit macro AUROC at step 201 | 0.62948 | 0.62916 |
| First sustained warning checkpoint | 201 | 201 |
| Covariance reference | 115 | 115 |

The local AUC includes all ten digits. The first sustained warning was 86 denoising steps after the covariance reference. The two runs use the same training and generation seed protocol on separate environments. This comparison tests reproducibility under the fixed protocol.

The [Hal comparison plot](seed33/hal_reproduction.png) and [numeric summary](seed33/hal_reproduction.json) use the held-out parent trajectories. The comparison reads the original curve from `f8e801d:results/proposal/curves.csv` and calls the pinned `point_auc`, `bootstrap_grid`, and `onset_row` functions. The local class labels were checked against the stored final predictions. The AUC at step 201 was also cross-checked with scikit-learn.

## Complete evaluation

The original runner completed all 2,000 parent trajectories, 35,200 cloned continuations, and all three failure-outcome reports. The full process took about 31 minutes from protocol write to report completion and released the shared GPU lock. The full report independently confirmed the Hal AUC and held-out failure count in the table above.

| Wrong-digit method | Published onset | Local onset |
| --- | ---: | ---: |
| Hal | 201 | 201 |
| Condition strength | No sustained warning | No sustained warning |
| Perturbation sensitivity | 275 | 275 |
| Per-step probe | 425 | 425 |
| Cloning | 50 | 100 |

Cloning was evaluated on the matched 400-parent subset and required additional diffusion continuations. The other onsets in the table use 1,000 held-out images. The onset comparison uses the same prespecified rule and treats each result as an estimate on its evaluation grid.

The full outputs include [wrong-digit curves](seed33/wrong_digit.png), [onset estimates](seed33/onsets.csv), [per-digit counts](seed33/counts.csv), and [final-image examples](seed33/label_audit.png). The [training progress plot](seed33/training_progress.png) shows both training curves and the completed evaluation workload.
