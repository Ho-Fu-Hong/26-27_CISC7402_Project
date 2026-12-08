# CIFAR-10 RGB training pilot

PR #3 merged the grayscale MNIST reproduction into `master`. This pilot follows the teammate's initial CIFAR-10 DDPM training settings at `30f3988` for a local color-image run. It uses the official 50,000-image CIFAR-10 training split and a fixed update budget. The dataset entry is `data/splits/cifar10_split.json`.

## Setup

- 32 x 32 RGB images in 10 classes from [CIFAR-10](https://cave.cs.toronto.edu/kriz/cifar.html).
- The [Zenodo copy](https://zenodo.org/records/10089977) of the Python archive was verified against the dataset's MD5 `c58f30108f718f92721af3b95e74349a` before extraction into `data/raw/`. torchvision verified the extracted files on load.
- Seed 0, base width 32, batch size 64, learning rate 0.0002, and 5,000 optimizer updates. Both the training budget and the 500-step stochastic sampling schedule match the teammate's initial DDPM run.
- Sample previews use the same seed sequence at CFG 1 and CFG 4. Column headings identify requested classes. The previews are for visual inspection.

## Reproduction command

From the project root in PowerShell, with the unpacked CIFAR-10 Python archive under `data/raw/`:

```powershell
. .\env.ps1
$env:CISC7402_CIFAR_PILOT_ROOT = (Get-Location).Path
git archive --format=zip --output=.cache/cifar10-30f3988.zip 30f3988 scripts src
Expand-Archive -LiteralPath .cache/cifar10-30f3988.zip -DestinationPath .cache/cifar10-30f3988
Copy-Item -LiteralPath results/cifar10_pilot/run_pilot.py -Destination .cache/cifar10-30f3988/run_pilot.py
$runRoot = Join-Path $env:CISC7402_CIFAR_PILOT_ROOT 'results\cifar10_pilot'
New-Item -ItemType Directory -Path "$runRoot\smoke","$runRoot\seed0" -Force | Out-Null
Push-Location -LiteralPath .cache/cifar10-30f3988
try {
    python -u -m run_pilot --smoke 2>&1 | Tee-Object -FilePath "$runRoot\smoke\console.log"
    if ($LASTEXITCODE -ne 0) { throw 'The smoke test failed.' }
    python -u -m run_pilot 2>&1 | Tee-Object -FilePath "$runRoot\seed0\console.log"
    if ($LASTEXITCODE -ne 0) { throw 'The formal pilot failed.' }
} finally { Pop-Location }
```

The smoke test runs 20 optimizer updates with the same RGB model shape and batch size as the formal run. It also exercises both sampler settings. The formal run starts from random weights.

## Observed results

The CUDA smoke test completed 20 updates and 20 RGB previews. The formal run completed 5,000 updates in 133.83 seconds of training on an RTX 3070 Laptop GPU with Python 3.10.10 and PyTorch 2.5.1+cu121. The first logged mini-batch loss was 0.19291 at update 100. The last logged mini-batch loss was 0.02386 at update 5,000.

The model generated 40 previews, with two samples per requested class at CFG 1 and CFG 4. Both settings reuse the same initial seeds. The array check passed for all RGB samples. The saved DDPM checkpoint passed a strict CPU load and a 32 x 32 RGB forward pass, and the run released the GPU lock.

- [Training curve](seed0/training_loss.png)
- [Generated color previews](seed0/generated_previews.png)
- [Run metrics and seeds](seed0/run.json)

The local checkpoint is `seed0/ddpm.pt`. Its SHA-256 is `4ae1de0c3a91818b44ce1f14d0b98ed509d1305d66315614166a8ccf0dd97e73`. The training curve measures denoising loss. A wrong-class rate and Hal AUROC require independent final-image labels. See the [scoring review and blinded human-label pilot](../../docs/cifar10_scoring_review.md).
