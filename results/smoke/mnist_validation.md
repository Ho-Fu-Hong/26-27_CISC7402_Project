# MNIST generated-validation smoke run

Run on 2026-11-20 with PyTorch 2.5.1+cu121. The checkpoints contain randomly initialized
weights, so the measurements below verify the runner and its files. Trained-model performance
remains pending. Model initialization used the project seed, 0. Validation used the configured
seed 1000, with separate trajectory and perturbation streams for each digit.

## Checks performed

| Run | Images | Recorded checkpoints | Check |
| --- | ---: | ---: | --- |
| `smoke_cpu_complete` | 20 | 50 | All ten digits, full schedule, strict JSON, blind-image ID mapping, and an early AUC figure |
| `smoke_cpu_complete_short` | 20 | 3 | Low-confidence branch, unavailable Hal during window warm-up, and a missing AUC when every image was labeled bad |
| `smoke_cuda_repeat_lenet` and `smoke_cuda_repeat_resnet` | 20 each | 3 each | Replacing the judge preserved the images, features, internal scores and audit order exactly in these runs |
| `smoke_cuda_complete` | 80 | 50 | Default architecture and batch size on CUDA, then shared GPU lock cleanup |

An additional CPU repeat matched the images and internal scores after changing the confidence
cutoff. A synthetic metric check showed the difference between within-digit and pooled AUC.
Two simultaneous lock attempts admitted one owner. A duplicate output directory was rejected
and the existing report hash stayed the same.

## Reproduce the CLI smoke runs

Run from the project root. Each output directory must be new. The local run directories under
`results/mnist_validation/` hold the exact invocation, checkpoint hashes, seeds and outputs.

```powershell
. .\env.ps1
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
@'
from dataclasses import asdict
from pathlib import Path
import torch
from src.config import SEED, DiffusionConfig
from src.models import ConditionalUNet, LeNet5, ResNet18MNIST

root = Path(".cache/mnist_validation_smoke")
root.mkdir(parents=True, exist_ok=True)
torch.manual_seed(SEED)
small = DiffusionConfig(base_channels=8)
weights = ConditionalUNet(base=small.base_channels).state_dict()
torch.save({"config": asdict(small), "state_dict": weights}, root / "untrained_ddpm.pt")
torch.save(LeNet5().state_dict(), root / "untrained_judge.pt")
short = DiffusionConfig(timesteps=21, base_channels=8)
torch.save({"config": asdict(short), "state_dict": weights}, root / "untrained_ddpm_short.pt")
torch.manual_seed(SEED)
default = DiffusionConfig()
weights = ConditionalUNet(base=default.base_channels).state_dict()
torch.save({"config": asdict(default), "state_dict": weights}, root / "untrained_ddpm_default.pt")
torch.save(ResNet18MNIST().state_dict(), root / "untrained_resnet18.pt")
'@ | python -

$fixture = '.cache/mnist_validation_smoke'
$output = 'results/mnist_validation'
python -m scripts.mnist_validation --ddpm "$fixture/untrained_ddpm.pt" --judge "$fixture/untrained_judge.pt" --device cpu --seeds-per-class 2 --output-dir "$output/smoke_cpu_complete"
python -m scripts.mnist_validation --ddpm "$fixture/untrained_ddpm_short.pt" --judge "$fixture/untrained_judge.pt" --device cpu --seeds-per-class 2 --tau 0.5 --output-dir "$output/smoke_cpu_complete_short"
python -m scripts.mnist_validation --ddpm "$fixture/untrained_ddpm_short.pt" --judge "$fixture/untrained_judge.pt" --device cuda --seeds-per-class 2 --output-dir "$output/smoke_cuda_repeat_lenet"
python -m scripts.mnist_validation --ddpm "$fixture/untrained_ddpm_short.pt" --judge "$fixture/untrained_resnet18.pt" --judge-name resnet18 --device cuda --seeds-per-class 2 --output-dir "$output/smoke_cuda_repeat_resnet"
python -m scripts.mnist_validation --ddpm "$fixture/untrained_ddpm_default.pt" --judge "$fixture/untrained_judge.pt" --output-dir "$output/smoke_cuda_complete"
```

The CUDA rerun used deterministic algorithms after an earlier comparison showed small
floating-point differences. Compare judges on the same hardware and software with the same
DDPM checkpoint and sample count. [PyTorch 2.5.1 reproducibility notes](https://github.com/pytorch/pytorch/blob/v2.5.1/docs/source/notes/randomness.rst)

## Single-checkpoint cloning

The smoke used the same untrained fixtures. Clone streams used seeds 1021–1030, separate
from the original trajectories, perturbations and blind-audit order.

| Run | DDPM step | Parent states | Continuations | Check |
| --- | ---: | ---: | ---: | --- |
| `smoke_clone_cpu` | 10 | 40 | 120 | The 50 original sample rows matched the CPU run without cloning exactly. Only four states per digit were cloned. |
| `smoke_clone_cpu_null` | 20 | 20 | 40 | The synthetic confidence cutoff flagged all originals and continuations. Within-digit AUC was null and the incomplete Hal window was excluded from both sides of its paired comparison. |
| `smoke_clone_cuda_reference` | 380 | 40 | 80 | The 80 original samples and their scores matched the CUDA run without cloning exactly. The GPU lock was released. |

The three CPU unit tests cover an exact replay from the full-precision pre-update state,
fresh suffix draws with the same failure rule, and matched AUC support. CLI checks
reject terminal, unrecorded and out-of-range steps, and reject fewer than two repeats.

```powershell
. .\env.ps1
python -m unittest discover -s tests -p test_mnist_cloning.py -v
$fixture = '.cache/mnist_validation_smoke'
$output = 'results/mnist_validation'
python -m scripts.mnist_validation --ddpm "$fixture/untrained_ddpm_short.pt" --judge "$fixture/untrained_judge.pt" --device cpu --seeds-per-class 5 --output-dir "$output/smoke_clone_cpu_baseline"
python -m scripts.mnist_validation --ddpm "$fixture/untrained_ddpm_short.pt" --judge "$fixture/untrained_judge.pt" --device cpu --seeds-per-class 5 --clone-step 10 --clones 3 --output-dir "$output/smoke_clone_cpu"
python -m scripts.mnist_validation --ddpm "$fixture/untrained_ddpm_short.pt" --judge "$fixture/untrained_judge.pt" --device cpu --seeds-per-class 2 --clone-step 20 --clones 2 --tau 1 --output-dir "$output/smoke_clone_cpu_null"
python -m scripts.mnist_validation --ddpm "$fixture/untrained_ddpm_default.pt" --judge "$fixture/untrained_judge.pt" --device cuda --clone-step 380 --clones 2 --output-dir "$output/smoke_clone_cuda_reference"
```

## Per-step logistic probe

The fitting and validation base seeds were 2000 and 1000. The checks used the untrained
checkpoints above. Two separate sample archives were generated for each normal comparison.

| Probe run | Fitting samples | Validation samples | Fits | Check |
| --- | ---: | ---: | ---: | --- |
| `smoke_probe_cpu_final` | 50 | 50 | 3 of 3 | Independent seeds and matched comparisons, including cloning at t=10 |
| `smoke_probe_cpu_final_null` | 50 | 20 | 0 of 3 | The validation cutoff of 1 made every fitting outcome bad, so scores stayed unavailable |
| `smoke_probe_cuda_pair` | 80 | 80 | 50 of 50 | Full-schedule bottleneck features generated on CUDA and logistic fitting on CPU, with a cloning comparison at t=380 |

The probe tests verify disjoint seeds, consistent checkpoints, and isolation of the fitting
procedure from changes in validation labels or unrelated validation features. The CLI rejected
a validation directory supplied as the fitting run. Re-running validation after adding the
fitting split reproduced the original arrays and the cloning summary exactly on CPU.

```powershell
. .\env.ps1
python -m unittest discover -s tests -v
$fixture = '.cache/mnist_validation_smoke'
$output = 'results/mnist_validation'
python -m scripts.mnist_validation --ddpm "$fixture/untrained_ddpm_short.pt" --judge "$fixture/untrained_judge.pt" --device cpu --seeds-per-class 5 --split probe-train --output-dir "$output/smoke_probe_cpu_train"
python -m scripts.mnist_validation --ddpm "$fixture/untrained_ddpm_short.pt" --judge "$fixture/untrained_judge.pt" --device cpu --seeds-per-class 5 --clone-step 10 --clones 3 --output-dir "$output/smoke_probe_cpu_validation"
python -m scripts.mnist_probe --train "$output/smoke_probe_cpu_train" --validation "$output/smoke_probe_cpu_validation" --output-dir "$output/smoke_probe_cpu_final"
python -m scripts.mnist_probe --train "$output/smoke_probe_cpu_train" --validation "$output/smoke_clone_cpu_null" --output-dir "$output/smoke_probe_cpu_final_null"
python -m scripts.mnist_validation --ddpm "$fixture/untrained_ddpm_default.pt" --judge "$fixture/untrained_judge.pt" --device cuda --split probe-train --output-dir "$output/smoke_probe_cuda_train"
python -m scripts.mnist_probe --train "$output/smoke_probe_cuda_train" --validation "$output/smoke_clone_cuda_reference" --output-dir "$output/smoke_probe_cuda_pair"
```

## Proposal checkpoint format

The CPU smoke saved the same untrained LeNet-5 and DDPM weights in both formats. The native,
proposal and mixed-format runs each scored 20 images at 3 checkpoints. All sample arrays
matched exactly. The proposal run recorded the protocol path and SHA-256 in `summary.json`.
The wrapped DDPM without a protocol and the protocol with `base=7` both exited with status 2
before sampling. All six existing unit tests passed.

```powershell
. .\env.ps1
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
@'
import json
from dataclasses import asdict
from pathlib import Path

import torch

from src.config import DiffusionConfig
from src.models import ConditionalUNet, LeNet5

root = Path('.cache/mnist_proposal_import_smoke')
root.mkdir(parents=True, exist_ok=True)
torch.manual_seed(42)
ddpm = ConditionalUNet(base=8).state_dict()
judge = LeNet5().state_dict()
config = DiffusionConfig(timesteps=21, base_channels=8)
torch.save({'config': asdict(config), 'state_dict': ddpm}, root / 'native_ddpm.pt')
torch.save(judge, root / 'native_judge.pt')
torch.save({'weights': ddpm, 'metrics': {}}, root / 'ddpm.pt')
torch.save({'weights': judge, 'metrics': {}}, root / 'judge.pt')
for name, base in [('protocol', 8), ('invalid_protocol', 7)]:
    (root / f'{name}.json').write_text(json.dumps({'seed': 42, 'timesteps': 21, 'base': base}))
'@ | python -
$fixture = '.cache/mnist_proposal_import_smoke'
$output = 'results/mnist_validation'
$sampling = @('--device', 'cpu', '--seeds-per-class', '2')
python -m scripts.mnist_validation @sampling --ddpm "$fixture/native_ddpm.pt" --judge "$fixture/native_judge.pt" --output-dir "$output/smoke_import_native"
python -m scripts.mnist_validation @sampling --ddpm "$fixture/ddpm.pt" --judge "$fixture/judge.pt" --proposal-protocol "$fixture/protocol.json" --output-dir "$output/smoke_import_proposal"
python -m scripts.mnist_validation @sampling --ddpm "$fixture/native_ddpm.pt" --judge "$fixture/judge.pt" --output-dir "$output/smoke_import_mixed"
python -m scripts.mnist_validation @sampling --ddpm "$fixture/ddpm.pt" --judge "$fixture/judge.pt" --output-dir "$output/smoke_import_missing_protocol"
python -m scripts.mnist_validation @sampling --ddpm "$fixture/ddpm.pt" --judge "$fixture/judge.pt" --proposal-protocol "$fixture/invalid_protocol.json" --output-dir "$output/smoke_import_invalid_protocol"
python -m unittest discover -s tests -v
```
