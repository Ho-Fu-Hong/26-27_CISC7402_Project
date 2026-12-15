# Early CIFAR-10 guidance comparisons

[Project overview](../../README.md) · [Training records](results/ddpm/) · [Early-warning code](scripts/cifar10_early_warning.py) · [Later transfer study](../../results/cifar_rms/README.md)

The historical implementation at `30f3988` compared classifier-free guidance scales with the same 20,000-update checkpoint. These counts use the Airbench96 judge on the 500 held-out images in each run. A within-class AUROC needs both successes and failures. The number of eligible classes shrinks as the judge makes fewer disagreements with the requested class.

| CFG | Wrong class | Eligible classes | Source |
| ---: | ---: | ---: | --- |
| 2.5 | 67 | 8 | [Run](results/ddpm/cifar10_early_warning_cfg25/run.json) · [Labels](results/ddpm/cifar10_early_warning_cfg25/labels.csv) |
| 4 | 25 | 5 | [Run](results/ddpm/cifar10_early_warning_cfg4/run.json) · [Labels](results/ddpm/cifar10_early_warning_cfg4/labels.csv) |
| 5.5 | 20 | 4 | [Run](results/ddpm/cifar10_early_warning_cfg55/run.json) · [Labels](results/ddpm/cifar10_early_warning_cfg55/labels.csv) |

These results describe classifier agreement. The later transfer panel used a separate 45,000-update EMA and recorded both classifier outputs and masked visual judgments. The [conditional-only run](results/ddpm/cifar10_early_warning/run.json) used a different checkpoint and is excluded from the table.

For the training arguments see the [training log](results/ddpm/cifar10_ddpm_base64_steps20000_seed0.json). Sampling requires local DDPM and Airbench96 weights. Use the recorded flags with `python -m scripts.cifar10_early_warning` from a disposable copy of this directory and set a fresh `--out` directory.
