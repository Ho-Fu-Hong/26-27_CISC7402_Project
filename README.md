# Can a diffusion model recognize its own bad generations?

Course project for CISC 7402 (direction 3.1.2). For a fixed condition, only the random seed varies;
the question is whether signals computed inside the model early in the reverse process predict
whether the final sample will fail.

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

## Conventions

- Time uses the DDPM index: larger `t` means more noise.
- Main experiments use the stochastic (ancestral) sampler, which the cloning ceiling needs.
- Thresholds and hyperparameters are chosen on the validation split only.
- Only one run uses the GPU at a time (`results/GPU.lock`).
