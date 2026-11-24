# Two-dimensional Gaussian mixture pilot

## Setup

The target has two equally likely Gaussian components at `(-2, 0)` and `(2, 0)`, each with
standard deviation `0.5` along both axes. A sample counts as a gap outcome if `abs(x) < 0.5`
and `abs(y) < 1.0`. The analytic score and MLP use the same initial draws from the exact noisy
mixture, 100-step schedule, and stochastic reverse noise. The MLP predicts the forward noise.
Training, validation initialization, and reverse-noise seeds are `0`, `1000`, and `1001`.

The direct mixture is a reference for the target distribution. Its gap probability is small
and positive. The analytic score is evaluated with the same finite-step sampler as the MLP.
Hal uses a trailing ten-prediction window ending at the current DDPM step. The first nine steps
in generation have no full-window score. The experiment uses one unconditional mixture.

## Output

| Method | Gap outcomes | Gap rate | Hal AUC at `t=75` | `t=50` | `t=25` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct mixture | 6 / 5,000 | 0.12% | | | |
| Analytic score | 8 / 5,000 | 0.16% | 0.570 | 0.528 | 0.847 |
| MLP | 69 / 5,000 | 1.38% | 0.496 | 0.638 | 0.853 |

The MLP produced more gap outcomes under these settings. On the MLP validation trajectories,
Hal was near chance early and ranked the gap outcomes more clearly later. The analytic-score
AUC comes from just eight gap outcomes. This single pilot does not establish the first reliable
warning step or variability across trained models.

- [Sample comparison](validation_seed1000/sample_comparison.png)
- [Hal AUC by DDPM step](validation_seed1000/hal_auc.png)
- [Run settings, training loss, timing, and metrics](validation_seed1000/summary.json)

## Reproduce

```powershell
. .\env.ps1
python -m unittest discover -s tests -v
python -m scripts.gmm_pilot --smoke --output-dir results/gmm_pilot/smoke_seed1000_rerun
python -m scripts.gmm_pilot --output-dir results/gmm_pilot/validation_seed1000_rerun
```

All nine unit tests passed. The smoke used 64 samples per method, 16 reverse steps, and 30 MLP
updates. The analytic arm had no gap outcomes and the MLP arm had 12. These smoke counts verify
the pipeline. The full run used 2,000 MLP updates. Measured CPU time was 4.86 seconds for
training and 0.69 seconds for sampling both arms, excluding startup and figure rendering.
The runner also saves the raw arrays and MLP weights locally in the selected run directory.
