# Two-dimensional Gaussian mixture pilot

The [trajectory replay](commitment/README.md) compares the covariance reference and Hal warning with first and persistent mode confidence on the same paths.

## Setup

The target has two equally likely Gaussian components at `(-2, 0)` and `(2, 0)`, each with
standard deviation `0.5` along both axes. A sample counts as a gap outcome if `abs(x) < 0.5`
and `abs(y) < 1.0`. The analytic score and MLP use the same initial draws from the exact noisy
mixture, 100-step schedule, and stochastic reverse noise. The MLP predicts the forward noise.
Training, validation initialization, and reverse-noise seeds were `(0, 1000, 1001)` in the
first run and `(1, 1002, 1003)` in the repeat. The model, schedule, gap rule, sample count,
and Hal window were identical across runs.

The direct mixture is a reference for the target distribution. Its gap probability is small
and positive. The analytic score is evaluated with the same finite-step sampler as the MLP.
Hal uses a trailing ten-prediction window ending at the current DDPM step. The first nine steps
in generation have no full-window score. The experiment uses one unconditional mixture.

## Output

| Training seed | Method | Gap outcomes | Gap rate | Hal AUC at `t=75` | `t=50` | `t=25` |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Direct mixture | 6 / 5,000 | 0.12% | | | |
| 0 | Analytic score | 8 / 5,000 | 0.16% | 0.570 | 0.528 | 0.847 |
| 0 | MLP | 69 / 5,000 | 1.38% | 0.496 | 0.638 | 0.853 |
| 1 | Direct mixture | 7 / 5,000 | 0.14% | | | |
| 1 | Analytic score | 10 / 5,000 | 0.20% | 0.439 | 0.702 | 0.656 |
| 1 | MLP | 59 / 5,000 | 1.18% | 0.529 | 0.555 | 0.828 |

Both runs produced more gap outcomes with the MLP. On its validation trajectories, Hal was near
chance at `t=75` and ranked gap outcomes more clearly at `t=25`. Midpoint AUC fell from 0.638
to 0.555 in the repeat, so the earliest reliable warning step remains unresolved. The
analytic-score AUC is based on eight and ten gap outcomes, respectively.

- First run: [sample comparison](validation_seed1000/sample_comparison.png), [Hal AUC](validation_seed1000/hal_auc.png), [settings and metrics](validation_seed1000/summary.json)
- Repeat: [sample comparison](validation_seed1002/sample_comparison.png), [Hal AUC](validation_seed1002/hal_auc.png), [settings and metrics](validation_seed1002/summary.json)

## Sustained Hal warning across twelve new seeds

The [warning protocol](warning_protocol.md) was committed at `6e08e5e` before running
training seeds 2 through 13. It requires at least eleven of twelve runs to exceed AUC 0.60
at both checkpoints of a pair. The two pilot runs were excluded.

| DDPM checkpoint pair | Runs above 0.60 at both | Result |
| --- | ---: | --- |
| `60 → 50` | 2 / 12 | Below required support |
| `50 → 40` | 8 / 12 | Below required support |
| `40 → 30` | 12 / 12 | First qualifying pair |

The first qualifying pair had a Bonferroni-adjusted p-value of 0.002197. Median AUC rose from
0.622 at `t=50` to 0.684 at `t=40` and 0.805 at `t=30`. The first qualifying checkpoint
was the 60th denoising prediction, confirmed at the 70th. The pair identifies the first
sustained warning on the chosen grid for this Gaussian setup. At the last pair, `10 → 0`,
only seven runs met the floor at both steps.

The MLP gap rate ranged from 0.94% to 2.08%, versus 0.02% to 0.24% for the analytic sampler.
The MLP had more gap outcomes in all twelve runs. All ten unit tests passed. The seed-2
smoke used 64 samples per method and had one analytic and nine MLP gap outcomes. Independently
recomputed all validation gap counts, checkpoint AUC values, and adjusted tests from the raw
arrays and confirmed agreement with the aggregate output.

[Across-seed Hal chart](hal_warning/hal_reliability.png) · [Per-seed metrics and commands](hal_warning/summary.json)

## Covariance reference and Hal warning on the same schedule

The exact clean mixture has covariance `diag(4.25, 0.25)`. Following the proposal, use the
first reverse step where the largest eigenvalue times cumulative signal retention reaches one
(`4.25 * alpha_bar[t] >= 1)). This applies the high-dimensional spectral convention as a
reference for the two-dimensional pilot. [Biroli et al., Eq. 4 and Appendix B.1](https://arxiv.org/html/2402.18491)

| Event | DDPM `t` | Denoising step | Exact noisy mixture with mode posterior above 0.90 |
| --- | ---: | ---: | ---: |
| Covariance reference | 52 | 48 | 53.94% |
| First qualifying Hal checkpoint | 40 | 60 | 82.28% |
| Confirming Hal checkpoint | 30 | 70 | 95.12% |

The first qualifying Hal checkpoint was twelve denoising steps after the covariance reference.
The posterior column comes from the known noisy mixture at each fixed step. Hal AUC comes from
the trained MLP's validation trajectories and predicts the gap outcome. The chosen ten-step grid
sets the resolution of the Hal result. An independent numerical integration verified the three
posterior values and the time conversion.

[Common-axis comparison chart](speciation/comparison.png) · [Reference and curve data](speciation/summary.json)

## Reproduce

```powershell
. .\env.ps1
python -m unittest discover -s tests -v
python -m scripts.gmm_pilot --smoke --output-dir results/gmm_pilot/smoke_seed1000_rerun
python -m scripts.gmm_pilot --output-dir results/gmm_pilot/validation_seed1000_rerun
python -m scripts.gmm_pilot --seed 1 --smoke --output-dir results/gmm_pilot/smoke_seed1002_rerun
python -m scripts.gmm_pilot --seed 1 --output-dir results/gmm_pilot/validation_seed1002_rerun
python -m scripts.gmm_speciation
```

All nine unit tests passed. The smoke used 64 samples per method, 16 reverse steps, and 30 MLP
updates. The analytic arm had no gap outcomes and the MLP arm had 12. These smoke counts verify
the pipeline. The full run used 2,000 MLP updates. Measured CPU time was 4.86 seconds for
training and 0.69 seconds for sampling both arms, excluding startup and figure rendering.
The repeat smoke passed with the same short schedule. The analytic arm had zero gap outcomes
and the MLP had nine. The full repeat used 4.49 seconds for CPU training and 0.60 seconds for
sampling. Gap labels and per-step AUC values from both runs were verified against the raw arrays.
The runner saves the raw arrays and MLP weights locally in the selected run directory.
