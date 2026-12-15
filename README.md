# Can a diffusion model recognize its own bad generations?

**CISC7402 · Mathematics for Artificial Intelligence · Group 33**

For a fixed requested digit, can a diffusion model tell which of two noisy trajectories is more likely to go wrong? **On MNIST, yes.** At a fixed budget, a rule chosen on validation pairs reduced wrong-digit errors on fresh seeds. On CIFAR-10, the same rule selected fewer recognizable images according to one masked AI reader.

[Research history](EXPERIMENT_HISTORY.md) · [Reproduction guide](REPRODUCIBILITY.md) · [Team contributions](CONTRIBUTIONS.md) · [Results and figures](docs/RESULTS.md) · [CPU notebook](notebooks/diffusion_evidence.ipynb)

## Check the main results

From the repository root, run this with Python 3.10 or later. It reads the included tables and requires only the standard library. No downloads or training are involved.

```console
python -m scripts.check_submission
```

| Question | Observation | Evidence |
| --- | --- | --- |
| Does mode separation predict warning time? | In the Gaussian mixture, the covariance reference was step 48. Hal first qualified at 60, confirmed at 70. Distance to the boundary ranked gap risk better at 60. | [Gaussian control](results/gmm_pilot/commitment/README.md) |
| Does an internal warning replicate? | Hal first warned of a wrong digit at step 201 in both the original MNIST run and the independent refit. The covariance reference was 115. | [Original onsets](results/proposal/onsets.csv) · [Refit](results/mnist_reproduction/seed33/onsets.csv) |
| Does acting on the score help? | At 781 calls per return, lower RMS reduced LeNet-5 errors from 9.13% expected under uniform choice to 6.08% on 7,500 returns. | [Locked choice and paired estimates](results/mnist_equal_budget/README.md) |
| Does the rule transfer? | At a separate CIFAR-10 budget, lower RMS returned 235 clear matches in 320 pairs versus 248 expected under uniform choice. | [Transfer](results/cifar_rms/README.md) · [Probe](results/cifar_probe/README.md) |
| Can airplanes become easier to recognize? | The reader recognized 12, 22 and 26 of 64 requests under the original, weaker-guidance and continued settings, respectively. The last comparison confounds training duration and class weighting. | [Separate follow-up](results/airplane/README.md) |

![Validation-selected policies and the direction of the transfer effect](results/report_checks/figures/03_selection.png)

Hal measures variation across recent clean predictions. RMS measures the root mean square difference between conditional and unconditional noise predictions. We rank within each requested class. The step counts run from noise toward the final image. The visual labels used for transfer are AI judgments. Classifier agreement is reported separately.

## Trace the work

- **Theory and warning.** [Gaussian paths](results/gmm_pilot/README.md), [fresh MNIST cohorts](results/mnist_reproduction/fresh/README.md), [multiple generators and judges](results/mnist_robustness/README.md), [stochastic continuations](results/mnist_continuations/README.md).
- **Original experiments.** [MNIST implementation](experiments/original_mnist/), [original outputs](results/proposal/), [color and cross-dataset controls](experiments/cross_dataset/), [early CIFAR-10 guidance experiments](experiments/cifar10_cfg/).
- **Checks and counterexamples.** [Disagreements](results/mnist_visual_audit/README.md), [color pilots](results/cifar10_pilot/README.md), [sensitivity checks](results/report_checks/README.md), [limits on ranking](results/final_checks/BOUNDS.md), [numerical audit](results/final_checks/AUDIT.md).
- **Scope.** This branch collects code and evidence for the course report. The dated notes, proposal text and figure inserts document earlier research stages. Figure numbers in those working files can differ from the submitted manuscript. See the [history](EXPERIMENT_HISTORY.md) for the mapping.

The tables support CPU checks without access to training hardware. They do not include every raw trajectory, model or image. The [reproduction guide](REPRODUCIBILITY.md) distinguishes table checks from rerunning generation.


Last update: 22:13 15/12/2026
