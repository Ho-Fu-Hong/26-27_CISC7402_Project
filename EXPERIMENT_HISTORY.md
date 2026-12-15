# Experiment history

[Overview](README.md) · [Reproduction](REPRODUCIBILITY.md) · [Contributions](CONTRIBUTIONS.md)

## From a timing hypothesis to a selection test

The [proposal](proposal_2page.tex) asked whether model signals could flag failure early and whether warning coincided with separation into modes. The evidence below distinguishes a warning in a population from a decision that improves a returned image.

### 1. What does an early warning measure?

In a two-mode Gaussian mixture the boundary is known. The [speciation calculation](results/gmm_pilot/README.md) predicts separation at step 48. The [warning protocol](results/gmm_pilot/warning_protocol.md) requires neighboring checkpoints to clear a threshold across independent fits. Hal first qualified at 60. At that checkpoint the [geometric control](results/gmm_pilot/commitment/ambiguity.csv) ranked gap outcomes better in every fit. The [trajectory analysis](results/gmm_pilot/commitment/README.md) also distinguishes crossing a confidence threshold from staying on the final side.

### 2. Does it generalize to learned digit generation?

The [original MNIST study](results/proposal/onsets.csv) and [seed-33 reproduction](results/mnist_reproduction/README.md) agree on the first Hal warning for wrong digits. Repeated continuations warned earlier, at 50 and 100 respectively. A test with the same training recipe cannot measure variability across fitted generators. The [fresh-seed panels](results/mnist_reproduction/fresh/README.md) change generation randomness, while the [three-fit study](results/mnist_robustness/README.md) also varies training seeds and judges.

The initial weak-response hypothesis did poorly for wrong digits. The opposite sign was checked separately. [Pooling requested digits](results/final_checks/README.md) can reverse a comparison because most cross-digit pairs then compare different tasks. The [continuation bounds](results/final_checks/BOUNDS.md) quantify how much better a ranking might be with access to more futures.

### 3. What happens when we choose a candidate?

The first [Hal comparison](results/mnist_reproduction/fresh/selection.json) against a seeded random pick was inconclusive. The [fixed-budget design](results/mnist_equal_budget/protocol.json) allowed inexpensive signals to decide later. The [validation decision](results/mnist_equal_budget/selected.json) fixed lower RMS before confirmation. The [effects table](results/mnist_equal_budget/effects.csv) separates three comparators: exact uniform expectation, a seeded pick and Hal. The mean signed change in within-digit squared pixel distance was −3.13% over 30 digit–generator cells, a proxy for variation.

### 4. What carries over to color images?

[Initial CFG experiments](experiments/cifar10_cfg/) compared classifier outcomes. [Pilot reviews](results/cifar10_pilot/README.md) exposed discrepancies between labels and recognizability. On [new pairs](results/cifar_rms/transfer.json), the locked MNIST direction lost 4.06 percentage points against the uniform expectation for one masked AI reader. The validation-selected alternative changed both timing and direction. The [probe experiments](results/cifar_probe/README.md) and [airplane follow-up](results/airplane/README.md) address different questions.

The airplane study used fresh seeds, retained all images and made no RMS selection. Compared with the original setting, the selected arm gained 19 clear matches and lost five. Both arms had 61 classifier hits. Other classes declined in aggregate. We cannot infer that guidance caused the transfer reversal.

## Additional dataset controls

The [cross-dataset experiments](experiments/cross_dataset/) vary channels, training duration, data and judge. The two RGB digit controls share the original labels. One replicates grayscale channels and one assigns a fixed hue per image. A missing onset indicates that the criterion did not pass on the observed grid. Counts are held-out classifier errors and cannot be read as comparable human quality scores across datasets.

| Panel | Wrong / 1,000 | First sustained Hal warning | Logs |
| --- | ---: | --- | --- |
| Three-channel grayscale MNIST | 221 | 126 | [Onsets](experiments/cross_dataset/results/proposal_mnist_rgb/onsets.csv) · [Labels](experiments/cross_dataset/results/proposal_mnist_rgb/labels.csv) |
| Fixed-color MNIST | 310 | 250 | [Onsets](experiments/cross_dataset/results/proposal_mnist_color/onsets.csv) · [Labels](experiments/cross_dataset/results/proposal_mnist_color/labels.csv) |
| Fashion-MNIST | 204 | Undetected | [Onsets](experiments/cross_dataset/results/proposal_fashionmnist/onsets.csv) · [Labels](experiments/cross_dataset/results/proposal_fashionmnist/labels.csv) |
| SVHN | 833 | Undetected | [Onsets](experiments/cross_dataset/results/proposal_svhn/onsets.csv) · [Labels](experiments/cross_dataset/results/proposal_svhn/labels.csv) |
| CIFAR-10, 5k updates | 768 | Undetected | [Onsets](experiments/cross_dataset/results/proposal_cifar10/onsets.csv) · [Labels](experiments/cross_dataset/results/proposal_cifar10/labels.csv) |
| CIFAR-10, 50k updates | 610 | Undetected | [Onsets](experiments/cross_dataset/results/proposal_cifar10_50k/onsets.csv) · [Labels](experiments/cross_dataset/results/proposal_cifar10_50k/labels.csv) |

## Find the report evidence

| Report topic | Files in this branch |
| --- | --- |
| Gaussian paths and warning | [Figure source](results/report_checks/figures/01_gaussian.png) · [Paths](results/gmm_pilot/commitment/curves.csv) |
| MNIST timing and selection | [Warning panels](results/report_checks/figures/02_warning.png) · [Selection panels](results/report_checks/figures/03_selection.png) |
| Transfer and airplane pairs | [Confirmation labels](results/cifar_rms/confirmation_visual.csv) · [Scores](results/cifar_rms/confirmation_scores.csv) · [Airplanes](results/airplane/first_eight.png) |
| Appendix diagnostics | [Onset replay](results/final_checks/onset_replay.csv) · [Ranking and pooling](results/final_checks/figures/) · [Ablations](results/report_checks/figures/) |
| Quantitative checks | [Claim groups](results/final_checks/claims.csv) · [Airplane outcomes](results/airplane/per_class.csv) |
