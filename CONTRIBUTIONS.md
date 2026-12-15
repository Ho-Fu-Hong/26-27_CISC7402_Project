# Contributions and provenance

[Overview](README.md) · [Research history](EXPERIMENT_HISTORY.md) · [Reproduction guide](REPRODUCIBILITY.md)

This submission brings together three lines of work. Roles describe contributions to the experiments. The original branches and commits preserve the development history. The author block and individual contribution statement are in the course report.

| Role | Contribution | Original revision and evidence |
| --- | --- | --- |
| Early diffusion and RGB experiments | Developed the initial diffusion implementation and CIFAR-10 training and evaluation code. Compared guidance settings and measured classifier-based failures. | `30f3988` · [Implementation and CFG records](experiments/cifar10_cfg/) |
| Original MNIST and dataset controls | Implemented the conditional MNIST study, internal scores, probes and repeated continuations. Extended the setup to other datasets and color controls. | `f8e801d` · [Original code](experiments/original_mnist/) · [Original results](results/proposal/) · `b5c9e0c` · [Additional panels](experiments/cross_dataset/) |
| Theory, replication and integration | Implemented Gaussian controls, reproduced MNIST, tested selection and robustness across models and judges, evaluated transfer, and integrated evidence and the report. | `8ac0b7a` · [Refit](results/mnist_reproduction/README.md) · `1b8b032` · [Main analyses](docs/RESULTS.md) · [Airplane follow-up](results/airplane/README.md) |

The main analyses include merged work from several contributors. The submission commit packages existing work. Its author and diff size do not measure the distribution of research effort.

## How this snapshot was assembled

- The root code and evidence follow `1b8b032` with the [airplane experiment](results/airplane/) from the local research revision `c091de0`. That local identifier records provenance. All files needed to check the airplane results are here, even if that older revision is unavailable remotely.
- The original MNIST results are included at `results/proposal/`. Separate source snapshots keep the different versions of `src` and `scripts` from overwriting one another. Preserved machine-specific commands use relative project paths in the imported run logs.
- The submission adds navigation, the standard-library checker, checkout settings for line endings, and a test-directory setup fix. Archived results, class labels and checkpoint values have not been retuned. Personal notes, individual human ballots, course materials and the manuscript are outside this snapshot.
- Codex and ChatGPT assisted with code, checks, analysis, writing, figures and presentation materials. Claude Code also assisted with setup, early MNIST work and presentation notes. The CIFAR-10 visual outcomes in the main analysis and airplane follow-up are from one masked AI reader.
