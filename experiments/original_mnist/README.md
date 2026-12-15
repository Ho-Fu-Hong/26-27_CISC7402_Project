# Original conditional MNIST experiment

[Original results](../../results/proposal/) · [Independent refit](../../results/mnist_reproduction/README.md) · [Project overview](../../README.md)

This source snapshot is from `f8e801d`. The original held-out labels, onsets, curves and protocol are at the project root under `results/proposal/`. The later refit has its own weights and outcome files. Do not pool the two panels.

For a fresh run, activate the environment at the project root first. In a separate copy of this directory the entry point is `python -m scripts.proposal`. The [sampling code](src/proposal_sampling.py) and [report code](src/proposal_report.py) define the rollout and the sustained-warning rule. Use `--smoke` before a long run. The historical code resolves paths relative to this directory.
