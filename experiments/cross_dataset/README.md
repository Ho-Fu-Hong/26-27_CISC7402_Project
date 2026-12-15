# Cross-dataset controls

[Panel counts and onsets](../../EXPERIMENT_HISTORY.md#additional-dataset-controls) · [Study code](scripts/proposal.py) · [Judge definitions](src/judges.py) · [All result folders](results/)

Snapshot `b5c9e0c` extends the MNIST setup. Both RGB controls use digit labels. One copies grayscale into each channel and the other assigns a stable random hue to each image. Cloning is disabled by default for these two controls. The CIFAR-10 and SVHN classifiers have separate weight sources and checksums. Comparisons across datasets also change the evaluation problem.

The historical command for each run appears in its `completed.json` beside its `protocol.json`. To run an example after activating the root environment, work in a separate copy of this directory and use fresh output paths.

```console
python -m scripts.proposal --dataset mnist_rgb --smoke --out results/replay_rgb_smoke
python -m scripts.proposal --dataset mnist_rgb --out results/replay_rgb
```

The RGB digit study reuses a grayscale judge if available or trains one from scratch. The judged labels and their split assignments in the included CSVs can be checked without the original weights.
