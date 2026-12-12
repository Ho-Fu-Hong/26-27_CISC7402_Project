# Fresh-seed MNIST checks

The follow-up varies only generation randomness. Both [seed-33 weights](../README.md) stay fixed throughout. No training or real MNIST test images are used. The endpoint is LeNet-5 disagreement with the requested digit on the unquantized, clamped final sample. This is a classifier proxy for failure.

## 1. Replication across generation seeds

The fresh sample contains 237 wrong digits in 3,000 images. Every cohort supports above-chance ranking at the prespecified step 201 by its individual pointwise interval. The exact warning time varies. None of these cohorts first crosses at 201.

| Cohort | Wrong / 1,000 | Hal AUROC at 201 | Pointwise 95% interval | Onset → confirmation | Sampling seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| [A](A_run.json) | 71 | 0.6222 | 0.5478–0.6884 | 176 → 201 | 141.61 |
| [B](B_run.json) | 83 | 0.5965 | 0.5334–0.6658 | 250 → 275 | 136.00 |
| [C](C_run.json) | 83 | 0.5726 | 0.5195–0.6183 | 250 → 275 | 135.14 |

All ten digits contributed to each macro average. There were 2–24 errors per 100 samples in individual digit strata. Conditional bootstrap intervals cannot capture unobserved types of failure in such small strata. The simultaneous lower bounds at 201 were 0.5104, 0.4897 and 0.4695. The last two cohorts had isolated crossings at 176 that did not persist at the next checkpoint. The simultaneous bands cover the grid within a method and cohort only. See [per-digit support](hal_digits.csv), [grid estimates](hal_grid.csv), [sample scores](labels.csv) and [summary](hal.json).

## Frozen design

[Protocol](protocol.json) lists the split and checkpoint hashes, ranges, grid and bootstrap settings. Each range gives a unique CUDA RNG stream to each trajectory, with requested digit equal to the zero-based offset modulo ten. The historical sequence was 100033–102032. A technical smoke check uses 810000–810019. Validation uses 814000–814999. Cohorts A, B and C use 811000–811999, 812000–812999 and 813000–813999, respectively. Each evaluation cohort contains 100 samples per digit.

- Use the original stochastic, unguided 500-step conditional DDPM and its beta variance. Save Hal for every complete causal window of ten unclipped clean estimates, including the current pre-update estimate. Record conditional versus unconditional RMS distance on the original 21-point grid only. The null branch never affects sampling. A reverse step of 201 corresponds to DDPM index 299.
- Compute AUROC separately for each requested digit with both outcomes, then average equally. Resample within digit and outcome using the original 500 paired bootstrap draws. Report the fixed step-201 pointwise percentile interval separately from the simultaneous band. Band half-width is the 95th percentile of the largest absolute bootstrap deviation on the defined grid for one score and cohort. The first of two neighboring lower bounds strictly above 0.5 gives the onset. The pooled covariance reference is step 115.
- Freeze the new positive RMS hypothesis on validation before generating A, B or C. Preserve the original negative sign. Pairing, policy RNGs and the primary matched contrast are specified in the protocol before inspecting held-out results. No cohort is used to retune the model or select a step.
- Local compressed archives contain every image, seed, digit, prediction, target probability, Hal path and RMS grid. The tracked run manifests contain SHA-256 hashes, hardware, times and memory use. Text hashes use LF line endings. Binary hashes use unmodified bytes.

## Validation

The [decision record](validation_gate.json) predates all held-out runs. All ten digits had both outcomes, with 84 errors among 1,000 samples. At step 201 positive RMS had macro AUROC 0.6656 with pointwise 95% interval 0.6068–0.7233. This cleared the predefined lower bound of 0.5. Test both signs, keeping positive RMS a separate follow-up hypothesis.

## Reproduction

Use the existing project environment from the root. Restore the snapshot only if absent. A clean replication needs a separate checkout with the tracked outputs set aside and the protocol in place. The sampler refuses to replace existing cohorts. Each sampling command obtains the shared project GPU lock. The original training entry point is never invoked.

```powershell
. .\env.ps1
if (-not (Test-Path .cache/mnist-reproduction-f8e801d)) {
    git archive --format=zip --output=.cache/mnist-reproduction-f8e801d.zip f8e801d scripts src data/splits
    Expand-Archive .cache/mnist-reproduction-f8e801d.zip .cache/mnist-reproduction-f8e801d
}
python -u scripts/mnist_fresh.py sample smoke
python -u scripts/mnist_fresh.py sample validation
python scripts/mnist_fresh_report.py regression
python scripts/mnist_fresh_report.py gate
python -u scripts/mnist_fresh.py sample A
python -u scripts/mnist_fresh.py sample B
python -u scripts/mnist_fresh.py sample C
python scripts/mnist_fresh_report.py hal
```

The initial snapshot integrity check stopped before sampling due to Windows line endings. Normalizing CRLF for the Git blob check resolved this. The [smoke run](smoke_run.json) took 4.98 seconds for 20 paths and 14.18 seconds including comparison to the original full observer. Images, class predictions, target probabilities, IDs, all Hal values and every recorded RMS value matched exactly. The compressed archive used 44,381 bytes. Linear smoke projections per 1,000 trajectories were about 249 seconds and 2.22 MB, within the planned 30 minutes and 1 GiB. These are estimates. The optional [regression check](regression.json) needs the original local parent archives and reproduces the archived onset, AUROC and simultaneous width.
