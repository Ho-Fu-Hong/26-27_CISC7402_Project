# Fresh-seed MNIST checks

The follow-up varies only generation randomness. Both [seed-33 weights](../README.md) stay fixed throughout. No training or real MNIST test images are used. The endpoint is LeNet-5 disagreement with the requested digit on the unquantized, clamped final sample. This is a classifier proxy for failure.

![Fresh MNIST warning, paired risk reduction and score direction](fresh_mnist.png)

[Vector figure](fresh_mnist.svg). Each cohort contains 1,000 trajectories. Panel A displays macro AUROC and marks the first of two qualifying checkpoints. Panel B shows the paired difference in wrong-digit percentages at a matched budget. Panel C compares the two signs of the same RMS feature at step 201. The plot command also writes a local vector PDF for LaTeX.

## 1. Replication across generation seeds

The fresh sample contains 237 wrong digits in 3,000 images. Every cohort supports above-chance ranking at the prespecified step 201 by its individual pointwise interval. The exact warning time varies. None of these cohorts first crosses at 201.

| Cohort | Wrong / 1,000 | Hal AUROC at 201 | Pointwise 95% interval | Onset → confirmation | Sampling seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| [A](A_run.json) | 71 | 0.6222 | 0.5478–0.6884 | 176 → 201 | 141.61 |
| [B](B_run.json) | 83 | 0.5965 | 0.5334–0.6658 | 250 → 275 | 136.00 |
| [C](C_run.json) | 83 | 0.5726 | 0.5195–0.6183 | 250 → 275 | 135.14 |

All ten digits contributed to each macro average. There were 2–24 errors per 100 samples in individual digit strata. Conditional bootstrap intervals cannot capture unobserved types of failure in such small strata. The simultaneous lower bounds at 201 were 0.5104, 0.4897 and 0.4695. The last two cohorts had isolated crossings at 176 that did not persist at the next checkpoint. The simultaneous bands cover the grid within a method and cohort only. See [per-digit support](hal_digits.csv), [grid estimates](hal_grid.csv), [sample scores](labels.csv) and [summary](hal.json).

## 2. Matched selection at step 201

The **primary comparison** reduced observed wrong-digit risk from 107/1,500 (7.13%) to 101/1,500 (6.73%). The paired interval includes zero. The evidence for an advantage over this seeded random policy remains inconclusive.

| Cohort | Pairs | Random wrong | Hal wrong | Gains | Losses | Net saved | Reduction in percentage points (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 500 | 31 | 28 | 17 | 14 | 3 | 0.60 (−1.60, 2.80) |
| B | 500 | 41 | 39 | 16 | 14 | 2 | 0.40 (−1.80, 2.60) |
| C | 500 | 35 | 34 | 18 | 17 | 1 | 0.20 (−2.20, 2.60) |
| All | 1,500 | 107 | 101 | 51 | 45 | 6 | 0.40 (−0.87, 1.67) |

Each pair contains consecutive seeds within the same cohort and requested digit. Retain the lower Hal at the fixed step regardless of the measured onset. Independent RNGs resolve ties (none occurred) and draw one uniform baseline choice. A gain switches a wrong random choice to a correct Hal choice. A loss reverses this change. The 10,000 bootstrap draws resample whole pairs within each digit and cohort, preserving the actual baseline decisions.

For a **secondary comparison**, average over both possible random choices per pair. This gives 118.5 expected errors (7.90%) and a 1.17 percentage point reduction (95% paired interval 0.23 to 2.10). This expectation removes random choice noise. It is separate from the 107 observed baseline failures. Only 213 pairs had one correct and one wrong candidate. Hal chose correctly in 124 of them. Both candidates failed in 12 pairs, the oracle error count.

The offline replay charges each policy 2 × 201 + 299 = 701 conditional denoiser evaluations per output. A single unselected path costs 500. Finishing both for an oracle costs 1,000. Actual archive generation completed both paths and measured RMS at 21 steps on each, totaling 1,042 per pair including null predictions. These budgets count per-sample evaluations, with no measured speedup claim. See [all decisions](selection_pairs.csv), [per-digit results](selection_digits.csv) and [intervals](selection.json).

## 3. Condition strength as a risk score

The proposal treated a weak condition signal as evidence of risk. The earlier seed-33 runs motivated the opposite hypothesis. After an independent [validation decision](validation_gate.json), all three new cohorts supported the **positive association** at step 201. Larger RMS differences between conditional and null predictions tended to accompany later errors within the same requested digit. We never varied guidance strength, so this association does not establish a causal effect.

| Cohort | Original −RMS AUROC | New +RMS AUROC (pointwise 95% interval) | +RMS onset → confirmation | +RMS minus Hal (paired 95% interval) |
| --- | ---: | ---: | ---: | ---: |
| A | 0.3789 | 0.6211 (0.5560, 0.6799) | 176 → 201 | −0.0010 (−0.0713, 0.0688) |
| B | 0.3556 | 0.6444 (0.5833, 0.6998) | 176 → 201 | +0.0479 (−0.0340, 0.1260) |
| C | 0.3940 | 0.6060 (0.5484, 0.6597) | 250 → 275 | +0.0334 (−0.0320, 0.1034) |

The original direction never met the onset rule. Reversing the same ranking complements its AUROC, including half credit for ties. The two signs represent one feature. All step-201 paired intervals against Hal include zero, so superiority remains unestablished. RMS requires an extra null prediction at each measured checkpoint. The selection experiment used Hal alone. See [step-201 RMS](strength.csv), [digit support](condition_digits.csv), [onsets](condition.json), [grid](condition_grid.csv) and [paired estimates](paired_auc.csv).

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
python -m scripts.mnist_pair_selection
python scripts/mnist_fresh_report.py condition
python scripts/plot_mnist_fresh.py
python -m unittest discover -s tests -v
```

All 24 tests passed. The [output checks](../../../tests/test_mnist_fresh_outputs.py) independently compare all wrong/correct score pairs at 201, recompute onset from the lower bounds and verify every random and Hal choice using only tracked tables. The generation and bootstrap scripts use the pinned source snapshot. The figure and output checks can run without that snapshot.

The initial snapshot integrity check stopped before sampling due to Windows line endings. Normalizing CRLF for the Git blob check resolved this. The [smoke run](smoke_run.json) took 4.98 seconds for 20 paths and 14.18 seconds including comparison to the original full observer. Images, class predictions, target probabilities, IDs, all Hal values and every recorded RMS value matched exactly. The compressed archive used 44,381 bytes. Linear smoke projections per 1,000 trajectories were about 249 seconds and 2.22 MB, within the planned 30 minutes and 1 GiB. These are estimates. The optional [regression check](regression.json) needs the original local parent archives and reproduces the archived onset, AUROC and simultaneous width.
