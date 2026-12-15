# CIFAR-10 transfer of early RMS retention

This study follows the [MNIST fixed-cost result](../mnist_equal_budget/README.md). It asks three questions in order. Can a lower conditional versus null prediction distance select better CIFAR-10 images? Does a larger candidate pool help? When do classifier matches disagree with visual readings?

## Findings on December 13

**The direct MNIST transfer failed.** On 320 fresh same-class pairs, keeping the lower RMS at 279 gave 235 visual matches (73.44%) against 248 expected under uniform retention (77.50%). The paired change was **−4.06 percentage points** (95% interval −6.72 to −1.25). Against keeping the first candidate, it improved 12 pairs and regressed on 23, a net loss of 11. See the [primary result](transfer.json).

The [validation comparison](selected.json) produced two distinct findings. Continuing training increased masked AI matches on 80 matched seeds from 62 to 63, with one improvement and no regression. Near-duplicate appearances across arms were possible. This small change is weak evidence for a training benefit. On the continued model's 80 validation pairs, lower RMS at 279 yielded 57 matches. **Higher RMS at 201** yielded 63 and was locked in `606ed96` as a secondary rule. It had the highest validation count among six options. The primary rule remained unchanged.

![Transfer and recognition results](cifar_rms.png)

### Candidate pools

All groups use the same 640 fresh images. The first three policy columns count AI matches. The last three columns refer to the validation-selected rule. The oracle counts groups with any matching image.

| K | Groups | First | Uniform expected | Lower RMS 279 | Lower Hal 279 | Oracle | Higher RMS 201 | Gains / losses / net vs first | Calls per return |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 320 | 246 | 248 | 235 | 242 | 285 | 259 (80.94%) | 26 / 13 / +13 | 1,402 |
| 4 | 160 | 128 | 124 | 119 | 118 | 155 | 134 (83.75%) | 16 / 10 / +6 | 2,206 |
| 8 | 80 | 65 | 62 | 57 | 56 | 78 | 69 (86.25%) | 12 / 8 / +4 | 3,814 |

Higher RMS at 201 improved over uniform expectation by 3.44 points (1.25–5.63), 6.25 (2.66–9.84) and 8.75 (3.13–14.53) for K of 2, 4 and 8. Eight versus four added 2.50 points (−2.50 to 7.50) at an extra 1,608 calls per return. Eight versus two added 5.31 points (0.63–10.31). The higher-RMS rule changes both the time and direction relative to direct transfer. The data do not isolate the effect of either change or establish an optimal K. All intervals here are descriptive, with no multiple-comparison correction. See the [full paired estimates](pools.json).

The K=2 improvement over the first candidate was concentrated in deer (+7 of the +13 net). Birds went from 17 to 19 matches in 32 pairs, with five improvements and three regressions. For birds, higher RMS tied the first candidate on total matches at K=4 (10/16) and K=8 (6/8). Airplanes remained difficult at K=8 (2/8). The [class table](per_class.csv) gives all decisions by class and policy, including Airbench96 matches and mean top-1 confidence.

### Classifier and visual disagreement

The [confirmation labels](confirmation_visual.csv) contain 496 AI target matches, 134 unclear images and ten clear wrong classes. [Airbench96](confirmation_airbench.csv) matched 627 targets. The judges both matched on 490 images, only Airbench matched on 137, only the visual reviewer matched on six and neither matched on seven.

| Target | AI matches / 64 | Airbench matches / 64 | Unclear | Clear wrong |
|---|---:|---:|---:|---:|
| Airplane | 19 | 63 | 45 | 0 |
| Automobile | 64 | 64 | 0 | 0 |
| Bird | 36 | 63 | 27 | 1 |
| Cat | 50 | 59 | 14 | 0 |
| Deer | 40 | 64 | 24 | 0 |
| Dog | 33 | 58 | 22 | 9 |
| Frog | 63 | 64 | 1 | 0 |
| Horse | 63 | 64 | 1 | 0 |
| Ship | 64 | 64 | 0 | 0 |
| Truck | 64 | 64 | 0 | 0 |

Mean Airbench top-1 confidence was 0.773 overall, 0.797 for shared matches and 0.715 for Airbench-only matches. The maximum was 0.855, so no generated confirmation image reached the planned 0.90 threshold. This threshold cannot distinguish strong disagreements on this panel. See [confidence summaries](confidence.csv). The validation real controls gave 17/20 visual and 19/20 classifier matches. Both matched all 20 separate confirmation controls.

**Historical human evidence.** On a separate earlier CFG 4 packet (`30bafee678280531`, 20k checkpoint), one human reviewer matched 5/90 targets, marked 84 unclear and gave one other clear label. Airbench matched 87/90, including 82 without a corresponding human match. For birds, horses and trucks, the human counts were 0, 5 and 0 of 30 versus 27, 30 and 30 for Airbench. This older study used different weights, guidance and class coverage. No human rating was imputed for the new batch. See the [separate comparisons](disagreement.json).

### Audit trail

The [training log](train_full.json) records 613.347 seconds and 772 MiB peak reserved for the 10,000 updates. The [sampling smoke](smoke_both.json) reproduced all 40 uninterrupted images exactly. The [validation ballot](validation_ai.txt) was committed at `0b69f5c`. The [confirmation decisions](choices.csv) at `bee93f8` preceded [completion of the suffixes](confirmation_suffix.json). The [confirmation ballot](confirmation_ai.txt) at `a84aa42` preceded the label joins and all classifier inference. An initial classifier smoke stopped on a missing import before writing predictions. Both packet smoke tests and full classifier passes then completed with the import restored. All generated images and the separate review keys remain local.

## Design

The [protocol](protocol.json) and training smoke were committed in `b151dd9`. The existing base-64 DDPM has 20,000 initial updates plus 15,000 uniform continuation updates. Its EMA hash matches the local [earlier CFG 5.5 study](../cifar10_pilot/README.md). This model exposes both conditional and null predictions from a single network trained with 10% condition dropout. The separate NVIDIA conditional and unconditional networks are outside this transfer test.

Continue the EMA for a fixed 10,000 updates on all 50,000 official training images. Use seed 137, Adam, a cosine learning rate from 0.00005 to 0.00001, batch 64 and EMA 0.999. The 20-update smoke starts separately. The [fixed split](../../data/splits/cifar10_split.json) keeps the official test set unused. Validation uses generated seeds 901000–901159. Compare the first 80 with the starting EMA using exactly the same class, seed, sampler and scale. Use only the new EMA for the separate confirmation panel at 902000–902639.

1. **Direct transfer.** At reverse step 279 (DDPM index 221), compute the pixelwise root mean square of the difference between the conditional and null noise predictions **before** combining them for guidance. Keep the lower value from each same-class pair. This direction is frozen regardless of validation. CIFAR-10 uses CFG 5.5 at every step. MNIST used unguided sampling, so this is a test of a decision rule under a changed sampler and data distribution.
2. **Pool size.** Partition each class into ordered blocks of eight. Within each block return four winners from consecutive pairs, two from consecutive groups of four, or one from all eight. Compare with the first member of each group, exact uniform expectation, ten-estimate guided Hal and an oracle with access to the final labels. Also retain a secondary RMS rule chosen on the 80 validation pairs. Step and direction are identical for all K after validation.
3. **Judge disagreement.** A single AI reviewer reads every shuffled PNG without the requested class, seed, model, score or classifier label. A clear target match counts as a success. An unclear image and a clear wrong class both count as failures and remain separate in the tables. Class codes follow the protocol's order from 0 to 9 and ? means unclear. Each panel includes two real controls per class from the classifier validation range. They were seen in DDPM training and are excluded from policy selection. Airbench96 operates only on the decoded PNGs after freezing the AI readings. Human ballots are independent and kept local.

Use the stochastic 500-step DDPM and seed-specific CUDA streams. Save the state and RNG after 350 transitions. Freeze the scores and compute choices before completing either held-out suffix. The audit completes all images, including losers. For a policy that stops K−1 paths after step s, cost is 2 × (500 + (K−1)s) per retained image because each CFG update needs both conditional and null calls. A single draw costs 1,000. A complete audit costs 1,000K per group. These are per-image denoiser evaluations. There is no wall-clock speedup claim.

For each comparison, keep the same requested class and seed pools. A gain corrects an unsuccessful first candidate and a loss reverses that change. The primary comparison averages over both possible random choices per pair. Average subgroup outcomes within each parent block before comparing K. Resample eight whole blocks with replacement per class in 10,000 paired draws, seed 906000. The direct K=2 test passes only if the 95% percentile interval for improvement over uniform lies entirely above zero. All other comparisons are descriptive. K=8 has only eight returns per class.

## Reproduction

Use the existing project environment, the pinned RGB source under `.cache/cifar10-30f3988`, the original CIFAR-10 download and both local checkpoints in the protocol. The source files are checked against the Git tree before importing. In a separate copy, start with the study plan and preserve the original output folder. The runners refuse to replace prior results. Each training, sampling or classifier stage acquires the shared GPU lock.

```powershell
. .\env.ps1
python -u -m scripts.cifar_rms_train smoke
python -u -m scripts.cifar_rms_train full
python -u -m scripts.cifar_rms_sample smoke both
python -u -m scripts.cifar_rms_sample validation both
python -m scripts.cifar_rms_review validation prepare
# Read the shuffled sheets and save the complete validation_ai.txt ballot before decoding.
python -m scripts.cifar_rms_review validation freeze
python -m scripts.cifar_rms_analysis validation
python -u -m scripts.cifar_rms_sample confirmation prefix
python -m scripts.cifar_rms_analysis choices
# Save the full decision table before running the suffix.
python -u -m scripts.cifar_rms_sample confirmation suffix
python -m scripts.cifar_rms_review confirmation prepare
# Read the shuffled sheets and save the complete confirmation_ai.txt ballot before decoding.
python -m scripts.cifar_rms_review confirmation freeze
python -m scripts.cifar_rms_analysis transfer
python -m scripts.cifar_rms_analysis pools
foreach ($phase in @('validation','confirmation')) {
    python -m scripts.cifar_rms_review $phase smoke
    if ($LASTEXITCODE) { throw "Classifier smoke failed." }
    python -m scripts.cifar_rms_review $phase airbench
    if ($LASTEXITCODE) { throw "Classifier run failed." }
}
python -m scripts.cifar_rms_analysis disagreement
python -m scripts.cifar_rms_classes
python -m scripts.plot_cifar_rms
python -m unittest discover -s tests -p 'test_cifar_rms*.py' -v
```

With the published output tables, the final two commands rebuild the figure and verify the recorded results on CPU. Recomputing the historical comparison additionally requires the original private human export, prediction CSV and local packet. A synthetic local check confirmed the new form's pixel hashes, both export roles, disagreement accounting and rejection of duplicate reviewer roles.

For human review, share only `local/share/review.html`. It contains one complete octet per class and ten real controls. Provide both separate exports from the same packet to `python -m scripts.cifar_rms_analysis human --reviews results/cifar_rms/local/cifar-rms-review-A.json results/cifar_rms/local/cifar-rms-review-B.json`. The joint criterion requires both reviewers to name the target. A single octet per class supports counts only. Never mix the new packet with previous bird-only, three-class or ten-class packets.
