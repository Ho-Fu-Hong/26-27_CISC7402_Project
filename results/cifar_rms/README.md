# CIFAR-10 transfer of early RMS retention

This study follows the [MNIST fixed-cost result](../mnist_equal_budget/README.md). It asks three questions in order. Can a lower conditional versus null prediction distance select better CIFAR-10 images? Does a larger candidate pool help? When do classifier matches disagree with visual readings?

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
python -m unittest discover -s tests -p test_cifar_rms.py -v
```

For human review, share only `local/share/review.html`. It contains one complete octet per class and ten real controls. Provide both separate exports from the same packet to `python -m scripts.cifar_rms_analysis human --reviews results/cifar_rms/local/cifar-rms-review-A.json results/cifar_rms/local/cifar-rms-review-B.json`. The joint criterion requires both reviewers to name the target. A single octet per class supports counts only. Never mix the new packet with previous bird-only, three-class or ten-class packets.
