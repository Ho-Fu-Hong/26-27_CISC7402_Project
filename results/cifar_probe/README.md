# CIFAR-10 early recognition and a separate augmentation check

The [protocol](protocol.json) was committed before collecting new outcomes. Two questions use disjoint new samples. Can a trained early selector beat the previous validation winner? Does an additional 6,000 updates with horizontal flips improve recognition? Neither analysis changes the prior [90-image human review](../cifar_rms/README.md).

## Design

- The frozen 45k EMA and its sampling code come from the [RMS study](../cifar_rms/protocol.json). Each stochastic DDPM path uses 500 steps and CFG 5.5. The requested class is the seed modulo ten. The smoke run checks that interrupting the sampler at reverse step 201 gives exactly the same final pixels and Hal as the uninterrupted sampler. The old 160-image validation subset must replay exactly, including RMS at 201 and the hash of every quantized image.
- Probe fitting uses 400 newly generated images, seeds 910000–910399. Only correct masked AI class readings are positive. Compare each positive to every negative **within its own class**. Each pair also enters with reversed sign and label. Normalize by the training set's pooled within-class standard deviation, weight eligible classes equally and fit a zero-intercept L2 logistic model. The output is a relative preference score, not a calibrated probability of failure.
- The three feature sets are eight log signals, 256 pooled activations, or both. The signals include seven conditional versus null RMS measurements and guided Hal over steps 192–201. Activations are the conditional and null U-Net bottleneck means at reverse step 201 (DDPM index 299). No classifier outputs, later states or final pixels enter these features. For each set, try four regularization strengths. Only the 160 replayed validation readings determine the model and regularization. The smoke fit uses the first 80 training images to check the pipeline.
- Lock the selected model, then generate 400 fresh prefixes, seeds 912000–912399. For each K, partition the ten classes separately into consecutive groups. Commit all selections before completing the suffixes. Complete **every** candidate for auditing. The primary comparison is four-way retention against maximum RMS at step 201, on the same 100 pools. Each method would need 2 × (4 × 201 + 299) = 2,206 denoiser evaluations per return, excluding training and probe overhead. Other comparisons are descriptive. Macro AUC includes only classes with at least five successes and five failures.
- The separate generator run starts from the same 45k EMA. Use a fresh Adam optimizer with cosine decay from 0.00003 to 0.000005, batch 64, flip probability 0.5 and EMA 0.999. Train only on the fixed 50,000 DDPM training examples, with no official test data. Score the final 51k EMA and the original on identical seeds 913000–913119. This estimates the combined change from further optimization and augmentation. No unaugmented 51k arm isolates flips alone.
- Each shuffled sheet contains 30 images in row-major order. Codes 0–9 follow the CIFAR-10 order in the parent protocol. A question mark means unclear and counts as a miss. Commit one masked AI reading per image before opening the mapping or running Airbench96. Include disjoint real controls from the Airbench validation indices. These are DDPM training images, so they measure reading behavior only. Report the top class, confidence and target probability separately. A single AI reader supplies both training and evaluation labels. Common biases can carry across splits. No human responses enter either analysis.
- Pair gains and losses within the same pool or seed. Resample whole units within each requested class 10,000 times. The two-sided percentile intervals are conditional on these models, the fixed class mix and one reader. They omit retraining and reader uncertainty. Reusing the existing validation split makes fresh confirmation important. Neither the old 640-image confirmation set nor the pending human packet is used to fit or select the new model.

## Reproduction

The first `python -m scripts.cifar_probe_review fit classify` attempt stopped before writing predictions. On the first 32 inputs, cold and repeated TorchScript probabilities differed by up to 0.000792325. The repeat using an explicit warm-up recorded zero top-class changes and identical warmed probabilities. The fit packet and its ballot preceded this classifier-only change. The same warm-up and repeat check apply to all saved classifier outputs. Airbench96 is never an input to the ranker.

Run from the project root. The recorded commands, seeds, digests and timings are in the adjacent JSON files. Use the existing project environment with no package changes. Each GPU entry point acquires the exclusive project lock. Sampling requires the pinned RGB source, the prior 45k model, the unchanged review page, local data and Airbench96 from the [parent run](../cifar_rms/README.md). The raw arrays, full RNG states and sheets stay under the ignored `local/` directory. The weights are local. Commands that create run artifacts refuse to replace existing files. Use fresh output locations for a new study.

```powershell
. .\env.ps1
python -u -m scripts.cifar_probe_train smoke
python -u -m scripts.cifar_probe_train full
python -u -m scripts.cifar_probe_sample smoke both
python -u -m scripts.cifar_probe_sample fit both
python -m scripts.cifar_probe_review fit prepare
python -u -m scripts.cifar_probe_sample validation both
# Read the shuffled sheets and freeze fit_ai.txt before decoding.
python -m scripts.cifar_probe_review fit freeze
python -m scripts.cifar_probe_review fit classify
python -m scripts.cifar_probe_rank smoke
python -m scripts.cifar_probe_rank train
# Lock selected.json before confirmation.
python -u -m scripts.cifar_probe_sample confirmation prefix
python -m scripts.cifar_probe_rank choose
# Lock choices.csv before suffixes.
python -u -m scripts.cifar_probe_sample confirmation suffix
python -m scripts.cifar_probe_review confirmation prepare
python -u -m scripts.cifar_probe_sample paired both
python -m scripts.cifar_probe_review paired prepare
# Freeze confirmation_ai.txt and paired_ai.txt before decoding.
python -m scripts.cifar_probe_review confirmation freeze
python -m scripts.cifar_probe_review confirmation classify
python -m scripts.cifar_probe_review paired freeze
python -m scripts.cifar_probe_review paired classify
python -m scripts.cifar_probe_report save
```
