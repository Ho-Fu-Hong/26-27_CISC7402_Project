# CIFAR-10 RGB training pilot

PR #3 merged the grayscale MNIST reproduction into `master`. This pilot follows the teammate's initial CIFAR-10 DDPM training settings at `30f3988` for a local color-image run. It uses the official 50,000-image CIFAR-10 training split and a fixed update budget. The dataset entry is `data/splits/cifar10_split.json`.

## Setup

- 32 x 32 RGB images in 10 classes from [CIFAR-10](https://cave.cs.toronto.edu/kriz/cifar.html).
- The [Zenodo copy](https://zenodo.org/records/10089977) of the Python archive was verified against the dataset's MD5 `c58f30108f718f92721af3b95e74349a` before extraction into `data/raw/`. torchvision verified the extracted files on load.
- Seed 0, base width 32, batch size 64, learning rate 0.0002, and 5,000 optimizer updates. Both the training budget and the 500-step stochastic sampling schedule match the teammate's initial DDPM run.
- Sample previews use the same seed sequence at CFG 1 and CFG 4. Column headings identify requested classes. The previews are for visual inspection.

## Reproduction command

From the project root in PowerShell, with the unpacked CIFAR-10 Python archive under `data/raw/`:

```powershell
. .\env.ps1
$env:CISC7402_CIFAR_PILOT_ROOT = (Get-Location).Path
git archive --format=zip --output=.cache/cifar10-30f3988.zip 30f3988 scripts src
Expand-Archive -LiteralPath .cache/cifar10-30f3988.zip -DestinationPath .cache/cifar10-30f3988
Copy-Item -LiteralPath results/cifar10_pilot/run_pilot.py -Destination .cache/cifar10-30f3988/run_pilot.py
$runRoot = Join-Path $env:CISC7402_CIFAR_PILOT_ROOT 'results\cifar10_pilot'
New-Item -ItemType Directory -Path "$runRoot\smoke","$runRoot\seed0" -Force | Out-Null
Push-Location -LiteralPath .cache/cifar10-30f3988
try {
    python -u -m run_pilot --smoke 2>&1 | Tee-Object -FilePath "$runRoot\smoke\console.log"
    if ($LASTEXITCODE -ne 0) { throw 'The smoke test failed.' }
    python -u -m run_pilot 2>&1 | Tee-Object -FilePath "$runRoot\seed0\console.log"
    if ($LASTEXITCODE -ne 0) { throw 'The formal pilot failed.' }
} finally { Pop-Location }
```

The smoke test runs 20 optimizer updates with the same RGB model shape and batch size as the formal run. It also exercises both sampler settings. The formal run starts from random weights.

## Observed results

The CUDA smoke test completed 20 updates and 20 RGB previews. The formal run completed 5,000 updates in 133.83 seconds of training on an RTX 3070 Laptop GPU with Python 3.10.10 and PyTorch 2.5.1+cu121. The first logged mini-batch loss was 0.19291 at update 100. The last logged mini-batch loss was 0.02386 at update 5,000.

The model generated 40 previews, with two samples per requested class at CFG 1 and CFG 4. Both settings reuse the same initial seeds. The array check passed for all RGB samples. The saved DDPM checkpoint passed a strict CPU load and a 32 x 32 RGB forward pass, and the run released the GPU lock.

- [Training curve](seed0/training_loss.png)
- [Generated color previews](seed0/generated_previews.png)
- [Run metrics and seeds](seed0/run.json)

The local checkpoint is `seed0/ddpm.pt`. Its SHA-256 is `4ae1de0c3a91818b44ce1f14d0b98ed509d1305d66315614166a8ccf0dd97e73`. The training curve measures denoising loss. A wrong-class rate and Hal AUROC require independent final-image labels. See the [scoring review and blinded human-label pilot](../../docs/cifar10_scoring_review.md).

## RGB Hal and blinded final-image review

The validation protocol freezes the trained EMA checkpoint, CFG 4, and 100 fresh seeds `749000–749099`, with ten images per requested class. The original 500-step stochastic sampler records Hal at reverse steps 10 through 500, every ten steps. Each score averages the population variance over the last ten raw, guided clean estimates across all RGB pixels. DDPM index `t` equals `500 - reverse_step` at these checkpoints. The final checkpoint serves as an endpoint reference for the warning curve.

On December 8, 2026, `python -u -m blind_hal prepare --smoke` produced ten images with seeds `750000–750009`. Repeating those trajectories with Hal recording disabled produced identical final RGB arrays. `python -u -m blind_hal prepare` generated 100 unique 32 × 32 RGB images and a 100 × 50 finite Hal array in 23.75 seconds. Both CUDA runs released the GPU lock. The packet was checked for class-key leakage, PNG validity and balance by requested class. An Edge smoke check exercised rating, editing and JSON export. Synthetic reviews verified outcome counts, exclusions and AUROC calculation.

### Prepare and review

After the pinned source snapshot has been extracted as described above, run from the project root. The preparation commands expect fresh output directories and protect completed packets from overwrite.

```powershell
. .\env.ps1
$env:CISC7402_CIFAR_PILOT_ROOT = (Get-Location).Path
Copy-Item -LiteralPath results/cifar10_pilot/run_pilot.py,results/cifar10_pilot/blind_hal.py -Destination .cache/cifar10-30f3988
Push-Location -LiteralPath .cache/cifar10-30f3988
try {
    python -u -m blind_hal prepare --smoke
    if ($LASTEXITCODE -ne 0) { throw 'RGB Hal smoke failed.' }
    python -u -m blind_hal prepare
    if ($LASTEXITCODE -ne 0) { throw 'RGB Hal sampling failed.' }
} finally { Pop-Location }
```

Share only `blind_hal_seed749000/review.html`. It embeds images with random IDs and offers the ten CIFAR-10 classes and `Unrecognizable`. Two reviewers choose different roles, A and B, review independently, and export separate JSON files. Save the exports in `blind_hal_seed749000/`. The class key, Hal archive, and complete run record live alongside the form under that ignored directory. Keep those files with the experiment owner until ratings are complete.

### Analyze

Run from the project root in PowerShell after both exports arrive:

```powershell
. .\env.ps1
$env:CISC7402_CIFAR_PILOT_ROOT = (Get-Location).Path
$blindOut = Join-Path $env:CISC7402_CIFAR_PILOT_ROOT 'results\cifar10_pilot\blind_hal_seed749000'
Push-Location -LiteralPath .cache/cifar10-30f3988
try {
    python -u -m blind_hal analyze --reviews "$blindOut\cifar10-review-A.json" "$blindOut\cifar10-review-B.json"
    if ($LASTEXITCODE -ne 0) { throw 'Blind review analysis failed.' }
} finally { Pop-Location }
```

The analysis reports exact reviewer agreement and agreement on a recognizable class. It counts agreed correct and agreed wrong-class labels separately from jointly unrecognizable and disagreement. AUROC uses only agreed correct and agreed wrong-class images within each requested class. Each eligible class contains at least one sample of each outcome. The macro average weights eligible classes equally. `class_counts.csv` records the support for each class, `hal_auc.csv` records per-step rankings, and `review_summary.json` records agreement and eligibility. Sparse counts make the AUROC descriptive. Use this validation pilot to judge labeling feasibility before allocating a separately labeled fitting set and held-out evaluation set for any probe.

### First review and image check

On December 9, 2026, one reviewer reported marking all 100 images unrecognizable. The JSON export is pending. Under the predefined consensus rule, an image requires a recognizable label from both reviewers to enter the primary AUROC. If confirmed by the export, this batch provides no eligible classes regardless of the second review. The result concerns label feasibility for this checkpoint and does not estimate the predictive value of Hal.

Re-ran the saved seeds `749000–749099` in batches of 20 using `run_pilot.sample(model, diffusion, batch, 4.0)` with Hal recording disabled, a strict load of the same EMA checkpoint, and the same 500-step schedule. Quantized the outputs with `np.rint(255 * rgb).astype(np.uint8)` and joined the decoded HTML PNGs by blind ID. All 100 images matched pixel for pixel. The local `pixel_check.json` records the comparison. A visual check found weak subject contours in the packet compared with CIFAR-10 training examples at the same resolution. Similar ambiguity is visible in the original pilot previews at both CFG 1 and CFG 4.

For a follow-up, screen a small validation batch with a stronger RGB checkpoint before committing to a second large review. The teammate's base-64, 20,000-update run at `30f3988` provides a reference configuration and sample grid. Its logged CFG-4 outcomes use a different checkpoint and a classifier, so they do not establish human agreement for the local pilot.

## Base-64 follow-up feasibility screen

Use the teammate's base-64, 20,000-update settings from `30f3988` with seed 0, batch size 64, and learning rate 0.0002. Train from random weights on the same 50,000 official training images and retain the 500-step stochastic schedule and CFG 4 for generation. Width and update budget both change, so this screen only compares the resulting checkpoints for labeling feasibility.

From the project root, after extracting the source snapshot and dataset as described above:

```powershell
. .\env.ps1
$env:CISC7402_CIFAR_PILOT_ROOT = (Get-Location).Path
Copy-Item -LiteralPath results/cifar10_pilot/run_pilot.py,results/cifar10_pilot/blind_hal.py -Destination .cache/cifar10-30f3988
Push-Location -LiteralPath .cache/cifar10-30f3988
try {
    python -u -m run_pilot --protocol base64_protocol.json --smoke
    if ($LASTEXITCODE -ne 0) { throw 'Base-64 training smoke failed.' }
    python -u -m run_pilot --protocol base64_protocol.json
    if ($LASTEXITCODE -ne 0) { throw 'Base-64 training failed.' }
    python -u -m blind_hal --protocol blind_hal_base64_protocol.json prepare --smoke
    if ($LASTEXITCODE -ne 0) { throw 'Base-64 sampling smoke failed.' }
    python -u -m blind_hal --protocol blind_hal_base64_protocol.json prepare
    if ($LASTEXITCODE -ne 0) { throw 'Base-64 sampling failed.' }
} finally { Pop-Location }
```

The blind runner verifies the EMA checkpoint hash saved by the formal training run. The smoke samples use seeds `752000–752009`. The follow-up packet uses seeds `751000–751019`, two independent trajectories per requested class. Hal uses the same ten-estimate window and 50 checkpoints as the first pilot. Reviewers share only `blind_hal_seed751000/review.html`, make independent selections, and save both exports in that folder. Use the previous `analyze` command with `$blindOut` pointing to `blind_hal_seed751000` and insert `--protocol blind_hal_base64_protocol.json` before `analyze`.

Twenty samples screen recognizable agreement and show where both outcomes occur. With two examples per requested class, even an eligible class supplies at most one correct-versus-wrong comparison. A larger freshly seeded validation batch is needed before interpreting Hal's ranking. Probe fitting requires a separate labeled batch.

### Observed follow-up results

On December 10, 2026, the 20-update CUDA smoke training run finished in 2.62 seconds. The formal run completed 20,000 updates in 1,082.46 seconds on the local RTX 3070 Laptop GPU. Mini-batch loss was 0.12884 at update 100 and 0.03794 at update 20,000. The final EMA checkpoint is 9,722,072 bytes with SHA-256 `de6f0dd4e849959d1e14430b80474b8c7fcd13573bb5c3fd645047925a97c9ab`.

The sampling smoke test strictly loaded that checkpoint and produced ten RGB images and 500 finite Hal scores. The final arrays were identical with Hal recording enabled and disabled. The formal sample run produced 20 unique valid RGB PNGs and 1,000 finite Hal scores in 6.61 seconds. The packet was checked for balance and disclosure of hidden fields. Edge loaded the local form, and the GPU lock was released. Both human ratings are pending.

- Follow-up loss curve (local only, `base64_seed0/training_loss.png`) and training run record (local only, `base64_seed0/run.json`)
- Local 20-image blind review form (local only, `blind_hal_seed751000/review.html`)

### Exploratory AI blind review

On December 10, 2026, an AI reviewer inspected the 20 final PNGs in the randomized order of packet `9dffafaf166bf69a` at nearest-neighbor enlargement. The review used only the images and blind IDs. It assigned a single CIFAR-10 class to 9 images and marked 11 unrecognizable. Several unclear images showed animal-like shapes with too little detail to distinguish a class. The 20 decisions are saved locally in `blind_hal_seed751000/ai_review.json` under reviewer role `AI`. This first pass measures recognizability for the AI reviewer. Both independent human ratings are pending for the planned consensus analysis.

After freezing the AI ratings, joined the saved ratings to the requested classes by packet ID and image ID. The 20 images yielded 9 correct, 0 recognizable wrong-class, and 11 unrecognizable outcomes. All 9 recognizable images matched the requested class. Airplane, automobile, and ship each had two correct images. Bird, horse, and truck each had one correct and one unrecognizable image. The remaining four classes each had two unrecognizable images. No requested class supplied both correct and recognizable wrong-class outcomes, so the primary Hal AUROC cannot be calculated from the AI ratings. Per-class counts and the saved review hash are in the local `blind_hal_seed751000/ai_review_class_counts.json`.

### Hal ranking with unrecognizability as the outcome

In this exploratory reanalysis, a positive label means the frozen AI review marked the final image unrecognizable. The same 20 trajectories supply one recognizable and one unrecognizable image each for bird, horse, and truck. At each of the 50 recorded reverse steps, a class receives AUROC 1 when Hal ranks its unrecognizable image higher, 0 for the reverse ranking, and 0.5 for a tie. The macro AUROC gives each of the three classes equal weight. The same six images are compared at each checkpoint.

| Requested class | First correct ranking | Correct checkpoints | First checkpoint with correct ranking through step 500 |
| --- | ---: | ---: | ---: |
| Bird | 30 | 39/50 | 190 |
| Horse | 10 | 28/50 | 500 |
| Truck | 10 | 46/50 | 120 |

Macro AUROC first reached 1 at reverse step 30 (DDPM `t=470`) and dropped to 2/3 at step 40. All three pairs ranked correctly at 15 of 50 checkpoints. The horse pair reversed repeatedly and was still reversed at step 490. The bird and truck sequences show earlier persistent rankings for their individual pairs. The small number of independently labeled pairs and repeated use of the same images limit the analysis to describing these trajectories. Step 500 is an endpoint reference.

Reproduce the local curve (local only, `blind_hal_seed751000/ai_recognizability_auc.png`) and 50-checkpoint table (local only, `blind_hal_seed751000/ai_recognizability_auc.csv`) from the project root:

```powershell
. .\env.ps1
python -m results.cifar10_pilot.ai_recognizability results/cifar10_pilot/blind_hal_seed751000
```

### Fresh-seed replication on bird, horse, and truck

The replication freezes the same base-64 checkpoint by SHA-256, CFG 4, the last-ten-estimate Hal window, and the same 50 reverse checkpoints. The protocol requests 30 trajectories per class with new seeds `753000–753089` and specifies truck at step 120 and bird at step 190 before sampling. Horse and the remaining recorded checkpoints are exploratory. The `Unrecognizable` visual label defines a positive outcome. At each fixed checkpoint the AUROC uses the within-class Hal ranking, and a 95% percentile interval resamples the recognizable and unrecognizable images separately within that class (10,000 draws, seed `753200`).

On December 11, 2026, the GPU smoke check with seeds `754000–754002` reproduced the final images with Hal enabled and disabled. The formal sampling run took 33.26 seconds, produced 90 unique RGB images and 4,500 finite Hal scores, and released the GPU lock. The AI reviewed packet `30bafee678280531` before any per-image requested classes or Hal scores were inspected. The reviewer knew the three sampled conditions and used the full CIFAR-10 label list in shuffled display order. The per-image ratings were frozen in `ai_review.json` with SHA-256 `761e90b359dc0be42bb2caa1009430c0f13648164036b2a87337ea4623d1cc16` before joining the data.

| Requested class | Recognizable | Unrecognizable | Fixed reverse step | Hal AUROC | 95% bootstrap interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Truck | 25 | 5 | 120 | 0.368 | 0.072–0.712 |
| Bird | 10 | 20 | 190 | 0.265 | 0.095–0.460 |
| Horse | 28 | 2 | | | |

All 63 recognizable images matched their requested classes. At the fixed checkpoint, Hal ranked the unrecognizable image higher in 46 of 125 truck comparisons and 53 of 200 bird comparisons, with zero ties. The positive ranking direction from the first pilot did not recur at either step. The truck interval spans 0.5, and the bird estimate showed reversed ranking in this batch. These intervals describe sampling uncertainty under one AI review. The small unrecognizable count for horse limits interpretation of its exploratory curve.

From the project root, after preparing the pinned source snapshot and base-64 checkpoint as above:

```powershell
. .\env.ps1
$env:CISC7402_CIFAR_PILOT_ROOT = (Get-Location).Path
Copy-Item -LiteralPath results/cifar10_pilot/run_pilot.py,results/cifar10_pilot/blind_hal.py -Destination .cache/cifar10-30f3988
Push-Location -LiteralPath .cache/cifar10-30f3988
try {
    python -u -m blind_hal --protocol blind_hal_replication_protocol.json prepare --smoke
    if ($LASTEXITCODE -ne 0) { throw 'Replication sampling smoke failed.' }
    python -u -m blind_hal --protocol blind_hal_replication_protocol.json prepare
    if ($LASTEXITCODE -ne 0) { throw 'Replication sampling failed.' }
} finally { Pop-Location }
# After the independent AI ratings are frozen in ai_review.json and ai_review.sha256:
python -m results.cifar10_pilot.ai_recognizability results/cifar10_pilot/blind_hal_seed753000
```

Local outputs: 50-checkpoint AUC curve (local only, `blind_hal_seed753000/ai_recognizability_auc.png`), AUC table (local only, `blind_hal_seed753000/ai_recognizability_auc.csv`), and fixed-checkpoint summary (local only, `blind_hal_seed753000/ai_recognizability_summary.json`).

### Human review of the 90-image packet

Share only the offline review form (local only, `blind_hal_seed753000/review.html`). Reviewers A and B complete the same 90 images independently and export their JSON files. Two `Unrecognizable` ratings define a positive outcome. Two ratings selecting the same named class define a recognizable outcome. Record all other pairs as disagreements and exclude them from the consensus AUROC. The two checkpoints remain truck at reverse step 120 and bird at reverse step 190.

Keep the exports in the packet directory and run from the project root:

```powershell
. .\env.ps1
$packet = 'results/cifar10_pilot/blind_hal_seed753000'
python -m results.cifar10_pilot.ai_recognizability $packet --reviews "$packet/cifar10-review-A.json" "$packet/cifar10-review-B.json"
```

The command writes `human_ai_recognizability_summary.json` with agreement and outcome counts by requested class. It compares human-consensus AUROC and AI AUROC on the same consensus images and includes the original AI AUROC on all images. A class needs both outcomes for AUROC and at least two of each for the percentile interval. The offline form and analysis were checked with synthetic ratings. The human exports are pending.

### Airbench96 scores on the 90 final images

The teammate's audit at `30f3988` records a TorchScript checkpoint named `cifar10_airbench96_seed0.pt`, input `float32 RGB NCHW 32x32 [0,1]`, and six-view test-time augmentation. The scorer in that branch supplies rounded eight-bit RGB values scaled to `[0,1]`. The remote branch and local project do not contain that checkpoint. GitHub API access limited the Releases and Actions artifact checks.

The [official Airbench repository](https://github.com/KellerJordan/cifar10-airbench) provides source code, and the pinned tree and [Releases page](https://github.com/KellerJordan/cifar10-airbench/releases) did not provide weights. The local fallback uses upstream `train96` at `4c1b6d1e3889b037efadcfd5c0ea65b246592362`, seed 0, and the fixed 45,000/5,000 train/validation partition of the official training images in `data/splits/cifar10_split.json`. The loader's validation cache supplies the held-out part of that partition. The exported TorchScript wrapper accepts the same eight-bit RGB input contract and uses upstream normalization and six-view augmentation. Record the fallback as a newly trained checkpoint with its own fingerprint.

Train and score from the project root after fetching the pinned source into `.cache/cifar10-airbench-upstream`:

```powershell
. .\env.ps1
python -m results.cifar10_pilot.train_airbench96 --smoke
python -m results.cifar10_pilot.train_airbench96
$packet = 'results/cifar10_pilot/blind_hal_seed753000'
python -m results.cifar10_pilot.airbench_predict $packet --checkpoint checkpoints/cifar10_airbench96_upstream_seed0.pt --source upstream-local
```

The prediction command reads the embedded blind PNGs and exports one row per blind image ID with the predicted class and the highest softmax probability. The sidecar JSON records the packet and checkpoint hashes. Use `--source team` with the teammate's trusted TorchScript file if it becomes available. Use `--outputs probabilities` if that verified export returns probabilities directly. The two sources write separate filenames.

After both human exports are available, use the same 90-image packet and add the prediction CSV to the comparison:

```powershell
. .\env.ps1
$packet = 'results/cifar10_pilot/blind_hal_seed753000'
python -m results.cifar10_pilot.ai_recognizability $packet --reviews "$packet/cifar10-review-A.json" "$packet/cifar10-review-B.json" --airbench "$packet/airbench96_upstream-local_predictions.csv"
```

The human consensus remains the reference for recognizability. Compare the AI binary label and Airbench uncertainty (`1 - top1_confidence`) on exactly the same agreed images within each requested class. Count Airbench predictions that differ from the requested class separately and use that outcome for the team-style Hal AUROC at the two fixed steps. No confidence threshold is selected.

On December 11, the CUDA smoke check completed and matched the TorchScript export to upstream six-view logits. The formal local run trained for 37 epochs at batch size 1,024 and took 1,089.84 seconds. Its accuracy on the 5,000 held-out real training images was 95.64%. The checkpoint SHA-256 is `402f59e693e330a02cdc6f8df030bea70624d19135d748f7809eba3673538486`. Scored and verified all 90 blind images in packet `30bafee678280531` and saved `airbench96_upstream-local_predictions.csv` and its provenance sidecar in the packet folder. The CSV and checkpoint hashes matched recorded metadata, and the GPU lock was released. The human comparisons are pending both exports.

## CIFAR-10 recognizability improvement

The project owner's independent export for packet `30bafee678280531` marked 84 of 90 images unrecognizable. It marked all 30 bird targets, 25 of 30 horse targets, and 29 of 30 truck targets unrecognizable. The other six ratings identified five horse targets as horse and one truck target as automobile. The other reviewer was reported to have similar impressions. No second export was available. Airbench96 chose the requested class for 87 of the 90 images, making its class-match count a weak proxy for the owner's recognition of an image. This prompted the quality sweep. The earlier packet contributes no labels for choosing between the new variants.

The protocol freezes the original base-64 model and the same Airbench96 classifier. Continue the DDPM once on the full official CIFAR-10 training split, starting from the saved EMA weights. Initialize a new Adam optimizer, keep condition dropout and the 500-step schedule, and decay the learning rate from `0.0001` to `0.00002`. Save EMA checkpoints after 5,000 and 15,000 additional updates. Compare both with the baseline at CFG 4 and unit reverse noise. At the 15,000-update checkpoint also test CFG 5.5 and, separately, CFG 4 with reverse transition noise scaled by 0.85. The initial noise is shared, and all variants retain stochastic transitions.

Use matched validation seeds `755000–755035`, 12 per requested class, with all 36 outputs assessed by Airbench96 for each variant. Blind the AI reviewer to the variant and requested class across the same first five validation trajectories per class for each variant. Choose by the number of clearly recognizable images matching the requested class, then bird matches, then Airbench class matches, then Airbench mean top-1 confidence. This selection rule gives visual review priority because the measurements on the earlier packet diverged. Freeze the chosen variant before sampling the full new blind packet on disjoint seeds `756000–756029`. Include every generated image in its class-balanced batch and record Hal at all 50 checkpoints. The new packet estimates visual feasibility. AI ratings and generated-image classifier scores both require human assessment of the new batch.

From the project root after preparing the pinned source snapshot:

```powershell
. .\env.ps1
$env:CISC7402_CIFAR_PILOT_ROOT = (Get-Location).Path
Copy-Item -LiteralPath results/cifar10_pilot/continue_rgb.py,results/cifar10_pilot/sample_quality.py,results/cifar10_pilot/run_pilot.py,results/cifar10_pilot/blind_hal.py -Destination .cache/cifar10-30f3988
Push-Location .cache/cifar10-30f3988
try {
    python -u -m continue_rgb --smoke
    if ($LASTEXITCODE -ne 0) { throw 'Continuation smoke failed.' }
    python -u -m continue_rgb
    if ($LASTEXITCODE -ne 0) { throw 'Continuation failed.' }
    python -u -m sample_quality smoke
    if ($LASTEXITCODE -ne 0) { throw 'Sampling smoke failed.' }
    python -u -m sample_quality validation
    if ($LASTEXITCODE -ne 0) { throw 'Validation sampling failed.' }
} finally { Pop-Location }
$quality = 'results/cifar10_pilot/quality_improvement'
$protocol = Get-Content results/cifar10_pilot/quality_protocol.json -Raw | ConvertFrom-Json
foreach ($variant in $protocol.variants) {
    python -m results.cifar10_pilot.airbench_predict "$quality/validation/$($variant.name)" --checkpoint checkpoints/cifar10_airbench96_upstream_seed0.pt --source upstream-local
    if ($LASTEXITCODE -ne 0) { throw 'Validation scoring failed.' }
}
python -m results.cifar10_pilot.quality_review prepare
# Save the blinded visual labels in visual_validation/ai_review.json, then rank the variants.
python -m results.cifar10_pilot.quality_review rank
```

### December 11 results

The CUDA continuation smoke check passed. The checkpoints at 5,000 and 15,000 additional updates were saved after 307.92 and 917.73 seconds, respectively. The 15,000-update continuation has SHA-256 `e10947e70bd6711ebbe721fcbdac534955795b1cf3ec701a075314bcfb225e39`.

In round one, the baseline, both CFG-4 continuations, and the 15,000-update CFG-5.5 candidate each had 10 of 15 recognizable and correct visual ratings. Their Airbench96 matches out of 36 were 34, 35, 35, and 36. The 0.85 reverse-noise candidate had 6 of 15 visual matches and 28 of 36 Airbench96 matches. The higher classifier match count alone provided little evidence of clearer subjects.

In round two, `quality_protocol_round2.json` reused the original and round-one choice as controls on matched validation seeds `759100–759135`. The two new variants clipped the predicted clean image to `[-1,1]` before the sampler update. The second of those also decreased CFG linearly from 6 to 2 over the reverse trajectory. These variants and the unmodified CFG-5.5 candidate each had 15 of 21 clear, correct visual ratings, compared with 14 of 21 for the original. The original and both constant CFG-5.5 candidates matched all 36 targets by Airbench96. The annealed variant matched 31. The ranking chose the 15,000-update checkpoint at constant CFG 5.5 with unit stochastic noise and the original update. Sampling smoke checks verified identical final pixels with and without Hal recording.

After selection, ran both the frozen choice and the baseline on the same 30 held-out seeds `756000–756029`. The AI reviewed their 60 final images with both variant and requested class hidden. Two pairs became recognizable and correct, and none changed in the opposite direction. The small gain was one bird and one horse. Airbench96 assigned the requested class to all 30 images in each arm.

| Requested class | Baseline visual matches | Chosen variant visual matches | Samples per arm |
| --- | ---: | ---: | ---: |
| Bird | 3 | 4 | 10 |
| Horse | 9 | 10 | 10 |
| Truck | 8 | 8 | 10 |
| Total | 20 | 22 | 30 |

The holdout describes this AI review. The bird images still include six marked unrecognizable. The new 30-image packet (local only, `quality_improvement/round2/review/review.html`) contains every selected-variant image from the frozen batch. Its Hal archive contains 1,500 finite scores, and Airbench96 recorded the top class and confidence on every PNG. Human review may now independently check recognition in a smaller batch. Existing comparison code can join the two future exports, the frozen AI labels, and Airbench96 predictions by this packet's blind IDs.

To reproduce round two, use `--protocol quality_protocol_round2.json` on the `sample_quality` and `quality_review` commands, and use `results/cifar10_pilot/quality_improvement/round2` for the outputs. After selection, `sample_quality review` prepares the chosen variant and `sample_quality control` prepares the matched baseline. Run `airbench_predict` for both final folders and `quality_review holdout --protocol quality_protocol_round2.json` for the pooled blind visual assessment. The per-arm totals are in `quality_improvement/round2/holdout_summary.json`.

### Bird-focused continuation

On the earlier 90-image packet, the project owner recognized none of the 30 bird targets. The AI recognized and matched 10 of them, and Airbench96 matched 27. On the matched 30-seed comparison, the original and current checkpoints had 3 of 10 and 4 of 10 recognizable, correct bird targets by AI. Airbench96 matched 10 of 10 for both, with mean top-1 confidence 0.695 and 0.787. The newer packet had no available human export at the time of this comparison. See `quality_improvement/bird_focus/prior_packet_comparison.json` for counts and packet IDs.

Use `quality_protocol_bird.json` for the next continuation. Start from the frozen 15,000-update continuation and retain CFG 5.5, unit reverse noise, 500 steps, and condition dropout. Draw CIFAR-10 training examples with replacement. Each bird example has weight 4, and every other training example has weight 1. Save EMA weights after 4,000 and 10,000 additional updates.

Compare the current checkpoint and both new checkpoints on matched validation seeds `760000–760035`. Capture Airbench96 scores and blind AI visual labels for the same 36 images per variant. Eligible variants must reach the current checkpoint's total visual class matches across bird, horse, and truck. Rank by visual bird matches, then overall visual matches, then Airbench96 matches and mean top-1 confidence. Freeze the selection before the paired holdout on seeds `761000–761029`, so the holdout can assess the result without changing the choice.

From the project root, use the same PowerShell setup as above and copy the current runners to `.cache/cifar10-30f3988`. From that snapshot run `python -u -m continue_rgb --protocol quality_protocol_bird.json --smoke`, then omit `--smoke` for the full continuation. Run `sample_quality smoke` and `sample_quality validation` with `--protocol quality_protocol_bird.json`, then score each validation packet with the fixed `airbench_predict` command. From the project root, use `quality_review prepare --protocol quality_protocol_bird.json` before visual review and `quality_review rank --protocol quality_protocol_bird.json` after ratings are frozen. For paired holdout, repeat the two-packet workflow with `sample_quality review`, `sample_quality control`, and `quality_review holdout`, all using this protocol. After scoring and freezing the held-out visual ratings, run `quality_review summarize-holdout --protocol quality_protocol_bird.json`. Local outputs are under `quality_improvement/bird_focus/`.

The 20-update CUDA smoke test passed. At 4,000 updates the run recorded 78,929 bird exposures out of 256,000 training examples. At 10,000 updates it recorded 197,472 out of 640,000 and took 614.78 seconds. The AI judged 6 of 12 bird targets clear and correct for the current checkpoint, compared with 5 of 12 for each additional checkpoint. The overall visual counts were 30, 29, and 29 out of 36, respectively. Airbench96 matched all 36 targets in each arm. The frozen rule retained the current checkpoint. These measurements demonstrate the failed candidate improvement under the visual review protocol. The unchanged selection did not need a duplicate holdout packet.

The follow-up sampling run used `quality_protocol_bird_sampling.json` to compare the same checkpoint with CFG 5.5, CFG 7.5, and CFG 5.5 with reverse transition noise scaled to 1.10. It retained the 500-step stochastic schedule and compared the three variants on matched seeds `765000–765035`. The blinded visual sample used the first eight trajectories per class, and Airbench96 scored all 36 per variant. This follow-up uses the same bird-first choice rule and a disjoint holdout if the chosen sampling variant changes.

| Sampler | Bird visual matches | All visual matches | Bird Airbench96 matches | All Airbench96 matches |
| --- | ---: | ---: | ---: | ---: |
| Current CFG 5.5 | 4/8 | 20/24 | 12/12 | 36/36 |
| CFG 7.5 | 4/8 | 20/24 | 12/12 | 36/36 |
| CFG 5.5, reverse noise 1.10 | 2/8 | 18/24 | 10/12 | 34/36 |

The sampling smoke check verified unchanged outputs with Hal enabled and disabled. Neither sampling change improved bird recognizability in the blinded validation. The current CFG 5.5 model remains the chosen version, so retain the existing 30-image review packet. For this run use the same sampling, Airbench scoring, and visual review commands with `quality_protocol_bird_sampling.json` and the `quality_improvement/bird_sampling` directory. Both validation summaries and frozen AI reviews remain in their respective output folders. Re-ran the shared holdout summary in an isolated copy of the previous paired run and recovered the same 22 versus 20 visual matches and two improved pairs.

### Longer-trained CIFAR-10 reference checkpoint

The reference is the [official NVIDIA class-conditional CIFAR-10 DDPM++ VP checkpoint](https://github.com/NVlabs/edm#training-new-models), `edm-cifar10-32x32-cond-vp.pkl`. The official configuration reports eight V100 GPUs and about two days of training. Pin code revision `008a4e5316c8e3bfe61a62f874bddba254295afb` and checkpoint SHA-256 `b27385e4f2f8d4d1e2e2c03864c5a9574a0c58ba81eb11625ae6d15c401f4796`. The reference uses the official EDM sampler with 40 steps and positive stochastic churn. The local CFG-5.5 model uses its original 500-step stochastic DDPM sampler. Both arms receive the same class targets and independent per-image seeds. The contrast measures the whole generation pipeline's final-image quality. The EDM packet has its own sampler provenance and final-image scores.

The frozen `quality_protocol_edm.json` schedules 36 paired validation seeds `768000–768035` and 30 separate confirmation seeds `769000–769029`. Each set is balanced across bird, horse, and truck. For validation, the reference must add at least three clear, correct bird images out of 12 and at least four clear, correct images overall. For confirmation it must add at least two clear, correct bird images out of 10, reach at least seven bird matches, and add at least three clear, correct images overall. These are practical release criteria. The AI reviews the shuffled PNGs with class and variant hidden. Freeze each visual review before running Airbench96, which provides a separate comparison using the same classifier and image IDs.

Clone the official code under `.cache/edm-upstream` and save the fixed checkpoint URL from the protocol under `checkpoints/edm_reference/`. Run `sample_edm_reference smoke` and `sample_edm_reference validation` as project-root Python modules. Use the pinned local source snapshot and `sample_quality validation --protocol quality_protocol_edm.json --variant local_cfg55` for the other arm. Use `quality_review prepare --protocol quality_protocol_edm.json` to obtain the blinded visual sample. After visual ratings are frozen, run `airbench_predict` on both packets and then `quality_review rank --protocol quality_protocol_edm.json`. If validation passes, use `sample_edm_reference review` for the candidate and `sample_quality control --protocol quality_protocol_edm.json` for the matched holdout control. Prepare with `quality_review holdout --protocol quality_protocol_edm.json`, freeze the visual ratings, run Airbench96, and finalize with `quality_review summarize-holdout --protocol quality_protocol_edm.json`. Begin every Python sequence with `. .\env.ps1` from the project root.

| Split | Generator | Clear and correct by visual AI, birds | Clear and correct by visual AI, all | Airbench96 target matches, birds | Airbench96 target matches, all |
| --- | --- | ---: | ---: | ---: | ---: |
| Validation | Local CFG 5.5 | 5/12 | 29/36 | 12/12 | 36/36 |
| Validation | NVIDIA DDPM++ VP | 11/12 | 34/36 | 11/12 | 35/36 |
| Confirmation | Local CFG 5.5 | 4/10 | 24/30 | 10/10 | 30/30 |
| Confirmation | NVIDIA DDPM++ VP | 7/10 | 26/30 | 8/10 | 27/30 |

The reference passed validation. In confirmation, five bird pairs gained a clear, correct rating and two lost one. The overall confirmation gain was two, below the required three, so the new packet stays internal. Confirmation horse matches fell from ten to nine and truck matches stayed at ten. Airbench96 matched all ten confirmation bird targets in the local arm, including six judged unrecognizable in the visual review. It matched eight in the reference arm, including one judged unrecognizable. Both phases used a single AI visual reviewer and the same Airbench96 checkpoint.

Verified the two three-image smoke runs, paired seed and class sequences, disjoint validation and confirmation seeds, checkpoint hashes, packet completeness, and that each blinded visual review was saved before its Airbench96 scores. Results are in `quality_improvement/edm_reference/validation_summary.json` and `quality_improvement/edm_reference/holdout_summary.json`. The NVIDIA comparison covers final-image quality. A separate experiment would be required to calibrate Hal on its denoising trajectory.

### Bird-only paired human review

Use the same checkpoints and stochastic samplers for all 20 new bird seeds `773000–773019` in `quality_protocol_edm_birds.json`. Two retrospective screening batches suggested better bird recognizability by the AI. This targeted follow-up checks whether the improvement extends to independent human reviewers. It covers the bird class only and measures final-image recognition. Retain every sample from each seed and arm. The public HTML contains the 40 mixed PNGs and their anonymous IDs. The private key joins IDs to seeds and arms. Give the same HTML to both reviewers and keep the key and AI and Airbench96 outputs private until both human exports are collected.

With the same PowerShell setup as the previous experiment, run `sample_edm_reference smoke --protocol quality_protocol_edm_birds.json` and the paired `sample_quality smoke --protocol quality_protocol_edm_birds.json --variant local_cfg55` in the pinned source snapshot. The three-image local GPU smoke passed identical-output checks with and without Hal. A single-image diagnosis under the same seed showed small GPU differences even between two runs with Hal disabled. Separate smoke seeds were excluded from the human packet. Run `bird_review prepare --smoke` for smoke packaging. Repeat both sampling commands with `validation` in place of `smoke` for the fixed bird set, then run `bird_review prepare` as a project-root module.

The shareable HTML is at `quality_improvement/edm_bird_review/mixed/review.html`. Select reviewer A or B, pick one class when it is clear, and choose **Unrecognizable** when uncertain. Each reviewer exports an independent JSON with **Download ratings** after scoring all 40 images. The AI reviewed numbered contact sheets from the same public order and the ordered ratings were piped into `bird_review record-ai` as JSON. Airbench96 then scored these exact PNGs with the same upstream-local checkpoint. Keep the two reviews independent and release the joined scores after both are complete.

An initial mixed-packet encoding failed its source-pixel check because uint8 pixels were passed into an encoder that expects float RGB in `[0,1]`. The corrected HTML preserves every source PNG byte. Both AI and Airbench96 scores were regenerated on the corrected packet before release.

Run the following from the project root after activating `. .\env.ps1`.

```powershell
$packet = 'results/cifar10_pilot/quality_improvement/edm_bird_review/mixed'
python -m results.cifar10_pilot.airbench_predict $packet --checkpoint checkpoints/cifar10_airbench96_upstream_seed0.pt --source upstream-local
python -m results.cifar10_pilot.bird_review compare
python -m results.cifar10_pilot.bird_review compare --human 'path/to/cifar10-review-A.json' 'path/to/cifar10-review-B.json'
```

The last command validates distinct and complete exports from the same packet. It writes per-arm clear bird, other class, and unrecognizable counts for each visual reviewer, human agreement, Airbench96 class matches and top-1 confidence, per-image disagreements, and gains and losses by paired seed. Human labels are pending.

### EDM sampling adjustments for bird recognition

The project owner informally reported recognizing about 60% of the mixed bird packet. No exported labels accompanied that observation. The existing human packet remains available for independent review. The sampler experiment uses new seeds and the NVIDIA conditional DDPM++ VP as its baseline.

Compare the 40-step stochastic baseline, an 80-step variant, and two 40-step classifier-free guidance variants at scale 1.5 and 2.0. The guidance variants combine the conditional denoiser output with the output of the separately trained unconditional VP checkpoint, using `D_cond + (scale - 1) * (D_cond - D_uncond)` at each evaluation. This uses the combination in [Classifier-Free Diffusion Guidance, section 3](https://openreview.net/pdf?id=qw8AKxfYbI#page=3). The [NVIDIA checkpoint list](https://docs.nvidia.com/fastgen/networks#edmedm2-checkpoints) identifies both checkpoints. The config pins their hashes. The sampler settings retain positive stochastic churn. Airbench96 scores the completed images after the blinded visual review is frozen.

The frozen protocol uses smoke seeds `776000–776002`, paired validation seeds `777000–777011`, and paired confirmation seeds `778000–778011`. Validation requires at least two additional birds clearly recognized and at least 9/12 clear bird ratings. The highest qualifying visual count wins, with ties resolved in the protocol order. Confirmation requires both at least two additional birds clearly recognized and at least 10/12 clear bird ratings. The small sample and single visual reviewer make these practical screening criteria.

Activate `. .\env.ps1` and use `quality_protocol_edm_bird_sampling.json`. Run `sample_edm_reference smoke --protocol quality_protocol_edm_bird_sampling.json --variant <variant>` for each configured arm, followed by `validation` for each. Pool all validation images with `quality_review prepare --protocol quality_protocol_edm_bird_sampling.json`. Save the blinded ratings to `visual_validation/ai_review.json` before running `airbench_predict` on each validation folder and `quality_review rank --protocol quality_protocol_edm_bird_sampling.json`. For a passing candidate, the same sampler module's `review` and `control` phases use the frozen candidate and baseline on fresh confirmation seeds. Generate the contact sheets with `quality_review holdout`, freeze ratings in `visual_holdout/ai_review.json`, run Airbench96 on both folders, and summarize with `quality_review summarize-holdout` using the same protocol.

| Sampler | Clear birds by AI | Airbench96 bird matches |
| --- | ---: | ---: |
| Stochastic EDM, 40 steps | 10/12 | 12/12 |
| Stochastic EDM, 80 steps | 10/12 | 12/12 |
| Stochastic EDM, 40 steps, CFG 1.5 | 10/12 | 12/12 |
| Stochastic EDM, 40 steps, CFG 2.0 | 10/12 | 12/12 |

All arms passed the three-image CUDA smoke run. All three variants tied the baseline in clear bird count on validation. The confirmation gate was closed, and the 40-step baseline was retained. Per-arm outputs and the frozen labels are in `quality_improvement/edm_bird_sampling/`.

### Choosing one of two bird images with EDM Hal

On another set of fresh seeds, generate two bird candidates per pair with the same 40-step baseline. Pair consecutive seeds in generation order. Compare always keeping the first seed with selecting the lower-Hal candidate at step 20 or 30 from exactly the same pool. Observe the denoiser's first clean estimate at each stochastic EDM step, after its noise increase and before the Heun correction. At the chosen step, compute the mean pixel-channel population variance over the most recent ten clean estimates. The steps refer to the EDM sampling loop and have their own noise schedule.

The frozen `quality_protocol_edm_bird_hal.json` uses `780000–780002` for the CUDA smoke run, `781000–781031` for validation, and `782000–782031` for confirmation if the rule qualifies. Choose the validation checkpoint by the number of clear birds, resolving ties in favor of the earlier step. Both stages require a net gain of at least two and at least 12 clear birds out of 16 selections. Compare with an oracle that counts pairs where the frozen reviewer found at least one clear bird. Every trajectory was completed for evaluation.

Activate `. .\env.ps1`, then run `sample_edm_reference smoke` and `sample_edm_reference validation` with `--protocol quality_protocol_edm_bird_hal.json`. Run `edm_hal_birds prepare` to render the shuffled contact sheets. Pipe an ordered JSON array of all 32 visual labels into `edm_hal_birds record-ai` before running `airbench_predict` on `quality_improvement/edm_bird_hal/validation/edm_cond_vp` with the same fixed classifier. Run `edm_hal_birds score` to reproduce the paired summary. For a passing rule, generate the new seeds with `sample_edm_reference review` and add `--cohort review` to the three `edm_hal_birds` commands.

| Equal candidate pool | Clear birds by AI | Airbench96 bird matches | AI gains | AI losses |
| --- | ---: | ---: | ---: | ---: |
| Keep first seed | 9/16 | 15/16 | 0 | 0 |
| Choose lower Hal at EDM step 20 | 8/16 | 15/16 | 2 | 3 |
| Choose lower Hal at EDM step 30 | 10/16 | 15/16 | 2 | 1 |

The oracle found a clear bird in 13 of 16 pairs. Step 30 gained one clear image overall and fell short of the gate. No confirmation packet was run. Verified matching smoke PNG pixels with and without Hal, the Hal formula on a fixed fixture, separate seeds from the earlier bird review and sampler screen, and paired selections from the archived scores. The local validation summary is `quality_improvement/edm_bird_hal/validation_summary.json`.

### Limit bird guidance to a noise interval

Test the approach in [Applying Guidance in a Limited Interval Improves Sample and Distribution Quality in Diffusion Models, sections 3.2 and 4](https://proceedings.neurips.cc/paper_files/paper/2024/file/dd540e1c8d26687d56d296e64d35949f-Paper-Conference.pdf#page=4) on the existing CIFAR-10 bird generator. The two candidate intervals come from the ImageNet experiments in Table 1 and are starting points for this bird-only validation. Use the same NVIDIA conditional and unconditional VP checkpoints and 40-step stochastic EDM sampler throughout. Compare the baseline without added guidance, full-trajectory CFG 2.0, and CFG 2.0 on either `0.28 < sigma <= 2.90` or `0.60 < sigma <= 5.00`. Outside the interval, use only the conditional denoiser. Use the actual evaluation noise level for both Heun evaluations.

`quality_protocol_edm_bird_interval.json` pins smoke seeds `784000–784002`, validation seeds `785000–785015`, and separate confirmation seeds `786000–786019`. Validation requires at least 12 clear birds and a gain of at least three over the baseline. The highest qualifying count wins, with ties resolved in protocol order. Confirmation requires at least 15 clear birds and the same minimum gain of three. Freeze visual ratings before Airbench96 and use only visual ratings for selection. These are practical screening criteria for one AI reviewer.

Run the same `sample_edm_reference`, `quality_review`, and Airbench96 commands as in the sampling adjustment experiment, substituting `quality_protocol_edm_bird_interval.json`. Confirm only the selected candidate and the baseline with fresh seeds. A CPU fixture covers the lower and upper interval boundaries and verifies that the unconditional denoiser is called only inside the interval. The sampler records the number of unconditional calls per run. Output is under `quality_improvement/edm_bird_interval/`.

| Sampler | Clear birds by AI | Airbench96 bird matches | Unconditional evaluations per trajectory |
| --- | ---: | ---: | ---: |
| 40-step baseline | 14/16 | 15/16 | 0 |
| CFG 2.0 throughout | 13/16 | 16/16 | 79 |
| CFG 2.0, interval (0.28, 2.90] | 15/16 | 16/16 | 17 |
| CFG 2.0, interval (0.60, 5.00] | 14/16 | 16/16 | 18 |

The baseline left room for only two improvements on this set. None reached the fixed gain of three, so the scheduled 20-seed confirmation remained unused. The best interval produced one additional clear bird in validation.

For a retrospective diagnosis, rerun the best interval on all 32 seeds from the earlier archived EDM Hal validation packet, `781000–781031`. Keep the earlier baseline PNGs and their frozen AI labels, including all clear and unclear outcomes. Rate the new predictions in random order before applying Airbench96 and matching them to the old seeds. The protocol is `quality_protocol_edm_bird_interval_recheck.json`. Run the candidate through `sample_edm_reference validation --variant edm_cfg_mid`, use `quality_review prepare`, freeze the visual review, run `airbench_predict`, and then run `python -m results.cifar10_pilot.compare_bird_interval_recheck`. The three-image interval smoke run above used the same sampler and checkpoints.

On this archived validation batch, the clear bird count rose from 18/32 to 25/32, with seven improving pairs and zero regressions. Airbench96 class matches rose from 31/32 to 32/32. These baseline examples came from a previously reviewed validation batch. The follow-up comparison on 32 previously unused seeds `790000–790031` fixes the one interval before generation and requires at least four net additional and at least 24 clear birds. Reproduce the same two-arm sampling, blinds, and scoring workflow with `quality_protocol_edm_bird_interval_confirm.json`.

On those fresh seeds, clear bird counts were 24/32 for the baseline and 25/32 for the interval. Two pairs improved, one regressed, and the other 29 had the same visual outcome. Airbench96 matched 32/32 for each. The net gain of one missed the fixed four-image criterion. The larger archival gain did not repeat, so retain the current sampler and human review packet. Both fresh comparisons used one AI visual reviewer. The three analyses retain their raw ratings, source-seed keys, Airbench96 outputs, and summaries in their configured output directories.

### AI review before the human bird comparison

The [AI-only protocol](quality_protocol_bird_ai_first.json) supplements the [human plan](bird_human_plan.md). The old packet already has frozen AI labels. Keep all 32 fresh seed pairs `805000–805031` from the same two pipelines as in the human comparison. The improvement under study is the switch from the local CFG-5.5 sampler to the frozen conditional NVIDIA 40-step sampler. No weight updates or candidate search. Descriptively report clear birds, changes in both directions and net gain. No decision about human confirmation uses the AI result.

Shuffle 16 masking images among the 64 new images for one visual AI review. Use the first four horse and four truck targets per arm in ascending seed order from the earlier three-class validation. No selection by quality. Only the anonymous numbered sheets are viewed before recording all 80 answers. Choose any of the ten classes when clear, otherwise use `unrecognizable`. The reviewer knows the experimental design. Never reveal the mapping, earlier scores or predictions during rating. Save all answers, hash the order and labels, then run Airbench96 on the 64 new PNGs only. Never include masking examples in the paired result.

Run in PowerShell from the project root, with the cached source at `30f3988` and the pinned EDM checkout. Each GPU runner takes the shared lock. Use fresh output paths only.

```powershell
. .\env.ps1
$env:CISC7402_CIFAR_PILOT_ROOT = (Get-Location).Path
$protocol = 'quality_protocol_bird_ai_first.json'
$work = 'results/cifar10_pilot/quality_improvement/bird_ai_first'
Copy-Item -LiteralPath results/cifar10_pilot/blind_hal.py -Destination .cache/cifar10-30f3988/blind_hal.py
function New-AiBirdCohort([ValidateSet('smoke','validation')] [string]$Phase) {
    if (Test-Path results/GPU.lock) { throw 'GPU busy.' }
    python -u -m results.cifar10_pilot.sample_edm_reference $Phase --protocol $protocol
    if ($LASTEXITCODE) { throw 'EDM failed.' }
    Push-Location .cache/cifar10-30f3988
    try {
        python -u -m sample_quality $Phase --protocol $protocol --variant local_cfg55
        if ($LASTEXITCODE) { throw 'DDPM failed.' }
    } finally { Pop-Location }
    $extra = @()
    if ($Phase -eq 'smoke') { $extra += '--smoke' }
    python -m results.cifar10_pilot.bird_review prepare --protocol $protocol @extra
    if ($LASTEXITCODE) { throw 'Packet failed.' }
}
New-AiBirdCohort smoke
python -m results.cifar10_pilot.airbench_predict "$work/mixed_smoke" --checkpoint checkpoints/cifar10_airbench96_upstream_seed0.pt --source upstream-local
if ($LASTEXITCODE) { throw 'Smoke inference failed.' }
```

The eight-pair smoke cohort used `804000–804007`. EDM, local DDPM with a replay, and Airbench96 recorded 12.45, 10.78 and 1.09 seconds inside their GPU stages. Peak PyTorch reservations were 408, 56 and 46 MiB. The initial shell invocation split the smoke argument into characters. The corrected array above packaged the same 16 PNGs. All source bytes matched, all 32 displayed crops including masks matched nearest-neighbor enlargement, local replay matched with Hal off, and the lock was released. The smoke cohort contributes no ratings.

After smoke passes, use the same activated PowerShell session. For a new rating, enter one JSON array of 80 labels in numbered order from `mixed/visual/blind_1.png` through `blind_6.png`. Store the input in `ordered_ai_labels.json` in the work directory. Never reuse ratings across different packets or adjust labels after unblinding.

```powershell
New-AiBirdCohort validation
# Stop for the independent visual pass before running these commands.
Get-Content "$work/ordered_ai_labels.json" -Raw | python -m results.cifar10_pilot.bird_review record-ai --protocol $protocol
if ($LASTEXITCODE) { throw 'Rating freeze failed.' }
python -m results.cifar10_pilot.airbench_predict "$work/mixed" --checkpoint checkpoints/cifar10_airbench96_upstream_seed0.pt --source upstream-local
if ($LASTEXITCODE) { throw 'Inference failed.' }
python -m results.cifar10_pilot.bird_review compare --protocol $protocol
python -m unittest discover -s tests -v
```

#### December 12 supplementary AI results

Revision `865af8a`, packet `f814840642aa5295`, 32 bird pairs. One visual AI rated all 80 displayed images before the classifier ran. The ordered input was piped directly to `record-ai` and archived afterward. The frozen AI file SHA-256 is `50523248d0dc493783d86df7fc6fcbe89a634fc5ce7db411bb0337f70476f840`. The 16 archival masks are absent from the table.

| Pipeline | Clear bird by AI | Unrecognizable by AI | Other class by AI | Airbench bird | Mean top-1 confidence | Airbench bird but visually unclear |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Local CFG 5.5 | 13/32 | 19 | 0 | 31/32 | 0.7479 | 18 |
| NVIDIA conditional VP | 24/32 | 8 | 0 | 32/32 | 0.7299 | 8 |

The visual AI gained 15, lost 4 and had 13 unchanged pairs (9 jointly successful, 4 jointly unsuccessful), a net gain of 11/32 or 34.375 percentage points. Airbench gained one and lost none. The candidate's mean top-1 confidence was lower despite the larger visual count. This single review measures the complete generation pipelines on one additional validation cohort. It does not establish human recognition, isolate the effect of weights, establish a Hal warning or change the earlier three-class decision.

The local, NVIDIA and Airbench stages recorded 18.51, 29.34 and 8.07 seconds respectively, with peak PyTorch reservations of 56, 408 and 64 MiB. The process wall times including startup were 27.46, 34.43 and 12.93 seconds. The lock was released. Verified all 64 PNGs against source bytes, all 80 numbered crops, seed separation, the frozen answer order, paired counts and mean confidences. All 12 unit tests passed, including masked-order and joint-recognition fixtures. The local `quality_improvement/bird_ai_first/` directory contains the protocol, hashes, logs, source packets, display, reviews, Airbench class and confidence CSV and joined `mixed/internal_comparison.{json,csv}`.

Only share `quality_improvement/human_validation_share/review.html` for the next human step. Its SHA-256 is `09e9848593a1014966c0baf60d2520ade7f6484429327379b8b9b75572dbb3b5`, identical to the existing 40-image human validation HTML. Keep those two reviews independent and the original key private. The fresh human confirmation remains gated on both valid human exports.

### Ten-class validation with denoiser selection

The new [ten-class protocol](quality_protocol_ten_class.json) tests a different question from the bird-only comparison. Can the frozen generator itself select a more recognizable image among four completed draws? Run the same NVIDIA stochastic sampler for airplane, automobile, bird, cat, deer, dog, frog, horse, ship and truck. Keep all 160 PNGs, ordered seed keys and scores. No additional training, CFG, Hal threshold, external selector or use of the official test split. The human bird confirmation stays separate and unopened.

- Smoke uses `820000–820039`. Validation uses `821000–821159`, cycling through the ten classes. Each class has four non-overlapping pools of four samples in seed order. Compare keeping the first with choosing one from the **same pool**. The selected seed can differ. A shared output receives just one rating. This compares selection policies, not two generators at the same single-draw cost.
- Decode each PNG back to RGB in [-1,1]. At sigma 0.5 and 1.0 add two independent Gaussian perturbations and their negatives per level. Share perturbations across candidates within each pool and across labels. Score each of the ten conditioning labels by mean squared clean-image reconstruction error divided by sigma squared, averaged across those eight perturbations. Select the image maximizing the smallest non-target error minus target error. Break ties by generation order. This requires 80 extra label-conditioned predictions per completed image. It tests post-generation self-selection and does not measure early warning.
- AI validation uses all 40 pools. The independent reviewers see the first two pools per class fixed before generation. Both packets add one randomly selected real image per class from [45000,50000) of the official training split, using the fixed Airbench validation partition. Smoke references are disjoint. These are resolution and review controls, with just one example per class. They do not count toward the generation result. All unique first and selected choices are shown in anonymous shuffled order. There is no manual curation.
- The primary visual outcome is a clear identification matching the requested class. Also separate wrong labels, unclear responses and human disagreement. Count paired gains, regressions and ties. The descriptive AI screen requires at least 30/40 correct and net +3. Human success requires both reviewers to identify the requested class. Report individuals alongside the joint result. Shared images receive the same rating for both policies. Airbench96 runs only after the frozen AI export. It scores the exact reviewed PNGs and plays no role in selection.
- The human HTML shows the original 32×32 image with smooth and pixelated browser zooms. All views use the same bytes. The AI uses the existing numbered nearest-neighbor sheets. Avoid attributing a difference between AI and human scores solely to reviewer ability. The two evaluations share images and have different displays.

Run from the project root with fresh output paths. The sampler, scoring and classification processes take `results/GPU.lock` separately.

```powershell
. .\env.ps1
$protocol = 'quality_protocol_ten_class.json'
$work = 'results/cifar10_pilot/quality_improvement/ten_class'
New-Item -ItemType Directory -Path $work -ErrorAction Stop
Copy-Item "results/cifar10_pilot/$protocol" "$work/protocol.json"
function New-TenClassCohort([ValidateSet('smoke','validation')] [string]$Phase) {
    $extra = @()
    if ($Phase -eq 'smoke') { $extra += '--smoke' }
    python -u -m results.cifar10_pilot.sample_edm_reference $Phase --protocol $protocol
    if ($LASTEXITCODE) { throw 'Generation failed.' }
    python -u -m results.cifar10_pilot.ten_class rank @extra
    if ($LASTEXITCODE) { throw 'Scoring failed.' }
    python -u -m results.cifar10_pilot.ten_class prepare @extra
    if ($LASTEXITCODE) { throw 'Packaging failed.' }
}
New-TenClassCohort smoke
# Check the smoke run, complete pool alignment, image identity and available VRAM.
New-TenClassCohort validation
# Use only rank/ai/visual/blind_*.png to supply a JSON array of labels in display order.
Get-Content "$work/ordered_ai_labels.json" -Raw | python -m results.cifar10_pilot.ten_class record-ai
if ($LASTEXITCODE) { throw 'Review freeze failed.' }
python -m results.cifar10_pilot.airbench_predict "$work/rank/ai" --checkpoint checkpoints/cifar10_airbench96_upstream_seed0.pt --source upstream-local
if ($LASTEXITCODE) { throw 'Airbench inference failed.' }
python -m results.cifar10_pilot.ten_class compare
# After both ten-class exports are frozen in the human folder
python -m results.cifar10_pilot.ten_class compare --human "$work/rank/human/ten-class-review-A.json" "$work/rank/human/ten-class-review-B.json"
```

The local run stores the full pool under `validation/edm_cond_vp` and all per-label errors in `rank/errors.npz`. The independent human packet is a subset of the AI cohort. Share only the standalone HTML. The paired summary and per-image classes and confidence are in the corresponding `rank/ai` or `rank/human` comparison files.

#### December 12 ten-class results

The protocol was frozen before generation (SHA-256 `29880529b29ae47c8fa751f9b398e1624ee02c86cb48a87097ba1cd35f408077`). The 40-image smoke took 29.22 s for sampling and 28.40 s for scoring. The 160-image validation took 109.73 s and 103.52 s for the same stages, with respective peak PyTorch reservations of 630 and 1,246 MiB. The 76-image classifier stage took 7.90 s. The timing fields come from the stage records and exclude process startup. The GPU lock was released.

One AI reviewer saw 66 distinct generated choices and 10 real controls in packet `639467cebaac5e39`. The two policies coincided in 14 of the 40 pools. The AI answers were frozen before classification (SHA-256 `796bd3af0998fc3c6ac6c6de624e17e97ac536ff75324e336939c8885c22c0f7`). All entries below are visual AI class matches out of four pools per class.

| Target | First | Selected | Gains | Losses |
| --- | ---: | ---: | ---: | ---: |
| Airplane | 3 | 3 | 0 | 0 |
| Automobile | 4 | 4 | 0 | 0 |
| Bird | 3 | 3 | 0 | 0 |
| Cat | 1 | 3 | 2 | 0 |
| Deer | 3 | 3 | 1 | 1 |
| Dog | 4 | 4 | 0 | 0 |
| Frog | 3 | 3 | 0 | 0 |
| Horse | 4 | 4 | 0 | 0 |
| Ship | 3 | 4 | 1 | 0 |
| Truck | 3 | 4 | 1 | 0 |
| Total | 31 | 35 | 5 | 1 |

Unclear responses fell from eight to four. Both policies had one clear but incorrect class. The AI screen passed with a net gain of four, including no net change for birds. Airbench96 matched 40/40 for each policy, with mean top-1 confidence 0.7987 and 0.8170 respectively. On the ten real controls, the AI recognized seven correctly and abstained on three. Airbench96 matched eight. A single small validation batch cannot establish that generated images are easier to recognize than real images or that the improvement generalizes to people.

The human validation packet `fbdf3a881f3f1156` has 34 distinct generated choices for 20 paired comparisons and 10 real controls. Share only `quality_improvement/ten_class_share/review.html`. Its SHA-256 is `0f5acb7a213eabaa706ec2cac7f569c1dd96f6fd0046889937b7ef7a79f27a2d`. Checked the pixel identities, all group winners, the independent paired counts, class balance and the human lookup against the AI packet. Both roles passed simulated navigation, edits and export. All 14 unit tests passed. No human result was inferred from the AI review.
