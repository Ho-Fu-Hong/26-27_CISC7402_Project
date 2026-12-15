# Airplane recognition after weighted continuation

**One masked AI reader recognized 26 of 64 airplanes with the 55k EMA at CFG 3, versus 12 with the original 45k EMA at CFG 5.5.** Matched outcomes improved on 19 seeds, worsened on five and stayed the same on 40. The net gain of 14 is 21.88 percentage points (paired 95% bootstrap interval 7.81 to 35.94). This cleared the prespecified airplane threshold. These intervals describe seed variation conditional on one reader and one run.

| Confirmation arm | Clear target / 64 | Unclear | Other class | Airbench96 hits | Mean top-1 confidence |
|---|---:|---:|---:|---:|---:|
| Original 45k, CFG 5.5 | 12 | 52 | 0 | 61 | 0.702 |
| Original 45k, CFG 3 | 22 | 42 | 0 | 64 | 0.753 |
| Continued 55k, CFG 3 | 26 | 38 | 0 | 61 | 0.750 |

**Interpretation.** Lowering guidance on the original EMA accounted for ten of the fourteen additional matches (15 gains and five losses). At fixed CFG 3, continuation added four matches (five gains and one loss), or 6.25 points with a paired interval of 0.00 to 14.06. This leaves uncertainty about the benefit of training itself. No experiment here isolates the cause of background-only outputs.

On the other nine classes the visual outcome fell from 129 to 125 of 144 (two gains and six losses, −2.78 points), short of the five-point warning threshold. Deer lost two net matches, dogs and horses one each. Airbench96 went from 141 to 135. These small samples cannot establish that other classes were preserved. Keep this as a separate diagnostic. The original transfer study's 19/64 result used different seeds and must not serve as the comparator here.

![First eight matched pairs in seed order](first_eight.png)

[All 64 pairs](all_airplanes.png) · [Every visual label and classifier score](confirmation_airbench.csv) · [Training and validation protocol](protocol.json)

## Validation results

| EMA updates | CFG 3 | CFG 4 | CFG 5.5 |
|---|---:|---:|---:|
| 45,000 | 7/32 | 5/32 | 3/32 |
| 50,000 | 9/32 | 8/32 | 5/32 |
| 55,000 | 10/32 | 7/32 | 5/32 |

Airplane validation seeds were 962000–962031 and confirmation seeds were 963000–963063. Other classes used 962100–962171 and 963100–963243 respectively. All 360 validation images and 480 confirmation images were retained. The one training run took 712.963 seconds and reserved 772 MiB at peak. It presented 196,725 airplane examples in 640,000 training exposures. GPU work finished at 13:06 Macau time. The plots were saved at 13:07.

## Scope and design

This is a separate, exploratory follow-up to the [original transfer experiment](../cifar_rms/README.md). The airplane category was chosen after inspecting that earlier panel. None of those images or outcomes enter these estimates. No change was made to the main model, test results, Figure 4 or manuscript.

The [protocol](protocol.json) was frozen at `d0a2f60`. Starting from the 45,000-update EMA, one run sampled training examples with replacement, giving each airplane four times the weight of any other image. The expected airplane share was 4/13. The 50k and 55k EMAs come from the same trajectory. The [training record](train_full.json) contains observed counts, configuration and weight digests. The 20-step smoke restored its own weights and verified finite outputs. Its step-20 loss and the formal run's differ by about 6e-8. The training setup does not guarantee a bitwise rerun. The [sampler smoke](smoke_generation.json) reproduced all four reference arrays from the original prefix and suffix implementation exactly.

On 32 validation seeds we compared three guidance strengths at each checkpoint. The original weights serve as controls. We selected the continued model with the largest number of clear airplane matches, breaking ties by fewer updates then lower CFG. [The lock](locked.json) was committed at `3cd1706` before confirmation. We compared this candidate with the original 45k CFG 5.5 system and also with 45k at the selected scale. We did not run a continuation with ordinary class weights, so a fixed-scale contrast still combines the effects of additional optimization and class weighting.

The primary comparison pairs 64 new airplane requests by class and seed. The threshold is at least eight net gains and a positive lower endpoint of a paired 95% percentile bootstrap interval (10,000 draws, seed 964001). A separate check flags a decline of more than five percentage points pooled over the other nine classes, 16 seeds each. The paired sampler uses 500 ancestral updates with unit stochastic noise and one generator per seed. All arms share initial noise and reverse innovations for matched requests.

## Reading the images

One AI reader knew the task. Each sheet displayed anonymous IDs, the original 32-pixel images and nearest-neighbor enlargements. It withheld target, seed, weights, guidance, pairing and Airbench output. Airplanes were overrepresented and similar images could be recognized across settings. This procedure cannot establish a human recognition rate. Each clear image received one of the ten CIFAR-10 classes. A question mark means unclear. Both an unclear image and a clear but incorrect label count as misses. We froze the [validation](validation_ai.txt) and [confirmation](confirmation_ai.txt) responses in tile order before computing Airbench96 scores. The labels encode airplane, automobile, bird, cat, deer, dog, frog, horse, ship and truck as digits 0 through 9.

The 72 other-class validation images were masking items. They do not enter checkpoint selection. Confidence is the mean of the per-image maximum predicted probability. The classifier is the same locally trained Airbench96 used in the original study. Validation and confirmation CSV files contain every predicted class, top-1 confidence, target probability, visual label, seed, target, arm, tile ID and RGB digest. The unrounded images, decoded pixels, masked sheets and weights are retained locally. The [paired results](summary.json) and [class totals](per_class.csv) can be replayed without the weights.

## Commands

Run in PowerShell from the project root. For a read-only replay of a checkout, run only the environment setup, unit tests and `airplane_report check`. Full regeneration needs the pinned source and local checkpoints from the original experiment. Use an empty output location for regenerated artifacts. Each GPU stage takes the repository GPU lock and exits if it is already held.

```powershell
. .\env.ps1
python -m unittest discover -s tests -p test_airplane.py -v
python -u -m scripts.airplane_train smoke
python -u -m scripts.airplane_train full
python -u -m scripts.airplane_sample smoke
python -u -m scripts.airplane_sample validation
python -u -m scripts.airplane_review validation prepare
# Read the shuffled sheets and save one line of labels per sheet to validation_ai.txt.
python -u -m scripts.airplane_review validation freeze
# Freeze the selection before generating confirmation images.
python -u -m scripts.airplane_sample confirmation
python -u -m scripts.airplane_review confirmation prepare
# Record confirmation_ai.txt in the same way.
python -u -m scripts.airplane_review confirmation freeze
python -u -m scripts.airplane_review validation smoke
python -u -m scripts.airplane_review validation airbench
python -u -m scripts.airplane_review confirmation smoke
python -u -m scripts.airplane_review confirmation airbench
python -u -m scripts.airplane_report save
python -u -m scripts.airplane_report check
python -u -m scripts.airplane_figure
```
