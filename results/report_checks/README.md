# What transfers across diffusion experiments?

These are **retrospective checks** on already scored runs. The [plan](protocol.json) preserves all previous primary endpoints, thresholds and model choices. No human labels or official test data are used. All directions and percentage-point changes below refer to **more correct returns**.

## 1. Hold the time fixed before comparing RMS directions

For each same-class pair let L and H indicate success under the lower and higher conditional versus null RMS. If M pairs among N have exactly one success and the lower RMS wins W of them, the exact gain over a fair coin is

$$
\Delta_{\rm low}=\frac{1}{2N}\sum_i (L_i-H_i)
=\frac{W-M/2}{N}.
$$

Both-success and both-failure pairs contribute zero. The fraction of mixed pairs limits attainable gain. Which side wins those pairs determines the sign. The panels below use the same paths at both steps within each row pair. They retain each study's endpoint.

| Panel and endpoint | Step | Mixed / total pairs | Low wins | High wins | Low vs uniform (pp) |
|---|---:|---:|---:|---:|---:|
| MNIST parents, LeNet | 201 | 176 / 1,000 | 109 | 67 | +2.10 |
| MNIST parents, LeNet | 279 | 176 / 1,000 | 115 | 61 | +2.70 |
| CIFAR-10, masked AI | 201 | 74 / 320 | 26 | 48 | −3.44 |
| CIFAR-10, masked AI | 279 | 74 / 320 | 24 | 50 | −4.06 |
| CIFAR-10, Airbench96 | 201 | 13 / 320 | 4 | 9 | −0.78 |
| CIFAR-10, Airbench96 | 279 | 13 / 320 | 7 | 6 | +0.16 |

On CIFAR-10 moving the lower-RMS decision from 279 to 201 changed 100 choices but added just two matches (11 gains, nine losses). Reversing direction at 201 added 22. Thus 235 → 237 → 259 separates two changes in the *same* 320 pairs. The contrast between 201 and 279 alone cannot explain the direction reversal. The higher-RMS result at 279 is a retrospective complement and cannot replace the validation-selected higher RMS at 201.

A completely separate [MNIST continuation panel](../mnist_continuations/README.md) provides the 1,000 parent pairs above. Average success over 16 fresh continuations per state gives +1.84 and +2.68 points for lower RMS under LeNet. For the original [three-model budget study](../mnist_equal_budget/README.md), lower RMS at 279 won 832 of 1,207 mixed LeNet comparisons across 7,500 returns (+3.05 points). Each of 2,500 pair indices was reused across the three generators.

The RGB denoiser uses CFG 5.5 and the MNIST model uses no guidance. The same RMS can indicate strong class evidence or a difficult denoising state. The data do not identify either mechanism. Training, resolution, sampler and endpoint all vary. The Airbench comparison on identical RGB outputs has very few informative pairs. A near-zero difference there cannot establish visual equivalence. See [all judges](direction.csv), [per-class counts](direction_classes.csv) and [timing and provenance](direction.json).

## CPU replay

Run from the project root with the existing environment. Each analysis has a smoke command and an immutable save mode in its JSON record. Use check mode on the committed outputs.

~~~powershell
. .\env.ps1
python -m scripts.audit.direction check
~~~
