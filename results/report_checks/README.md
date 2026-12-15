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

## 2. Which step-201 inputs carry ranking information?

The [nine arms](ablation.csv) each use the same pairwise logistic objective on 400 fit images. Each arm selects its own C from four values using only the original 160 validation images. The scoring script reads all [locked coefficients](ablation_lock.json) before evaluating the existing 100 four-way pools. The initial scorer stopped on a reference-column name before producing results. After correction the complete [36-fit grid](ablation_grid.csv) was byte-identical. The original bottleneck choices replayed exactly.

| Inputs | Dimensions | Validation / 40 | AI matches / 100 | Gains / losses vs high RMS |
|---|---:|---:|---:|---:|
| Last log RMS | 1 | 31 | 90 | 0 / 0 |
| Log Hal, fitted sign | 1 | 32 | 90 | 6 / 6 |
| Seven log RMS values | 7 | 32 | 90 | 1 / 1 |
| RMS history and Hal | 8 | 32 | 90 | 1 / 1 |
| Conditional branch | 128 | 34 | 94 | 6 / 2 |
| Null branch | 128 | 34 | 93 | 5 / 2 |
| Conditional minus null | 128 | 33 | 94 | 5 / 1 |
| Original concatenation | 256 | 34 | 94 | 6 / 2 |
| Concatenation and signals | 264 | 33 | 93 | 5 / 2 |

The conditional branch alone matched the original two-branch hit count. The null branch was one match behind, so the observed lift cannot be attributed entirely to the label-dependent difference. More scalar measurements added no net matches. A fitted sign on Hal differs from the fixed lower-Hal comparator. These are retrospective comparisons on reused data, with no new winner selected. Only airplanes and deer meet the original five-per-outcome rule for [within-class AUC](ablation.json). Their mean cannot summarize all ten classes.

Fit seed 914000 and sample ranges follow the [parent plan](../cifar_probe/protocol.json). To reproduce from new output paths use the ablation smoke, fit, score and check actions in that order. The local CPU run executed these four actions in one process.

## 3. Does selection reduce within-class variation?

The [36 comparisons](diversity.csv) use both RGB panels separately. Each pair of distinct pools contributes one selected distance. Its uniform expectation averages over all K² ways to choose one candidate per pool. Averaging those expectations excludes impossible pairs from the same pool. Each class has equal weight. Percent changes compare the mean distance across ten classes with its uniform mean. All images enter, even misses.

| Panel and rule | K | AI hits / returns | Full RGB change | Coarse RGB change |
|---|---:|---:|---:|---:|
| Transfer, lower RMS 279 | 2 | 235 / 320 | −6.69% | −6.11% |
| Transfer, higher RMS 201 | 2 | 259 / 320 | +3.85% | +3.26% |
| Transfer, higher RMS 201 | 4 | 134 / 160 | +7.10% | +5.81% |
| Probe panel, higher RMS 201 | 4 | 90 / 100 | +9.38% | +9.96% |
| Probe panel, learned selector | 4 | 94 / 100 | −0.61% | −4.08% |

On the 400-image panel the learned rule returned four more AI matches than high RMS at K=4. Its outputs had less variation on both scales than those chosen by high RMS. Against uniform retention its full-resolution change was small, and [five of ten classes](diversity_classes.csv) showed a decrease. Coarser averaging showed a larger reduction. Color, background, noise and object position can all move these distances. The numbers do not establish loss of semantic diversity. K=8 on this panel leaves just five returns per class.

The local image check verified every 8-bit RGB hash for 1,040 generated candidates against the masked readings. The [27,960 distance rows](pixel_distances.csv) contain integer squared differences for full images and for 4 × 4 block sums. Divide by the [recorded denominators](diversity.json) for per-element squared distances on the unit scale. Standard replay needs no images. With the local pixel archives, run the additional check-images action.

## 4. Do the effects depend on a single class?

[All 40 single-class omissions](omissions.csv) preserve their respective aggregate directions. The probe advantage drops to +1.11 points without airplanes. Removing deer reduces the high-RMS gain to +2.08. Leaving out one of the three fitted MNIST models gives +2.98 to +3.17 points. Neither check measures uncertainty over new training runs.

| Contrast | Estimate (pp) | Omit one class | Pointwise 95% | Joint 95% |
|---|---:|---:|---:|---:|
| MNIST low 279 vs uniform | +3.05 | +2.63 to +3.20 | +2.49 to +3.60 | −1.95 to +8.05 |
| RGB low 279 vs uniform | −4.06 | −4.69 to −2.60 | −6.72 to −1.25 | −9.06 to +0.94 |
| RGB high 201 vs uniform | +3.44 | +2.08 to +3.82 | +1.25 to +5.63 | −1.56 to +8.44 |
| RGB probe vs high 201, K=4 | +4.00 | +1.11 to +4.44 | −1.00 to +9.00 | −1.00 to +9.00 |

The first three contrasts use K=2. [10,000 resamples](sensitivity.json) draw within each class. Each MNIST pair index keeps all three DDPMs together. Each RGB octet keeps both policies and all four pairs together. Each probe quartet keeps both selections. The two RGB experiments use disjoint seeds. Pointwise percentile intervals can vary slightly from earlier runs due to the bootstrap seed.

For a descriptive four-comparison family, take the 95th percentile of the largest absolute deviation from the observed effects across each joint resample. The common half-width of 5.00 points is driven by the less precise estimates. All four joint bands include zero. This deliberately conservative, unstandardized summary compares changes in the same units. It does not replace the individual studies' prespecified primary tests or account for AI reader uncertainty. See the [numeric table](sensitivity.csv).

## 5. Portable verification notebook

Open [diffusion_evidence.ipynb](../../notebooks/diffusion_evidence.ipynb) in Colab or Jupyter and run all cells with a CPU runtime. No repository checkout, GPU, file upload within the notebook, package installation or authentication code is required. The notebook itself contains project data. Share it only with the intended audience.

The embedded archive contains 32 numeric arrays and no image files, review identifiers, credentials or human responses. It covers Gaussian path counts, within-digit Hal, disagreement of fresh continuations, validation and equal-budget selection, RGB direction, all nine probe refits, retention diversity and the blocked bootstrap. The notebook starts from saved evidence and does not repeat DDPM training. The ten Python cells ran locally in an empty namespace, then ran again from the serialized notebook. The hosted Colab interface was not used. [Execution record and input digests](notebook.json).

The editable cells are in [replay_cells.txt](../../scripts/audit/replay_cells.txt). The builder creates the numeric payload from the original tables, records the stdout and embeds the chart. The smoke, build and check actions ran locally in sequence.

## 6. Figures for the report

The [English LaTeX blocks](figures/captions.tex) use graphicx and a figures directory beside the main TeX file. Consider the first three plots for the main text and the last two for the appendix. No image from a review packet appears in the plots.

| Plot | Reading guide |
|---|---|
| [1 · Gaussian confidence](figures/01_gaussian.png) | Separate the first crossing from persistent commitment. |
| [2 · MNIST warning](figures/02_warning.png) | Compare step-201 discrimination with future randomness. |
| [3 · Retention and transfer](figures/03_selection.png) | The left side is the prospective MNIST result. The right side uses separate matched timing panels. |
| [4 · RGB ablation and dispersion](figures/04_ablation.png) | All four-way outcomes use a single masked AI reader. |
| [5 · Sensitivity](figures/05_sensitivity.png) | Read the joint band as a separate retrospective check. |

The [builder](../../scripts/audit/figures.py) creates five 300 dpi PNG files, five local vector PDFs, a five-page preview in local/figures.pdf and a ZIP containing the individual assets and captions in local/report_figures.zip. PDFs and ZIP files are generated locally. The script checks plot extents, caption filenames and ZIP integrity. TeX compilation is separate. Run with the project package versions for matching raster hashes.

## CPU replay

Run from the project root with the existing environment. Each analysis has a smoke command and an immutable save mode in its JSON record. Use check mode on the committed outputs.

~~~powershell
. .\env.ps1
python -m scripts.audit.direction check
python -m scripts.audit.ablation check
python -m scripts.audit.diversity check
python -m scripts.audit.sensitivity check
python -m scripts.audit.notebook check
python -m scripts.audit.figures smoke
python -m scripts.audit.figures build
~~~
