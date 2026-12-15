# How much risk can the prefix reveal?

We can estimate two limits on the best attainable ranking from the existing [continuation experiment](../mnist_continuations/README.md). At step 279 the LeNet estimates are **0.935 and 0.972 AUROC**. The two limits are different statistical targets. Each has its own sampling uncertainty. An unrestricted estimate of the failure probability given the prefix would be very useful here, even though the next noise draw can still change an individual outcome.

## Observations and targets

The seed-33 DDPM contributes 200 parents per requested digit at reverse steps 115, 201 and 279 (DDPM indices 385, 299 and 221). Each recorded state precedes the next noise draw. The same 2,000 paths supply all three checkpoints. At each checkpoint 16 independently randomized futures per state provide binary errors for two judges. The same images serve both judges. No original terminal label enters the estimates below. All 96,000 continuation labels per judge are used.

| Judge | Step | Hal AUROC | RMS AUROC | 15/1 lower estimate (95% interval) | 16 upper estimate (95% interval) |
|---|---:|---:|---:|---:|---:|
| LeNet | 115 | 0.533 | 0.521 | 0.680 (0.658, 0.693) | 0.834 (0.824, 0.840) |
| LeNet | 201 | 0.612 | 0.635 | 0.843 (0.824, 0.853) | 0.922 (0.915, 0.927) |
| LeNet | 279 | 0.637 | 0.699 | 0.935 (0.920, 0.941) | 0.972 (0.966, 0.974) |
| ResNet | 115 | 0.537 | 0.530 | 0.678 (0.655, 0.692) | 0.833 (0.824, 0.839) |
| ResNet | 201 | 0.611 | 0.648 | 0.837 (0.815, 0.847) | 0.919 (0.911, 0.924) |
| ResNet | 279 | 0.629 | 0.681 | 0.932 (0.916, 0.938) | 0.969 (0.964, 0.972) |

The same derivation gives the expected **percentage-point reduction in wrong digits** when retaining the lower-risk member of a random same-digit pair relative to a uniform draw.

| Judge | Step | Hal | RMS | Lower estimate (95% interval) | Upper estimate (95% interval) |
|---|---:|---:|---:|---:|---:|
| LeNet | 115 | 0.39 | 0.10 | 2.80 (2.44, 3.06) | 5.11 (4.84, 5.34) |
| LeNet | 201 | 1.69 | 1.86 | 5.39 (4.86, 5.83) | 6.55 (6.06, 7.00) |
| LeNet | 279 | 1.92 | 2.75 | 7.07 (6.32, 7.74) | 7.65 (6.92, 8.33) |
| ResNet | 115 | 0.44 | 0.17 | 2.78 (2.42, 3.04) | 5.10 (4.83, 5.33) |
| ResNet | 201 | 1.53 | 1.89 | 5.24 (4.72, 5.66) | 6.43 (5.95, 6.84) |
| ResNet | 279 | 1.63 | 2.24 | 7.05 (6.33, 7.67) | 7.61 (6.91, 8.24) |

On the same parents at 279, the estimated gain of the 15-sibling rule exceeded that of RMS by 4.32 points under LeNet (paired 95% interval 3.60–5.02). The rule needs a judge and 15 × 221 further denoiser evaluations per candidate for scoring alone. RMS needs one null query. This calculation quantifies available information under an unrestricted budget. The [781-call test](../mnist_equal_budget/README.md) measures actual policy utility on a separate sample across three models.

## Derivation

Work inside one requested digit with a fixed model, judge and reverse checkpoint. Let $Z$ contain the observable prefix, $Y=1$ denote a wrong final digit and $p(Z)=\Pr(Y=1\mid Z)$. Assume independent parents and conditionally independent, identically distributed stochastic futures, including the future used for evaluation. Scores can depend on the prefix and independent auxiliary randomness. A larger score signals higher risk. Ties receive half credit.

For distinct independent parents $i,j$, write

$$
D=E[p_i(1-p_j)+p_j(1-p_i)]=2\pi(1-\pi),\quad
T_s=E[(p_i-p_j)\operatorname{sign}(s_i-s_j)],\quad \pi=E[p_i].
$$

$D$ is the probability that the two terminal outcomes differ. Given the scores and prefixes, the difference between the probabilities of correct and reversed ordering on such pairs, before normalizing, is $(p_i-p_j)\operatorname{sign}(s_i-s_j)$. Conditional on discordant outcomes, concordance plus half the tie probability therefore equals

$$
\operatorname{AUROC}(s)=\frac12+\frac{T_s}{2D}\quad(D>0).
$$

The uniform pair has risk $(p_i+p_j)/2$. Selecting the lower score reduces this risk by $(p_i-p_j)\operatorname{sign}(s_i-s_j)/2$ in expectation with fair ties. Hence the mean gain is $T_s/2$ in probability units. Both targets are maximized by ordering the true risks, giving $T_* = E|p_i-p_j|$. Normalizing by $D$ explains how a useful ranking can coexist with small absolute savings for a rare error.

### Lower endpoint

Select $k$ of the $K=16$ siblings uniformly without replacement for each parent. Score by their error count $a$ and evaluate on the remaining $K-k$ outcomes. The two sets are independent given the prefix and the split. Thus the expected signed held-out difference is $T_k\le T_*$. It is a feasible randomized ordering under the stated assumptions. For observed total $m$, average over **all** splits by weighting each $a$ by

$$
H_{ma}=\frac{\binom{m}{a}\binom{K-m}{k-a}}{\binom{K}{k}},
\qquad M_{ma}=H_{ma}\frac{m-a}{K-k}.
$$

With $S_{ab}=\operatorname{sign}(a-b)$, use $MSH^\top+(MSH^\top)^\top$ as the pair kernel. The fixed primary split is 15/1. Under LeNet at 279 the 1, 4, 8 and 15 scoring-sibling estimates were 0.771, 0.884, 0.917 and 0.935 AUROC. Averaging over splits reduces variability. It creates no new independent parents.

### Upper endpoint

Write $q=m/K$. Since $E[q_i-q_j\mid Z_i,Z_j]=p_i-p_j$, convexity gives $T_*\le E|q_i-q_j|$. This optimistic quantity includes sampling noise and requires no fitted risk model. It differs from the [earlier 16-sibling AUROC](../mnist_continuations/README.md#how-reliable-is-a-small-cloning-panel), which ranked **original** outcomes on each parent. The earlier 0.922 value and the present 0.935 lower estimate at 279 use different finite evaluation samples. Their ordering cannot establish that fewer continuations are better.

### Estimation and uncertainty

Use the mean kernel over all distinct ordered parent pairs, with $D$ estimated by the kernel $q_i(1-q_j)+q_j(1-q_i)$. In a histogram of error counts, subtract each self-pair once, retaining different parents with equal counts. A diagonal entry of the split kernel can be negative. For Hal and RMS, evaluate the logged prefix score on the same independent sibling fractions. Compute the AUROC ratio **within each digit** before macro-averaging all ten. For gain, average $50T$ to report percentage points.

The inequalities concern population quantities. The plug-in estimates have sampling error and finite-sample ratio bias. Neither the gap between the endpoints nor a pair of estimated endpoints is a confidence interval. Each displayed interval is a pointwise percentile interval for **one** endpoint, conditional on the seed-33 model, from 5,000 draws of whole parents within digit (seed 941016). Indices are shared across checkpoints, judges and scores. No simultaneous onset, sharp bound, exact population coverage, causal mechanism or human judgment is claimed. In particular, checkpoint 115 is a covariance reference. Three measurements cannot locate a sudden transition there.

[Estimates and intervals](ceiling.csv) · [Per-digit denominators](ceiling_digits.csv) · [Manifest](ceiling.json) · [Implementation](../../scripts/final_checks/ceiling.py) · [Exact toy checks](../../tests/test_final_checks.py)

```powershell
. .\env.ps1
python -m scripts.final_checks.ceiling smoke
python -m scripts.final_checks.ceiling check
python -m unittest discover -s tests -p test_final_checks.py -v
```
