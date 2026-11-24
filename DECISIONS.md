# Decisions

## 2026-10-24 — Proposal design
- "Bad" is defined by concrete, automatically checkable failure types first; reward scores are secondary.
- Training-free internal signals are the main subject; a supervised probe on the same states is the upper bound.
- Empirical study plus a toy theory component (Gaussian mixture commitment time vs. speciation time).
- Settings: 2D Gaussian mixture (theory) -> class-conditional DDPM on MNIST (core) -> Stable Diffusion 1.5 (extension).
- Signals: x0-hat variance, condition strength, perturbation sensitivity.
- Evaluation: predictability curve (AUC and Spearman against t) computed within each condition; top-1-of-N selection against compute, next to the oracle best-of-N.
- Only papers actually read are cited.

## 2026-11-18 — Applying the scoring criteria of Guo et al. (2026) and Aithal et al. (2024) to MNIST
- Final-quality target: the judge classifier's probability of the requested class, p(c | x), plus a bad label
  (wrong class or p(c | x) below a threshold chosen on validation). The text-image evaluators of Guo et al.
  need natural-language prompts and are not used on MNIST.
- Hal(x) of Aithal et al.: main results use a causal window that ends at step t and sweep all t; the paper's
  post-hoc MNIST setting (re-noise the final sample, steps 150 -> 100 of 500) is reproduced as a sanity check.
- Probe: per-step logistic regression and a small MLP on the denoiser's bottleneck features, evaluated with
  within-class Spearman as in Guo et al. The text-alignment loss of Guo et al. does not apply (no text).
- Environment: project-local `.venv`, pinned `requirements.txt`, local git repository without a remote.
