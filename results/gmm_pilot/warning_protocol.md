# Fixed protocol for sustained Hal warning

Set before running the new seeds. The first two training seeds (`0` and `1`) motivated this
check and are excluded. Use training seeds `2` through `13`, with the pilot's derived validation
and reverse-noise seeds (`1004` through `1027` in disjoint pairs). Keep the model, training
budget, 5,000 validation samples per arm, gap region, 100-step sampler, and causal Hal window fixed.

## Decision rule

1. For each MLP run, evaluate Hal AUC at DDPM `t=90,80,...,0` in generation order. This grid
   starts at the first full ten-step Hal window. Use unrounded AUC values.
2. A seed supports a pair of adjacent checkpoints if its AUC is strictly above `0.60` at both.
   The floor corresponds to ranking a randomly chosen gap outcome above a randomly chosen
   non-gap outcome more often than six out of ten, with ties given half credit. A missing AUC
   or an AUC equal to `0.60` does not count toward support.
3. For each pair, run a one-sided exact binomial test against a support probability of `0.5`.
   Apply Bonferroni correction across all nine pairs at family level `0.05`. With twelve seeds,
   the corrected test requires at least eleven successes for a pair.
4. Report the first qualifying pair and its following checkpoint as confirmation. If no pair
   qualifies, report that the rule found no reliable warning on this grid.

The inference is across separately trained MLPs with independently seeded finite validation
sets. The analytic-score sampler remains a generation-quality reference. Report its gap counts
without using it to select the warning step. The grid locates a sustained warning at checkpoint
resolution. It leaves the exact onset between checkpoints unresolved.

[SciPy exact binomial test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html)
· [NIST Bonferroni method](https://www.itl.nist.gov/div898/handbook/prc/section4/prc463.htm)

## Run commands

```powershell
. .\env.ps1
python -m unittest discover -s tests -v
python -m scripts.gmm_pilot --seed 2 --smoke
foreach ($pilotSeed in 2..13) {
    $validationSeed = 1000 + 2 * $pilotSeed
    python -m scripts.gmm_pilot --seed $pilotSeed --output-dir "results/gmm_pilot/warning_runs/validation_seed$validationSeed"
    if ($LASTEXITCODE -ne 0) { throw "Gaussian validation run failed for seed $pilotSeed." }
}
python -m scripts.gmm_warning
```

Individual run summaries and raw arrays stay under `warning_runs/`. The aggregate analysis
records the metric at every fixed checkpoint for each seed, the run commands, and the adjusted
tests in `hal_warning/summary.json`.
