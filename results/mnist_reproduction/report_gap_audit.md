# Main study audit for the December report

December 12, 2026. Evidence review only. No new model runs or outcome-dependent tuning. Sources include the local 15-slide presentation and speaker notes (especially slides 10–14), the [two-page proposal](../../proposal_2page.tex), the [longer methods draft](../../proposal_sec4-5.tex), the course guidelines §§2–3 and 5–7, and the results below.

## The three promises on slide 14

| Question | Evidence now | Remaining work |
| --- | --- | --- |
| Can we repeat the warning on new seeds? | The [seed-33 reproduction](README.md) and both checkpoints are in the integration branch at `8ac0b7a`. Two executions used the same generation seed schedule. | Evaluate disjoint new generation seeds with both networks frozen. Separate this from sensitivity to retraining, which would require independent training seeds. |
| Which method warns first for each outcome? | All three outcomes and five comparisons are in the table below. | Report instability, paired differences and the cloning subset. No need to train the three-outcome pipeline again for this table. |
| Does Hal improve selection at equal compute? | The local parent archives contain per-step signals, seed IDs, final labels and images. The current AUC curves rank risks but do not measure policy outcomes. | Compare Hal and random retention on identical within-digit pools using matched denoiser evaluation budgets. Report failure counts and paired uncertainty. |

## Evidence that can go directly into the report

Each cell shows the original run at `f8e801d` followed by the local seed-33 reproduction. Values are first qualifying reverse steps, with larger steps closer to the completed image. A dash means the prespecified direction never met the rule. Counts are held-out positives out of 1,000. Sources are the original `results/proposal/{counts,onsets}.csv` and local [counts](seed33/counts.csv) and [onsets](seed33/onsets.csv).

| Outcome | Positives | Hal | Weak condition | Perturbation | Logistic probe | Cloning subset |
| --- | --- | --- | --- | --- | --- | --- |
| Wrong digit | 96 / 93 | 201 / 201 | – / – | 275 / 275 | 425 / 425 | 50 / 100 |
| Classifier reject | 174 / 186 | 201 / 201 | – / – | 275 / – | 201 / 176 | 100 / 50 |
| Fragmented stroke | 85 / 88 | 325 / 325 | 26 / 26 | 300 / 300 | 76 / 76 | 100 / 100 |

- Wrong digit means disagreement with LeNet-5. Rejection includes wrong digits and low target confidence. Fragmentation requires a correct prediction with unusually many foreground pixels outside the largest eight-connected component. The outcomes overlap. Avoid adding the counts. The early fragmentation results challenge the expectation that detail failures are always late. Audit this proxy before generalizing it to human-visible defects.
- At step 201, wrong-digit Hal versus the probe has a paired AUROC difference of +0.1126 locally (pointwise 95% interval +0.0350 to +0.1898) and +0.0621 in the original (−0.0122 to +0.1436). This does not support uniform superiority. Hal itself falls from 0.6292 at step 201 to 0.4983 at step 500 locally. See [paired AUC](seed33/paired_auc.csv) and [intervals](seed33/intervals.csv). The onset rule uses a simultaneous band within each method and outcome and two adjacent qualifying grid points. Pointwise intervals serve a different purpose.
- Cloning uses eight continuations per parent on 400 sampled parents and eleven checkpoints. On the local matched subset at step 100, nine digits had both outcomes. Cloning AUROC was 0.6280 versus Hal 0.4768. Compare on these same parents and steps. A finite clone fraction is a noisy risk estimate, not a guaranteed empirical upper bound.
- The prespecified risk score negates condition strength. Wrong-digit AUROC at step 201 is 0.3242 in the original and 0.3248 locally. A reversed association is plausible. Preserve the original sign in the report. Any proposed alternative must be validated separately and frozen before fresh evaluation.
- A separate **seed-0** study at `f8e801d` already tested class competition on intermediate previews. At 60% progress, target error minus best-rival error scored 0.7282 AUROC and an external preview judge scored 0.9786 on 500 held-out trajectories with 35 wrong digits. The same external judge also defined final failure. Keep these results separate from the seed-33 cohort. The mirrored branch contains the same results, not another replication. See `results/mnist/self_recognition/test/{run.json,auc.csv}`.

## Recommended combined follow-up

1. Use a separate generated validation set for any design choices. Retain the proposal sampler, causal ten-estimate Hal, fixed real-data split and judge. Use the reserved fresh generation range 811000–811999 for one evaluation only after checking it is unused and freezing the configuration. Keep the original 21-point onset grid and 500 bootstrap replicates. Report the step-201 AUC, exact detected onset or absence, and per-digit support. Step 201 is a prior result to check, not a required outcome.
2. For a minimal selection test use two candidates per digit-specific pool. Compare lower Hal to a uniformly random choice from the same two after both reach step 201. Complete one suffix. Both policies cost 2 × 201 + 299 = 701 conditional denoiser evaluations per returned image in the proposed Hal-only implementation. A single full trajectory costs 500. Completing both to derive the oracle costs 1,000. Distinguish simulated policy cost, actual evaluation cost and elapsed time. Resolve ties independently of labels. Retain both full trajectories for the offline comparison. Report paired gains, losses, net, failure rates and stratified paired uncertainty. A replay of the already inspected archive is exploratory.
3. For the question of what information matters, compare the current clean preview alone with its recent motion on matched seeds. If using the external LeNet preview score, label it explicitly as external. A small independent blind check of correct, wrong and fragmented outputs would test label validity. Leave MLP probes, pooled versus within-digit Spearman and more training runs for time permitting.

## Theory and submission checks

- Slide 10 uses the [exact mixture marginal](../gmm_pilot/README.md) at a given time. It does not measure the first persistent crossing on each learned reverse path. Step 60 is the first qualifying grid checkpoint, confirmed at 70. The earlier pair failed, which does not locate an exact continuous onset. The [Gaussian rule](../gmm_pilot/warning_protocol.md) differs from the MNIST rule. Compare the order of events within each schedule. The pooled MNIST covariance reference at 115 is not proof of individual class commitment in a conditional model.
- No final report source or ICLR style file was located in the checked project tree or team branch snapshots. Prepare the ICLR 2027 main text within nine pages, references separately, and appendix with protocol tables, contributions by role and an explicit account of where and how AI was used. Verify the actual contributor list rather than inferring membership from speaker count. The local Gaussian scripts and evidence are missing from `origin/master` at `8ac0b7a`. Include them in a reviewed handoff before submission. No remote changes were made.

### Recheck the archive

```powershell
git show f8e801d:results/proposal/onsets.csv
git show f8e801d:results/proposal/paired_auc.csv | Select-String '^wrong_digit,all_test,201,x0'
git show f8e801d:results/mnist/self_recognition/test/auc.csv
$original = git show f8e801d:results/proposal/counts.csv | ConvertFrom-Csv
$local = Import-Csv results/mnist_reproduction/seed33/counts.csv
foreach ($table in @($original, $local)) {
    $table | Where-Object split -eq 'test' | Group-Object outcome | ForEach-Object {
        "$($_.Name) $(($_.Group | Measure-Object positive -Sum).Sum) / $(($_.Group | Measure-Object total -Sum).Sum)"
    }
}
Get-Content results/mnist_reproduction/seed33/onsets.csv
Get-Content results/mnist_reproduction/seed33/intervals.csv | Select-String '^wrong_digit,all_test,201,|^wrong_digit,clone_subset,100,'
```
