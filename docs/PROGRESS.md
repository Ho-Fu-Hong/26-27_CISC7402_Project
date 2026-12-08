# Progress

Last updated: 2026-12-08

## Done
- Topic chosen: course direction 3.1.2, "Can a diffusion model recognize its own bad generations?"
- Three papers read in full (Guo et al. 2026, Aithal et al. 2024, Biroli et al. 2024); notes in `reading_notes.md`.
- Two-page proposal drafted in `proposal_2page.tex`; long version kept in `proposal_sec1-3.tex` and `proposal_sec4-5.tex`; citations verified in `references.bib`.
- `AGENTS.md` adapted to this course project; personal project guide at `docs/project_guide.html`.
- Local PDFs in `paper/` confirmed to be the same papers as proposal sections 3.4 and 3.5.
- Scoring criteria of Guo et al. and Aithal et al. mapped to MNIST (see `DECISIONS.md`).
- Environment: project-local `.venv` with pinned `requirements.txt`.
- Code: data split, judge classifiers, class-conditional DDPM with a signal-recording sampler, signals, metrics.
- Smoke test passed end to end (see `results/smoke/README.md`).
- Local work pushed to the team repository on `feature/mnist-pipeline`; PR #1 opened into `main` (closed, superseded by PR #2).
- Branches `master` (team integration branch) and `max-branch` (project owner's personal branch) created from `main`.
- Branch workflow set in `AGENTS.md`: agent work for the project owner is committed on `max-branch`; each finished stage goes to `master` through a PR; `main` stays the GitHub default branch and is left untouched.
- PR #2 merged the initial MNIST pipeline, proposal and project documentation, and smoke-test evidence into `master` at `07ec4d8` on 2026-11-24. The remote `main` remains at `5a12ebd`.
- Rebased ten unpublished `max-branch` commits onto `origin/master` and verified that the resulting tracked files matched the pre-rebase tree.
- Read `origin/branche_astral` at `b214c38` and documented the notebook's conditional DDPM, CFG sweep, and FID/IS input and accumulation issues.
- Reviewed the original scoring methods and alternatives against primary sources. The standalone memo in `docs/mnist_scoring_review.html` recommends retaining the MNIST judge, causal Hal, and a supervised probe baseline with a held-out validation protocol.
- Verified the fixed train and validation split is disjoint and covers the full MNIST training set. Added `--validation-only` to classifier training and verified on CPU with synthetic data that the flag skips test data and test accuracy logging. The default still reports both metrics.
- Computed the MNIST training-split covariance reference on CPU with `python -m scripts.mnist_speciation`. Under the project's 500-step schedule, the pooled reference falls at DDPM `t=385` (114 updates completed before that step). Per-digit covariance diagnostics range from `t=381` to `417`. The run inputs and outputs are in `results/speciation/mnist_train.json`.
- Added `scripts/mnist_validation.py` to sample all ten digits from saved checkpoints, compute within-digit AUC, and save a blind audit sheet and per-step arrays. The AUC chart marks the covariance reference when the schedule matches.
- Verified the validation runner on CPU and CUDA with untrained checkpoints. Verified CUDA lock cleanup and identical denoising trajectories when switching judges under the same CUDA settings. Commands and smoke checks are recorded in `results/smoke/mnist_validation.md`.
- Added optional single-checkpoint stochastic cloning. The runner keeps the parent state at full precision, estimates failure risk with fresh suffix noise, and compares within-digit AUC on the same eligible originals. CPU and CUDA checks are recorded in `results/smoke/mnist_validation.md`.
- Added `scripts/mnist_probe.py` for per-step logistic regression on denoiser features. The runner uses a separately seeded fitting archive, checks checkpoint compatibility, and evaluates probe, signals and cloning on matched validation rows.
- Verified the probe on CPU with untrained checkpoint archives, including 50 fitted models on full-schedule fixtures and a degenerate run that correctly omitted every probe score.
- Added flushed per-epoch LeNet-5 console progress and a read-only training-curve notebook at `notebooks/lenet5_training.ipynb`. Verified the CLI and both notebook charts on synthetic CPU data.
- Checked teammate branch `branch_chen` at `f8e801d`. The proposal run used the same fixed MNIST split and includes training logs, three outcome definitions, within-digit AUC curves, a per-step probe, stochastic cloning, and warning-onset estimates in `results/proposal/`. The LeNet-5 log reports validation accuracy of 0.983. For the wrong-digit outcome, the generated held-out set reports a sustained Hal onset at reverse step 201 and a covariance reference at reverse step 115. The reference is the same schedule position as local DDPM `t=385`.
- Added proposal checkpoint support to `scripts.mnist_validation` with a matching `--proposal-protocol` for the wrapped DDPM. CPU smoke tests verified identical sample arrays for native, proposal, and mixed packaging with the same untrained weights and seeds. The six unit tests passed.
- Implemented and ran the two-dimensional Gaussian mixture pilot on CPU. With a shared 100-step sampler and 5,000 validation samples per method, the analytic-score sampler had 8 gap outcomes (0.16%) and the MLP had 69 (1.38%). MLP Hal AUC was 0.496 at DDPM `t=75`, 0.638 at `t=50`, and 0.853 at `t=25`. The smoke run and all nine unit tests passed. See `results/gmm_pilot/README.md` for figures and recorded settings.
- Repeated the two-dimensional Gaussian mixture protocol with training, validation, and reverse-noise seeds `1`, `1002`, and `1003`. The analytic-score sampler had 10 gap outcomes (0.20%) and the MLP had 59 (1.18%). MLP Hal AUC was 0.529, 0.555, and 0.828 at the same three checkpoints. The gap-rate difference and stronger late Hal ranking recurred. Midpoint AUC varied across runs. Verified both runs against their raw arrays.
- Fixed the sustained Hal warning protocol before running twelve new seeds. A qualifying pair requires the same eleven or more seeds to score above 0.60 AUC at both adjacent ten-step checkpoints. See `results/gmm_pilot/warning_protocol.md`.
- Ran the twelve new Gaussian validation seeds. The first qualifying pair was DDPM `t=40 → 30` with 12/12 seeds and a Bonferroni-adjusted p-value of 0.002197. The preceding pair `t=50 → 40` had 8/12. The MLP had more gap outcomes than the analytic sampler in all twelve runs. Verified the aggregate from the raw arrays and passed all ten unit tests. Results are in `results/gmm_pilot/hal_warning/`.
- Created the seven-slide internal progress briefing in the project owner's ChatGPT Spaces library. It covers team contributions, the two-dimensional Gaussian results, the teammate's MNIST findings, the checkpoint handoff, and the report roadmap.
- Aligned the Gaussian covariance speciation reference with the fixed Hal analysis. The reference was DDPM `t=52` (denoising step 48) and the first qualifying Hal checkpoint was `t=40` (step 60), twelve steps later. The exact noisy mixture had a component posterior above 0.90 for 53.94%, 82.28%, and 95.12% of states at `t=52`, `40`, and `30`. A separate integration verified those fractions. See `results/gmm_pilot/speciation/`.
- Prepared the English midterm presentation draft in ChatGPT Spaces. It has twelve content slides plus a cover, outline, and closing slide. Speaker notes divide the content among three presenters for 4:30 each, leaving 1:30 for transitions within the fifteen-minute limit. The draft includes the teammate's MNIST examples and AUC chart, the Gaussian timing comparison, and the final-report roadmap.
- Revised slide 14 and its speaker notes to present the MNIST replication as the immediate next step. Added open questions about warning times by failure type and Hal-based sample selection at the same compute budget.
- Reviewed the 15-slide Canva PDF export. Flagged a mismatch between the cloning references on slides 5 and 12 and the four methods plotted on slide 12. Checked the Gaussian warning checkpoints and the MNIST wrong-digit counts and warning onset against the experiment records.
- Completed the midterm presentation on November 25. The project owner reported that the instructor found the topic interesting and the team answered all questions raised.
- Fetched GitHub on November 29. PR #2 remains the latest merge to `master`, and there are no open PRs. `branch_chen` remains at `f8e801d`. The November 27 additions to `branche_astral` include CIFAR-10 DDPM training, Airbench96 outcome labels, and AUC curves for three training-free signals and a per-step probe.
- Fetched GitHub on December 7. `master`, `main`, `max-branch`, and `branch_chen` have the same remote tips as on November 29. `branche_astral` advanced to `30f3988` on December 2, adding CIFAR-10 runs at CFG scales 2.5 and 5.5. Remote PR refs still show only #1 and #2. The live PR status check hit the GitHub API rate limit.
- Checked the supplied teammate message about the instructor's suggestion to try a color-image dataset. CIFAR-10 provides ten classes of 32 x 32 color images. The CIFAR-10 experiment loads an Airbench96 checkpoint and labels generated images as wrong-class when the final prediction differs from the requested class. The teammate's classifier audit reports 96.04% accuracy on the real CIFAR-10 test split. The checkpoint's training or download provenance remains unverified.
- Rechecked the remote refs and local checkpoint directory on December 8. The remote tips are unchanged, and the local checkpoint directory contains the seed-33 protocol JSON only. Reviewed the teammate's training budget and warning-onset implementation to plan the MNIST follow-up.
- Scanned all six GitHub branch trees and their reachable history for `.pt` files on December 8. No matching files were found. GitHub returned no Releases and zero Actions artifacts. The experiment records reference checkpoint paths.
- Completed a CUDA smoke reproduction of the teammate's MNIST implementation at `f8e801d`. Trained fresh seed-33 LeNet-5 and base-32 DDPM checkpoints with the fixed MNIST split using the same five epochs and 5,000 DDPM updates. The judge's best validation accuracy was 98.38%. See `results/mnist_reproduction/README.md` for commands, logs, and checkpoint hashes.
- Reproduced the primary MNIST wrong-digit Hal result on the local seed-33 run. The judge flagged 93 of 1,000 held-out samples. Hal first met the same sustained warning rule at step 201 in both runs. The local Hal AUROC at that step was 0.62916, compared with 0.62948 in the original. See `results/mnist_reproduction/seed33/hal_reproduction.png`.

## In progress
- The validation, probe, cloning, and LeNet-5 visualization work remains local on `max-branch`. A validation PR draft is available in `.cache/pr-mnist-validation.md`.
- The local seed-33 reproduction has recorded all 2,000 parent trajectories. The full cloning continuations and original report are in progress. Training curves and the console log are in `results/mnist_reproduction/seed33/`.
- Rechecked branch trees, Releases, Actions artifacts, and the local workspace on November 29. The trained MNIST checkpoints remain unavailable through those sources. The local `checkpoints/proposal/protocol.json` records the seed-33 run from `f8e801d` and matches the loader's 500-step, base-32 schedule.
- The December 7 check found no trained checkpoint files in the remote branch trees or the local `checkpoints/` directory. The workspace contains the proposal LaTeX sources. A final-report draft was not found.
- The CIFAR-10 runs are exploratory. The CFG-4 run has 25 wrong-class outcomes among 500 held-out samples, with five classes eligible for within-class AUC. The run without CFG used a different checkpoint and averaged AUC across ten eligible classes.
- The CFG 2.5, 4, and 5.5 runs record the same DDPM and Airbench96 checkpoints and sampling seed. The held-out wrong-class counts are 67, 25, and 20 out of 500, respectively. The AUC averages cover eight, five, and four eligible classes, respectively. Interpret the wrong-class counts and the AUC curves separately.
- Reviewed complementary directions for MNIST. ResNet-18 can serve as a second judge on matched samples. A small MLP probe can test whether nonlinear predictions improve on the existing logistic probe.
- Learning Unit 1 covers the scoring methods from proposal sections 3.4 and 3.5. The project owner's explanation of Q1 is pending.
- The HTML memo is available locally. ChatGPT Library upload is on hold at the project owner's request.

## Next
- Draft the main report now from the completed 2D Gaussian and teammate MNIST evidence. Keep the warning criteria and schedules specific to each setting. Add a CIFAR-10 appendix only if the different AUC class coverage is documented.
- Prioritize one MNIST wrong-digit follow-up. For the same trained models, obtain and verify the seed-33 `judge.pt` and `ddpm.pt` and evaluate new generation seeds. For independent training, use a new training seed and match the fixed MNIST split, LeNet-5 five-epoch budget, and base-32 DDPM with 5,000 updates and 500 sampling steps. Confirm the smoke test and local runtime before committing the remaining report time.
- Before comparing onset steps, align the checkpoint grid and the sustained warning rule with the teammate's protocol. The local evaluator records every ten DDPM steps. The teammate's onset analysis uses a separate grid and a simultaneous bootstrap band. Report per-digit wrong-digit counts, eligible classes, and within-digit Hal AUC with the new seed and model provenance.
- Before the December 15 submission, record team contributions and AI use. Include any fresh MNIST results only once verified, and describe pending replication as a limitation if it remains incomplete.
- Prepare the later local commits for a separate validation PR. Get approval before pushing or opening it.
- Before any confirmed LeNet-5 training, verify best-validation checkpoint selection on a smoke run. Train with `--validation-only`, monitor epoch metrics in PowerShell, and plot them in the notebook.
- Run a small pilot with fresh generated validation seeds and the verified checkpoints. Start with wrong-digit labels, review the blind audit sheet, and check failure counts and within-digit AUC for the training-free signals. Use only validation samples to assess any confidence cutoff. Compare the curves with the fixed training-covariance reference when the noise schedule matches.
- Start with Q1 on the final-image judge, then give feedback on the remaining answers before the project owner works through the Hal equation and implementation.
- Use the optional cloning check near the covariance reference on generated validation trajectories. Revisit the number of continuations if the estimated ranking is unstable.
- Generate a separate `--split probe-train` archive and run the logistic probe against the validation archive using the frozen validation label rule.
- Reproduce the post-hoc MNIST Hal setting of Aithal et al. as a sanity check.
- Review the Gaussian chart with the project owner. If needed for the theory section, measure per-trajectory commitment times separately from the analytic per-step posterior fraction.
- Consider the small MLP probe comparison once trained MNIST trajectories are available.

## Notes
- The seed-33 reproduction checkpoints are local. The MNIST covariance reference describes the data and schedule. MNIST smoke-test outputs verify that the pipeline runs.
- `project_hub.html` is the old handbook and is no longer updated.
