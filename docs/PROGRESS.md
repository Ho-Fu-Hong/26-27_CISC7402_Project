# Progress

Last updated: 2026-11-18

## Done
- Topic chosen: course direction 3.1.2, "Can a diffusion model recognize its own bad generations?"
- Three papers read in full (Guo et al. 2026, Aithal et al. 2024, Biroli et al. 2024); notes in `reading_notes.md`.
- Two-page proposal drafted in `proposal_2page.tex`; long version kept in `proposal_sec1-3.tex` and `proposal_sec4-5.tex`; citations verified in `references.bib`.
- `AGENTS.md` adapted to this course project; personal project guide at `docs/project_guide.html`.
- Local PDFs in `paper/` confirmed to be the same papers as proposal sections 3.4 and 3.5.
- Scoring criteria of Guo et al. and Aithal et al. mapped to MNIST (see `DECISIONS.md`).
- Environment: `.venv` with pinned `requirements.txt`; local git repository without a remote.
- Code: data split, judge classifiers, class-conditional DDPM with a signal-recording sampler, signals, metrics.
- Smoke test passed end to end (see `results/smoke/README.md`).
- Local work pushed to the team repository on `feature/mnist-pipeline`; PR #1 opened into `main` (closed, superseded by PR #2).
- Branches `master` (team integration branch) and `max-branch` (project owner's personal branch) created from `main`.
- Branch workflow set in `AGENTS.md`: agent work for the project owner is committed on `max-branch`; each finished stage goes to `master` through a PR; `main` stays the GitHub default branch and is left untouched.
- Work from `feature/mnist-pipeline` moved to `max-branch` (fast-forward, same commits); PR #2 opened from `max-branch` into `master`.

## In progress
- PR #2 (`max-branch` into `master`) waits for the project owner's review and merge.

## Next
- With the project owner's go-ahead: train the judges (LeNet-5, ResNet-18) and the full DDPM.
- Generate trajectories for all ten classes and compute predictability curves.
- Reproduce the post-hoc MNIST Hal setting of Aithal et al. as a sanity check.
- Per-step probes, cloning ceiling, and the Gaussian mixture theory part.

## Notes
- No experimental results yet; smoke-test numbers only show that the pipeline runs.
- `project_hub.html` is the old handbook and is no longer updated.
