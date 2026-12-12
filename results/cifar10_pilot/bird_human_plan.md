# Bird recognition before the report deadline

**Approved on 2026-12-12 (Macau), with AI review first.** Run a separate [AI validation](quality_protocol_bird_ai_first.json) before collecting human exports. The original [human settings](quality_protocol_bird_human_confirm.json) remain frozen. The additional run cannot select a model, replace either reviewer, open the confirmation gate, or consume the confirmation seeds. No training, downloads or new packages are needed.

## Decision and evidence

Ask whether two people more often identify a bird with the frozen NVIDIA pipeline than with the frozen local pipeline on matched fresh seeds. Both the weights and sampler differ. Equal seeds pair the draws within a class, without equating reverse trajectories or compute. Limit claims to bird recognition by these reviewers. They may know the target and one has previewed the validation packet. Hide pipeline identity and avoid claiming full class blindness.

| Use of time | Evidence available on December 12 | Decision |
| --- | --- | --- |
| Continue local EMA or adapt the NVIDIA weights | Fourfold bird weighting for 4k or 10k updates gave **5/12 each vs 6/12** by one visual AI. The 10k run took 614.78 s. A further short run tests a new adaptation and requires new independent labels. No validated NVIDIA training path here. | Skip this round. |
| Use the already downloaded NVIDIA conditional VP | One visual AI gave **5 to 11/12** and **4 to 7/10** bird matches. The second batch gained five and lost two bird matches. The three-class result **24 to 26/30** missed the required net three. | Primary, with human validation first. No new checkpoint search or multi-class claim. |
| More sampler tuning | The limited-interval recheck gained seven and lost zero on old seeds. On fresh seeds it gained two and lost one, **24 to 25/32**, below net four. Both got **32/32** Airbench matches. Longer sampling and constant guidance tied, and selecting by Hal missed its gate. | Keep standard stochastic EDM. |
| Reserve compute for MNIST | The same seed protocol produced step 201 twice. That does not establish stability to new generation noise. | Sole fallback, test fresh trajectories with fixed weights. |

Evidence is in the [pilot record](README.md), local `quality_improvement/{bird_focus,edm_reference,edm_bird_interval_recheck,edm_bird_interval_confirm}` summaries, source `run.json` files and blind keys, and the [MNIST reproduction](../mnist_reproduction/README.md). Never pool the earlier AI batches with new human ratings.

## Fixed arms and data

- Local control `quality_improvement/models/plus15000/ddpm.pt` under this pilot, base 64, seed 0 for 20k updates then seed 1 for 15k, EMA, stochastic DDPM 500, CFG 5.5, reverse noise 1.0, original update. No extra updates. The archived Hal values stay out of selection.
- Candidate `checkpoints/edm_reference/edm-cifar10-32x32-cond-vp.pkl`, NVIDIA DDPM++ VP EMA, pinned EDM revision `008a4e53`, 40 stochastic steps, churn 3 over sigma 0.05 to 50, noise 1, no extra CFG. No unconditional model.
- Secondary judge `checkpoints/cifar10_airbench96_upstream_seed0.pt`, original RGB PNG, six-view inference. Full SHA-256 values for all three files are in the settings. Recheck against disk before running.
- Keep [the fixed split](../../data/splits/cifar10_split.json). Local DDPM used all 50,000 official train images. Airbench used train indices [0,45000) and validation [45000,50000). No use of the official test set. Generated cohorts are separate from these real-data splits.

## Decisions in order

| Cohort | Paired seeds, bird only | Advance only if all conditions hold |
| --- | --- | --- |
| Human validation, existing packet `9024f8065564b56b` | 773000–773019, 40 PNGs | By Dec 13 at 18:00, both exports valid, candidate at least 12/20 joint successes, net at least +3, neither individual net negative. |
| Technical smoke, only after validation passes | 800000–800007, 16 PNGs | Pass the technical checks below. Never use these images for quality selection. |
| One frozen human confirmation | 801000–801031, 64 PNGs | By Dec 14 at 18:00, both exports valid, candidate at least 20/32 joint successes, net at least +4, neither individual net negative. |

These floors ask for roughly three in five images recognized jointly and a paired gain of at least 12.5 percentage points, with a check against opposing individual trends. They are workload and practical effect decisions, without a statistical power claim. A failed or missing validation stops CIFAR generation. Freeze both arms and the config hash before smoke. A failed confirmation ends the comparison without retuning, extra seeds or changing the outcome. Missing exports mean incomplete human evidence. Finish the main report independently, freeze all experiments Dec 14 at 18:00 and reserve the remaining time for the Dec 15 23:59 submission.

### Blind scoring contract

1. Give reviewers only the same shuffled offline `mixed/review.html`. Keep the key, prior AI labels, model scores, seed order and arm results private. Do not discuss scores between rounds. Independently choose one of ten classes only when clear, otherwise `Unrecognizable`. Freeze A and B JSON hashes before joining. Require two distinct roles, matching packet ID, every ID exactly once, valid labels, two different arms and one image per arm for every seed. Keep every output including duplicates, disagreements and unclear images. Reject invalid exports for correction without replacing images.
2. For every image define `Y = 1` only when **A and B both say bird**. All other complete responses score zero for this endpoint. Separately report other classes, unclear, disagreement, exact agreement, both bird, and each individual's results. A disagreement does not establish a wrong class.
3. Within each seed use (local, NVIDIA). Report counts `00, 01, 10, 11`, gains `G = 01`, losses `L = 10`, unchanged `00 + 11`, net `G - L`, and paired rate difference `(G - L)/N`. Repeat for each reviewer. Check that net equals the difference of arm totals and all four cells sum to N. On confirmation only, add a descriptive two-sided exact McNemar p-value from a fair binomial on G+L discordant pairs, with p=1 for no discordance. No statistical selection.
4. Join Airbench by packet and blind image ID after human freeze. Report each top-1 class and confidence, per-arm bird hits and mean top-1 confidence, and hits without joint human recognition. Top-1 confidence need not be the bird probability. No threshold, ranking, filtering, tie-breaking or replacement of a missing reviewer. Keep existing AI labels separate. No new AI review is required.
5. No CIFAR Hal claim here. For any later exploratory Hal study require at least 10 agreed bird and 10 jointly unrecognizable examples **within each fixed pipeline and bird cohort** before computing that endpoint. Exclude disagreements and named other classes for that separate analysis. For wrong-class Hal require at least 10 agreed bird and 10 agreed same non-bird labels instead. These are minimum support checks, not precision guarantees. Lock a causal window and checkpoint on separate validation trajectories per sampler before fresh confirmation. Never transfer DDPM steps to EDM or pool arms. This packet has no matching EDM Hal archive.

## Local runbook for human review

Use PowerShell at the project root. Keep a command transcript, Git revision, protocol hash, checkpoints, ordered seeds, timings, peak memory, output sizes, PNGs, blind keys, frozen reviews, sidecars and paired tables under the respective `results/` run folders. Never overwrite an existing packet. The proposed JSON is input to the samplers. They do **not** enforce the human gates. Record the validation decision before running the next block.

```powershell
. .\env.ps1
$ErrorActionPreference = 'Stop'
$pilot = 'results/cifar10_pilot'
$protocol = 'quality_protocol_bird_human_confirm.json'
$config = Get-Content "$pilot/$protocol" -Raw | ConvertFrom-Json
$old = "$pilot/$($config.human_validation.packet)"
$new = "$pilot/$($config.work_dir)"
Get-FileHash "$pilot/$protocol"
# Only after both exports are frozen in the old mixed folder
python -m results.cifar10_pilot.bird_review compare --human "$old/cifar10-review-A.json" "$old/cifar10-review-B.json"
if ($LASTEXITCODE) { throw 'Check human exports.' }
```

The updated `compare` reports changes per reviewer and under `both_clear_bird` for joint success. The following independent CPU calculation uses the raw exports in either mixed directory. Save its output with the decision. Run it on the old packet first, then on the new packet only after both new exports are frozen.

```powershell
$score = @'
import sys
from collections import Counter
from pathlib import Path
from results.cifar10_pilot.blind_hal import read_json, read_human_reviews
from results.cifar10_pilot.airbench_predict import load_packet
folder = Path(sys.argv[1])
packet, ids, _ = load_packet(folder)
key = read_json(folder / "private_key.json")
seeds = read_json(folder / "run.json")["paired_seeds"]
assert key["packet_id"] == packet and sorted(ids) == sorted(r["id"] for r in key["rows"])
assert seeds == list(range(int(sys.argv[2]), int(sys.argv[2]) + int(sys.argv[3])))
reviews = read_human_reviews([folder / f"cifar10-review-{r}.json" for r in "AB"], key)
arms = ("local_cfg55", "edm_cond_vp")
index = {(r["seed"], r["arm"]): r["id"] for r in key["rows"] if r["requested"] == "bird"}
assert len(index) == len(ids) == 2 * len(seeds)
for roles in ("AB", "A", "B"):
    def success(seed, arm):
        return int(all(reviews[r][index[seed, arm]] == "bird" for r in roles))
    cells = Counter(tuple(success(s, a) for a in arms) for s in seeds)
    g, l, both = cells[0,1], cells[1,0], cells[1,1]
    print(roles, dict(cells), "local", l+both, "candidate", g+both,
          "gains", g, "losses", l, "net", g-l, "delta", (g-l)/len(seeds))
'@
python -c $score $old 773000 20
if ($LASTEXITCODE) { throw 'Invalid paired validation.' }
```

**Stop here until the human validation gate passes.** Recheck all planned seeds against other local runs and reserved protocols. Use the cached `30f3988` source and matching pilot runners as in the [original paired review](README.md#bird-only-paired-human-review). The legacy phase named `validation` writes both source arms in the layout expected by `bird_review.prepare`. In the **human confirmation directory only**, it is the single held-out confirmation, never a selection batch. The `bird_review` CLI now accepts a protocol override but requires an AI export for `compare`. Use the independent calculation above for human-only packets.

```powershell
$env:CISC7402_CIFAR_PILOT_ROOT = (Get-Location).Path
$pack = @'
import sys
from results.cifar10_pilot import bird_review as b
b.PROTOCOL = sys.argv[1]
p = b.read_json(b.PILOT / b.PROTOCOL)
b.prepare(b.PILOT / p["work_dir"], p, sys.argv[2] == "smoke")
'@
function New-PairedBirdPacket([ValidateSet('smoke','validation')] [string]$Phase) {
    if (Test-Path results/GPU.lock) { throw 'GPU busy.' }
    python -u -m results.cifar10_pilot.sample_edm_reference $Phase --protocol $protocol
    if ($LASTEXITCODE) { throw 'EDM failed.' }
    Push-Location .cache/cifar10-30f3988
    try {
        python -u -m sample_quality $Phase --protocol $protocol --variant local_cfg55
        if ($LASTEXITCODE) { throw 'DDPM failed.' }
    } finally { Pop-Location }
    python -c $pack $protocol $Phase
    if ($LASTEXITCODE) { throw 'Packaging failed.' }
}
New-PairedBirdPacket smoke
```

Check smoke before the next command. Confirm exact source PNG bytes in the shuffled packet, matching seed/class keys, finite arrays, unchanged local pixels with Hal on/off, 16 complete anonymous entries, export validation, lock release and resource limits. Exercise Airbench on `$new/mixed_smoke` with the scoring command below. Exclude smoke scores from decisions. Keep smoke and confirmation separate.

```powershell
# Only after the smoke checks pass
New-PairedBirdPacket validation
# Check all 64 PNGs and keys before releasing only the new mixed HTML.
# After both independent exports are saved and frozen
python -c $score "$new/mixed" 801000 32
if ($LASTEXITCODE) { throw 'Invalid paired confirmation.' }
python -m results.cifar10_pilot.airbench_predict "$new/mixed" --checkpoint checkpoints/cifar10_airbench96_upstream_seed0.pt --source upstream-local
if ($LASTEXITCODE) { throw 'Airbench scoring failed.' }
```

### Resource limits and fallback

- **Estimates for the 8 GB laptop.** The archived 20-image runs recorded 14.22 s locally and 18.27 s for EDM. The validation source and mixed directories together occupy under 1 MiB. Budget 10 minutes GPU wall time including starts and checks, 100 MiB added disk, and 10–20 minutes per person per packet plus coordination. Reserve an hour for packaging and analysis. No new weights. Review latency is the main constraint.
- Run one process at a time under the runners' exclusive `results/GPU.lock`. Stop on an existing lock. Verify release after each run. Use inference only, one generator at a time, generation batch 8. Airbench runs separately in its existing chunks of up to 32. Record elapsed wall time and folder byte deltas with PowerShell. Measure peak allocated and reserved MiB inside each locked GPU stage with PyTorch counters, or sample device use with `nvidia-smi` during the locked run and label that a sampled peak. Check free VRAM before scaling. For each generator project four full batches from the eight-image smoke time, conservatively including repeated initialization and the local repeat. For Airbench allow four times the 16-image smoke and check the 32-image batch separately if headroom is tight.
- Require at least 1 GiB device headroom, projected GPU time at most 10 minutes and projected disk at most 100 MiB. On memory pressure only, reduce generation and smoke batch to 4 in a recorded technical revision, use a fresh output directory, retest before confirmation and keep formal seeds fixed. Scale per-batch projections accordingly. Stop on persistent failure, provenance mismatch, invalid pixels or budget overrun. Never inspect quality to decide a rerun.
- **Fallback if validation fails or is missing by Dec 13 at 18:00, or smoke blocks confirmation.** Only if the report has time remaining, use the [seed-33 DDPM and LeNet-5](../mnist_reproduction/README.md) with zero updates and one new stochastic 500-step run. Verify both hashes, use the fixed MNIST split and `f8e801d` sampling and reporting routines. Use a dedicated inference wrapper after approval. Avoid the training entry point. Reserve smoke seeds 810000–810019 and formal seeds 811000–811999, digit = zero-based index modulo 10. Save the seed configuration under `results/mnist_reproduction/` before execution. Keep all 1,000 parents solely for evaluation. Measure smoke time and disk before admitting the run under an estimated 30-minute and 1 GiB cap. Use batch 20 and the shared GPU lock.
- For MNIST record wrong-digit counts per digit, eligible digits, macro within-digit Hal AUROC at step 201 and earliest sustained onset or no detection. Use the original 10-estimate causal window, first and last included in the rounded 21-point grid from 1 to 500, 500 bootstrap replicates, and two consecutive simultaneous 95% lower bounds above 0.5. Use only digits with both outcomes and flag sparse counts. No new probe, cloning, training, or onset tuning. This checks sampling sensitivity with fixed weights. A late or failed bird confirmation goes directly to report writing.
