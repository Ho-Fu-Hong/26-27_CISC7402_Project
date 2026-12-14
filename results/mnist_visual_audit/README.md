# Can the classifier labels be read visually?

A single AI reviewer read masked digits from the [matched MNIST panel](../mnist_robustness/README.md). Each image received a digit or an abstention. The six pages were fixed at `c688f4b` and the [full ballot](ai.txt) at `e758897`, before running the decoder. The reviewer knew the study design and prior aggregate results. Individual target, stratum, generator and predicted labels were hidden on the pages.

| Group | Target read | Other digit | Unclear | Agrees with LeNet | Agrees with ResNet |
|---|---:|---:|---:|---:|---:|
| Both correct, below or at fragmentation cutoff | 27 | 0 | 3 | 27 | 27 |
| Both correct, flagged for fragmentation | 22 | 1 | 7 | 22 | 22 |
| Only LeNet wrong | 9 | 6 | 15 | 4 | 9 |
| Only ResNet wrong | 3 | 12 | 15 | 3 | 9 |
| Both wrong | 1 | 19 | 10 | 19 | 17 |
| Real validation controls | 30 | 0 | 0 | — | — |

Half of the 60 classifier disagreements yielded no clear reading. For the 30 shared errors, the most frequent outcome was a clear digit other than the target. Under the fragmentation rule, 22 of 30 flagged outputs still conveyed the requested digit. Missing strokes and digit identity answer different questions. The review measured identity only.

The sample deliberately overrepresents rare outcomes. Each generated group uses ten draws per model, with no within-group balancing by requested digit. Different groups can have different digit mixes. The AI response provides a qualitative check. This sample cannot estimate human recognition, population accuracy or which judge is better. No thresholds or policies were adjusted.

[Sheets 1](sheet_1.png) · [2](sheet_2.png) · [3](sheet_3.png) · [4](sheet_4.png) · [5](sheet_5.png) · [6](sheet_6.png) · [Decoded rows](readings.csv) · [Counts](summary.json)

## Replay

To reconstruct the sheets from local matched evaluation archives and MNIST training data, use a separate copy of the study folder with just the [plan](protocol.json). Seed 890001 selects and shuffles the panel. The control indices refer to the original MNIST training collection, restricted to the fixed validation subset. The script refuses to overwrite sheets or decoded rows.

```powershell
. .\env.ps1
python -m scripts.mnist_visual_audit prepare
# After blind review, place one 30-character line per sheet in ai.txt, in row-major order.
# Use the archived ballot for an exact replay of the published counts.
python -m scripts.mnist_visual_audit decode
python -m unittest discover -s tests -p test_visual_audit.py -v
```

The CPU checks use tracked files only. They verify the sheet pixels, all 180 readings and each generated item's group, target and two predictions against the [source table](../mnist_robustness/step201.csv).
