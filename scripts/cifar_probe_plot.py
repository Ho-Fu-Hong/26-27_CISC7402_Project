"""Draw the two paired AI comparisons without showing images from the human review."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from scripts.cifar_probe_train import OUT, P, read, save, sha
from scripts.cifar_probe_sample import rows


def draw():
    report = read(OUT / "report.json")
    left = [r for r in rows(OUT / "per_class.csv") if r["k"] == "4"]
    right = report["augmentation"]["classes"]
    if list(right) != P["classes"] or [r["target"] for r in left] != P["classes"]:
        raise ValueError("Class order mismatch.")
    panels = [
        ("A    Early selection", "Learned probe vs higher RMS at step 201", left, report["primary"]),
        ("B    Extra training", "51k EMA with flip training vs 45k EMA", list(right.values()), report["augmentation"]),
    ]
    ink, muted, gain, loss = "#14304a", "#486177", "#00796c", "#bc4d23"
    bound = max(2, max(int(r[k]) for _, _, rs, _ in panels for r in rs for k in ("gains", "losses"))) + 1
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "text.color": ink}):
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 6.0))
        fig.subplots_adjust(left=.117, right=.98, top=.71, bottom=.20, wspace=.34)
        fig.text(.025, .935, "CIFAR-10   /   Paired changes in visual recognition", fontsize=17, weight="bold")
        fig.text(.025, .88, "A gain means only the new method matched the requested class. Unchanged outcomes are omitted.",
                 color=muted, fontsize=10)
        for ax, (heading, subtitle, items, total) in zip(axes, panels):
            ax.text(0, 1.20, heading, transform=ax.transAxes, weight="bold", fontsize=13)
            ax.text(0, 1.12, subtitle, transform=ax.transAxes, fontsize=10, color=muted)
            ax.text(0, 1.035, "Losses", transform=ax.transAxes, color=loss, weight="bold")
            ax.text(1, 1.035, "Gains", ha="right", transform=ax.transAxes, color=gain, weight="bold")
            for i, r in enumerate(items):
                for key, sign, color in (("gains", 1, gain), ("losses", -1, loss)):
                    n = int(r[key])
                    ax.barh(i, sign*n, color=color, height=.57, zorder=2)
                    if n:
                        ax.text(sign*(n+.25), i, str(n), ha="center", va="center", fontsize=9, color=color)
            ax.axvline(0, lw=1, color=muted, zorder=3)
            ax.set(yticks=range(10), yticklabels=[x.capitalize() for x in P["classes"]],
                   ylim=(9.6, -.6), xlim=(-bound, bound))
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
            ax.xaxis.set_major_formatter(lambda val, pos: str(abs(int(val))))
            ax.grid(axis="x", color="#dce5ed", lw=.7)
            ax.tick_params(length=0, pad=6, colors=ink, labelsize=9)
            for spine in ax.spines.values():
                spine.set_visible(False)
            lo, hi = total["interval_pp"]
            gains = "gain" if total["gains"] == 1 else "gains"
            losses = "loss" if total["losses"] == 1 else "losses"
            ax.text(.5, -.17, f'{total["gains"]} {gains}   /   {total["losses"]} {losses}   /   net {total["net"]:+d} of {total["n"]}',
                    transform=ax.transAxes, ha="center", weight="bold", fontsize=10)
            ax.text(.5, -.25, f'Change {total["difference_pp"]:+.1f} pp   (95% interval {lo:+.1f} to {hi:+.1f})',
                    transform=ax.transAxes, ha="center", fontsize=9, color=muted)
        fig.text(.025, .018, "One masked AI reader. Resampling units within each class are four-image pools in A and matched seeds in B.",
                 color=muted, fontsize=9)
        for ext in ("pdf", "png"):
            fig.savefig(OUT / f"paired_changes.{ext}", dpi=165,
                        metadata={"CreationDate": None} if ext == "pdf" else {})
        plt.close(fig)
    record = dict(command="python -m scripts.cifar_probe_plot", script_sha256=sha(Path(__file__)),
                  report_sha256=sha(OUT / "report.json"), per_class_sha256=sha(OUT / "per_class.csv"))
    dest = OUT / "plot.json"
    if dest.exists():
        if read(dest) != record:
            raise ValueError("Figure inputs changed.")
    else:
        save(dest, record)


if __name__ == "__main__":
    draw()
