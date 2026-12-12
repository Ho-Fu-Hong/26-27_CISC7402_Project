"""Draw conditional disagreement and finite-sibling ranking from published summaries."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter
import numpy as np

from scripts.mnist_continuations import OUT, STEPS
from scripts.mnist_fresh import read

INK, GREEN, RED, BLUE, MUTED = "#142e47", "#006d77", "#983c61", "#365da3", "#51677b"


def main():
    study = read(OUT / "evaluation_summary.json")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": "#adbdca", "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "ytick.major.size": 0, "xtick.major.size": 3, "axes.axisbelow": True, "pdf.fonttype": 42})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.3, 4.7))
    fig.subplots_adjust(left=0.07, right=0.979, top=0.785, bottom=0.307, wspace=0.22)
    for panel, letter, title, subtitle in [
            (ax, "A", "Different outcomes from the same state",
             "Probability that two continuations differ on correctness"),
            (bx, "B", "Predicting the original outcome",
             "Within-digit AUROC for LeNet-5 errors on the original paths")]:
        panel.text(0, 1.26, f"{letter}   {title}", transform=panel.transAxes, fontsize=12, weight="bold")
        panel.text(0, 1.125, subtitle, transform=panel.transAxes, fontsize=9.5, color=MUTED)
        panel.grid(axis="y", color="#e2e9ef")
        panel.set_xticks(STEPS, labels=[f"Step {s}" for s in STEPS])
        panel.set_xlim(STEPS[0] - 23, STEPS[-1] + 23)
    for label, judge, offset, color, marker in [
            ("LeNet-5", "lenet", -3, GREEN, "o"), ("ResNet-18", "resnet", 3, RED, "D")]:
        rows = study[judge]["checkpoints"]
        if [r["step"] for r in rows] != STEPS:
            raise ValueError("Unexpected checkpoint order.")
        values, lo, hi = [np.array([row["same"][key] for row in rows]) for key in ("value", "low", "high")]
        ax.errorbar(np.array(STEPS) + offset, values, yerr=[values - lo, hi - values], color=color, marker=marker,
                    capsize=4, lw=1.7, markersize=6, markeredgewidth=1.2, label=label)
    ax.yaxis.set_major_locator(MultipleLocator(0.03))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_ylim(0, ax.get_ylim()[1] * 1.06)
    bx.axhline(0.5, ls="--", lw=1, color=MUTED)
    for label, key, color, marker in [
            ("Hal", "hal", BLUE, "^"), ("RMS", "rms", RED, "D"), ("16 continuations", "all", GREEN, "o")]:
        values = [row["ranking"][key] for row in study["lenet"]["checkpoints"]]
        bx.plot(STEPS, values, color=color, marker=marker, lw=2, markersize=7,
                markeredgewidth=0.8, markeredgecolor="white", label=label)
    bx.set_ylim(min(0.47, bx.get_ylim()[0]), 1.0)
    for panel in (ax, bx):
        panel.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False,
                     fontsize=9.5, handlelength=1.7, columnspacing=1.5)
    fig.text(0.07, 0.08, "One frozen generator and 2,000 new parents. Bars show 95% intervals from resampling "
             "parents within digit. Rankings are descriptive.", fontsize=9.4, color=MUTED)
    fig.text(0.07, 0.033, "The original completion is excluded from the 16 independent continuations. "
             "Hal and RMS require no continuation samples.", fontsize=9.4, color=MUTED)
    fig.savefig(OUT / "continuations.png", dpi=165)
    fig.savefig(OUT / "continuations.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
