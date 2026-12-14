"""Plot the preregistered transfer test and matched classifier audit using only saved results."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from scripts.cifar_rms_train import OUT, read

INK, TEAL, RED, GREY, BLUE = "#172d48", "#006e71", "#a43456", "#50657a", "#3468a1"


def main():
    effects = read(OUT / "pools.json")["results"]
    check = read(OUT / "disagreement.json")["confirmation"]["trained"]
    selected = read(OUT / "selected.json")["secondary"]
    plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": "#a8b9c7", "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": GREY, "ytick.color": INK,
                         "ytick.major.size": 0, "axes.axisbelow": True, "pdf.fonttype": 42})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.1, 6.2))
    fig.subplots_adjust(left=0.075, right=0.975, top=0.818, bottom=0.285, wspace=0.42)
    for panel, title, subtitle in [
            (ax, "A   Does a larger pool help?", "AI match rate minus uniform expectation, percentage points"),
            (bx, "B   Classifier and visual agreement", "Target matches among all 64 generated candidates per class")]:
        panel.text(0, 1.20, title, transform=panel.transAxes, weight="bold", fontsize=13)
        panel.text(0, 1.10, subtitle, transform=panel.transAxes, color=GREY, fontsize=9.7)
    ax.axhline(0, ls="--", lw=1.0, color=GREY)
    ax.grid(axis="y", color="#e4ebf0")
    for name, label, offset, color, marker in [
            ("direct", "Lower RMS at 279", -0.18, TEAL, "o"),
            ("validated", ("Higher" if selected.startswith("high") else "Lower") + " RMS at " + selected[-3:],
             0.0, RED, "D"), ("hal", "Lower Hal at 279", 0.18, BLUE, "^")]:
        if name == "validated" and selected == "low279":
            continue
        values = [row["vs_uniform"] for row in effects if row["policy"] == name]
        means, lo, hi = [np.array([r[k] for r in values]) for k in ("gain_pp", "low", "high")]
        ax.errorbar(np.arange(3) + offset, means, yerr=[means - lo, hi - means], fmt=marker, label=label,
                    ms=7, capsize=4, color=color, lw=1.8, zorder=3)
    ax.set_xticks(range(3), ["2 candidates\n320 returns", "4 candidates\n160 returns", "8 candidates\n80 returns"])
    ax.set_xlim(-0.46, 2.46)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, fontsize=9.4,
              columnspacing=0.85, handletextpad=0.2)
    groups = [r for r in check if r["target"] != "all"]
    y = np.arange(len(groups))
    ai, classifier = [np.array([r[key] / r["n"] for r in groups]) for key in ("visual", "airbench")]
    bx.set_yticks(y, [r["target"].capitalize() for r in groups])
    bx.set_xlim(0, 1.04)
    bx.set_xticks(np.linspace(0, 1, 6))
    bx.invert_yaxis()
    bx.xaxis.set_major_formatter(PercentFormatter(1))
    bx.grid(axis="x", color="#e4ebf0")
    bx.hlines(y, ai, classifier, color="#afc1ce", lw=2.2)
    bx.scatter(ai, y, color=TEAL, marker="o", s=50, label="Masked AI reading", zorder=3)
    bx.scatter(classifier, y, color=RED, marker="D", s=41, label="Airbench96", zorder=3)
    bx.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, fontsize=9.4)
    fig.text(0.075, 0.069, "Whiskers show 95% paired bootstrap intervals. Only the two-candidate lower-RMS rule "
             "at 279 was the primary test.", fontsize=9.8, color=GREY)
    fig.text(0.075, 0.029, "One reviewer, one fitted DDPM and 80 same-class blocks of eight. "
             "Real controls and historical human readings are excluded.", fontsize=9.8, color=GREY)
    fig.savefig(OUT / "cifar_rms.png", dpi=150)
    fig.savefig(OUT / "cifar_rms.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
