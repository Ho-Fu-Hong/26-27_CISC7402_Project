"""Render a report figure from the tracked tables without rerunning the sampler."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

OUT = Path(__file__).resolve().parents[1] / "results/mnist_reproduction/fresh"
PALETTE = {"A": "#006d77", "B": "#bb571e", "C": "#5844a0", "combined": "#172c42"}


def read(stem):
    return json.loads((OUT / f"{stem}.json").read_text(encoding="utf-8"))


def dot(ax, estimate, ci, y, color, marker="o"):
    ax.hlines(y, *ci, color=color, lw=2.2)
    ax.plot(estimate, y, marker=marker, markersize=7.3, color=color,
            markeredgecolor="white", markeredgewidth=0.8)


def main():
    hal, policy, condition = read("hal"), read("selection"), read("condition")
    with (OUT / "hal_grid.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    ink = PALETTE["combined"]
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": "#a8b7c5", "text.color": ink,
                         "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink,
                         "ytick.major.size": 0, "xtick.major.size": 3, "svg.fonttype": "none",
                         "svg.hashsalt": "mnist-fresh-33"})
    fig, (curve, effect, signs) = plt.subplots(1, 3, figsize=(13.8, 4.7),
                                              gridspec_kw={"width_ratios": [1.28, 1, 1]})
    fig.subplots_adjust(left=0.054, right=0.982, bottom=0.235, top=0.805, wspace=0.27)
    for ax, title, subtitle in [
        (curve, "A   Hal over denoising", "Dots mark the first qualifying grid step"),
        (effect, "B   Two-candidate selection", "Risk reduction with paired 95% intervals"),
        (signs, "C   Condition strength", "Step 201 with pointwise 95% intervals"),
    ]:
        ax.text(0, 1.19, title, transform=ax.transAxes, fontsize=13, weight="bold")
        ax.text(0, 1.075, subtitle, transform=ax.transAxes, fontsize=10, color="#465c72")
        ax.grid(axis="y" if ax is curve else "x", color="#e4ebf1", zorder=0)
        ax.set_axisbelow(True)
    curve.axhline(0.5, color="#657890", ls="--", lw=1.2)
    for name, stats in hal.items():
        series = {int(row["reverse_step"]): float(row["auc"]) for row in rows if row["cohort"] == name}
        onset = stats["onset"]
        curve.plot(list(series), list(series.values()), color=PALETTE[name], lw=1.8,
                   label=f"{name} ({onset or 'none'})")
        if onset is not None:
            curve.scatter(onset, series[onset], color=PALETTE[name], zorder=3, s=62,
                          edgecolors="white", linewidths=1)
    curve.set(xlim=(0, 500), xticks=[0, 100, 201, 300, 400, 500],
              xlabel="Denoising step", ylabel="Within-digit macro AUROC")
    curve.margins(y=0.16)
    curve.legend(loc="lower center", bbox_to_anchor=(0.5, -0.42), ncol=3,
                 fontsize=10, columnspacing=1.4, frameon=False)

    effect.axvline(0, color="#657890", ls="--", lw=1.2)
    for i, (name, color) in enumerate(PALETTE.items()):
        s = policy[name]
        y = 3 - i
        if name == "combined":
            effect.axhspan(-0.42, 0.42, color="#eff4f8", zorder=-1)
        dot(effect, s["reduction_pp"], s["reduction_pp_95"], y, color)
    effect.set(ylim=(-0.55, 3.55), yticks=[3, 2, 1, 0], yticklabels=["A", "B", "C", "All"],
               xlabel="Random − Hal error rate (pp)")
    effect.xaxis.set_major_locator(MaxNLocator(5))
    effect.margins(x=0.12)
    effect.text(0.5, -0.32, "1,500 pairs  ·  701 conditional calls per output",
                transform=effect.transAxes, ha="center", va="center", fontsize=9)

    signs.axvline(0.5, color="#657890", ls="--", lw=1.2)
    for method, delta, color, marker, label in [
        ("weak_condition", 0.11, "#9d4922", "s", "Original −RMS"),
        ("strong_condition", -0.11, "#006d77", "o", "New +RMS"),
    ]:
        for i, name in enumerate(hal):
            if method in condition[name]:
                s = condition[name][method]
                dot(signs, s["auc_201"], s["pointwise_95"], 2 - i + delta, color, marker)
        signs.plot([], [], marker=marker, color=color, label=label)
    signs.set(yticks=[2, 1, 0], yticklabels=list(hal), ylim=(-0.5, 2.5), xlabel="Within-digit macro AUROC")
    signs.set(xticks=[0.3, 0.4, 0.5, 0.6, 0.7], xlim=(0.275, 0.725))
    signs.legend(loc="lower center", bbox_to_anchor=(0.5, -0.42), ncol=2, fontsize=10,
                 columnspacing=1.3, frameon=False)
    fig.savefig(OUT / "fresh_mnist.png", dpi=180)
    fig.savefig(OUT / "fresh_mnist.pdf", metadata={"CreationDate": None})
    svg = OUT / "fresh_mnist.svg"
    fig.savefig(svg, metadata={"Date": None})
    lines = svg.read_text(encoding="utf-8").splitlines()
    svg.write_text("".join(line.rstrip() + "\n" for line in lines), encoding="utf-8")
    plt.close(fig)


if __name__ == "__main__":
    main()
