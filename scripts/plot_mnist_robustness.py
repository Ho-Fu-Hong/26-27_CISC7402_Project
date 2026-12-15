"""Draw paper figures from the tracked aggregate tables only."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "results/mnist_robustness"
INK = "#142e47"
MUTED = "#4b6072"
JUDGES = {"lenet": ("LeNet-5", "#006d77", "o"), "resnet": ("ResNet-18", "#973f62", "D")}
CURVES = {"hal": ("Hal", "#006d77"), "rms": ("Condition RMS", "#b05c12"),
          "perturb": ("Perturbation", "#8693a1"), "logistic": ("Logistic probe", "#654ba2")}


def table(stem):
    with (OUT / f"{stem}.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def style():
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": "#a8b7c5", "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "ytick.major.size": 0, "xtick.major.size": 3, "axes.axisbelow": True,
                         "axes.titleweight": "bold", "axes.titlepad": 10, "legend.frameon": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "matched-mnist"})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=180)
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def contrasts(ax, row, y, judge, keys):
    name, color, marker = JUDGES[judge]
    y += 0.12 if judge == "lenet" else -0.12
    center, low, high = (float(row[k]) for k in keys)
    ax.hlines(y, low, high, color=color, lw=2)
    ax.plot(center, y, marker=marker, markersize=6.5, color=color, label=name,
            markeredgecolor="white", markeredgewidth=0.7)


def legend(ax, **kw):
    handles, names = ax.get_legend_handles_labels()
    unique = dict(zip(names, handles))
    ax.legend(unique.values(), unique.keys(), **kw)


def comparison(seeds):
    grid = table("grid")
    estimates = table("estimates")
    extra = table("preview_auc")
    fig, axes = plt.subplots(2, len(seeds), figsize=(12, 7.1), sharex="row", sharey="row")
    fig.subplots_adjust(left=0.149, right=0.982, top=0.88, bottom=0.124, hspace=0.56, wspace=0.13)
    methods = [("hal", "Hal"), ("rms", "Condition RMS"), ("perturb", "Perturbation"),
               ("target", "Target error"), ("margin", "Rival margin"), ("logistic", "Logistic probe"),
               ("mlp", "MLP probe"), ("preview", "External preview")]
    fig.text(0.149, 0.96, "A   Within-digit AUROC over denoising", weight="bold", fontsize=13)
    fig.text(0.149, 0.47, "B   Step 201 predictions against two final judges", weight="bold", fontsize=13)
    for i, seed in enumerate(seeds):
        ax, bx = axes[:, i]
        ax.set_title(f"Training seed {seed}", fontsize=11)
        ax.axhline(0.5, color=MUTED, ls=":", lw=1)
        ax.axvline(201, color=MUTED, ls="--", lw=0.8)
        for method, (label, color) in CURVES.items():
            rows = [r for r in grid if r["training_seed"] == seed and r["outcome"] == "wrong" and r["method"] == method]
            x, y = [int(r["step"]) for r in rows], [float(r["auc"]) for r in rows]
            ax.plot(x, y, color=color, lw=2 if method == "hal" else 1.45, label=label)
        ax.set(xlim=(0, 500), xticks=[0, 100, 201, 300, 400, 500], xlabel="Denoising step")
        ax.grid(axis="y", color="#e6ebf0")
        bx.axvline(0.5, color=MUTED, ls=":", lw=1)
        bx.grid(axis="x", color="#e6ebf0")
        for j, (method, _) in enumerate(methods):
            for judge, endpoint in (("lenet", "wrong"), ("resnet", "second_judge")):
                if method in ("target", "margin"):
                    row = next(r for r in extra if r["training_seed"] == seed and r["judge"] == judge
                               and r["method"] == method and r["step"] == "201")
                    key = "auc"
                else:
                    row = next(r for r in estimates if r["training_seed"] == seed and r["outcome"] == endpoint
                               and r["method"] == method)
                    key = "auc_201"
                contrasts(bx, row, len(methods) - 1 - j, judge, (key, "low", "high"))
        bx.set(yticks=np.arange(len(methods)), yticklabels=[label for _, label in reversed(methods)],
               ylim=(-0.6, len(methods) - 0.4), xlabel="Within-digit AUROC")
        bx.margins(x=0.06)
    axes[0, 0].set_ylabel("LeNet-5 wrong-digit AUROC")
    legend(axes[0, -1], ncol=4, loc="lower right", bbox_to_anchor=(1.05, 1.221), columnspacing=1.3, fontsize=9)
    legend(axes[1, -1], ncol=2, loc="lower right", bbox_to_anchor=(1.05, 1.05), columnspacing=1.4)
    fig.text(0.149, 0.021, "Intervals are pointwise 95% paired bootstrap intervals. The external preview uses LeNet-5. "
             "The two probes use separate fitting paths.", color=MUTED, fontsize=9)
    save(fig, "ranking")


def retention(seeds):
    rows, previews = table("policy"), table("preview_policy")
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.3), sharey=True, sharex=True)
    fig.subplots_adjust(left=0.2, right=0.97, bottom=0.26, top=0.785, wspace=0.15)
    fig.text(0.2, 0.914, "Wrong digits avoided by choosing between two candidates", weight="bold", fontsize=13)
    methods = [("hal", 201, "Hal at 201"), ("rms", 201, "Condition RMS at 201"),
               ("margin", 201, "Rival margin at 201"), ("margin", 300, "Rival margin at 300")]
    costs = {}
    for i, seed in enumerate(seeds):
        ax = axes[i]
        ax.set_title(f"Training seed {seed}", fontsize=11)
        ax.axvline(0, color=MUTED, lw=1.1, ls="--")
        ax.grid(axis="x", color="#e6ebf0")
        for j, (method, step, label) in enumerate(methods):
            for judge, endpoint in (("lenet", "wrong"), ("resnet", "second_judge")):
                if method == "margin":
                    r = next(v for v in previews if v["training_seed"] == seed and v["judge"] == judge
                             and int(v["step"]) == step)
                else:
                    r = next(v for v in rows if v["training_seed"] == seed and v["outcome"] == endpoint
                             and v["method"] == method)
                costs[label] = int(r["conditional_calls"]) + int(r.get("null_calls", 0))
                contrasts(ax, r, 3 - j, judge, ("expected_gain_pp", "expected_low", "expected_high"))
        ax.set(ylim=(-0.5, 3.5), yticks=range(4), xlabel="Error reduction (pp)")
        ax.margins(x=0.1)
    axes[0].set_yticklabels([f"{k}  ({costs[k]})" for k in reversed(costs)])
    legend(axes[-1], loc="lower right", bbox_to_anchor=(1.08, 1.17), ncol=2)
    fig.text(0.2, 0.08, "Each row compares a policy with uniform retention at its own cost. Parentheses show denoiser evaluations per returned image.",
             color=MUTED, fontsize=9)
    fig.text(0.2, 0.031, "Positive values indicate fewer errors. Intervals resample whole pairs within digit. Each generator uses the same 1,500 seed pairs.",
             color=MUTED, fontsize=9)
    save(fig, "retention")


if __name__ == "__main__":
    style()
    trained = sorted({row["training_seed"] for row in table("policy")})
    comparison(trained)
    retention(trained)
