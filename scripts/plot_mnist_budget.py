"""Compare frozen policies from the published validation counts and confirmation estimates."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "results/mnist_equal_budget"
NAMES = {"hal": "Hal", "rms": "Condition RMS", "target": "Target error", "margin": "Rival margin"}
INK, GREEN, RED, MUTED = "#142e47", "#006d77", "#983c61", "#51677b"


def main():
    lock = json.loads((OUT / "selected.json").read_text(encoding="utf-8"))
    with (OUT / "effects.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["model"] == "combined"]
    if len(rows) != 2 * len(NAMES) or {r["cost"] for r in rows} != {"781"}:
        raise ValueError("Expected two endpoints at equal budget.")
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": "#adbdca", "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
                         "ytick.major.size": 0, "xtick.major.size": 3, "axes.axisbelow": True, "pdf.fonttype": 42})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.7, 4.6), sharey=True, gridspec_kw={"width_ratios": (1, 1.58)})
    fig.subplots_adjust(left=0.185, right=0.975, bottom=0.275, top=0.788, wspace=0.15)
    for panel, title, subtitle in [
            (ax, "A   Validation", "LeNet-5 errors out of 1,500 decisions"),
            (bx, "B   Confirmation on fresh seeds", "Error reduction against uniform retention with 95% intervals")]:
        panel.text(0, 1.22, title, transform=panel.transAxes, fontsize=13, weight="bold")
        panel.text(0, 1.09, subtitle, transform=panel.transAxes, fontsize=10, color=MUTED)
        panel.grid(axis="x", color="#e3eaf0")
    bx.axvline(0, ls="--", color="#576e80", lw=1.1)
    ticks = []
    for y, key in enumerate(reversed(NAMES)):
        selected = key == lock["selected"]
        count = lock["wrong"][key]
        step = next(r["decision_step"] for r in rows if r["policy"] == key)
        ticks.append(f"{NAMES[key]}  ({step})")
        if selected:
            for panel in (ax, bx):
                panel.axhspan(y - 0.43, y + 0.43, color="#e0f2ef", zorder=-2)
        ax.barh(y, count, height=0.42, color=GREEN if selected else "#91a4b6")
        ax.text(count + 3, y, str(count), va="center", color=INK, weight="bold" if selected else "normal")
        for label, judge, offset, color, marker in [
                ("LeNet-5", "lenet", 0.115, GREEN, "o"), ("ResNet-18", "resnet", -0.115, RED, "D")]:
            r = next(r for r in rows if r["policy"] == key and r["judge"] == judge)
            pos = y + offset
            center, low, high = [float(r["uniform_" + k]) for k in ("gain_pp", "low", "high")]
            bx.hlines(pos, low, high, color=color, lw=2)
            bx.scatter(center, pos, color=color, marker=marker, s=50, edgecolor="white", linewidth=0.85,
                       label=label if y == 0 else None, zorder=3)
    ax.set(yticks=np.arange(len(ticks)), yticklabels=ticks, xlabel="Wrong digits", ylim=(-0.53, len(ticks) - 0.47))
    ax.set_xlim(0, 1.23 * max(lock["wrong"].values()))
    bx.set_xlabel("Error reduction (percentage points)")
    bx.margins(x=0.07)
    bx.legend(ncol=2, loc="upper center", frameon=False, bbox_to_anchor=(0.5, -0.235), fontsize=10)
    fig.text(0.185, 0.096, "Shading marks the validation choice.", color=GREEN, weight="bold", fontsize=10)
    fig.text(0.185, 0.033, "Parentheses show the decision step. All policies cost 781 denoiser calls. "
             "Intervals keep all three generators together for each seed pair.", color=MUTED, fontsize=9.3)
    fig.savefig(OUT / "comparison.png", dpi=180)
    fig.savefig(OUT / "comparison.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
