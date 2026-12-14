"""Create a unified set of plots and captions from the archived numerical evidence."""
import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np

from .common import CONT, MN, OUT, ROOT, emit, manifest, read, require, rows, sha

FIG = OUT / "figures"
GMM = ROOT / "results/gmm_pilot/commitment/curves.csv"
WARN = ROOT / "results/mnist_robustness/estimates.csv"
BRANCH = CONT / "evaluation_summary.json"
COST = MN / "effects.csv"
INK, LIGHT, RULE = "#162d43", "#526578", "#dee6eb"
BLUE, ORANGE, GREEN = "#166699", "#b84915", "#0b776d"
PDF_META = {"CreationDate": None, "ModDate": None, "Creator": "CISC 7402"}
STYLE = {"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9.2,
         "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 7,
         "axes.spines.top": False, "axes.spines.right": False, "axes.labelsize": 8,
         "axes.labelcolor": INK, "axes.edgecolor": LIGHT, "axes.linewidth": .65, "text.color": INK,
         "xtick.color": LIGHT, "ytick.color": LIGHT, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
         "xtick.major.size": 2.5, "ytick.major.size": 2.5, "legend.frameon": False,
         "legend.fontsize": 7.2, "legend.handlelength": 1.5, "legend.columnspacing": 1.3,
         "legend.handletextpad": .5, "legend.borderaxespad": 0, "pdf.fonttype": 42,
         "axes.axisbelow": True, "axes.unicode_minus": True}


def pair(titles, left=.09, gap=.34, h=2.42, bottom=.21):
    fig, axes = plt.subplots(1, 2, figsize=(6.45, h))
    fig.subplots_adjust(left=left, right=.975, top=.825, bottom=bottom, wspace=gap)
    for a, s in zip(axes, titles):
        a.set_title(s)
    return fig, axes


def grid(a, axis="x"):
    a.grid(axis=axis, color=RULE, lw=.55)
    if axis == "x":
        a.spines["left"].set_visible(False)
        a.tick_params(axis="y", length=0)


def key(color, marker, label):
    return Line2D([], [], color=color, marker=marker, lw=1.1, markersize=4, label=label)


def interval(ax, y, x, lo, hi, color, marker):
    ax.hlines(y, lo, hi, color=color, lw=1.35)
    ax.plot(x, y, marker=marker, color=color, markersize=4.8, markeredgecolor="white", markeredgewidth=.45)


def gaussian():
    source = rows(GMM)
    fig, (a, b) = pair(["A   Confidence on learned paths", "B   Persistent mode assignment"], left=.086, gap=.28)
    def curve(ax, arm, field, name, color, mark, ls):
        rec = [r for r in source if r["group"] == arm]
        x = [int(r["reverse_step"]) for r in rec]
        y = [100*int(r[field])/int(r["n"]) for r in rec]
        ax.plot(x, y, label=name, lw=1.55, color=color, ls=ls, zorder=3)
        ax.plot(mark, y[x.index(mark)], "o", color=color, ms=4, zorder=4)
    curve(a, "learned", "seen", "Ever ≥90%", BLUE, 48, "-")
    curve(a, "learned", "persistent", "Persistent", ORANGE, 48, "--")
    curve(b, "learned_outside", "persistent", "Outside gap", BLUE, 60, "-")
    curve(b, "learned_gap", "persistent", "In gap", ORANGE, 60, "--")
    for ax, mark in ((a, 48), (b, 60)):
        grid(ax, "y")
        ax.axvline(mark, ls=":", color=LIGHT, lw=.95)
        ax.set(xlim=(0, 101), ylim=(-2, 103), xlabel="Reverse step", yticks=[0, 25, 50, 75, 100],
               xticks=[0, 25, mark, 75 if mark == 48 else 80, 100])
        ax.legend(loc="upper left", bbox_to_anchor=(.005, 1.01))
    a.set_ylabel("Share of paths (%)")
    return fig


def warning():
    fig, (a, b) = pair(["A   Hal at reverse step 201", "B   Same-state disagreement"], left=.088, gap=.44)
    table = rows(WARN)
    for j, (outcome, color, marker) in enumerate((("wrong", BLUE, "o"), ("second_judge", ORANGE, "s"))):
        items = [r for r in table if r["outcome"] == outcome and r["method"] == "hal"]
        require([r["training_seed"] for r in items] == ["33", "43", "53"], "Unexpected training seeds.")
        for i, r in enumerate(items):
            interval(a, 2-i+.12-.24*j, *[float(r[k]) for k in ("auc_201", "low", "high")], color, marker)
    grid(a)
    a.axvline(.5, color=LIGHT, lw=.9, ls=":")
    a.set(yticks=[2, 1, 0], yticklabels=["33", "43", "53"], ylabel="DDPM seed", ylim=(-.4, 3.05),
          xlim=(.49, .69), xticks=[.5, .55, .6, .65], xlabel="Mean within-digit AUROC")
    a.legend(handles=[key(BLUE, "o", "LeNet-5"), key(ORANGE, "s", "ResNet-18")], ncol=2,
             loc="upper center", bbox_to_anchor=(.5, 1.01))
    grid(b, "y")
    info = read(BRANCH)["lenet"]["checkpoints"]
    x = [r["step"] for r in info]
    y, lo, hi = [100*np.array([r["same"][k] for r in info]) for k in ("value", "low", "high")]
    b.errorbar(x, y, yerr=[y-lo, hi-y], color=GREEN, fmt="o-", capsize=2.5, lw=1.3, ms=4)
    for i, j in zip(x, y):
        b.text(i, j+1.2, f"{j:.2f}%", ha="center", color=GREEN, fontsize=7.5, weight="bold")
    b.set(xlabel="Reverse step", ylabel="Disagreement (%)", xticks=x, xlim=(90, 303),
          yticks=[0, 4, 8, 12, 16], ylim=(0, 18))
    return fig


def selection():
    fig, (a, b) = pair(["A   MNIST at 781 calls", "B   Lower RMS vs uniform"], left=.117, gap=.57)
    table = rows(COST)
    methods = ["rms", "target", "margin", "hal"]
    for j, (judge, color, marker) in enumerate((("lenet", BLUE, "o"), ("resnet", ORANGE, "s"))):
        for i, name in enumerate(methods):
            r, = [r for r in table if r["judge"] == judge and r["model"] == "combined" and r["policy"] == name]
            interval(a, 3-i+.12-.24*j, *[float(r[k]) for k in ("uniform_gain_pp", "uniform_low", "uniform_high")],
                     color, marker)
    grid(a)
    a.set(yticks=[3, 2, 1, 0], yticklabels=["RMS", "Target", "Margin", "Hal"], ylim=(-.48, 4.11),
          xlim=(0, 4), xticks=range(5), xlabel="Gain vs uniform (pp)")
    a.legend(handles=[key(BLUE, "o", "LeNet-5"), key(ORANGE, "s", "ResNet-18")], ncol=2,
             loc="upper center", bbox_to_anchor=(.5, 1.02))
    grid(b)
    data = rows(OUT / "direction.csv")
    for y, judge in zip([2, 1, 0], ("lenet", "masked_AI", "airbench")):
        values = [float(r["low_pp"]) for r in data if r["judge"] == judge and r["panel"] != "MNIST_budget"]
        b.plot(values, [y, y], color="#a8b6c2", lw=1.25)
        for v, c, m in zip(values, [BLUE, ORANGE], ["o", "s"]):
            b.plot(v, y, marker=m, color=c, ms=5, markeredgecolor="white", markeredgewidth=.5)
    b.axvline(0, ymax=.82, color=LIGHT, ls=":", lw=1)
    b.set(yticks=[2, 1, 0], yticklabels=["Digit · LeNet", "RGB · AI", "RGB · CNN"], ylim=(-.4, 3.05),
          xlim=(-5, 4), xticks=[-4, -2, 0, 2, 4], xlabel="Gain vs uniform (pp)")
    b.legend(handles=[key(BLUE, "o", "Step 201"), key(ORANGE, "s", "Step 279")], ncol=2,
             loc="upper center", bbox_to_anchor=(.5, 1.02))
    return fig


def ablation():
    fig, (a, b) = pair(["A   Inputs to the RGB probe", "B   Within-class variation"], left=.171, gap=.48, h=2.8)
    table = rows(OUT / "ablation.csv")
    grid(a)
    names = ["RMS", "Hal", "RMS history", "All signals", "Conditional", "Null", "Difference", "Both branches", "All inputs"]
    a.axvline(90, color=LIGHT, ls=":", lw=.9)
    for i, row in enumerate(table):
        v = int(row["hits"])
        a.hlines(8-i, 90, v, lw=1.2, color="#adc5cc")
        a.plot(v, 8-i, "s" if i == 7 else "o", color=ORANGE if i == 7 else BLUE, ms=4.5)
    a.set(yticks=range(8, -1, -1), yticklabels=names, xticks=range(90, 95),
          xlim=(89.6, 94.4), ylim=(-.55, 8.55), xlabel="AI matches per 100 pools")
    table = rows(OUT / "diversity.csv")
    for j, (scale, color, mark) in enumerate((("rgb", BLUE, "o"), ("coarse", ORANGE, "s"))):
        for y, rule in zip([2, 1, 0], ["high201", "probe", "lowHal201"]):
            item, = [r for r in table if r["panel"] == "probe" and r["scale"] == scale
                     and r["k"] == "4" and r["policy"] == rule]
            v = float(item["relative_pct"])
            pos = y+.12-.24*j
            b.hlines(pos, 0, v, color=color, lw=1.1)
            b.plot(v, pos, marker=mark, color=color, ms=4.5)
    grid(b)
    b.axvline(0, ymax=.85, color=LIGHT, lw=.85)
    b.set(yticks=[2, 1, 0], yticklabels=["High RMS", "Probe", "Low Hal"], ylim=(-.48, 2.9),
          xticks=[-15, -10, -5, 0, 5, 10], xlim=(-15, 12), xlabel="Distance vs uniform (%)")
    b.legend(handles=[key(BLUE, "o", "32 × 32"), key(ORANGE, "s", "8 × 8")], ncol=2,
             loc="upper center", bbox_to_anchor=(.5, 1.02))
    return fig


def sensitivity():
    fig, ax = plt.subplots(figsize=(6.45, 2.12))
    fig.subplots_adjust(left=.295, right=.963, top=.79, bottom=.23)
    table = rows(OUT / "sensitivity.csv")
    grid(ax)
    for i, r in enumerate(table):
        pos = 3-i
        ax.hlines(pos, float(r["joint_low"]), float(r["joint_high"]), color="#a5b3be", lw=1.5)
        ax.hlines(pos, float(r["point_low"]), float(r["point_high"]), color=BLUE, lw=3.8)
        ax.plot(float(r["pp"]), pos, "o", color="white", markeredgecolor=BLUE, ms=4.8)
        ax.hlines(pos-.22, float(r["omission_min"]), float(r["omission_max"]), color=ORANGE, lw=1.6)
    ax.axvline(0, color=INK, ls=":", lw=.9)
    ax.set(xlim=(-10, 10), xticks=[-10, -5, 0, 5, 10], ylim=(-.6, 3.4), yticks=[3, 2, 1, 0],
           yticklabels=["MNIST · low 279", "RGB · low 279", "RGB · high 201", "RGB · probe vs high 201"],
           xlabel="Change in target matches (percentage points)")
    ax.legend(handles=[Line2D([], [], color=c, lw=w, label=k) for c, w, k in
              [(BLUE, 3.8, "Pointwise 95%"), ("#a5b3be", 1.5, "Joint 95%"), (ORANGE, 1.6, "Omit one class")]],
              loc="upper center", bbox_to_anchor=(.5, 1.28), ncol=3)
    return fig


PLOTS = [gaussian, warning, selection, ablation, sensitivity]


def build(action):
    folder = OUT / "local"
    folder.mkdir(exist_ok=True)
    smoke = action == "smoke"
    dest = folder if smoke else FIG
    dest.mkdir(exist_ok=True)
    names = []
    with plt.rc_context(STYLE), PdfPages(folder / ("preview.pdf" if smoke else "figures.pdf"),
                                        metadata=PDF_META) as book:
        for i, draw in enumerate(PLOTS, 1):
            fig = draw()
            name = f"{i:02d}_{draw.__name__}"
            names.append(name)
            fig.canvas.draw()
            extent = fig.get_tightbbox(fig.canvas.get_renderer())
            require(extent.x0 >= 0 and extent.y0 >= 0 and extent.x1 <= fig.get_figwidth()
                    and extent.y1 <= fig.get_figheight(), f"Clipping in {name}: {extent.bounds}")
            fig.savefig(dest / (name+".png"), dpi=155 if smoke else 300)
            if not smoke:
                fig.savefig(dest / (name+".pdf"), metadata=PDF_META)
            book.savefig(fig)
            plt.close(fig)
    if smoke:
        print("Checked all figure boundaries.")
        return
    source = FIG / "captions.tex"
    require(all(source.read_text(encoding="utf-8").count(name+".pdf") == 1 for name in names),
            "Caption paths do not match the generated PDFs.")
    with ZipFile(folder / "report_figures.zip", "w", compression=ZIP_DEFLATED) as pack:
        for name in names:
            for suffix in (".pdf", ".png"):
                pack.write(FIG / (name+suffix), "figures/"+name+suffix)
        pack.write(source, "figures/captions.tex")
    with ZipFile(folder / "report_figures.zip", "r") as pack:
        require(pack.testzip() is None and len(pack.namelist()) == 11, "Invalid figure bundle.")
    info = manifest(__file__, "build", [GMM, WARN, BRANCH, COST, source] + [OUT / (stem+".csv")
                    for stem in ("direction", "ablation", "diversity", "sensitivity")])
    record = dict(**info, smoke="python -m scripts.audit.figures smoke", figures=names,
                  plot_sha256={name: sha(FIG / (name+".png")) for name in names})
    emit("figures.json", record, (OUT / "figures.json").exists())
    print("Verified five PDF/PNG pairs and the caption bundle.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["smoke", "build"])
    build(parser.parse_args().action)
