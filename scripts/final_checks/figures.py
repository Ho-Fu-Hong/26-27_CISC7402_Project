"""Render the three supplemental report figures without inference or network access."""
import io

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image

from scripts.audit.figures import BLUE, GREEN, INK, LIGHT, ORANGE, PDF_META, RULE, STYLE
from .cases import choose, display_arrays
from .support import DEST, ROOT, cli, emit, record, require, rows, sha

FOLDER = DEST / "figures"
LOCAL = DEST / "local"
PURPLE = "#714ca0"


def examples():
    data = choose()
    pixels = display_arrays(data)
    fig = plt.figure(figsize=(7.2, 3.55))
    style = dict(ha="center", va="center")
    for row, policy in enumerate(("hal", "rms")):
        y = .526-.382*row
        fig.text(.056, y+.144, policy.upper() if row else "Hal", fontsize=10, weight="bold", **style)
        fig.text(.056, y+.086, "Step "+("279" if row else "281"), color=LIGHT, fontsize=8, **style)
        for i, case in enumerate(data):
            cx = .217 + .219*i
            if row == 0:
                fig.text(cx, .945, case["cell"], fontsize=9.5, weight="bold", **style)
                fig.text(cx, .875, f"{case['population']:,} pairs   /   Target {case['digit']}",
                         color=LIGHT, fontsize=8, **style)
            ax = fig.add_axes([cx-.064, y, .128, .128*7.2/3.55])
            ax.imshow(pixels[i, row], cmap="gray", interpolation="nearest", vmin=0, vmax=255)
            ax.axis("off")
            for offset, judge in [(-.049, "lenet"), (.044, "resnet")]:
                pred = case[policy+"_"+judge]
                label = ("LeNet " if judge == "lenet" else "ResNet ")+str(pred)
                fig.text(cx+offset, y-.047, label, color=GREEN if pred == case["digit"] else ORANGE,
                         fontsize=7.8, weight="medium", **style)
    for x in (.3265, .5455, .7645):
        fig.add_artist(Line2D([x, x], [.08, .97], transform=fig.transFigure, color=RULE, lw=.7))
    fig.add_artist(Line2D([.018, .976], [.414, .414], transform=fig.transFigure, color=RULE, lw=.7))
    fig.text(.5, .027, "Columns use LeNet outcomes. Each policy costs 781 evaluations per retained image.",
             fontsize=7.7, color=LIGHT, **style)
    return fig


def bounds():
    data = rows(DEST / "ceiling.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.12))
    fig.subplots_adjust(left=.078, right=.975, bottom=.18, top=.766, wspace=.25)
    styles = [("hal", "Hal", ORANGE, "o"), ("rms", "RMS", BLUE, "s"),
              ("split15", "Lower estimate (15/1)", GREEN, "D"), ("upper", "Upper estimate (16)", PURPLE, "^")]
    for ax, metric, title in zip(axes, ("auc", "gain_pp"), ("A   Within-digit AUROC", "B   Gain over uniform (pp)")):
        group = [r for r in data if r["judge"] == "lenet" and r["metric"] == metric]
        require([int(x["step"]) for x in group] == [115, 201, 279], "Missing checkpoints.")
        for pos, (field, label, color, marker) in enumerate(styles):
            v = np.array([float(r[field]) for r in group])
            low = np.array([float(r[field+"_lo"]) for r in group])
            high = np.array([float(r[field+"_hi"]) for r in group])
            x = np.arange(3)+(pos-1.5)*.159
            ax.errorbar(x, v, yerr=np.vstack((v-low, high-v)), label=label, color=color, elinewidth=1.2,
                        marker=marker, ms=4.5, markeredgewidth=.7, capsize=2.5, ls="none", zorder=4)
        ax.set_xticks(range(3), [r["step"] for r in group])
        ax.set(xlabel="Reverse step", xlim=(-.48, 2.48))
        ax.set_title(title)
        ax.grid(axis="y", color=RULE, lw=.7)
        ax.axhline(.5 if metric == "auc" else 0, ls="--", color=LIGHT, linewidth=.8)
        ax.axvspan(.5, 1.5, color="#eff4f7", zorder=-1)
    axes[0].set(ylim=(.45, 1.01), yticks=[.5, .6, .7, .8, .9, 1])
    axes[1].set(ylim=(-.55, 8.6), yticks=[0, 2, 4, 6, 8])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, .967),
               ncol=4, fontsize=8.2, columnspacing=1.75)
    return fig


def pooling():
    table = rows(DEST / "pooling.csv")
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 3.95), sharex=True, sharey="row")
    fig.subplots_adjust(left=.105, right=.976, bottom=.152, top=.821, hspace=.22, wspace=.135)
    for col, (term, title) in enumerate((("hal", "A   Hal"), ("rms", "B   Condition RMS"),
                                         ("perturb", "C   Perturbation"))):
        group = [r for r in table if r["method"] == term and r["outcome"] == "wrong"]
        steps = sorted({int(x["step"]) for x in group})
        axes[0, col].set_title(title)
        for r, metric in enumerate(("auc", "rho_negative_confidence")):
            ax = axes[r, col]
            ax.axvline(201, color=LIGHT, lw=.85, ls=":")
            ax.axhline(0 if r else .5, ls=":", color=LIGHT, lw=.65)
            ax.grid(axis="y", color=RULE, lw=.6)
            for suffix, label, color, line, mark in (("within", "Within digit", BLUE, "-", "o"),
                                                     ("pooled", "Pooled", ORANGE, "--", "s")):
                vals = [np.mean([float(x[metric+"_"+suffix]) for x in group if int(x["step"]) == step])
                        for step in steps]
                ax.plot(steps, vals, color=color, ls=line, lw=1.4, label=label)
                ax.plot(201, vals[steps.index(201)], mark, ms=4.3, mec="white", mew=.5, color=color)
            ax.set(xlim=(0, 505), xticks=[1, 201, 350, 500])
    axes[0, 0].set_ylabel("Wrong-digit AUROC")
    axes[1, 0].set_ylabel("Spearman correlation")
    fig.text(.54, .036, "Reverse step", fontsize=8.5, ha="center", color=INK)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, .984),
               ncol=2, fontsize=8.2, columnspacing=2, handlelength=2.8)
    return fig


PLOTS = (examples, bounds, pooling)


def main(action):
    LOCAL.mkdir(exist_ok=True)
    if action == "save":
        FOLDER.mkdir(exist_ok=True)
    files = [DEST / x for x in ("cases.csv", "case_pixels.csv", "ceiling.csv", "pooling.csv")]
    files += [ROOT / "scripts/final_checks/cases.py", ROOT / "scripts/audit/figures.py"]
    info = record(__file__, "python -m scripts.final_checks.figures save", files)
    info.update(smoke="python -m scripts.final_checks.figures smoke", figures={})
    with plt.rc_context(STYLE), PdfPages(LOCAL / ("preview.pdf" if action == "smoke" else "supplement.pdf"),
                                         metadata=PDF_META) as book:
        for n, draw in enumerate(PLOTS, start=6):
            stem = f"{n:02d}_{draw.__name__}"
            fig = draw()
            fig.canvas.draw()
            box = fig.get_tightbbox(fig.canvas.get_renderer())
            require(box.x0 >= 0 and box.y0 >= 0 and box.x1 <= fig.get_figwidth() and box.y1 <= fig.get_figheight(),
                    f"Clipping in {stem}: {box.bounds}")
            book.savefig(fig)
            if action == "smoke":
                fig.savefig(LOCAL / (stem+".png"), dpi=155)
            else:
                fig.savefig(FOLDER / (stem+".pdf"), metadata=PDF_META)
                png = FOLDER / (stem+".png")
                buf = io.BytesIO()
                fig.savefig(buf, format="png", dpi=300)
                if action == "save":
                    with png.open("xb") as f:
                        f.write(buf.getvalue())
                buf.seek(0)
                with Image.open(buf) as actual, Image.open(png) as expected:
                    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
                info["figures"][stem] = sha(png)
            plt.close(fig)
    if action != "smoke":
        emit("figures.json", info, action)
    print("Checked three figure layouts.")


if __name__ == "__main__":
    cli(__doc__, main)
