"""Render predetermined examples and the complete paired airplane outcome panel."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.airplane_review import verified
from scripts.airplane_sample import CFG, OUT, REF, checked, chosen, name, read


def render():
    phase = "confirmation"
    records = verified(phase)
    pixels = checked(phase)
    results = read(OUT / "summary.json")
    score = results["confirmation"]["airplane"]
    by_key = {(r["arm"], r["seed"]): (p, r["visual"]) for r, p in zip(records, pixels) if not r["target"]}
    first = CFG[phase]["start"]
    arms = [REF, chosen()]
    colors = ["#24405d", "#116e65"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    for count, stem in [(8, "first_eight"), (64, "all_airplanes")]:
        height = .93 + count / 8 * 2.58
        fig = plt.figure(figsize=(10.65, height), facecolor="white")
        def label(x, y, text, size=10, color="#162d43", bold=False, align="left"):
            fig.text(x/10.65, 1-y/height, text, size=size, color=color, ha=align, va="center",
                     weight="bold" if bold else "normal")
        title = "First eight matched airplane requests" if count == 8 else "All 64 matched airplane requests"
        label(.12, .22, title, 15, bold=True)
        label(10.43, .22, "CIFAR-10  /  confirmation", 10, "#4d6578", align="right")
        for block in range(count // 8):
            y0 = .49 + block * 2.58
            for j, arm in enumerate(arms):
                y = y0 + .21 + j * 1.08
                label(.12, y+.36, "Original" if j == 0 else "Continued", 11, colors[j], True)
                label(.12, y+.63, f"{45+arm[0]//1000}k   CFG {arm[1]:g}", 9.2, colors[j])
                for i in range(8):
                    seed = first + block * 8 + i
                    x = 1.74 + i * 1.09
                    image, _ = by_key[name(arm), seed]
                    if j == 0:
                        label(x+.51, y0, str(seed), 9.5, "#445a6d", align="center")
                    ax = fig.add_axes([x/10.65, 1-(y+1.02)/height, 1.02/10.65, 1.02/height])
                    ax.imshow(image, interpolation="nearest")
                    ax.set_axis_off()
        label(.12, height-.23,
              f"Across all 64 pairs, one masked AI reader recorded {score['gains']} gains, "
              f"{score['losses']} losses and {score['ties']} unchanged outcomes.", 10, "#405365")
        fig.savefig(OUT / f"{stem}.png", dpi=145, facecolor="white")
        if count == 8:
            fig.savefig(OUT / f"{stem}.pdf", metadata={"Title": title})
        plt.close(fig)


if __name__ == "__main__":
    render()
