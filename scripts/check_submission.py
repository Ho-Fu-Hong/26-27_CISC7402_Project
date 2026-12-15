"""Check the submission's main comparisons from the bundled tables, using only Python."""
import csv
import json
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]


def rows(relative):
    with (ROOT / relative).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def metadata(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8-sig"))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def onset(folder):
    record, = (r for r in rows(folder + "/onsets.csv")
               if r["outcome"] in ("wrong_digit", "wrong_class") and r["method"] == "x0_window_variance")
    labels = [r for r in rows(folder + "/labels.csv") if r["split"] == "test"]
    check(len(labels) == 1000, folder + " test set")
    errors = sum(int(r[record["outcome"]]) for r in labels)
    timing = record["first_sustained_step"] or record["status"]
    print(f"{folder}: {errors}/{len(labels)} wrong, Hal onset {timing}")
    return errors, timing


def budget():
    base = "results/mnist_equal_budget/"
    check(metadata(base + "selected.json")["selected"] == "rms", "Validation decision")
    labels = {(r["model"], r["seed"]): r for r in rows(base + "confirmation_outcomes.csv")}
    pairs = rows(base + "confirmation_choices.csv")
    used = set()
    retained = 0
    uniform = 0
    for pair in pairs:
        keys = [(pair["model"], pair["seed_" + suffix]) for suffix in ("a", "b")]
        check(all(labels[k]["digit"] == pair["digit"] for k in keys), "Digit mismatch")
        used.update(keys)
        wrong = [labels[k]["lenet"] != pair["digit"] for k in keys]
        retained += wrong[int(pair["rms_pick"])]
        uniform += sum(wrong) / 2
    check(used == set(labels) and len(used) == 2 * len(pairs) == 15000, "Confirmation coverage")
    cells = rows(base + "per_digit.csv")
    changes = [100 * (float(r["retained_msd"]) / float(r["expected_msd"]) - 1) for r in cells]
    check(len({(r["model"], r["digit"]) for r in cells}) == len(cells) == 30, "Cell coverage")
    check(all(abs(v - float(r["change_pct"])) < 1e-8 for v, r in zip(changes, cells)), "Pixel change")
    check((retained, uniform, round(fmean(changes), 2)) == (456, 684.5, -3.13), "MNIST summary")
    print(f"MNIST errors in {len(pairs)} pairs: RMS {retained}, uniform {uniform}, "
          f"mean change in squared distance {fmean(changes):+.2f}%")


def transfer():
    base = "results/cifar_rms/"
    panel = {r["seed"]: r for r in rows(base + "confirmation_visual.csv") if r["arm"] == "trained"}
    matches = {s: r["visual"] == r["target"] for s, r in panel.items()}
    pairs = [r for r in rows(base + "choices.csv") if r["k"] == "2"]
    covered = set()
    for r in pairs:
        seeds = (r["first"], r["last"])
        check(r["direct"] in seeds and all(panel[s]["target"] == r["target"] for s in seeds), "CIFAR pair")
        covered.update(seeds)
    check(covered == set(matches) and len(covered) == 2 * len(pairs) == 640, "CIFAR coverage")
    kept = sum(matches[r["direct"]] for r in pairs)
    uniform = sum(matches.values()) / 2
    check((kept, uniform) == (235, 248), "CIFAR summary")
    print(f"CIFAR-10 masked matches in {len(pairs)} pairs: RMS {kept}, uniform {uniform}")
    votes = rows("results/airplane/confirmation_visual.csv")
    totals = []
    for arm in ("45k_5.5", "45k_3", "55k_3"):
        a = [r for r in votes if r["target"] == "0" and r["arm"] == arm]
        check(len(a) == 64, arm)
        totals.append(sum(r["visual"] == "airplane" for r in a))
    check(totals == [12, 22, 26], "Airplane totals")
    print("Separate airplane check, matches per 64:", totals)


def main():
    g = metadata("results/gmm_pilot/hal_warning/summary.json")["first_qualifying_pair"]
    steps = (100 - g["first_t"], 100 - g["confirming_t"])
    check(steps == (60, 70), "Gaussian check")
    print("Gaussian first and confirming reverse steps:", steps)
    check(onset("results/proposal") == (96, "201"), "Original MNIST")
    check(onset("results/mnist_reproduction/seed33") == (93, "201"), "Refitted MNIST")
    budget()
    transfer()
    for task, step in (("mnist_rgb", "126"), ("mnist_color", "250"), ("fashionmnist", "not_detected"),
                       ("svhn", "not_detected"), ("cifar10", "not_detected"), ("cifar10_50k", "not_detected")):
        check(onset("experiments/cross_dataset/results/proposal_" + task)[1] == step, task)
    for suffix in ("25", "4", "55"):
        folder = "experiments/cifar10_cfg/results/ddpm/cifar10_early_warning_cfg" + suffix
        run = metadata(folder + "/run.json")
        test = [r for r in rows(folder + "/labels.csv") if r["split"] == "test"]
        errors = sum(r["target"] != r["prediction"] for r in test)
        check((errors, len(test)) == (run["test_failures"], run["test_size"]), folder)
        print(f"Early CIFAR-10 CFG {run['cfg_scale']}: {errors}/{len(test)} classifier errors")


if __name__ == "__main__":
    main()
