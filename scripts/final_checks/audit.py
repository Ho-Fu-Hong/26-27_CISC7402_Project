"""Check report claims against locked observations, source summaries and the displayed evidence."""
from collections import defaultdict
import hashlib
from pathlib import Path
import re

import numpy as np
from threadpoolctl import threadpool_limits

from . import audit_mnist as mono, audit_rgb as color
from .support import CONT, DEST, MN, ROOT, cli, emit, read, record, require, rows


class Ledger:
    """Each assertion is grouped with its evidence and the level at which it was checked."""
    def __init__(self):
        self.inputs = defaultdict(set)
        self.tests = []
        self.section = None

    def start(self, section):
        self.section = section

    def json(self, path):
        self.inputs[self.section].add(path)
        return read(path)

    def csv(self, path):
        self.inputs[self.section].add(path)
        return rows(path)

    def test(self, name, result, expected, method="rows", decimals=0):
        x = np.asarray(result, dtype=float)
        require(x.shape == (len(expected),) and np.isfinite(x).all(), name)
        digits = [0 if isinstance(v, int) else decimals for v in expected]
        displayed = [f"{v:.{places}f}" for v, places in zip(x, digits)]
        target = [f"{v:.{places}f}" for v, places in zip(expected, digits)]
        require(all(float(s) == v for s, v in zip(target, expected)), "Insufficient precision for "+name)
        require(all(places or abs(actual-v) < 1e-8 for places, actual, v in zip(digits, x, expected)),
                "Non-integer count or contrast for "+name)
        require(displayed == target, f"{name} gave {displayed}, expected {target}.")
        self.tests.append(dict(area=self.section, check=name, method=method, values=" | ".join(displayed)))

    def manifest(self, modules):
        all_inputs = sorted(set.union(*self.inputs.values()))
        cfg = record(__file__, "python -m scripts.final_checks.audit save",
                     [Path(m.__file__) for m in modules]+all_inputs)
        cfg.update(smoke="python -m scripts.final_checks.audit smoke", tests=len(self.tests),
                   sections={k: [x.relative_to(ROOT).as_posix() for x in sorted(v)] for k, v in self.inputs.items()})
        return cfg


def run_mnist(book):
    mono.gaussian(book)
    mono.warnings(book)
    mono.continuations(book)
    mono.retention(book)


def check_bounds(book):
    """Independent 15/1 calculation using both possible held-out labels on each parent."""
    book.start("Prefix ranking")
    trials = book.csv(CONT/"evaluation.csv")
    reported = book.csv(DEST/"ceiling.csv")
    detailed = book.csv(DEST/"ceiling_digits.csv")
    for row in detailed:
        digit, judge = row["digit"], row["judge"]
        sample = [r for r in trials if r["digit"] == digit and r["step"] == row["step"]]
        count = np.array([sum(x != digit for x in r[judge+"_siblings"]) for r in sample])
        i, j = np.triu_indices(len(sample), 1)
        a, b = count[i], count[j]
        pa, pb = a/16, b/16
        left, right = pa*(1-pb), pb*(1-pa)
        den = np.mean(left+right)
        require(len(sample) == 200 and den > 0, "Missing parents.")
        t = {"split15": np.mean(left*np.sign(a-1-b)-right*np.sign(a-b+1)),
             "upper": np.mean(abs(pa-pb))}
        for method in ("hal", "rms"):
            risk = np.array([float(r[method]) for r in sample])
            t[method] = np.mean((pa-pb)*np.sign(risk[i]-risk[j]))
        for name, num in t.items():
            np.testing.assert_allclose([.5+num/(2*den), 50*num],
                                       [float(row["auc_"+name]), float(row["gain_pp_"+name])],
                                       rtol=0, atol=5.1e-10)
    doc = (DEST/"BOUNDS.md").read_text(encoding="utf-8")
    table = [s for s in doc.splitlines() if s.startswith(("| LeNet", "| ResNet"))]
    expected = []
    for r in reported:
        label = "LeNet" if r["judge"] == "lenet" else "ResNet"
        fmt = ".3f" if r["metric"] == "auc" else ".2f"

        def value(key):
            return format(float(r[key]), fmt)

        def limits(key):
            return value(key)+" ("+value(key+"_lo")+", "+value(key+"_hi")+")"

        expected.append("| "+" | ".join([label, r["step"], value("hal"), value("rms"),
                                         limits("split15"), limits("upper")])+" |")
        for name in ("hal", "rms", "split15", "upper"):
            part = [float(x[r["metric"]+"_"+name]) for x in detailed
                    if x["judge"] == r["judge"] and x["step"] == r["step"]]
            require(len(part) == 10 and abs(np.mean(part)-float(r[name])) < 1.1e-9, "Invalid macro-average.")
    require(sorted(table) == sorted(expected), "A bounds table changed.")
    book.test("Digit panels and matching rows with separate limits", [len(detailed), len(table)], [60, 12],
              "all distinct pairs")
    for r in reported:
        if r["judge"] == "lenet" and r["metric"] == "auc":
            target = {"115": [.680, .834, .521], "201": [.843, .922, .635], "279": [.935, .972, .699]}
            book.test("Step "+r["step"]+" lower, upper, RMS", [float(r[k]) for k in ("split15", "upper", "rms")],
                      target[r["step"]], "all distinct pairs", 3)


def check_pairs(book):
    book.start("Final comparisons")
    pairs = book.csv(MN/"confirmation_choices.csv")
    labels = {(r["model"], r["seed"]): r["lenet"] for r in book.csv(MN/"confirmation_outcomes.csv")}
    counts = np.zeros((2, 2), dtype=int)
    for row in pairs:
        if row["rms_pick"] == row["hal_pick"]:
            continue
        def correct(key):
            seed = row[("seed_a", "seed_b")[int(row[key])]]
            return int(labels[row["model"], seed] == row["digit"])
        counts[correct("hal_pick"), correct("rms_pick")] += 1
    b, win, loss, a = counts.ravel()
    book.test("Disagreements, both correct, both wrong, only RMS, only Hal, changed, net",
              [counts.sum(), a, b, win, loss, win+loss, win-loss], [2682, 2228, 30, 265, 159, 424, 106])
    joint = book.csv(DEST/"composition.csv")
    rates = []
    for endpoint in ("wrong", "second_judge"):
        by = {k: [x for x in joint if x["method"] == k and x["outcome"] == endpoint] for k in ("hal", "rms")}
        for h, r in zip(by["hal"], by["rms"]):
            require(h["model"] == r["model"] and float(h["macro_auc"]) < float(r["macro_auc"]) and
                    float(h["pooled_auc"]) > float(r["pooled_auc"]), "Ranking comparison changed.")
            rates.append(100*int(r["cross_pairs"])/int(r["pairs"]))
        if endpoint == "wrong":
            book.test("LeNet macro RMS, Hal, pooled RMS, Hal",
                      [np.mean([float(r[key]) for r in by[name]]) for key in ("macro_auc", "pooled_auc")
                       for name in ("rms", "hal")], [.644, .614, .600, .623], "pair counts", 3)
    book.test("Reversals, min and max cross-digit shares in percent", [len(rates), min(rates), max(rates)],
              [6, 90.22, 90.31], "pair counts", 2)


def inspect_documents():
    files = [ROOT/"docs/RESULTS.md", DEST/"README.md", DEST/"BOUNDS.md", DEST/"COVERAGE.md",
             ROOT/"results/report_checks/figures/captions.tex", DEST/"figures/supplement.tex",
             DEST/"appendix_note.tex"]
    hashes, labels, plots = {}, [], []
    for file in files:
        text = file.read_text(encoding="utf-8")
        hashes[file.relative_to(ROOT).as_posix()] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if file.suffix == ".tex":
            code = "\n".join(line for line in text.splitlines() if not line.startswith("%"))
            require(code.count("{") == code.count("}") and code.count("$") % 2 == 0, "Unbalanced TeX.")
            require(code.count(r"\begin{figure}") == code.count(r"\end{figure}") == code.count(r"\caption{"),
                    "Malformed figure blocks.")
            labels.extend(re.findall(r"\\label\{([^}]+)\}", code))
            for name in re.findall(r"\\includegraphics\[[^]]+\]\{figures/([^}]+)\.pdf\}", code):
                require((file.parent/(name+".png")).is_file(), "Missing source plot.")
                plots.append(name)
    require(len(plots) == len(set(plots)) == len(labels) == len(set(labels)) == 8, "Duplicate captions.")
    return hashes


def main(action):
    with threadpool_limits(limits=1):
        if action == "smoke":
            check = Ledger()
            check.start("Test")
            check.test("One correct rank and a tie", [mono.macro(np.array([True, False, False]),
                       np.array([1., 1., 0.]), np.zeros(3))], [.75], "toy", 2)
            require(mono.spread(np.array([[[0], [1]], [[2], [3]]])) == 4.5, "Spread identity.")
            print("Audit fixtures passed.")
            return
        book = Ledger()
        run_mnist(book)
        color.transfer(book)
        color.probe(book)
        color.edm_snapshot(action)
        color.historical(book)
        check_bounds(book)
        check_pairs(book)
        cfg = book.manifest([mono, color])
        cfg.update(reviewed_files=inspect_documents(),
                   scope="Evidence summary and eight figure blocks. Local raw checks run only with archives.",
                   caveat="Hashes detect edits. Arithmetic checks and human-readable claim mapping are separate.")
        emit("claims.csv", book.tests, action)
        emit("audit.json", cfg, action)
        print(len(book.tests), "claim groups passed.")


if __name__ == "__main__":
    cli(__doc__, main)
