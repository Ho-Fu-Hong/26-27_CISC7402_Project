"""Recalculate RGB endpoints from archived choices and separate AI and classifier observations."""
import numpy as np

from scripts.audit.common import OUT, PROBE, RGB
from .support import DEST, ROOT, emit, read, require, sha

EDM = ROOT / "results/cifar10_pilot/quality_improvement/ten_class/rank/ai/comparison.json"


def labels(book, folder, phase, arm):
    cfg = book.json(folder/"protocol.json")
    start, n = cfg[phase]
    data = book.csv(folder/f"{phase}_visual.csv")
    ballot = book.json(folder/f"{phase}_ballot.json")
    require(sha(folder/f"{phase}_visual.csv") == ballot["visual_sha256"], "Unverified visual labels.")
    air = book.csv(folder/f"{phase}_airbench.csv")

    def key(row):
        return row["image_id"] if folder == RGB else (row["arm"], row["seed"])

    predictions = {key(r): r for r in air}
    require(len(predictions) == len(air) == len(data) and {key(r) for r in data} == set(predictions),
            "Unmatched classifier rows.")
    sample = [r for r in data if r["arm"] == arm]
    classes = book.json(RGB/"protocol.json")["classes"]
    require([(int(r["seed"]), r["target"]) for r in sample] ==
            [(start+i, classes[i % 10]) for i in range(n)], "Unexpected order.")
    require(all(0 <= float(predictions[key(r)]["confidence"]) <= 1 for r in sample), "Invalid confidence.")
    return {int(r["seed"]): (int(r["target"] == r["visual"]),
                             int(r["target"] == predictions[key(r)]["predicted"])) for r in sample}


def limits(values, cfg):
    # Match the prespecified RNG order but draw indices with flat stratum offsets.
    x = np.asarray(values, dtype=float).reshape(10, -1)
    c, width = x.shape
    generator = np.random.default_rng(cfg["seed"])
    where = generator.integers(width, size=(cfg["repeats"], c, width))+width*np.arange(c)[:, None]
    samples = x.ravel()[where].mean(axis=(1, 2))
    return np.percentile(samples*100, [2.5, 97.5])


def scores(book, phase):
    return {int(r["seed"]): r for r in book.csv(RGB/f"{phase}_scores.csv") if r["arm"] == "trained"}


def pools(start, n, k):
    require(n % (10*k) == 0, "Unbalanced pools.")
    return np.arange(start, start+n).reshape(-1, 10).T.reshape(-1, k)


def choose(pool, values, key, high):
    return (max if high else min)(pool, key=lambda s: float(values[s][key]))


def transfer(book):
    book.start("RGB transfer")
    cfg = book.json(RGB/"protocol.json")
    train = book.json(RGB/"train_full.json")
    lock = book.json(RGB/"selected.json")
    phase = book.json(RGB/"confirmation_suffix.json")
    decisions = book.json(RGB/"choices.json")
    require(phase["selection_sha256"] == decisions["selected_sha256"] == sha(RGB/"selected.json") and
            sha(RGB/"choices.csv") == decisions["choices_sha256"] and
            sha(RGB/"confirmation_scores.csv") == phase["scores_sha256"], "Changed transfer decision.")
    require(cfg["base_sha256"] == train["base_sha256"] and train["restored"] and
            "35000-update" in cfg["train"]["data"], "Changed RGB weights.")
    book.test("Training increment, final updates, CFG", [train["updates"], 35000+train["updates"],
              cfg["sampling"]["cfg"]], [10000, 45000, 5.5], "logs", 1)
    valid = labels(book, RGB, "validation", "trained")
    vscore = scores(book, "validation")
    val = {side+str(step): sum(valid[choose(pair, vscore, "rms"+str(step), side == "high")][0]
                                for pair in pools(*cfg["validation"], 2))
           for step in (279, 201, 350) for side in ("low", "high")}
    require(val == lock["validation_hits"] and max(val, key=val.get) == lock["secondary"] == "high201",
            "Different validation winner.")
    book.test("Validation wins at 279, 201, 350 with lower then higher RMS", list(val.values()),
              [57, 62, 56, 63, 57, 62])
    hit = labels(book, RGB, "confirmation", "trained")
    require(set(valid).isdisjoint(hit), "Validation overlap.")
    book.test("All candidates, AI matches, Airbench96 matches", [len(hit), *np.sum(list(hit.values()), axis=0)],
              [640, 496, 627])
    logged = book.csv(RGB/"choices.csv")
    values = scores(book, "confirmation")
    kept = {}
    for k in cfg["pools"]:
        groups = pools(*cfg["confirmation"], k)
        used = [r for r in logged if int(r["k"]) == k]
        require(len(groups) == len(used), "Pool count.")
        direct, high, uniform, low = [], [], [], []
        for group, row in zip(groups, used):
            a, b = choose(group, values, "rms279", False), choose(group, values, "rms201", True)
            require([int(row[j]) for j in ("first", "last", "direct", "validated")] ==
                    [group[0], group[-1], a, b], "Changed RGB retention.")
            direct.append(hit[a][0])
            high.append(hit[b][0])
            uniform.append(np.mean([hit[s][0] for s in group]))
            low.append(hit[choose(group, values, "rms201", False)][0])
        kept[k] = np.array(high).reshape(-1, 8//k).mean(axis=1)
        if k == 2:
            diff = (np.asarray(direct)-uniform).reshape(-1, 4).mean(axis=1)
            book.test("Direct pairs, hits, expected uniform hits, low201 minus low279, high minus low at 201",
                      [len(groups), sum(direct), sum(uniform), sum(low)-sum(direct), sum(high)-sum(low)],
                      [320, 235, 248, 2, 22])
            book.test("Direct AI match gain and octet limits in pp", [100*diff.mean(), *limits(diff, cfg["bootstrap"])],
                      [-4.06, -6.72, -1.25], "bootstrap", 2)
        book.test(f"Secondary high201 at K={k}, hits and returns", [sum(high), len(high)],
                  {2: [259, 320], 4: [134, 160], 8: [69, 80]}[k])
    diff = kept[8]-kept[4]
    book.test("K=8 minus K=4 and octet limits in pp", [100*diff.mean(), *limits(diff, cfg["bootstrap"])],
              [2.50, -2.5, 7.5], "bootstrap", 2)
    packet = book.json(RGB/"confirmation_human_packet.json")
    require(packet["sample_count"] == 90 and packet["page_sha256"] ==
            book.json(PROBE/"protocol.json")["protected_page_sha256"], "Changed human packet record.")
    page = RGB/"local/share/review.html"
    if page.exists():
        require(sha(page) == packet["page_sha256"], "Changed human review page.")
        print("Verified the original 90-image packet hash without reading any human votes.")


def probe(book):
    book.start("RGB probe")
    cfg = book.json(PROBE/"protocol.json")
    lock = book.json(PROBE/"selected.json")
    suffix = book.json(PROBE/"confirmation_suffix.json")
    require(sha(PROBE/"selected.json") == suffix["selected_sha256"] and
            sha(PROBE/"choices.csv") == suffix["choices_sha256"], "Changed probe decisions.")
    require(cfg["validation"] == book.json(RGB/"protocol.json")["validation"] and
            max(lock["grid"], key=lambda r: (r["matches"], r["macro"])) == lock["selected"],
            "Wrong validation selection.")
    fit = labels(book, PROBE, "fit", "baseline")
    val = book.csv(PROBE/"validation_features.csv")
    hit = labels(book, PROBE, "confirmation", "baseline")
    paired = [labels(book, PROBE, "paired", arm) for arm in ("baseline", "flip")]
    partitions = [set(fit), set(int(r["seed"]) for r in val), set(hit), set(paired[0])]
    require(len(set.union(*partitions)) == sum(map(len, partitions)) and set(paired[0]) == set(paired[1]),
            "Unexpected RGB overlap.")
    book.test("Probe fit, reused validation, confirmation, flip pairs", list(map(len, partitions)), [400, 160, 400, 120])
    counts = np.array([v[0] for v in hit.values()]).reshape(-1, 10).sum(axis=0)
    names = book.json(RGB/"protocol.json")["classes"]
    eligible = [name for name, count in zip(names, counts) if 5 <= count <= len(hit)//10-5]
    require(eligible == ["airplane", "deer"], "Changed within-class support.")
    book.test("Classes with at least five matches and five misses", [len(eligible)], [2])
    choices = [r for r in book.csv(PROBE/"choices.csv") if r["k"] == "4"]
    feat = {int(r["seed"]): r for r in book.csv(PROBE/"confirmation_features.csv")}
    picked = set()
    for row, pool in zip(choices, pools(*cfg["confirmation"], 4)):
        require(int(row["first"]) == pool[0] and int(row["probe"]) in pool and
                int(row["rms"]) == choose(pool, feat, "rms201", True), "Different comparison pools.")
        picked.add(int(row["probe"]))
    p, r = (np.array([hit[int(x[k])] for x in choices]) for k in ("probe", "rms"))
    gain = p[:, 0]-r[:, 0]
    book.test("Four-way pools, AI probe and RMS, Airbench96 probe and RMS, gains, losses",
              [len(choices), p[:, 0].sum(), r[:, 0].sum(), p[:, 1].sum(), r[:, 1].sum(),
               (gain == 1).sum(), (gain == -1).sum()], [100, 94, 90, 97, 98, 6, 2])
    book.test("Probe minus high RMS and pool limits in pp", [gain.mean()*100, *limits(gain, cfg["bootstrap"])],
              [4, -1, 9], "bootstrap")
    book.test("Leaving out airplanes, pp", [100*np.mean([x for x, c in zip(gain, choices)
              if c["target"] != "airplane"])], [1.11], "rows", 2)
    flip = book.json(PROBE/"flip_full.json")
    require(flip["base_sha256"] == book.json(RGB/"train_full.json")["checkpoint_sha256"] and flip["flipped"] > 0,
            "Flip run source.")
    change = np.array([paired[1][s][0]-paired[0][s][0] for s in sorted(paired[0], key=lambda s: (s % 10, s))])
    book.test("Flip updates, improved, regressed, matched-seed limits in pp", [flip["updates"], (change > 0).sum(),
              (change < 0).sum(), *limits(change, cfg["bootstrap"])], [6000, 1, 0, 0, 2.5], "bootstrap", 1)
    book.start("RGB diagnostics")
    table = book.csv(OUT/"ablation_choices.csv")
    fits = book.csv(OUT/"ablation.csv")
    totals = {k: sum(hit[int(z[k])][0] for z in table) for k in table[0] if k != "first"}
    require(totals == {r["arm"]: int(r["hits"]) for r in fits}, "Ablation hits.")
    book.test("Ablations, conditional hits, two-branch hits", [len(fits), totals["conditional"],
              totals["bottleneck"]], [9, 94, 94])
    pairs = book.csv(OUT/"pixel_distances.csv")
    actual, expected = [], []
    for row in pairs:
        if row["panel"] != "probe":
            continue
        i, j = int(row["i"]), int(row["j"])
        if i//4 == j//4:
            continue
        first = cfg["confirmation"][0]+names.index(row["label"])
        expected.append(int(row["rgb"]))
        if first+10*i in picked and first+10*j in picked:
            actual.append(int(row["rgb"]))
    require(len(actual) == 450 and len(expected) == 7200, "Cross-pool distance count.")
    book.test("Probe versus uniform full-resolution pixel distance change, percent",
              [100*(np.mean(actual)/np.mean(expected)-1)], [-.61], "distance pairs", 2)
    robust = book.json(OUT/"protocol.json")["robustness"]
    simultaneous = book.csv(OUT/"sensitivity.csv")
    book.test("Post hoc joint contrasts, bootstrap draws, intervals covering zero",
              [len(simultaneous), robust["repeats"], sum(float(x["joint_low"]) < 0 < float(x["joint_high"])
                                                       for x in simultaneous)], [4, 10000, 4], "joint table")


def edm_snapshot(action):
    """Preserve aggregate counts only. No correspondence keys, human packet or raw ballots are copied."""
    if action == "save" or EDM.is_file():
        source = read(EDM)
        result = []
        for reader in ("AI", "Airbench96"):
            for target, cell in sorted(source[reader]["by_class"].items()):
                result.append(dict(reader=reader, target=target, n=cell["first"]["n"],
                                   first=cell["first"]["correct"], selected=cell["selected"]["correct"],
                                   gains=cell["gains"], losses=cell["losses"]))
        emit("edm_counts.csv", result, action)
        emit("edm_source.json", dict(input=EDM.relative_to(ROOT).as_posix(), sha256=sha(EDM),
             command="python -m scripts.final_checks.audit save", scope="Previously reported class totals."), action)
        print("Checked local EDM class totals.")


def historical(book):
    book.start("Earlier EDM")
    book.json(DEST/"edm_source.json")
    table = book.csv(DEST/"edm_counts.csv")
    for reader, expected in (("AI", [40, 31, 35, 5, 1]), ("Airbench96", [40, 40, 40, 0, 0])):
        group = [r for r in table if r["reader"] == reader]
        require(len(group) == 10 and all(int(r["first"])+int(r["gains"])-int(r["losses"]) ==
                                        int(r["selected"]) for r in group), "EDM counts.")
        book.test(reader+" pools, first, selected, gains, losses",
                  [sum(int(r[k]) for r in group) for k in ("n", "first", "selected", "gains", "losses")],
                  expected, "class totals")
