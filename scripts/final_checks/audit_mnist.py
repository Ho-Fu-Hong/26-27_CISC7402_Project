"""Independent arithmetic for the Gaussian and MNIST claims. No training or neural inference."""
from math import comb

import numpy as np
from scipy.stats import rankdata

from .support import CONT, DEST, MN, ROB, ROOT, require, sha

G = ROOT/"results/gmm_pilot"
S = ROOT/"results/mnist_reproduction/seed33"
F = S.parent/"fresh"
V = ROOT/"results/mnist_visual_audit"


def crossing(lam, length, schedule):
    beta = np.linspace(schedule["beta_start"], schedule["beta_end"], length)
    hits = np.flatnonzero(np.cumprod(1-beta)[::-1]*lam >= 1)
    return int(hits[0]+1) if hits.size else None


def gaussian(book):
    book.start("Gaussian")
    spec = book.json(G/"speciation/summary.json")
    confirm = book.json(G/"hal_warning/summary.json")
    n = len(confirm["runs"])
    snap = crossing(2**2+.5**2, spec["timesteps"], spec["schedule"])
    book.test("Schedule length, covariance reference, posterior floor", [spec["timesteps"], snap,
              spec["mode_posterior_floor"]], [100, 48, .9], "schedule", 1)
    pooled = book.csv(G/"commitment/curves.csv")
    cells = book.csv(G/"commitment/per_seed.csv")
    for part, t, truth in (("learned", 48, [60000, 41310, 23274]), ("learned_gap", 60, [936, 24]),
                           ("learned_outside", 60, [59064, 42365])):
        keys = ["n", "seen", "persistent"] if t == 48 else ["n", "persistent"]
        sub = [r for r in cells if r["group"] == part]
        detail = [sum(int(r[k if k == "n" else f"{k}_{t}"]) for r in sub) for k in keys]
        one = next(r for r in pooled if r["group"] == part and int(r["reverse_step"]) == t)
        require(len(sub) == n and [int(one[k]) for k in keys] == detail, "Inconsistent path totals.")
        book.test(f"{part} at {t}, "+", ".join(keys), detail, truth, "run totals")
    auc = np.array([r["mlp_auc"] for r in confirm["runs"]])
    wins = np.minimum(auc[:, 1:], auc[:, :-1]) > confirm["auc_floor"]
    alpha = confirm["family_alpha"]/wins.shape[1]
    minimum = next(k for k in range(n+1) if sum(comb(n, j) for j in range(k, n+1))/2**n <= alpha)
    j = int(np.flatnonzero(wins.sum(0) >= minimum)[0])
    steps = [spec["timesteps"]-t for t in confirm["checkpoints"]]
    book.test("Runs, adjacent pairs, minimum support, first and confirming steps",
              [n, wins.shape[1], minimum, steps[j], steps[j+1]], [12, 9, 11, 60, 70], "exact tail")
    paired = book.csv(G/"commitment/ambiguity.csv")
    a = np.array([[float(r[k]) for k in ("ambiguity_auc", "hal_auc")] for r in paired])
    np.testing.assert_allclose(a[:, 1], auc[:, j], atol=1e-12)
    book.test("Boundary wins, median boundary and Hal AUROC", [sum(a[:, 0] > a[:, 1]), *np.median(a, axis=0)],
              [12, .7831, .6843], "run totals", 4)


def macro(y, score, digits):
    """Compare binary labels directly, giving ties half credit."""
    scores = []
    for d in np.unique(digits):
        a, b = score[(digits == d) & y], score[(digits == d) & ~y]
        require(len(a) and len(b), "Missing digit support.")
        scores.append(np.mean((a[:, None] > b)+.5*(a[:, None] == b)))
    return np.mean(scores)


def warnings(book):
    book.start("MNIST onset")
    ref, older = book.json(ROOT/"results/speciation/mnist_train.json"), book.json(S/"reference.json")
    lam, size = ref["pooled"]["lambda_max"], ref["pooled"]["n_images"]
    other = older["lambda_max"]
    require(size == older["train_images"] and abs(lam*size/(size-1)-other) < 1e-9, "Different covariance.")
    t = ref["schedule"]["timesteps"]
    book.test("Training size, covariance eigenvalues using N and N-1, reverse steps, DDPM index",
              [size, lam, other, crossing(lam, t, ref["schedule"]), crossing(other, t, ref["schedule"]),
               ref["pooled"]["ddpm_t"]], [55000, 20.44006, 20.44043, 115, 115, 385], "schedule", 5)
    labels = [r for r in book.csv(S/"labels.csv") if r["split"] == "test"]
    original = [sum(int(r[k]) for r in labels) for k in ("classifier_reject", "wrong_digit", "fragmented_stroke")]
    book.test("Generated evaluation, rejected, wrong, fragmented", [len(labels), *original], [1000, 186, 93, 88])
    curve = book.csv(S/"curves.csv")
    for label in ("classifier_reject", "wrong_digit", "fragmented_stroke"):
        entire = [r for r in curve if r["population"] == "all_test" and r["outcome"] == label]
        counts = [sum(r["method"] == m and np.isfinite(float(r["auc"])) for r in entire)
                  for m in ("x0_window_variance", "weak_condition", "perturbation_variance", "internal_probe")]
        require(counts == [491, 500, 500, 500], f"Unexpected grid for {label}.")
    book.test("Finite Hal, weak condition, perturbation, logistic steps per endpoint", counts,
              [491, 500, 500, 500], "grid")
    old = book.csv(S/"onsets.csv")
    def original_onset(label, method):
        return int(next(r["first_sustained_step"] for r in old if r["outcome"] == label and r["method"] == method))
    ob = [original_onset("wrong_digit", "x0_window_variance")]
    ob.extend(original_onset("fragmented_stroke", m) for m in ("x0_window_variance", "weak_condition", "internal_probe"))
    book.test("Original wrong Hal, fragment Hal, weak, logistic", ob, [201, 325, 26, 76], "grid")
    curve201 = {r["method"]: float(r["auc"]) for r in curve if r["population"] == "all_test"
                and r["outcome"] == "wrong_digit" and r["reverse_step"] == "201"}
    book.test("Original Hal minus logistic at 201", [curve201["x0_window_variance"]-curve201["internal_probe"]],
              [.1126], "grid", 4)
    audit = book.csv(DEST/"onset_replay.csv")
    fresh = [r for r in audit if r["panel"] in ("original", "A", "B", "C")]
    require(all(float(r["point_low"]) > .5 and int(r["n"]) == 1000 for r in fresh), "Fresh limits.")
    book.test("Hal reproduction and three fresh detections", [int(r["onset"]) for r in fresh],
              [201, 176, 250, 250], "rank replay")
    for key, onsets, endpoints in (("wrong", [151]*3, [.595, .631]),
                                    ("second_judge", [126]*3, [.607, .624]),
                                    ("fragment", [226, 201, 226], None)):
        sub = [r for r in audit if r["panel"].startswith("matched") and r["outcome"] == key]
        require(all(int(r["n"]) == 3000 for r in sub), "Wrong matched support.")
        book.test(key+" matched Hal detections", [int(r["onset"]) for r in sub], onsets, "rank replay")
        if endpoints:
            require(all(float(r["point_low"]) > .5 for r in sub), "Matched fixed-step limits.")
            points = [float(r["auc_201"]) for r in sub]
            book.test(key+" min and max fixed-step AUROC", [min(points), max(points)], endpoints, "rank replay", 3)
    gate = book.json(F/"validation_gate.json")
    require(gate["test_positive_rms"] and gate["preserve_negative_rms"] and
            gate["validation_positive_rms"]["pointwise_95"][0] > .5, "RMS gate.")
    split = book.json(F/"protocol.json")["cohorts"]
    sets = [set(range(s, s+n)) for s, n in split.values()]
    require(len(set.union(*sets)) == sum(map(len, sets)), "Overlapping fresh cohorts.")
    for letter in "ABC":
        require(book.json(F/f"{letter}_run.json")["gate_sha256"] == sha(F/"validation_gate.json"), "Gate hash.")

    book.start("MNIST judges")
    visual = book.csv(V/"readings.csv")
    different = [r for r in visual if r["group"] in ("lenet_only_wrong", "resnet_only_wrong")]
    wrong = [r for r in visual if r["group"] == "both_wrong"]
    book.test("Enriched disagreements, unreadable, shared errors, read as another digit",
              [len(different), sum(r["read"] == "?" for r in different), len(wrong),
               sum(r["read"] not in ("?", r["target"]) for r in wrong)], [60, 30, 30, 19])
    matched, preview = book.csv(ROB/"step201.csv"), book.csv(ROB/"preview_scores.csv")
    estimates = book.csv(ROB/"estimates.csv")
    counts = []
    for s in ("33", "43", "53"):
        group = [r for r in matched if r["training_seed"] == s]
        alt = [r for r in preview if r["training_seed"] == s]
        require([r["seed"] for r in group] == [r["seed"] for r in alt], "Preview order.")
        y = np.array([r["lenet_pred"] != r["digit"] for r in group])
        d = np.array([r["digit"] for r in group])
        vals = {k: macro(y, np.array([float(r[k]) for r in alt]), d) for k in ("target_201", "margin_201")}
        counts.append(vals["target_201"] > vals["margin_201"])
        for key in ("hal", "logistic", "mlp", "preview"):
            want = next(r for r in estimates if (r["training_seed"], r["method"], r["outcome"]) ==
                        (s, key, "wrong"))
            measured = macro(y, np.array([float(r[key]) for r in group]), d)
            require(abs(measured-float(want["auc_201"])) < 1e-9, "Mismatched preview or probe AUROC.")
    book.test("LeNet target-only AUROC above rival margin at 201, models", [sum(counts)], [3])


def percentile(matrix, seed, repeats):
    """Resample complete pairs or parents per stratum, with shared columns for paired outcomes."""
    rng = np.random.default_rng(seed)
    total = np.zeros((repeats, matrix.shape[-1]))
    for group in matrix:
        idx = rng.integers(len(group), size=(repeats, len(group)))
        total += group[idx].sum(axis=1)
    return np.percentile(total*(100/(matrix.shape[0]*matrix.shape[1])), [2.5, 97.5], axis=0)


def continuations(book):
    book.start("MNIST continuations")
    cfg, data = book.json(CONT/"protocol.json"), book.csv(CONT/"evaluation.csv")
    panels = []
    for step in cfg["checkpoints"]:
        rec = sorted((r for r in data if int(r["step"]) == step), key=lambda r: int(r["seed"]))
        digit = np.array([int(r["digit"]) for r in rec])
        wrong = np.array([r["lenet"] != r["digit"] for r in rec])
        siblings = np.array([[v != r["digit"] for v in r["lenet_siblings"]] for r in rec])
        require(siblings.shape == (2000, 16), "Expected 16 fresh outcomes.")
        i, j = np.triu_indices(16, 1)
        disagreement = (siblings[:, i] != siblings[:, j]).mean(axis=1)
        first, last = siblings[:, :8].sum(axis=1), siblings[:, 8:].sum(axis=1)
        corr = [np.corrcoef(rankdata(first[digit == d]), rankdata(last[digit == d]))[0, 1] for d in range(10)]
        panels.append(disagreement)
        point = [100*disagreement.mean(), macro(wrong, first+last, digit), np.mean(corr)]
        targets = {115: [14.91, .672, .335], 201: [11.50, .822, .603], 279: [7.60, .922, .728]}
        book.test(f"Step {step} disagreement percent", point[:1], targets[step][:1], "sibling pairs", 2)
        book.test(f"Step {step} original AUROC and half-panel Spearman", point[1:], targets[step][1:], "ranks", 3)
        if step in (201, 279):
            risk = np.array([float(r["rms"]) for r in rec]).reshape(-1, 10).T.reshape(-1, 2)
            hit = (~wrong).reshape(-1, 10).T.reshape(-1, 2)
            chosen = hit[np.arange(len(risk)), risk.argmin(axis=1)]
            book.test(f"Step {step} lower RMS versus uniform on 1000 parent pairs, pp",
                      [100*(chosen.mean()-hit.mean())], [2.1 if step == 201 else 2.7], "pairs", 2)
    diff = panels[0]-panels[-1]
    bounds = percentile(diff.reshape(-1, 10).T[:, :, None], cfg["bootstrap_seed"], cfg["bootstrap_repeats"])
    book.test("Disagreement decrease, parent-level 95 percent limits in pp",
              [100*diff.mean(), *bounds[:, 0]], [7.30, 6.56, 8.11], "bootstrap", 2)
    book.test("Fresh completions, extra calls per parent at 279",
              [len(data)*16, 16*(500-279)], [96000, 3536], "schedule")


def spread(values):
    """All unordered squared distances minus within-pool distances, averaged over distinct pools."""
    n, k = values.shape[:2]
    x = values.reshape(n*k, -1).astype(np.float64)
    total = n*k*np.square(x).sum()-np.square(x.sum(axis=0)).sum()
    within = np.square(x[::2]-x[1::2]).sum() if k == 2 else 0
    return (total-within)/(comb(n, 2)*k*k*x.shape[1])


def retention(book):
    book.start("MNIST retention")
    pairs = book.csv(F/"selection_pairs.csv")
    settings = book.json(F/"protocol.json")
    delta = np.array([int(r["random_wrong"])-int(r["hal_wrong"]) for r in pairs])
    require(all(int(r["gain"]) == x for r, x in zip(pairs, delta)), "Wrong primary comparator.")
    groups = np.array([[x for r, x in zip(pairs, delta) if r["cohort"] == c and int(r["digit"]) == d]
                       for c in "ABC" for d in range(10)])
    ci = percentile(groups[:, :, None], settings["paired_seed"], settings["paired_repeats"])
    book.test("First Hal vs random, pairs, net saved, interval in pp",
              [len(pairs), sum(delta), *ci[:, 0]], [1500, 6, -.87, 1.67], "bootstrap", 2)
    data = book.csv(ROB/"step201.csv")
    effects = []
    for model in ("33", "43", "53"):
        g = [r for r in data if r["training_seed"] == model]
        x = np.array([float(r["hal"]) for r in g]).reshape(-1, 10).T.reshape(-1, 2)
        y = np.array([r["digit"] != r["lenet_pred"] for r in g]).reshape(-1, 10).T.reshape(-1, 2)
        require((x[:, 0] != x[:, 1]).all(), "Unexpected Hal tie.")
        effects.append(100*(y.mean()-y[np.arange(len(y)), x.argmin(axis=1)].mean()))
    book.test("Matched Hal reductions vs uniform in pp", effects, [1.47, 1.17, 1.80], "pairs", 2)

    cfg = book.json(MN/"protocol.json")
    selected = book.json(MN/"selected.json")
    prefix, suffix = book.json(MN/"prefix.json"), book.json(MN/"complete.json")
    require(sha(MN/"confirmation_choices.csv") == prefix["choices_sha256"] == suffix["choices_sha256"] and
            sha(MN/"selected.json") == prefix["selected_sha256"] == suffix["selected_sha256"] and
            selected["frozen_at"] < prefix["started"] < prefix["choices_saved_at"] < suffix["suffix_started_at"],
            "Invalid confirmation lock.")
    require(sha(MN/"confirmation_outcomes.csv") == suffix["outcomes_sha256"], "Changed labels.")
    methods = cfg["policies"]
    cost = [cfg["timesteps"]+s+2*k for s, k in methods.values()]
    book.test("Policy costs for Hal, RMS, target, margin, full archive, unselected",
              [*cost, 2*(cfg["timesteps"]+sum(k for _, k in methods.values())), cfg["timesteps"]],
              [781]*4+[1090, 500], "schedule")
    seed_sets = []
    for phase in ("validation", "confirmation"):
        choices = book.csv(MN/f"{phase}_choices.csv")
        ending = book.csv(MN/f"{phase}_outcomes.csv")
        lookup = {(r["model"], r["seed"]): r for r in ending}
        seed_sets.append({int(s) for _, s in lookup})
        require(len(lookup) == len(ending) == 2*len(choices), "Pair counts.")
        order = [(r["model"], r["seed_"+i]) for r in choices for i in ("a", "b")]
        require(len(set(order)) == len(order) and set(order) == set(lookup), "Non-disjoint choices.")
        outcome = np.array([[lookup[k][j] != lookup[k]["digit"] for j in ("lenet", "resnet")] for k in order],
                           dtype=int).reshape(len(choices), 2, 2)
        ids = np.arange(len(choices))
        keep = {m: np.array([int(r[m+"_pick"]) for r in choices]) for m in (*methods, "random")}
        count = {m: int(outcome[ids, keep[m], 0].sum()) for m in methods}
        if phase == "validation":
            require(count == selected["wrong"] and min(count, key=count.get) == selected["selected"] == "rms",
                    "Validation policy mismatch.")
            book.test("Validation errors for Hal, RMS, target, margin", list(count.values()), [105, 81, 88, 104])
    require(seed_sets[0].isdisjoint(seed_sets[1]), "Reused validation seeds.")
    random, rms = (outcome[ids, keep[m]] for m in ("random", "rms"))
    uniform = outcome.mean(axis=1)
    gain = uniform-rms
    delta = random[:, 0]-rms[:, 0]
    book.test("Distinct pairs, returns, expected errors, RMS, Hal, hindsight, gains, losses, net",
              [len({r["seed_a"] for r in choices}), len(rms), uniform[:, 0].sum(), rms[:, 0].sum(), count["hal"],
               outcome[:, :, 0].min(axis=1).sum(), sum(delta > 0), sum(delta < 0), delta.sum()],
              [2500, 7500, 684.5, 456, 562, 81, 400, 195, 205], "pairs", 1)
    block = gain.reshape(3, 10, 250, 2)
    require((block.mean(axis=2) > 0).all(), "Nonpositive model-digit change.")
    ci = percentile(block.mean(axis=0), cfg["bootstrap_seed"], cfg["bootstrap_repeats"])
    for j, label, expected in ((0, "LeNet", [9.13, 6.08, 3.05, 2.49, 3.62]),
                               (1, "ResNet", [2.80, 2.21, 3.40])):
        rates = [100*uniform[:, j].mean(), 100*rms[:, j].mean()] if j == 0 else []
        book.test(label+" rates where shown, gain and paired limits in pp",
                  [*rates, 100*gain[:, j].mean(), *ci[:, j]], expected, "bootstrap", 2)
    spread_rows = book.csv(MN/"per_digit.csv")
    change = np.array([100*(float(r["retained_msd"])/float(r["expected_msd"])-1) for r in spread_rows])
    book.test("Mean change in mean squared pixel distance, percent", [change.mean()], [-3.13], "cell means", 2)
    files = [MN/f"confirmation_{m}_final.npz" for m in cfg["model_seeds"]]
    if all(f.exists() for f in files):
        for i, path in enumerate(files):
            require(sha(path) == suffix[f"final_{cfg['model_seeds'][i]}_sha256"], "Changed pixel archive.")
            with np.load(path, allow_pickle=False) as f:
                images = f["images"]
            for d in range(10):
                pools = images[d::10].reshape(250, 2, -1)
                chosen = pools[np.arange(len(pools)), keep["rms"].reshape(3, 10, 250)[i, d]]
                row = spread_rows[i*10+d]
                np.testing.assert_allclose([spread(pools), spread(chosen[:, None])],
                                           [float(row["expected_msd"]), float(row["retained_msd"])],
                                           rtol=1e-10, atol=1e-12)
        print("Verified 30 pixel comparisons against original MNIST archives.")
