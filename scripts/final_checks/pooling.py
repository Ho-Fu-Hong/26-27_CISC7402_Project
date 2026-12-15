"""Compare within-digit and pooled associations on the original MNIST evaluation grid."""
import gzip
import io

import numpy as np
from scipy.stats import rankdata

from .support import DEST, ROB, ROOT, cli, emit, read, record, require, rows, sha

DESIGN = read(ROB / "protocol.json")
MODELS = DESIGN["train_seeds"]
GRID = np.rint(np.linspace(1, DESIGN["timesteps"], DESIGN["grid_points"])).astype(int).tolist()
TERMS = [(k, step) for k in ("hal", "rms", "perturb") for step in GRID if (k, step) != ("hal", 1)]
COLUMNS = [f"{k}_{step}" for k, step in TERMS]
SOURCE = DEST / "signal_ranks.csv.gz"
MANIFESTS = [ROB / f"seed{s}_evaluation.json" for s in MODELS]
INPUTS = [ROB / x for x in ("step201.csv", "estimates.csv", "grid.csv", "protocol.json")] + MANIFESTS
DIGEST = ROOT / "results/report_checks/notebook.json"


def source_data():
    expected = read(DIGEST)["sha256"]["results/mnist_robustness/step201.csv"]
    table = rows(INPUTS[0], expected)
    first, n = DESIGN["evaluation"]
    require([(int(r["training_seed"]), int(r["seed"]), int(r["digit"])) for r in table] ==
            [(s, i, i % 10) for s in MODELS for i in range(first, first+n)], "Bad ordered outcomes.")
    return {k: np.array([r[k] for r in table], dtype=np.float32 if k.endswith("_p") else int)
            for k in ("training_seed", "seed", "digit", "wrong", "second_judge", "reject", "fragment",
                      "lenet_p", "resnet_p", "lenet_pred", "resnet_pred")}


def extract(local, data):
    """Export integer dense ranks. Preserve ties without storing images or network features."""
    chunks = []
    for path, manifest, seed in zip(local, MANIFESTS, MODELS):
        require(sha(path) == read(manifest)["archive_sha256"], "Changed local trajectories.")
        idx = data["training_seed"] == seed
        with np.load(path, allow_pickle=False) as f:
            for archive, key in (("digits", "digit"), ("seeds", "seed"), ("lenet_p", "lenet_p"),
                                 ("resnet_p", "resnet_p"), ("lenet_pred", "lenet_pred"),
                                 ("resnet_pred", "resnet_pred")):
                np.testing.assert_array_equal(f[archive], data[key][idx])
            arrays = {k: f[k] for k in ("hal", "rms", "perturb")}
            require(np.isnan(arrays["hal"][:, 0]).all(), "Hal at step one should be undefined.")
            raw = np.column_stack([arrays[k][:, GRID.index(step)] for k, step in TERMS])
            require(np.isfinite(raw).all(), "Missing grid values.")
            ranks = rankdata(raw, method="dense", axis=0).astype(int)
            chunks.append(np.column_stack((data["training_seed"][idx], data["seed"][idx], ranks)))
    return np.vstack(chunks)


def portable(data, action):
    local = [f.with_suffix(".npz") for f in MANIFESTS]
    header = ",".join(["training_seed", "seed"]+COLUMNS)
    if action == "save":
        matrix = extract(local, data)
        buf = io.StringIO()
        np.savetxt(buf, matrix, fmt="%d", delimiter=",", comments="", header=header)
        with SOURCE.open("xb") as f:
            f.write(gzip.compress(buf.getvalue().encode("ascii"), compresslevel=6, mtime=0))
    with gzip.open(SOURCE, "rt", encoding="ascii") as f:
        require(f.readline().strip() == header, "Unexpected score columns.")
        matrix = np.loadtxt(f, delimiter=",", dtype=int)
    if action == "check" and all(p.exists() for p in local):
        np.testing.assert_array_equal(matrix, extract(local, data))
        print("Checked source ranks against all three original archives.")
    np.testing.assert_array_equal(matrix[:, :2], np.column_stack([data["training_seed"], data["seed"]]))
    require(matrix.shape[1] == 2+len(TERMS) and np.min(matrix[:, 2:]) == 1, "Incomplete rank table.")
    return matrix[:, 2:]


def correlations(r, target):
    """Columnwise correlation with midranks of a single target. Input r is already midranked."""
    b = rankdata(target)
    left, right = r-r.mean(axis=0), (b-b.mean())[:, None]
    den = np.sqrt((left**2).sum(axis=0)*(right**2).sum())
    require((den > 0).all(), "Constant rank vector.")
    return (left*right).sum(axis=0)/den


def measures(score, bad, confidence=None):
    r = rankdata(score, axis=0)
    n = int(bad.sum())
    require(0 < n < len(r) and np.isin(bad, (0, 1)).all(), "Both outcomes required.")
    auc = (r[bad == 1].sum(axis=0)-n*(n+1)/2)/(n*(len(bad)-n))
    binary = correlations(r, bad)
    cont = np.full_like(auc, np.nan) if confidence is None else correlations(r, -confidence)
    return np.column_stack([auc, binary, cont])


def composition(score, digit, bad):
    """Explicit ordering of every error versus every success, including cross-digit comparisons."""
    failed, passed = bad.astype(bool), ~bad.astype(bool)
    a, b = score[failed, None], score[None, passed]
    count_twice = 2*(a > b).astype(int)+(a == b)
    same = digit[failed, None] == digit[None, passed]
    within = [count_twice[same & (digit[failed, None] == d)].mean()/2 for d in np.unique(digit)]
    require(np.isfinite(within).all() and (~same).any(), "Missing digit comparisons.")
    return dict(pairs=int(same.size), within_pairs=int(same.sum()), cross_pairs=int((~same).sum()),
                macro_auc=float(np.mean(within)), same_weighted_auc=float(count_twice[same].mean()/2),
                cross_auc=float(count_twice[~same].mean()/2), pooled_auc=float(count_twice.mean()/2))


def decompose(data, matrix, out):
    details = []
    for r in out:
        if r["step"] != 201 or r["outcome"] not in ("wrong", "second_judge") or r["method"] == "weak":
            continue
        keep = data["training_seed"] == r["model"]
        score = matrix[keep, TERMS.index((r["method"], 201))]
        result = composition(score, data["digit"][keep], data[r["outcome"]][keep])
        for key, label in (("macro_auc", "auc_within"), ("pooled_auc", "auc_pooled")):
            require(round(result[key], 9) == r[label], "Direct pair enumeration failed.")
        details.append(dict(model=r["model"], outcome=r["outcome"], method=r["method"], step=201,
                            **{k: round(v, 9) for k, v in result.items()}))
    return details


def analyze(data, matrix):
    prior = {(int(r["training_seed"]), r["outcome"], r["method"], int(r["step"])): float(r["auc"])
             for r in rows(INPUTS[2])}
    point = {(int(r["training_seed"]), r["outcome"], r["method"]): float(r["spearman"])
             for r in rows(INPUTS[1]) if r["spearman"]}
    metrics = ["auc", "rho_binary", "rho_negative_confidence"]
    out = []
    for seed in MODELS:
        pick = data["training_seed"] == seed
        digit = data["digit"][pick]
        rms = [i for i, (k, step) in enumerate(TERMS) if k == "rms"]
        fields = TERMS + [("weak", step) for step in GRID]
        x = np.column_stack([matrix[pick], -matrix[pick][:, rms]])
        for outcome in ("wrong", "second_judge", "reject", "fragment"):
            y = data[outcome][pick]
            field = {"wrong": "lenet_p", "second_judge": "resnet_p"}.get(outcome)
            z = data[field][pick] if field else None
            pooled = measures(x, y, z)
            within = np.mean([measures(x[digit == d], y[digit == d], z[digit == d] if field else None)
                              for d in range(10)], axis=0)
            for i, (method, step) in enumerate(fields):
                key = seed, outcome, method
                require(abs(prior[(*key, step)]-within[i, 0]) < 1e-12, "Original grid disagreement.")
                if step == 201 and field:
                    require(abs(point[key]-within[i, 2]) < 1e-12, "Original rank correlation changed.")
                row = dict(model=seed, outcome=outcome, method=method, step=step, n=len(y), digits=10)
                for j, metric in enumerate(metrics):
                    a, b = within[i, j], pooled[i, j]
                    for name, value in (("within", a), ("pooled", b), ("pooled_minus_within", b-a)):
                        row[metric+"_"+name] = "" if np.isnan(value) else round(float(value), 9)
                out.append(row)
    return out


def main(action):
    if action == "smoke":
        x = np.array([0, 0, 1, 1])[:, None]
        result = measures(x, x[:, 0], 1-x[:, 0])
        np.testing.assert_allclose(result, np.ones((1, 3)))
        np.testing.assert_allclose(measures(-x, x[:, 0])[:, :2], [[0, -1]])
        source_data()
        print("Direction, ties and parent IDs passed.")
        return
    data = source_data()
    matrix = portable(data, action)
    out = analyze(data, matrix)
    info = record(__file__, "python -m scripts.final_checks.pooling save", INPUTS+[DIGEST, SOURCE])
    info.update(smoke="python -m scripts.final_checks.pooling smoke", models=MODELS, evaluation=DESIGN["evaluation"],
                scope="Expanded proposal diagnostic. All archived training-free grid scores. No fit or search.",
                scores="Dense within-model ranks per signal and checkpoint. Weak is negative RMS. Hal missing at 1.",
                labels="Binary outcomes for each endpoint. Negative target confidence for wrong-digit outcomes.",
                breakdown="Post hoc enumeration of all same- and different-digit outcome pairs at step 201.",
                aggregation="Compute midranks per digit before averaging all ten. Pool only within model.",
                recheck="With local source NPZs, check also matches the portable ranks to the original archives.")
    emit("composition.csv", decompose(data, matrix, out), action)
    emit("pooling.csv", out, action)
    emit("pooling.json", info, action)
    print("Reproduced", len(out), "grid comparisons.")


if __name__ == "__main__":
    cli(__doc__, main)
