"""Within-class RGB dispersion versus exact uniform retention over the same pools."""
import argparse
import hashlib

import numpy as np

from .common import (CFG, NAMES, OUT, PROBE, RGB, emit, groups, hits, manifest, policy_seeds, read,
                     require, rows, sha, visual)

PANELS = {"transfer": (RGB, "trained", "trained_images.npz"), "probe": (PROBE, "baseline", "baseline.npz")}
DISTS = OUT / "pixel_distances.csv"
DEN = {"rgb": 32*32*3*255**2, "coarse": 8*8*3*(16*255)**2}


def squared(x):
    flat = x.reshape(len(x), -1).astype(np.float64)
    gram = flat @ flat.T
    dist = gram.diagonal()[:, None] + gram.diagonal()[None, :] - 2*gram
    require((dist >= 0).all() and (dist == np.rint(dist)).all(), "Expected exact integers.")
    return dist.astype(np.int64)


def extract():
    records, paths = [], []
    for panel, (folder, arm, archive) in PANELS.items():
        log = read(folder / "confirmation_suffix.json")
        path = folder / "local/confirmation" / archive
        require(sha(path) == log["outputs"][arm], "Image archive changed.")
        paths.append(path)
        labels = visual(folder, "confirmation", arm)
        with np.load(path) as raw:
            np.testing.assert_array_equal(raw["seeds"], [int(r["seed"]) for r in labels])
            pixels = raw["pixels"]
        require(pixels.shape == (len(labels), 32, 32, 3) and pixels.dtype == np.uint8, "Invalid RGB input.")
        require([hashlib.sha256(im.tobytes()).hexdigest() for im in pixels]
                == [r["pixel_sha256"] for r in labels], "Rating-to-pixel mismatch.")
        for c, name in enumerate(NAMES):
            x = pixels[c::10]
            coarse = x.reshape(len(x), 8, 4, 8, 4, 3).sum(axis=(2, 4))
            full, small = squared(x), squared(coarse)
            for i, j in zip(*np.triu_indices(len(x), 1)):
                records.append(dict(panel=panel, label=name, i=i, j=j, rgb=full[i, j], coarse=small[i, j]))
    return records, paths


def matrix(part, size, key):
    i, j = np.triu_indices(size, 1)
    require([(int(r["i"]), int(r["j"])) for r in part] == list(zip(i, j)), "Missing or duplicate distances.")
    mat = np.zeros((size, size))
    values = np.array([int(r[key]) for r in part])
    require(((values >= 0) & (values <= DEN[key])).all(), "Distance out of range.")
    mat[i, j] = mat[j, i] = values / DEN[key]
    return mat


def pool_distances(d, k, choices):
    """Average over unordered distinct pools. The uniform expectation includes every cross-pool pair."""
    m, rem = divmod(len(d), k)
    require(not rem and m >= 2 and len(choices) == m, "Insufficient pools.")
    require(np.array_equal(choices // k, np.arange(m)), "Wrong pool.")
    i, j = np.triu_indices(m, 1)
    uniform = d.reshape(m, k, m, k).mean(axis=(1, 3))[i, j].mean()
    selected = d[choices[i], choices[j]].mean()
    return float(selected), float(uniform)


def summarize(records):
    table, detail = [], []
    for panel, (folder, arm, _) in PANELS.items():
        y = hits(visual(folder, "confirmation", arm))
        size = len(y)//10
        matrices = {}
        for label in NAMES:
            part = [r for r in records if r["panel"] == panel and r["label"] == label]
            matrices[label] = {key: matrix(part, size, key) for key in DEN}
        for k in CFG["diversity"]["k"]:
            g = groups(len(y), k)
            for rule, idx in policy_seeds(folder, k).items():
                for key in CFG["diversity"]["features"]:
                    block = []
                    for c, name in enumerate(NAMES):
                        a, b = pool_distances(matrices[name][key], k, idx[c]//10)
                        block.append((a, b))
                        detail.append(dict(panel=panel, k=k, policy=rule, scale=key, label=name,
                            n=len(idx[c]), selected=a, uniform=b, relative_pct=100*(a/b-1)))
                    chosen, uniform = np.mean(block, axis=0)
                    table.append(dict(panel=panel, k=k, policy=rule, scale=key, n=idx.size,
                        hits=int(y[idx].sum()), uniform_hits=float(y[g].mean(axis=2).sum()),
                        selected=float(chosen), uniform=float(uniform), relative_pct=float(100*(chosen/uniform-1)),
                        classes_lower=sum(a < b for a, b in block)))
    return table, detail


def smoke():
    d = squared(np.array([[0], [1], [4], [5]]))
    result = pool_distances(d, 2, np.array([1, 2]))
    np.testing.assert_allclose(result, [9, (16+25+9+16)/4])
    print("Exact uniform smoke passed.")


def main(action):
    if action == "smoke":
        smoke()
        return
    check = action != "save"
    if action == "check":
        log = read(OUT / "diversity.json")
        records = rows(DISTS, log["distances_sha256"])
    else:
        records, paths = extract()
        emit(DISTS.name, records, check)
        info = manifest(__file__, "save", paths + [f / p for f in (RGB, PROBE)
                        for p in ("choices.csv", "confirmation_visual.csv")])
        emit("diversity.json", dict(**info, denominators=DEN, distances_sha256=sha(DISTS),
             smoke="python -m scripts.audit.diversity smoke", pairs=len(records)), check)
    table, detail = summarize(records)
    emit("diversity.csv", table, check)
    emit("diversity_classes.csv", detail, check)
    print(len(records), "within-class distances,", len(table), "policy summaries.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["smoke", "save", "check", "check-images"])
    main(parser.parse_args().action)
