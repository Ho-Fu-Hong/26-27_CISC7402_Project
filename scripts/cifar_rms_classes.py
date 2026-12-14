"""Descriptive class table for the locked CIFAR-10 decisions. No new model outputs."""
import numpy as np

from scripts.cifar_rms_analysis import (CLASSES, KS, OUT, POLICIES, changes, check_decisions,
                                         classifier_rows, correct, summary_table, write)


def class_results():
    items = [r for r in classifier_rows("confirmation") if r["arm"] == "trained"]
    by_seed = {r["seed"]: r for r in items}
    choices = check_decisions()
    results = []
    for k in KS:
        for name in POLICIES:
            for label in CLASSES:
                groups = [g for g in choices if g["target"] == label and int(g["k"]) == k]
                first = [by_seed[g["first"]] for g in groups]
                chosen = [by_seed[g[name]] for g in groups]
                all_images = [r for r in items if r["target"] == label]
                reference = correct(first)
                matches = correct(chosen)
                stats = summary_table(chosen)[-1]
                results.append(dict(k=k, policy=name, target=label, n=len(groups),
                                    first=int(reference.sum()), uniform=float(correct(all_images).sum() / k),
                                    retained=int(matches.sum()), **changes(reference, matches),
                                    unclear=stats["unclear"], wrong=stats["visual_wrong"],
                                    airbench=stats["airbench"], mean_top1=stats["mean_top1"],
                                    airbench_only=stats["airbench_only"], visual_only=stats["visual_only"]))
    return results


def confidence():
    items = [r for r in classifier_rows("confirmation") if r["arm"] == "trained"]
    rows = []
    for label in [*CLASSES, "all"]:
        group = [r for r in items if label == "all" or r["target"] == label]
        hits = correct(group).astype(bool)
        machine = correct(group, "predicted").astype(bool)
        conf = np.array([float(r["confidence"]) for r in group])
        for status, mask in [("all", np.ones_like(hits)), ("both", hits & machine),
                             ("airbench_only", ~hits & machine), ("visual_only", hits & ~machine),
                             ("neither", ~hits & ~machine)]:
            values = conf[mask]
            rows.append(dict(target=label, status=status, count=len(values),
                             mean=float(values.mean()) if len(values) else None,
                             median=float(np.median(values)) if len(values) else None,
                             maximum=float(values.max()) if len(values) else None,
                             at_least_90=int((values >= 0.9).sum())))
    return rows


if __name__ == "__main__":
    write(OUT / "per_class.csv", class_results())
    write(OUT / "confidence.csv", confidence())
