"""Post-confirmation check of digit-specific effects and within-digit pixel spread."""
import csv

import numpy as np

from scripts.mnist_budget import B, OUT, SEEDS, file_name, read, sha
from scripts.mnist_budget_report import chosen_errors, verify_gate, verify_outcomes


def expected_spread(pools):
    """Expected mean squared pixel distance between returns from two different pools."""
    x = np.asarray(pools, dtype=np.float64)
    if x.ndim < 3 or len(x) < 2 or x.shape[1] < 1 or not np.isfinite(x).all():
        raise ValueError("Expected at least two complete pools.")
    between = x.mean(axis=1).var(axis=0, ddof=1).mean()
    within = x.var(axis=1).mean()
    return float(2 * (between + within))


def risk_table():
    selected = verify_gate()
    digits, picks, labels = verify_outcomes("confirmation")
    decision = picks[selected]
    rows = []
    for i, model in enumerate(SEEDS):
        for digit in range(10):
            keep = digits == digit
            row = dict(model=model, digit=digit, pairs=int(keep.sum()), policy=selected)
            for judge, errors in labels.items():
                chosen = chosen_errors(errors, picks)[selected][i, keep]
                expected = errors[i, keep].mean(axis=-1)
                row[judge + "_expected"] = float(expected.sum())
                row[judge + "_wrong"] = int(chosen.sum())
                row[judge + "_reduction_pp"] = float(100 * (expected - chosen).mean())
            rows.append(row)
    return rows, digits, decision, labels


def audit():
    rows, digits, decision, labels = risk_table()
    manifest = read(OUT / "complete.json")
    first, count = B["confirmation"]
    for i, model in enumerate(SEEDS):
        path = file_name("confirmation", model, "final")
        if sha(path) != manifest[f"final_{model}_sha256"]:
            raise ValueError("Changed confirmation images.")
        with np.load(path) as data:
            np.testing.assert_array_equal(data["seeds"], first + np.arange(count))
            np.testing.assert_array_equal(data["digits"], np.arange(count) % 10)
            for judge, truth in labels.items():
                wrong = data[judge] != data["digits"]
                np.testing.assert_array_equal(wrong.reshape(-1, 10).T.reshape(-1, 2), truth[i])
            images = data["images"]
        for digit in range(10):
            pools = images[digit::10].reshape(-1, 2, 28, 28)
            chosen = pools[np.arange(len(pools)), decision[i, digits == digit]]
            expected, actual = expected_spread(pools), expected_spread(chosen[:, None])
            rows[i * 10 + digit].update(expected_msd=expected, retained_msd=actual,
                                       change_pct=100 * (actual / expected - 1))
    return rows


if __name__ == "__main__":
    rows = audit()
    with (OUT / "per_digit.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for k in ("lenet_reduction_pp", "resnet_reduction_pp", "change_pct"):
        values = np.array([r[k] for r in rows]).reshape(len(SEEDS), 10)
        print(k, "mean", values.mean(), "by digit", values.mean(0), "positive cells", int((values > 0).sum()))
