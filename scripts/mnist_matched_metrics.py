"""Within-digit estimates, paired uncertainty and held-out selection for the matched MNIST study."""
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts.mnist_robustness import GRID, INDEX, P, STEP


def sample_counts(rng, n, repeats):
    """Row zero uses all rows once. Subsequent counts encode resampling with replacement."""
    draws = rng.integers(n, size=(repeats, n))
    offsets = np.arange(repeats)[:, None] * n
    counts = np.bincount((draws + offsets).ravel(), minlength=n * repeats)
    return np.vstack([np.ones(n), counts.reshape(repeats, n)])


def auc_draws(matrix, digits, bad, repeats):
    """Paired class/outcome bootstrap equivalent to reranking, including ties."""
    rng = np.random.default_rng(P["bootstrap_seed"])
    valid = np.isfinite(matrix).all(axis=0)
    work = matrix[:, valid]
    totals = np.zeros((repeats + 1, work.shape[1]))
    used = 0
    for digit in np.unique(digits):
        pos = work[(digits == digit) & bad]
        neg = work[(digits == digit) & ~bad]
        if not len(pos) or not len(neg):
            continue
        bp = sample_counts(rng, len(pos), repeats)
        bn = sample_counts(rng, len(neg), repeats)
        for j in range(work.shape[1]):
            a, b = pos[:, j, None], neg[None, :, j]
            wins = (a > b) + 0.5 * (a == b)
            totals[:, j] += np.einsum("ij,ij->i", bp @ wins, bn) / (len(pos) * len(neg))
        used += 1
    output = np.full((repeats + 1, matrix.shape[1]), np.nan)
    if used:
        output[:, valid] = totals / used
    return output, used


def bounds(draws):
    return list(map(float, np.quantile(draws, [0.025, 0.975])))


def warning(runs):
    valid = np.isfinite(runs[0])
    if not valid.any():
        return None, None
    width = float(np.quantile(np.abs(runs[1:, valid] - runs[0, valid]).max(1), 0.95))
    above = runs[0] - width > 0.5
    adjacent = np.flatnonzero(above[:-1] & above[1:])
    return (int(GRID[adjacent[0]]) if len(adjacent) else None), width


def rank_correlation(score, target, digits):
    values = []
    for digit in np.unique(digits):
        mask = digits == digit
        if np.ptp(score[mask]) > 0 and np.ptp(target[mask]) > 0:
            values.append(spearmanr(score[mask], target[mask]).statistic)
    return (float(np.mean(values)) if values else None), len(values)


@threadpool_limits.wrap(limits=1)
def fit_probes(fit, evaluation):
    """Only training features and wrong-digit labels enter fitting."""
    if np.intersect1d(fit["seeds"], evaluation["seeds"]).size:
        raise ValueError("Overlapping generation seeds for probe evaluation.")
    cfg = P["probe"]
    x, z = fit["features"], evaluation["features"]
    y = fit["lenet_pred"] != fit["digits"]
    if np.unique(y).size != 2:
        raise ValueError("Cannot train probes on a single outcome.")
    logits = []
    for j in range(len(GRID)):
        classifier = make_pipeline(StandardScaler(), LogisticRegression(C=cfg["C"], max_iter=cfg["max_iter"]))
        classifier.fit(x[:, j], y)
        logits.append(classifier.decision_function(z[:, j]))
    scaler = StandardScaler().fit(x[:, INDEX])
    network = MLPClassifier(hidden_layer_sizes=(cfg["mlp_width"],), alpha=cfg["alpha"],
                            batch_size=cfg["batch_size"], learning_rate_init=cfg["lr"],
                            random_state=cfg["mlp_seed"], early_stopping=False)
    features = scaler.transform(x[:, INDEX])
    for _ in range(cfg["mlp_epochs"]):
        network.partial_fit(features, y, classes=[False, True])
    scores = network.predict_proba(scaler.transform(z[:, INDEX]))[:, 1]
    return np.stack(logits, axis=1), scores


def pair_indices(seeds, digits):
    ordered = np.lexsort((seeds, digits))
    a, b = ordered[::2], ordered[1::2]
    if len(a) != len(b) or (digits[a] != digits[b]).any() or np.unique(seeds).size != len(seeds):
        raise ValueError("Expected disjoint pairs within digits.")
    return a, b


def selection(seeds, digits, score, bad, repeats, step=STEP):
    """All policies use the same paired candidates and random draws."""
    a, b = pair_indices(seeds, digits)
    if not np.isfinite(score).all():
        raise ValueError("Unscored candidate.")
    tie = score[a] == score[b]
    coin = np.random.default_rng(P["tie_seed"]).integers(2, size=len(a))
    selected = np.where((score[b] < score[a]) | (tie & (coin == 1)), b, a)
    uniform = np.random.default_rng(P["selection_seed"]).integers(2, size=len(a))
    rand = np.where(uniform == 1, b, a)
    fail = bad.astype(int)
    expected = (fail[a] + fail[b]) / 2
    vs_random = fail[rand] - fail[selected]
    delta = np.column_stack([expected - fail[selected], vs_random])
    rng = np.random.default_rng(P["policy_bootstrap_seed"])
    boot = np.zeros((repeats, 2))
    for digit in np.unique(digits):
        idx = np.flatnonzero(digits[a] == digit)
        draws = rng.choice(idx, (repeats, len(idx)))
        boot += delta[draws].sum(1)
    boot *= 100 / len(a)
    lo, hi = bounds(boot[:, 0])
    low, high = bounds(boot[:, 1])
    return dict(pairs=len(a), ties=int(tie.sum()), selected_wrong=int(fail[selected].sum()),
                expected_wrong=float(expected.sum()), expected_gain_pp=float(100 * delta[:, 0].mean()),
                expected_low=lo, expected_high=hi, random_wrong=int(fail[rand].sum()),
                gains=int((vs_random > 0).sum()), losses=int((vs_random < 0).sum()),
                net=int(vs_random.sum()), random_gain_pp=float(100 * vs_random.mean()),
                random_low=low, random_high=high, oracle_wrong=int((bad[a] & bad[b]).sum()),
                conditional_calls=P["timesteps"] + step)
