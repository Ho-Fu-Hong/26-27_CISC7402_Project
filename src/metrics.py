"""Evaluation of a per-sample score against bad/good labels.

Higher score is read as "more likely bad". Within-condition metrics compare only seeds that
share a class, so differences between classes cannot inflate them.
"""
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


def auc_pooled(score, bad):
    bad = np.asarray(bad, dtype=bool)
    if bad.all() or (~bad).all():
        return float("nan")
    return float(roc_auc_score(bad, score))


def auc_within(score, bad, groups):
    """Mean AUC over groups that contain both bad and good samples; also returns how many groups counted."""
    score, bad, groups = np.asarray(score), np.asarray(bad, dtype=bool), np.asarray(groups)
    vals = [auc_pooled(score[groups == g], bad[groups == g]) for g in np.unique(groups)]
    vals = [v for v in vals if not np.isnan(v)]
    return (float(np.mean(vals)) if vals else float("nan")), len(vals)


def spearman_within(score, target, groups):
    """Mean Spearman correlation between score and a continuous target, computed per group."""
    score, target, groups = np.asarray(score), np.asarray(target), np.asarray(groups)
    vals = []
    for g in np.unique(groups):
        m = groups == g
        if m.sum() >= 3 and np.std(score[m]) > 0 and np.std(target[m]) > 0:
            vals.append(spearmanr(score[m], target[m]).statistic)
    return (float(np.mean(vals)) if vals else float("nan")), len(vals)


def removal_retention(score, bad, threshold):
    """Aithal et al. (2024) style: share of bad samples removed and good samples kept at a threshold."""
    score, bad = np.asarray(score), np.asarray(bad, dtype=bool)
    removed = float((score[bad] > threshold).mean()) if bad.any() else float("nan")
    retained = float((score[~bad] <= threshold).mean()) if (~bad).any() else float("nan")
    return removed, retained
