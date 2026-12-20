"""Evaluation metrics: discrimination, calibration, credit-risk KS, and group (slice) gaps."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> float:
    """ECE with equal-width bins: weighted mean |observed default rate - mean predicted PD|."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=True), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            ece += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(ece)


def ks_statistic(y: np.ndarray, p: np.ndarray) -> float:
    """Kolmogorov-Smirnov separation, the standard credit-scorecard metric (max TPR - FPR)."""
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Pick the decision threshold on validation data (never on test)."""
    grid = np.linspace(0.05, 0.95, 181)
    scores = [f1_score(y, p >= t, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def summary(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    pred = p >= threshold
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "ece": expected_calibration_error(y, p),
        "ks": ks_statistic(y, p),
        "threshold": threshold,
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
    }


def bootstrap_ci(y, p, metric=roc_auc_score, n: int = 1000, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap confidence interval for a test-set metric."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        vals.append(metric(y[i], p[i]))
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def group_report(y: np.ndarray, p: np.ndarray, groups: pd.Series, threshold: float) -> dict:
    """Per-group metrics plus the largest between-group gaps.

    - flag_rate gap ~ demographic parity difference (who gets flagged as high risk)
    - TPR gap ~ equal opportunity difference (defaulters caught, by group)
    - FPR gap (good payers wrongly flagged, by group)
    """
    y, p = np.asarray(y), np.asarray(p)
    groups = pd.Series(np.asarray(groups)).astype(str)
    rows = {}
    for g in sorted(groups.unique()):
        m = (groups == g).to_numpy()
        yt, pt = y[m], p[m]
        pred = pt >= threshold
        rows[g] = {
            "n": int(m.sum()),
            "default_rate": float(yt.mean()),
            "flag_rate": float(pred.mean()),
            "tpr": float(pred[yt == 1].mean()) if (yt == 1).any() else float("nan"),
            "fpr": float(pred[yt == 0].mean()) if (yt == 0).any() else float("nan"),
            "roc_auc": float(roc_auc_score(yt, pt)) if 0 < yt.mean() < 1 else float("nan"),
            "ece": expected_calibration_error(yt, pt),
        }

    def gap(key):
        vals = [r[key] for r in rows.values() if not np.isnan(r[key])]
        return float(max(vals) - min(vals)) if vals else float("nan")

    return {
        "groups": rows,
        "gaps": {k: gap(k) for k in ["flag_rate", "tpr", "fpr", "roc_auc", "ece"]},
    }
