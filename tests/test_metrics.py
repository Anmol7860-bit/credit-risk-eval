import numpy as np
import pandas as pd

from crisk import metrics as M


def test_ece_zero_for_perfectly_calibrated_bins():
    p = np.array([0.2] * 10 + [0.8] * 10)
    y = np.array([1, 1] + [0] * 8 + [1] * 8 + [0, 0])
    assert M.expected_calibration_error(y, p) < 1e-9


def test_ece_detects_overconfidence():
    y = np.array([0, 1] * 50)
    p = np.full(100, 0.95)
    assert abs(M.expected_calibration_error(y, p) - 0.45) < 1e-9


def test_ks_perfect_and_random():
    y = np.array([0] * 50 + [1] * 50)
    assert M.ks_statistic(y, np.linspace(0, 1, 100)) == 1.0
    rng = np.random.default_rng(0)
    assert M.ks_statistic(rng.integers(0, 2, 5000), rng.random(5000)) < 0.06


def test_group_report_gaps():
    y = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    p = np.array([0.9, 0.1, 0.9, 0.1, 0.9, 0.9, 0.1, 0.1])
    g = pd.Series(["a"] * 4 + ["b"] * 4)
    rep = M.group_report(y, p, g, threshold=0.5)
    assert rep["groups"]["a"]["tpr"] == 1.0 and rep["groups"]["b"]["tpr"] == 0.5
    assert abs(rep["gaps"]["tpr"] - 0.5) < 1e-9
    assert abs(rep["gaps"]["fpr"] - 0.5) < 1e-9


def test_threshold_tuned_in_range():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    p = np.clip(y * 0.6 + rng.random(500) * 0.4, 0, 1)
    t = M.best_f1_threshold(y, p)
    assert 0.05 <= t <= 0.95
