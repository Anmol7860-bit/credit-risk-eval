"""Stress tests: how much does performance drop when inputs are noisy or partly missing?"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import BILL, PAID


def money_noise(X: pd.DataFrame, rel_sd: float, seed: int) -> pd.DataFrame:
    """Multiplicative noise on bill and payment amounts (e.g. 10% reporting error)."""
    rng = np.random.default_rng(seed)
    X = X.copy()
    cols = ["LIMIT_BAL", *BILL, *PAID]
    X[cols] = X[cols] * rng.lognormal(0.0, rel_sd, size=X[cols].shape)
    return X


def drop_latest_status(X: pd.DataFrame) -> pd.DataFrame:
    """Simulate a stale record: the most recent repayment status (PAY_0) is unavailable (set to 0, 'paid on time')."""
    X = X.copy()
    X["PAY_0"] = 0
    return X


SCENARIOS = {
    "money_noise_10pct": lambda X, seed: money_noise(X, 0.10, seed),
    "money_noise_25pct": lambda X, seed: money_noise(X, 0.25, seed),
    "latest_status_missing": lambda X, seed: drop_latest_status(X),
}
