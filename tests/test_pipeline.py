"""Fast smoke tests on synthetic data shaped like the real dataset (no download needed)."""
import numpy as np
import pandas as pd
import pytest

from crisk import data as D
from crisk.models import MLPClassifier, MLPConfig, gradient_boosting, logistic_regression
from crisk.robustness import SCENARIOS


def synthetic(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"ID": np.arange(n)})
    df["LIMIT_BAL"] = rng.integers(10, 500, n) * 1000
    df["SEX"] = rng.integers(1, 3, n)
    df["EDUCATION"] = rng.integers(0, 7, n)
    df["MARRIAGE"] = rng.integers(0, 4, n)
    df["AGE"] = rng.integers(21, 75, n)
    for c in D.PAY_STATUS:
        df[c] = rng.integers(-2, 4, n)
    for c in D.BILL + D.PAID:
        df[c] = rng.integers(-1000, 100000, n)
    logit = 0.8 * df["PAY_0"] - 0.000004 * df["LIMIT_BAL"] - 1
    df[D.TARGET] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


def test_validate_rejects_missing_column():
    with pytest.raises(ValueError):
        D.validate(synthetic().drop(columns=["AGE"]))


def test_clean_folds_unknown_codes():
    df = D.clean(synthetic())
    assert set(df["EDUCATION"]) <= {1, 2, 3, 4}
    assert set(df["MARRIAGE"]) <= {1, 2, 3}


def test_split_is_stratified_and_disjoint():
    df = D.clean(synthetic())
    sp = D.split(df, 0.2, 0.15, seed=0)
    idx = [set(x.index) for x in (sp.X_train, sp.X_val, sp.X_test)]
    assert not (idx[0] & idx[1]) and not (idx[0] & idx[2]) and not (idx[1] & idx[2])
    assert abs(sp.y_test.mean() - df[D.TARGET].mean()) < 0.02


def test_models_learn_signal():
    from sklearn.metrics import roc_auc_score

    df = D.clean(synthetic(3000))
    sp = D.split(df, 0.2, 0.15, seed=0)
    lr = logistic_regression(0).fit(sp.X_train, sp.y_train)
    gbm = gradient_boosting(0).fit(sp.X_train.to_numpy(), sp.y_train)
    mlp = MLPClassifier(MLPConfig(max_epochs=15, patience=5), 0).fit(sp.X_train, sp.y_train, sp.X_val, sp.y_val)
    for p in (
        lr.predict_proba(sp.X_test)[:, 1],
        gbm.predict_proba(sp.X_test.to_numpy())[:, 1],
        mlp.predict_proba(sp.X_test)[:, 1],
    ):
        assert roc_auc_score(sp.y_test, p) > 0.7
    assert mlp.temperature > 0


def test_mlp_is_deterministic_for_a_seed():
    df = D.clean(synthetic())
    sp = D.split(df, 0.2, 0.15, seed=0)
    a = MLPClassifier(MLPConfig(max_epochs=3), 7).fit(sp.X_train, sp.y_train, sp.X_val, sp.y_val)
    b = MLPClassifier(MLPConfig(max_epochs=3), 7).fit(sp.X_train, sp.y_train, sp.X_val, sp.y_val)
    np.testing.assert_allclose(a.predict_proba(sp.X_test), b.predict_proba(sp.X_test), atol=1e-6)


def test_robustness_scenarios_preserve_shape():
    X = D.clean(synthetic())[D.NUMERIC + D.CATEGORICAL]
    for fn in SCENARIOS.values():
        out = fn(X, 0)
        assert out.shape == X.shape and not out.isna().any().any()
