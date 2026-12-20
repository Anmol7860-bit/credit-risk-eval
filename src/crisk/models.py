"""Models: logistic regression and gradient boosting baselines, and a PyTorch tabular MLP."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from torch import nn

from .data import BILL, CATEGORICAL, NUMERIC, PAID


def signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


MONEY = ["LIMIT_BAL", *BILL, *PAID]
OTHER_NUM = [c for c in NUMERIC if c not in MONEY]


def _numeric_block():
    return ColumnTransformer(
        [
            ("money", Pipeline([("log", FunctionTransformer(signed_log1p)), ("sc", StandardScaler())]), MONEY),
            ("num", StandardScaler(), OTHER_NUM),
        ]
    )


def logistic_regression(seed: int) -> Pipeline:
    pre = ColumnTransformer(
        [
            ("num", _numeric_block(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000, C=1.0, random_state=seed))])


def gradient_boosting(seed: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=400,
        max_leaf_nodes=31,
        early_stopping=True,
        validation_fraction=0.15,
        categorical_features=[NUMERIC.__len__() + i for i in range(len(CATEGORICAL))],
        random_state=seed,
    )


# ---------------------------------------------------------------- PyTorch tabular MLP


class TabularMLP(nn.Module):
    """MLP over standardized numeric features plus learned embeddings for categorical ones."""

    def __init__(self, n_num: int, cardinalities: list[int], emb_dim: int, hidden: list[int], dropout: float):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(c, emb_dim) for c in cardinalities])
        layers, d = [], n_num + emb_dim * len(cardinalities)
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embs)]
        return self.net(torch.cat([x_num, *embs], dim=1)).squeeze(1)


@dataclass
class MLPConfig:
    emb_dim: int = 4
    hidden: list[int] = field(default_factory=lambda: [128, 64])
    dropout: float = 0.2
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 256
    max_epochs: int = 60
    patience: int = 8


class MLPClassifier:
    """sklearn-style wrapper: fit on train, early-stop on validation PR-AUC, temperature-scale on validation."""

    def __init__(self, cfg: MLPConfig, seed: int):
        self.cfg, self.seed = cfg, seed
        self.temperature = 1.0
        self.history: list[dict] = []

    # preprocessing ------------------------------------------------------
    def _fit_pre(self, X: pd.DataFrame):
        self.num_pre = _numeric_block().fit(X[NUMERIC])
        self.cat_levels = {c: sorted(X[c].unique().tolist()) for c in CATEGORICAL}

    def _tensors(self, X: pd.DataFrame):
        x_num = torch.tensor(self.num_pre.transform(X[NUMERIC]), dtype=torch.float32)
        cat = []
        for c in CATEGORICAL:
            lookup = {v: i for i, v in enumerate(self.cat_levels[c])}
            cat.append(X[c].map(lookup).fillna(0).astype(int).to_numpy())
        x_cat = torch.tensor(np.stack(cat, axis=1), dtype=torch.long)
        return x_num, x_cat

    # training -----------------------------------------------------------
    def fit(self, X_tr, y_tr, X_val, y_val):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self._fit_pre(X_tr)
        xn, xc = self._tensors(X_tr)
        y = torch.tensor(y_tr, dtype=torch.float32)
        vn, vc = self._tensors(X_val)
        c = self.cfg
        self.model = TabularMLP(xn.shape[1], [len(self.cat_levels[k]) for k in CATEGORICAL], c.emb_dim, c.hidden, c.dropout)
        opt = torch.optim.AdamW(self.model.parameters(), lr=c.lr, weight_decay=c.weight_decay)
        loss_fn = nn.BCEWithLogitsLoss()
        gen = torch.Generator().manual_seed(self.seed)
        best, best_state, bad = -1.0, None, 0
        for epoch in range(c.max_epochs):
            self.model.train()
            perm = torch.randperm(len(y), generator=gen)
            total = 0.0
            for i in range(0, len(y), c.batch_size):
                b = perm[i : i + c.batch_size]
                opt.zero_grad()
                loss = loss_fn(self.model(xn[b], xc[b]), y[b])
                loss.backward()
                opt.step()
                total += loss.item() * len(b)
            val_logits = self._logits(vn, vc)
            val_ap = average_precision_score(y_val, torch.sigmoid(val_logits).numpy())
            self.history.append({"epoch": epoch + 1, "train_loss": total / len(y), "val_pr_auc": float(val_ap)})
            if val_ap > best + 1e-4:
                best, best_state, bad = val_ap, copy.deepcopy(self.model.state_dict()), 0
            else:
                bad += 1
                if bad >= c.patience:
                    break
        self.model.load_state_dict(best_state)
        self.best_epoch = int(np.argmax([h["val_pr_auc"] for h in self.history]) + 1)
        self._fit_temperature(self._logits(vn, vc), torch.tensor(y_val, dtype=torch.float32))
        return self

    @torch.no_grad()
    def _logits(self, xn, xc):
        self.model.eval()
        return self.model(xn, xc)

    def _fit_temperature(self, logits: torch.Tensor, y: torch.Tensor):
        """Temperature scaling (Guo et al., 2017): one scalar, fit on validation NLL."""
        log_t = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)
        loss_fn = nn.BCEWithLogitsLoss()

        def closure():
            opt.zero_grad()
            loss = loss_fn(logits / log_t.exp(), y)
            loss.backward()
            return loss

        opt.step(closure)
        self.temperature = float(log_t.exp().item())

    def predict_proba(self, X: pd.DataFrame, calibrated: bool = True) -> np.ndarray:
        xn, xc = self._tensors(X)
        logits = self._logits(xn, xc)
        if calibrated:
            logits = logits / self.temperature
        p = torch.sigmoid(logits).numpy()
        return np.stack([1 - p, p], axis=1)
