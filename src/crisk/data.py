"""Load, validate and split the UCI 'default of credit card clients' dataset.

30,000 Taiwanese credit card holders (Apr-Sep 2005), 23 features, binary target:
default on the next month's payment. Source mirror: FederatedAI/FATE on GitHub.
"""
from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_URL = (
    "https://raw.githubusercontent.com/FederatedAI/FATE/master/examples/data/UCI_Credit_Card.csv"
)
DATA_SHA256 = "a0f0ab49d6326671d6cd83be5c88dcf18007025fe9a53ecd699119c871176ca1"
TARGET = "default.payment.next.month"

CATEGORICAL = ["SEX", "EDUCATION", "MARRIAGE"]
PAY_STATUS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL = [f"BILL_AMT{i}" for i in range(1, 7)]
PAID = [f"PAY_AMT{i}" for i in range(1, 7)]
NUMERIC = ["LIMIT_BAL", "AGE", *PAY_STATUS, *BILL, *PAID]


def download(path: str | Path, url: str = DATA_URL, sha256: str = DATA_SHA256) -> Path:
    """Download the CSV once and verify its checksum so every run uses identical data."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != sha256:
        raise ValueError(f"Checksum mismatch for {path}: {digest}")
    return path


def load(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    validate(df)
    df = clean(df)
    return df


def validate(df: pd.DataFrame) -> None:
    """Schema checks that fail loudly instead of training on bad data."""
    missing = set(NUMERIC + CATEGORICAL + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if df[NUMERIC + CATEGORICAL + [TARGET]].isna().any().any():
        raise ValueError("Unexpected missing values")
    if not set(df[TARGET].unique()) <= {0, 1}:
        raise ValueError("Target must be binary 0/1")
    if df["ID"].duplicated().any():
        raise ValueError("Duplicate customer IDs")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fold undocumented category codes into 'other', as the dataset documentation describes."""
    df = df.copy()
    df["EDUCATION"] = df["EDUCATION"].where(df["EDUCATION"].isin([1, 2, 3]), 4)  # 0,5,6 -> other
    df["MARRIAGE"] = df["MARRIAGE"].where(df["MARRIAGE"].isin([1, 2]), 3)  # 0 -> other
    df["SEX"] = df["SEX"].astype(int)
    return df


@dataclass
class Split:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray


def split(df: pd.DataFrame, test_size: float, val_size: float, seed: int) -> Split:
    """Stratified train / validation / test split. The test set is touched only once, at the end."""
    X = df[NUMERIC + CATEGORICAL]
    y = df[TARGET].to_numpy()
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )
    rel_val = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=rel_val, stratify=y_tmp, random_state=seed
    )
    return Split(X_train, X_val, X_test, y_train, y_val, y_test)


def age_band(age: pd.Series) -> pd.Series:
    return pd.cut(age, bins=[0, 29, 39, 49, 200], labels=["<30", "30-39", "40-49", "50+"])
