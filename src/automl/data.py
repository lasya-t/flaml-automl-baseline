"""Churn data with interactions a linear model can't see, categoricals, and one leaky column.

`retention_call` records whether the retention team phoned the customer. They only phone customers who
have already asked to leave, so the column is filled in *after* the outcome. It is in the extract
because it lives in the same CRM table. Train/test is split by time: the test set is the last quarter.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORICAL = ["plan", "region", "device_brand", "contract"]


def load(n: int = 60_000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "quarter": rng.integers(0, 8, n),
        "tenure_months": rng.gamma(2, 14, n).round(),
        "monthly_bill": rng.normal(65, 22, n).clip(15, 200).round(2),
        "data_gb": rng.lognormal(2.4, 0.7, n).round(1),
        "support_calls_90d": rng.poisson(1.1, n),
        "dropped_calls_30d": rng.poisson(2.0, n),
        "late_payments_12m": rng.poisson(0.4, n),
        "household_lines": rng.integers(1, 6, n),
        "device_age_months": rng.integers(0, 60, n),
        "plan": rng.choice(["basic", "plus", "max", "prepaid"], n, p=[.35, .3, .15, .2]),
        "region": rng.choice(["north", "south", "east", "west"], n),
        "device_brand": rng.choice(["a", "b", "c", "d", "e"], n, p=[.4, .3, .15, .1, .05]),
        "contract": rng.choice(["month", "1y", "2y"], n, p=[.5, .3, .2]),
    })
    z = (-1.7 + 0.5 * df.support_calls_90d + 0.25 * np.maximum(df.dropped_calls_30d - 3, 0)
         - 0.025 * df.tenure_months + 0.5 * df.late_payments_12m
         # interactions: an old phone on a data-heavy plan, and a big bill on a month-to-month contract
         + 1.6 * ((df.device_age_months > 36) & (df.data_gb > 15))
         + 0.03 * (df.monthly_bill - 65) * (df.contract == "month")
         - 0.25 * (df.household_lines - 1) + np.where(df.plan == "prepaid", 0.6, 0.0)
         - np.select([df.contract == "1y", df.contract == "2y"], [0.6, 1.2], 0.0))
    df["p_true"] = 1 / (1 + np.exp(-z))  # kept to measure the best achievable AUC, never a feature
    df["churned"] = (rng.random(n) < df.p_true).astype(int)
    df["retention_call"] = ((df.churned == 1) & (rng.random(n) < 0.7)) | (rng.random(n) < 0.03)
    df["retention_call"] = df.retention_call.astype(int)
    for c in CATEGORICAL:
        df[c] = df[c].astype("category")
    return df


def split(df: pd.DataFrame, leaky: bool = False):
    feats = [c for c in df.columns if c not in ("churned", "quarter", "retention_call", "p_true")]
    if leaky:
        feats.append("retention_call")
    train, test = df[df.quarter < 7], df[df.quarter == 7]
    return train[feats], train.churned, test[feats], test.churned
