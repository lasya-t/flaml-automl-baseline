from __future__ import annotations

import lightgbm as lgb
import pandas as pd
from sklearn.metrics import roc_auc_score

from automl.data import load, split
from automl.run import baselines, flaml, importances


def ceiling(df) -> float:
    test = df[df.quarter == 7]
    return round(roc_auc_score(test.churned, test.p_true), 4)


def budgets(df, budgets=(10, 30, 90)) -> pd.DataFrame:
    Xtr, ytr, Xte, yte = split(df)
    rows = [{"model": "true probabilities (ceiling)", "test_auc": ceiling(df)}] + baselines(Xtr, ytr, Xte, yte)
    for b in budgets:
        rows.append(flaml(Xtr, ytr, Xte, yte, b)[0])
    return pd.DataFrame(rows)


def seeds(df, budget: float = 30, n: int = 3) -> pd.DataFrame:
    """How much the AutoML result moves between seeds, next to LightGBM defaults with different seeds."""
    Xtr, ytr, Xte, yte = split(df)
    rows = []
    for s in range(n):
        r, _ = flaml(Xtr, ytr, Xte, yte, budget, seed=s)
        rows.append({"seed": s, **r})
        m = lgb.LGBMClassifier(verbose=-1, random_state=s, subsample=0.8, subsample_freq=1).fit(Xtr, ytr)
        rows.append({"seed": s, "model": "LightGBM, defaults + bagging",
                     "test_auc": round(roc_auc_score(yte, m.predict_proba(Xte)[:, 1]), 4)})
    return pd.DataFrame(rows)


def leak(df, budget: float = 30) -> tuple[pd.DataFrame, pd.Series]:
    """With retention_call in the features. On the historical test quarter the column is filled in, so the
    score looks superb; at scoring time nobody has been called yet, so in production it is always 0."""
    Xtr, ytr, Xte, yte = split(df, leaky=True)
    r, a = flaml(Xtr, ytr, Xte, yte, budget)
    live = Xte.assign(retention_call=0)
    rows = [{"scored_on": "historical test quarter (leak present)", "test_auc": r["test_auc"],
             "validation_auc": r["validation_auc"]},
            {"scored_on": "as in production (retention_call = 0)",
             "test_auc": round(roc_auc_score(yte, a.predict_proba(live)[:, 1]), 4), "validation_auc": None}]
    return pd.DataFrame(rows), importances(a, Xtr.columns).head(5)


def main_data():
    return load()
