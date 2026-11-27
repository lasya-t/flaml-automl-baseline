"""Baselines and FLAML runs on the same split, all scored on the held-out last quarter."""
from __future__ import annotations

import os
import time
import warnings

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from flaml import AutoML  # noqa: E402
from sklearn.compose import make_column_transformer  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402

from automl.data import CATEGORICAL  # noqa: E402

ESTIMATORS = ["lgbm", "rf", "extra_tree", "xgboost", "lrl1"]


def baselines(Xtr, ytr, Xte, yte) -> list[dict]:
    num = [c for c in Xtr.columns if c not in CATEGORICAL]
    models = {
        "logistic regression": make_pipeline(
            make_column_transformer((StandardScaler(), num), (OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)),
            LogisticRegression(max_iter=3000)),
        "HistGradientBoosting, defaults": HistGradientBoostingClassifier(categorical_features="from_dtype",
                                                                         random_state=0),
        "LightGBM, defaults": lgb.LGBMClassifier(verbose=-1, random_state=0),
    }
    rows = []
    for name, m in models.items():
        t = time.perf_counter()
        m.fit(Xtr, ytr)
        rows.append({"model": name, "seconds": round(time.perf_counter() - t, 1),
                     "test_auc": round(roc_auc_score(yte, m.predict_proba(Xte)[:, 1]), 4)})
    return rows


def flaml(Xtr, ytr, Xte, yte, budget: float, seed: int = 0) -> tuple[dict, AutoML]:
    a = AutoML()
    t = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a.fit(Xtr, ytr, task="classification", metric="roc_auc", time_budget=budget, estimator_list=ESTIMATORS,
              eval_method="holdout", split_ratio=0.2, seed=seed, verbose=0, n_jobs=2, mlflow_logging=False)
    test_auc = roc_auc_score(yte, a.predict_proba(Xte)[:, 1])
    return {"model": f"FLAML, {budget:g}s", "seconds": round(time.perf_counter() - t, 1),
            "best_estimator": a.best_estimator,
            # config_history only holds the improvements; the per-learner counters hold every trial
            "trials": int(sum(getattr(a, "_iter_per_learner", {}).values())) or None,
            "improvements": len(a.config_history),
            "best_found_after_s": round(float(getattr(a, "_time_taken_best_iter", float("nan"))), 1),
            "validation_auc": round(1 - a.best_loss, 4), "test_auc": round(test_auc, 4)}, a


def importances(a: AutoML, cols) -> pd.Series:
    m = a.model.estimator
    imp = getattr(m, "feature_importances_", None)
    if imp is None:
        return pd.Series(dtype=float)
    s = pd.Series(np.asarray(imp, float), index=list(cols)[: len(imp)])
    return (s / s.sum()).sort_values(ascending=False).round(3)
