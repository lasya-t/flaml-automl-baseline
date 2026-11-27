import warnings

import pytest

from automl.data import load, split
from automl.experiments import ceiling
from automl.run import baselines, flaml

warnings.simplefilter("ignore")


@pytest.fixture(scope="module")
def df():
    return load(8_000, seed=1)


def test_split_is_by_time_and_hides_the_leak(df):
    Xtr, ytr, Xte, yte = split(df)
    assert "retention_call" not in Xtr and "p_true" not in Xtr and "quarter" not in Xtr
    assert len(Xte) == (df.quarter == 7).sum()
    assert "retention_call" in split(df, leaky=True)[0]


def test_leak_only_follows_churn(df):
    called = df[df.retention_call == 1]
    assert called.churned.mean() > 0.7


def test_baselines_stay_under_the_ceiling(df):
    Xtr, ytr, Xte, yte = split(df)
    top = ceiling(df)
    for r in baselines(Xtr, ytr, Xte, yte):
        assert 0.6 < r["test_auc"] <= top + 0.02


def test_flaml_short_run_reports_its_search(df):
    Xtr, ytr, Xte, yte = split(df)
    r, a = flaml(Xtr, ytr, Xte, yte, budget=4)
    assert r["trials"] and r["trials"] >= r["improvements"] >= 1
    assert r["best_estimator"] in {"lgbm", "rf", "extra_tree", "xgboost", "lrl1"}
    assert 0.6 < r["test_auc"] < 1


def test_flaml_happily_uses_the_leak(df):
    Xtr, ytr, Xte, yte = split(df, leaky=True)
    r, _ = flaml(Xtr, ytr, Xte, yte, budget=4)
    assert r["test_auc"] > 0.88
