# flaml-automl-baseline

What does an AutoML search ([FLAML](https://github.com/microsoft/FLAML)) buy over a model with default
settings on an ordinary tabular churn problem? And what doesn't it catch? Every model is scored on the same
held-out last quarter, and the data is simulated so the best possible AUC is known.

## The data

60,000 customer-quarters over two years, 14.9% churn, with numeric and categorical features. Churn has two
interactions a linear model can't see: an old phone on a data-heavy plan, and a big bill on a month-to-month
contract. Train on the first seven quarters, test on the eighth (7,333 rows).

There is also a `retention_call` column. The retention team only phones customers who have already asked to
leave, so it is filled in *after* the outcome. It's in the extract because it lives in the same CRM table.

## Results

`python -m automl` (with `PYTHONPATH=src`, about five minutes). FLAML searches LightGBM, XGBoost, random
forest, extra trees and L1 logistic regression, optimising ROC AUC on a 20% holdout of the training quarters.

| model | test AUC | time | trials | best found after | FLAML's validation AUC |
|---|---|---|---|---|---|
| *true probabilities (the ceiling)* | *0.7995* | | | | |
| logistic regression | 0.7696 | 0.1 s | | | |
| HistGradientBoosting, defaults | 0.7936 | 0.4 s | | | |
| LightGBM, defaults | **0.7948** | 0.3 s | | | |
| FLAML, 10 s | 0.7935 | 10 s | 95 | 5.6 s | 0.8023 |
| FLAML, 30 s | 0.7935 | 30 s | 154 | 5.4 s | 0.8023 |
| FLAML, 90 s | 0.7935 | 91 s | 217 | 5.5 s | 0.8023 |

- **Defaults were already within 0.005 of the ceiling.** LightGBM with default settings reached 0.7948 out of
  a possible 0.7995 in a third of a second. There was nothing left for a search to find.
- **More budget changed nothing.** FLAML found its best LightGBM configuration about 5.5 seconds in;
  none of the later trials (217 in total at 90 s) beat it.
- **The validation score is optimistic.** FLAML reports 0.8023, *above* the true ceiling for the test quarter.
  The best of 200 trials on one holdout set is partly luck. The test quarter (0.7935) is the number to quote.
- **The tree models earn their keep; the tuning doesn't.** The step from logistic regression to any
  gradient-boosted model (+0.025) is real, because of the interactions. The step from defaults to tuned is
  noise.

**Seeds** (FLAML 30 s, and default LightGBM with bagging, three seeds each):

| seed | FLAML test AUC | FLAML validation AUC | LightGBM test AUC |
|---|---|---|---|
| 0 | 0.7935 | 0.8023 | 0.7914 |
| 1 | 0.7959 | 0.8036 | 0.7931 |
| 2 | 0.7902 | 0.8038 | 0.7929 |

The search's result moves by ±0.003 between seeds, the same size as the gap to the defaults.

**Leakage**

| scored on | AUC |
|---|---|
| historical test quarter, leak present | **0.9272** (validation 0.9303) |
| as in production, where nobody has been called yet (`retention_call = 0`) | 0.7914 |

With the leaky column included, FLAML reports a superb model and puts 86% of the feature importance on
`retention_call`. Validation and test agree, so nothing looks wrong. In production the column is always 0,
so the model falls back to roughly its non-leaky skill. AutoML optimises whatever it's given. Checking that
every feature exists *at prediction time* is still a person's job; an importance this lopsided is the
clue to look for.

## When AutoML is worth it

Not here: a clean tabular problem where gradient boosting with defaults is already close to the ceiling.
It's more useful when the right model family isn't obvious, when there are many similar problems to set
up quickly, or as a check that a hand-built model isn't leaving much on the table, which is what it
confirmed here.

## Layout

```
src/automl/data.py          dataset, with the true probabilities and the leaky column
src/automl/run.py           baselines and a FLAML run, scored on the test quarter
src/automl/experiments.py   budgets, seeds, leakage
tests/                      pytest (short FLAML runs)
```

## Run

```
pip install -r requirements.txt
PYTHONPATH=src python -m automl
pytest -q
```

## Limits

One synthetic problem. Trial counts and the time of the best trial come from FLAML's internal counters
(`_iter_per_learner`, `_time_taken_best_iter`), which may change between versions.
