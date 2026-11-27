"""python -m automl   (about five minutes: the FLAML runs use their whole time budget)"""
import warnings

import pandas as pd

from automl.experiments import budgets, leak, main_data, seeds

warnings.simplefilter("ignore")
pd.set_option("display.width", 220)


def main() -> None:
    df = main_data()
    print(f"rows={len(df):,}  churn rate={df.churned.mean():.1%}  test = last quarter ({(df.quarter == 7).sum():,} rows)")
    print("\n== baselines and FLAML budgets\n" + budgets(df).to_string(index=False))
    print("\n== seeds\n" + seeds(df).to_string(index=False))
    t, imp = leak(df)
    print("\n== with the leaky retention_call column\n" + t.to_string(index=False))
    print("top feature importances of the chosen model:\n" + imp.to_string())


if __name__ == "__main__":
    main()
