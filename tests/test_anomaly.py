import numpy as np
import pandas as pd

from dqm import anomaly
from dqm.inject import split_days

FEATURES = ["rows_received", "revenue"]


def make_daily(n_days=140, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"date": pd.date_range("2011-01-03", periods=n_days),
                         "rows_received": rng.normal(1000, 30, n_days),
                         "revenue": rng.normal(20000, 600, n_days)})


def test_zscore_flags_an_obvious_spike():
    daily = make_daily()
    daily.loc[120, "rows_received"] = 5000
    flag, reason, _ = anomaly.zscore_flags(daily, FEATURES, window=8, min_history=4, threshold=3)
    assert flag[120] and reason[120] == "rows_received"


def test_zscore_uses_only_earlier_days():
    daily = make_daily()
    _, _, before = anomaly.zscore_flags(daily, FEATURES, 8, 4, 3)
    daily.loc[130:, "revenue"] *= 10            # change the future
    _, _, after = anomaly.zscore_flags(daily, FEATURES, 8, 4, 3)
    pd.testing.assert_frame_equal(before.loc[:129], after.loc[:129])


def test_isolation_forest_is_trained_on_training_days_only():
    daily = make_daily()
    train = daily.index < 100
    _, before = anomaly.isolation_forest_flags(daily, FEATURES, train, 0.03, 100, 42)
    daily.loc[100:, ["rows_received", "revenue"]] *= 5   # change only test days
    flag, after = anomaly.isolation_forest_flags(daily, FEATURES, train, 0.03, 100, 42)
    pd.testing.assert_series_equal(before[:100], after[:100])  # same model, same training scores
    assert flag[100:].all()                                     # and the changed days stand out


def test_split_keeps_training_before_test():
    days = list(pd.date_range("2011-01-01", periods=10))
    first_test = split_days(days, 0.7)
    assert first_test == days[7] and max(d for d in days if d < first_test) < first_test
