"""Unusual-day detection on gold daily metrics.

Baseline: rolling z-score against the previous same weekdays.
ML: Isolation Forest trained on training-period days only.
Neither method sees the answer keys.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


def zscore_flags(daily, features, window, min_history, threshold):
    """Flag a day if any feature is more than `threshold` std devs from the mean
    of the previous `window` same-weekday days (shift(1) = only earlier days).
    Returns (flag, reason, z table). daily must be sorted by date."""
    weekday = daily["date"].dt.dayofweek
    reason = pd.Series("", index=daily.index)
    z_table = {}
    for f in features:
        by_weekday = daily.groupby(weekday)[f]
        mean = by_weekday.transform(lambda s: s.shift(1).rolling(window, min_periods=min_history).mean())
        std = by_weekday.transform(lambda s: s.shift(1).rolling(window, min_periods=min_history).std())
        z = (daily[f] - mean) / std
        z_table[f"z_{f}"] = z.round(2)
        reason = reason.where(~(z.abs() > threshold), reason + f + "; ")
    reason = reason.str.rstrip("; ")
    return reason != "", reason, pd.DataFrame(z_table)


def weekday_adjust(daily, features, train_mask):
    """Divide each feature by its training-period median for the same weekday,
    so 1.0 means 'normal for this weekday'. Medians use training days only."""
    weekday = daily["date"].dt.dayofweek
    medians = daily[train_mask].groupby(weekday[train_mask])[features].median()
    return daily[features] / medians.reindex(weekday).to_numpy()


def isolation_forest_flags(daily, features, train_mask, contamination, n_estimators, random_state):
    """Fit scaler and model on training days only, then score every day.
    Returns (flag, score); lower score = more unusual. Days with a missing
    feature (e.g. no valid orders) cannot be scored and are left unflagged."""
    X = weekday_adjust(daily, features, train_mask).replace([np.inf, -np.inf], np.nan)
    ok = X.notna().all(axis=1)
    fit_rows = train_mask & ok
    scaler = StandardScaler().fit(X[fit_rows])
    model = IsolationForest(n_estimators=n_estimators, contamination=contamination,
                            random_state=random_state).fit(scaler.transform(X[fit_rows]))
    flag = pd.Series(False, index=daily.index)
    score = pd.Series(np.nan, index=daily.index)
    scaled = scaler.transform(X[ok])
    flag[ok] = model.predict(scaled) == -1
    score[ok] = model.score_samples(scaled).round(4)
    return flag, score
