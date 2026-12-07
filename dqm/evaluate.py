"""Measure results against the answer keys in data/truth (run after dqm.pipeline).

Row level: injected bad rows caught, missed, and good rows wrongly quarantined.
Day level (test period only): rolling z-score vs Isolation Forest.
Nothing here feeds back into rules or settings.

Run: python -m dqm.evaluate
"""
import pandas as pd

from dqm import anomaly
from dqm.config import load_config, path


def rate(a, b):
    return round(a / b, 4) if b else None


def row_level(cfg, rows_received):
    truth_dir, exp = path(cfg, "truth"), path(cfg, "exports")
    truth = pd.read_csv(truth_dir / "row_errors.csv")
    drift = pd.read_csv(truth_dir / "file_errors.csv")
    # Every line of a changed-column file is bad, whatever else was injected into it.
    drift_lines = [pd.DataFrame({"file": f, "error_type": "schema_drift",
                                 "line_no": range(1, len(pd.read_csv(path(cfg, "landing") / f, dtype=str)) + 1)})
                   for f in drift["file"]]
    truth = pd.concat([truth[~truth["file"].isin(drift["file"])], *drift_lines], ignore_index=True)

    flagged = pd.read_csv(exp / "quarantine.csv", usecols=["source_file", "line_no", "reason"],
                          dtype={"reason": str}).rename(columns={"source_file": "file"})
    m = truth.merge(flagged, on=["file", "line_no"], how="outer", indicator=True)
    caught, missed, wrong = (m["_merge"] == "both"), (m["_merge"] == "left_only"), (m["_merge"] == "right_only")
    good_rows = rows_received - len(truth)

    summary = pd.DataFrame([
        ("rows_received", rows_received), ("injected_bad_rows", len(truth)),
        ("caught", int(caught.sum())), ("missed", int(missed.sum())),
        ("good_rows", good_rows), ("good_rows_wrongly_flagged", int(wrong.sum())),
        ("precision", rate(caught.sum(), caught.sum() + wrong.sum())),
        ("recall", rate(caught.sum(), len(truth))),
        ("false_positive_rate", rate(wrong.sum(), good_rows)),
    ], columns=["metric", "value"])
    by_type = (m[~wrong].assign(caught=caught[~wrong]).groupby("error_type")["caught"]
               .agg(injected="size", caught="sum").reset_index())
    by_type["missed"] = by_type["injected"] - by_type["caught"]
    by_type["recall"] = (by_type["caught"] / by_type["injected"]).round(4)
    wrong_reasons = m.loc[wrong, "reason"].value_counts().rename_axis("reason").reset_index(name="rows")
    return summary, by_type, wrong_reasons


def day_scores(flag, truth):
    tp, fp, fn = int((flag & truth).sum()), int((flag & ~truth).sum()), int((~flag & truth).sum())
    return {"flagged": tp + fp, "caught": tp, "false_alarms": fp, "missed": fn,
            "precision": rate(tp, tp + fp), "recall": rate(tp, tp + fn)}


def day_level(cfg, rules, daily):
    unusual = pd.read_csv(path(cfg, "truth") / "unusual_days.csv", parse_dates=["date"])
    kind = daily["date"].map(dict(zip(unusual["date"], unusual["kind"])))
    test = daily["period"] == "test"
    is_unusual = kind.notna()

    results = [{"method": "Rolling z-score", "setting": "threshold 3.0", "used": "reported",
                **day_scores(daily.loc[test, "zscore_flag"], is_unusual[test])},
               {"method": "Isolation Forest", "setting": "contamination 0.03", "used": "reported",
                **day_scores(daily.loc[test, "iforest_flag"], is_unusual[test])}]
    f = rules["anomaly"]["isolation_forest"]
    for c in f["sensitivity_check"]:  # shown only to see how much the setting matters
        flag, _ = anomaly.isolation_forest_flags(daily, rules["anomaly"]["features"], ~test, c,
                                                 f["n_estimators"], f["random_state"])
        results.append({"method": "Isolation Forest", "setting": f"contamination {c}",
                        "used": "sensitivity only", **day_scores(flag[test], is_unusual[test])})

    per_day = daily.loc[is_unusual, ["date", "zscore_flag", "zscore_reason", "iforest_flag", "iforest_score"]]
    per_day.insert(1, "kind", kind[is_unusual])
    false_alarms = daily.loc[test & ~is_unusual & (daily["zscore_flag"] | daily["iforest_flag"]),
                             ["date", "zscore_flag", "zscore_reason", "iforest_flag", "iforest_score",
                              "rows_received", "revenue", "reject_share"]]
    return pd.DataFrame(results), per_day, false_alarms


def main():
    cfg, rules = load_config(), load_config("rules.yaml")
    exp = path(cfg, "exports")
    daily = pd.read_csv(exp / "daily_metrics.csv", parse_dates=["date"])

    summary, by_type, wrong_reasons = row_level(cfg, int(daily["rows_received"].sum()))
    methods, per_day, false_alarms = day_level(cfg, rules, daily)

    summary.to_csv(exp / "eval_rows_summary.csv", index=False)
    by_type.to_csv(exp / "eval_rows_by_error_type.csv", index=False)
    wrong_reasons.to_csv(exp / "eval_rows_wrongly_flagged.csv", index=False)
    methods.to_csv(exp / "eval_days_methods.csv", index=False)
    per_day.to_csv(exp / "eval_days_injected.csv", index=False, date_format="%Y-%m-%d")
    false_alarms.to_csv(exp / "eval_days_false_alarms.csv", index=False, date_format="%Y-%m-%d")

    pd.set_option("display.width", 160)
    for title, df in [("ROW LEVEL", summary), ("BY ERROR TYPE", by_type), ("WRONGLY FLAGGED BY REASON", wrong_reasons),
                      ("DAY LEVEL (test period)", methods), ("INJECTED DAYS", per_day)]:
        print(f"\n== {title}\n{df.to_string(index=False)}")
    print(f"\nFalse-alarm days in test period: {len(false_alarms)} (details in eval_days_false_alarms.csv)")


if __name__ == "__main__":
    main()
