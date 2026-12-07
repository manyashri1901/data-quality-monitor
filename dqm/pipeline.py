"""Run the pipeline: bronze -> silver + quarantine -> gold -> unusual-day checks -> exports.

The pipeline reads only data/landing and config/. It never reads data/truth.
Run: python -m dqm.pipeline
"""
import json
from datetime import datetime

import duckdb
import pandas as pd

from dqm import anomaly
from dqm.config import ROOT, load_config, path
from dqm.inject import split_days
from dqm.rules import check_schema, validate

META = ["source_file", "line_no", "file_date"]


def bronze(landing, rules):
    """Read every daily file as text, adding file name, line number and file date.
    Files with the wrong columns are rejected whole (every row quarantined)."""
    accepted, rejected = [], []
    for f in sorted(landing.glob("sales_*.csv")):
        df = pd.read_csv(f, dtype=str, keep_default_na=False)  # keep values exactly as sent
        problem = check_schema(list(df.columns), rules)
        df.insert(0, "source_file", f.name)
        df.insert(1, "line_no", range(1, len(df) + 1))
        df.insert(2, "file_date", pd.Timestamp(f.stem.removeprefix("sales_")))
        if problem:
            df = df.reindex(columns=META + rules["expected_columns"], fill_value="")
            rejected.append(df.assign(reason=problem))
        else:
            accepted.append(df)
    empty = pd.DataFrame(columns=META + rules["expected_columns"] + ["reason"])
    return pd.concat(accepted, ignore_index=True), pd.concat(rejected or [empty], ignore_index=True)


def silver(rows, rules):
    """Apply the rules. Passing rows get proper types; failing rows go to quarantine."""
    reason, _ = validate(rows, rules)
    passed = reason == ""
    quarantine = rows[~passed].assign(reason=reason[~passed])
    clean = rows[passed].copy()
    clean["Quantity"] = clean["Quantity"].astype(int)
    clean["Price"] = clean["Price"].astype(float)
    clean["InvoiceDate"] = pd.to_datetime(clean["InvoiceDate"], format=rules["date_format"])
    clean["is_cancellation"] = clean["Invoice"].str.startswith("C")
    return clean, quarantine


def run_sql(con, name):
    return con.sql((ROOT / "sql" / f"{name}.sql").read_text(encoding="utf-8")).df()


def calendar_alerts(daily, cal, first_test):
    """Missing file on an open weekday, or a file arriving on a closed weekday.
    Open weekdays are learned from training days only."""
    all_days = pd.date_range(daily["date"].min(), daily["date"].max())
    train_cal = all_days[all_days < first_test]
    train_files = daily.loc[daily["date"] < first_test, "date"]
    share = (train_files.dt.dayofweek.value_counts() / pd.Series(train_cal.dayofweek).value_counts()).fillna(0)
    open_weekdays = set(share[share >= cal["open_weekday_share"]].index)

    start, end = cal["holiday_window"]
    have = set(daily["date"])
    alerts = []
    for d in all_days:
        md = d.strftime("%m-%d")
        in_holiday = md >= start or md <= end
        if d.dayofweek in open_weekdays and d not in have and not in_holiday:
            alerts.append({"date": d, "alert": "missing_file", "detail": f"no file on an open {d:%A}"})
        if d in have and d.dayofweek not in open_weekdays:
            alerts.append({"date": d, "alert": "file_on_closed_day", "detail": f"file arrived on a {d:%A}"})
    return pd.DataFrame(alerts, columns=["date", "alert", "detail"]), sorted(open_weekdays)


def main():
    cfg, rules = load_config(), load_config("rules.yaml")
    started = datetime.now()

    # Bronze and silver
    accepted, rejected_files = bronze(path(cfg, "landing"), rules)
    clean, quarantine = silver(accepted, rules)
    quarantine = pd.concat([quarantine, rejected_files], ignore_index=True)
    received = (pd.concat([accepted[META], rejected_files[META]])
                .groupby(["source_file", "file_date"]).size().rename("rows").reset_index())

    # Gold and summaries with DuckDB SQL
    con = duckdb.connect()
    for name, df in {"received": received, "silver": clean, "quarantine": quarantine}.items():
        con.register(name, df)
    daily = run_sql(con, "gold_daily")
    daily["date"] = pd.to_datetime(daily["date"])
    con.register("gold", daily)
    errors_by_rule = run_sql(con, "errors_by_rule")
    monthly = run_sql(con, "monthly_quality")

    # Unusual-day checks
    a = rules["anomaly"]
    first_test = split_days(list(daily["date"]), cfg["split"]["train_fraction"])
    daily["period"] = (daily["date"] >= first_test).map({True: "test", False: "train"})
    train = daily["period"] == "train"
    z = a["zscore"]
    daily["zscore_flag"], daily["zscore_reason"], z_table = anomaly.zscore_flags(
        daily, a["features"], z["same_weekday_window"], z["min_history"], z["threshold"])
    daily = pd.concat([daily, z_table], axis=1)
    f = a["isolation_forest"]
    daily["iforest_flag"], daily["iforest_score"] = anomaly.isolation_forest_flags(
        daily, a["features"], train, f["contamination"], f["n_estimators"], f["random_state"])
    alerts, open_weekdays = calendar_alerts(daily, rules["calendar"], first_test)

    # Save layers (local only) and small exports (committed, Power BI friendly)
    out, exp = path(cfg, "output"), path(cfg, "exports")
    out.mkdir(parents=True, exist_ok=True)
    exp.mkdir(exist_ok=True)
    clean.to_pickle(out / "silver.pkl")
    quarantine.to_pickle(out / "quarantine.pkl")
    daily.to_pickle(out / "gold_daily.pkl")

    daily.to_csv(exp / "daily_metrics.csv", index=False, date_format="%Y-%m-%d")
    errors_by_rule.to_csv(exp / "errors_by_rule.csv", index=False)
    monthly.to_csv(exp / "monthly_quality.csv", index=False)
    alerts.to_csv(exp / "calendar_alerts.csv", index=False, date_format="%Y-%m-%d")
    quarantine[META + rules["expected_columns"] + ["reason"]].to_csv(
        exp / "quarantine.csv", index=False, date_format="%Y-%m-%d")

    run_info = {
        "run_finished": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "run_seconds": round((datetime.now() - started).total_seconds()),
        "dataset": "UCI Online Retail II (with injected errors)",
        "files": int(len(received)),
        "rows_received": int(daily["rows_received"].sum()),
        "rows_quarantined": int(len(quarantine)),
        "first_test_day": f"{first_test:%Y-%m-%d}",
        "open_weekdays": [["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][d] for d in open_weekdays],
    }
    (exp / "run_info.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")

    print(json.dumps(run_info, indent=2))
    test = daily["period"] == "test"
    print(f"Unusual days flagged in test period: z-score {int(daily.loc[test, 'zscore_flag'].sum())}, "
          f"Isolation Forest {int(daily.loc[test, 'iforest_flag'].sum())}")
    print(f"Calendar alerts: {alerts['alert'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
