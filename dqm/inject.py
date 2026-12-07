"""Stage 1b: split the clean reference into daily CSV files and inject known errors.

Writes:
  data/landing/sales_YYYY-MM-DD.csv   the files the pipeline receives
  data/truth/row_errors.csv           (file, line_no, error_type) for injected bad rows
  data/truth/file_errors.csv          whole files with a changed column name
  data/truth/unusual_days.csv         days changed on purpose, test period only
The pipeline never reads data/truth; it is only used to measure results.

Run: python -m dqm.inject
"""
import shutil

import numpy as np
import pandas as pd

from dqm.config import load_config, path

# Column names as the "company" sends them (the original UCI names).
SOURCE_NAMES = {
    "invoice": "Invoice", "stock_code": "StockCode", "description": "Description",
    "quantity": "Quantity", "invoice_date": "InvoiceDate", "price": "Price",
    "customer_id": "Customer ID", "country": "Country",
}
REQUIRED = ["Invoice", "StockCode", "Quantity", "InvoiceDate", "Price"]
BAD_TEXT = {"Quantity": "6 pcs", "Price": "12,50", "InvoiceDate": "2011-13-45 10:00:00"}


def split_days(days, train_fraction):
    """First test day: everything before it is training data."""
    return days[int(len(days) * train_fraction)]


def pick_unusual_days(test_days, types, per_type, min_gap, rng):
    """Pick random test days, at least min_gap days apart, and give each a type."""
    wanted = len(types) * per_type
    chosen = []
    for pos in rng.permutation(len(test_days)):
        day = test_days[pos]
        if all(abs((day - c).days) >= min_gap for c in chosen):
            chosen.append(day)
        if len(chosen) == wanted:
            break
    kinds = [t for t in types for _ in range(per_type)]
    return dict(zip(sorted(chosen), rng.permutation(kinds)))


def apply_unusual(rows, kind, rng):
    """Change a whole day so it looks unusual but its rows can still pass validation."""
    rows = rows.copy()
    if kind == "volume_spike":      # 3x the orders: copies get new invoice numbers
        copies = [rows]
        for k in (1, 2):
            c = rows.copy()
            prefix = np.where(c["Invoice"].str.startswith("C"), "C", "")
            c["Invoice"] = prefix + (c["Invoice"].str.lstrip("C").astype(int) + k * 1_000_000).astype(str)
            copies.append(c)
        rows = pd.concat(copies, ignore_index=True)
    elif kind == "partial_file":    # only 20% of the rows arrive
        rows = rows.sample(frac=0.2, random_state=int(rng.integers(1e9)))
    elif kind == "price_error":     # every price multiplied by 10
        rows["Price"] = (rows["Price"] * 10).round(2)
    elif kind == "invoice_merge":   # same rows, but sales orders merged 5 into 1 (bigger orders)
        sales = rows.loc[~rows["Invoice"].str.startswith("C"), "Invoice"].unique()
        target = {inv: sales[(i // 5) * 5] for i, inv in enumerate(sales)}
        rows["Invoice"] = rows["Invoice"].map(target).fillna(rows["Invoice"])  # cancellations unchanged
    # corrupt_file: rows unchanged here; it gets a much higher row-error rate instead.
    return rows


def inject_row_errors(rows, rate, types, rng):
    """Give a random share of rows one error each. Adds an _error column (None = good)."""
    rows = rows.astype({"Quantity": object, "Price": object, "InvoiceDate": object})
    rows["_error"] = None
    picked = rng.choice(len(rows), size=rng.binomial(len(rows), rate), replace=False)
    duplicates = []
    for pos in picked:
        i = rows.index[pos]
        kind = rng.choice(types)
        if kind == "missing_value":
            rows.at[i, rng.choice(REQUIRED)] = None
        elif kind == "wrong_type":
            col = rng.choice(list(BAD_TEXT))
            rows.at[i, col] = BAD_TEXT[col]
        elif kind == "impossible_amount":
            if rng.random() < 0.5:
                rows.at[i, "Price"] = -abs(float(rows.at[i, "Price"]))
            else:
                rows.at[i, "Quantity"] = 999_999
        elif kind == "date_mismatch":   # a date one year after the file's day
            rows.at[i, "InvoiceDate"] = str(pd.Timestamp(rows.at[i, "InvoiceDate"]) + pd.Timedelta(days=365))
        elif kind == "duplicate_row":   # the copy is the error, the original stays good
            duplicates.append(rows.loc[[i]].assign(_error="duplicate_row"))
            continue
        rows.at[i, "_error"] = kind
    # Shuffle, then add duplicate copies at the end so a copy always comes after its
    # original (the pipeline keeps the first occurrence and quarantines later ones).
    rows = rows.sample(frac=1, random_state=int(rng.integers(1e9)))
    return pd.concat([rows, *duplicates], ignore_index=True)


def main():
    cfg = load_config()
    rng = np.random.default_rng(cfg["seed"])
    clean = pd.read_pickle(path(cfg, "clean_reference")).rename(columns=SOURCE_NAMES)
    clean["day"] = clean["InvoiceDate"].dt.normalize()
    clean["InvoiceDate"] = clean["InvoiceDate"].dt.strftime("%Y-%m-%d %H:%M:%S")

    days = sorted(pd.to_datetime(clean["day"].unique()))   # list of pandas Timestamps
    first_test = split_days(days, cfg["split"]["train_fraction"])
    u = cfg["unusual_days"]
    # The source's last day (2011-12-09) is already incomplete (data stops at midday),
    # so it is not eligible as an injected unusual day.
    eligible = [d for d in days if first_test <= d < days[-1]]
    unusual = pick_unusual_days(eligible, u["types"],
                                u["per_type"], u["min_gap_days"], rng)
    normal_days = [d for d in days if d not in unusual]
    drift_pos = rng.choice(len(normal_days), size=cfg["schema_drift_files"], replace=False)
    drift_days = {normal_days[p] for p in drift_pos}

    landing, truth = path(cfg, "landing"), path(cfg, "truth")
    shutil.rmtree(landing, ignore_errors=True)   # rebuild from scratch every run
    landing.mkdir(parents=True)
    truth.mkdir(parents=True, exist_ok=True)

    row_truth, file_truth = [], []
    for day, rows in clean.groupby("day"):
        rows = rows.drop(columns="day")
        rate = cfg["row_errors"]["rate"]
        if day in unusual:
            rows = apply_unusual(rows, unusual[day], rng)
            if unusual[day] == "corrupt_file":
                rate = u["corrupt_file_error_rate"]
        rows = inject_row_errors(rows, rate, cfg["row_errors"]["types"], rng)

        name = f"sales_{day:%Y-%m-%d}.csv"
        bad = rows["_error"].notna()
        row_truth.append(pd.DataFrame({"file": name, "line_no": rows.index[bad] + 1,
                                       "error_type": rows.loc[bad, "_error"]}))
        rows = rows.drop(columns="_error")
        if day in drift_days:
            rows = rows.rename(columns={"Price": "UnitPrice"})
            file_truth.append({"file": name, "error_type": "schema_drift"})
        rows.to_csv(landing / name, index=False)

    row_truth = pd.concat(row_truth, ignore_index=True)
    row_truth.to_csv(truth / "row_errors.csv", index=False)
    pd.DataFrame(file_truth).to_csv(truth / "file_errors.csv", index=False)
    pd.DataFrame({"date": [f"{d:%Y-%m-%d}" for d in unusual], "kind": list(unusual.values())}
                 ).to_csv(truth / "unusual_days.csv", index=False)

    print(f"Daily files written: {len(days)}  (first test day {first_test:%Y-%m-%d})")
    print(f"Injected bad rows: {len(row_truth)}")
    print(row_truth["error_type"].value_counts().to_string())
    print(f"Schema-drift files: {sorted(f['file'] for f in file_truth)}")
    print("Unusual test days:")
    for d, k in unusual.items():
        print(f"  {d:%Y-%m-%d} {d:%a}  {k}")


if __name__ == "__main__":
    main()
