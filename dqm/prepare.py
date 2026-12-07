"""Stage 1a: build a clean reference set from the raw UCI Online Retail II file.

Errors are injected into this clean set later, so we know exactly which rows are
good and which are bad. Every row removed here is counted and exported.

Run: python -m dqm.prepare
"""
import pandas as pd

from dqm.config import load_config, path

RENAME = {
    "Invoice": "invoice", "StockCode": "stock_code", "Description": "description",
    "Quantity": "quantity", "InvoiceDate": "invoice_date", "Price": "price",
    "Customer ID": "customer_id", "Country": "country",
}


def load_raw(cfg):
    """Read both Excel sheets once, then reuse a faster pickle copy."""
    cache = path(cfg, "raw_cache")
    if cache.exists():
        return pd.read_pickle(cache)
    sheets = pd.read_excel(path(cfg, "raw_xlsx"), sheet_name=None,
                           dtype={"Invoice": str, "StockCode": str})
    raw = pd.concat(sheets.values(), ignore_index=True).rename(columns=RENAME)
    # Customer ID is read as a float (e.g. 13085.0); store it as text "13085".
    raw["customer_id"] = raw["customer_id"].astype("Int64").astype("string")
    raw.to_pickle(cache)
    return raw


def build_clean_reference(raw):
    """Remove rows whose status is unclear. Returns (clean rows, removal log)."""
    df = raw.copy()
    df["invoice"] = df["invoice"].astype(str)
    df["stock_code"] = df["stock_code"].astype(str)
    log = [{"step": "raw_rows", "rows": len(df), "reason": "rows in the downloaded file"}]

    def remove(df, mask, step, reason):
        log.append({"step": step, "rows": -int(mask.sum()), "reason": reason})
        return df[~mask]

    df = remove(df, df.duplicated(keep="first"), "exact_duplicates",
                "identical rows; unclear if real repeats")
    df = remove(df, ~df["stock_code"].str.match(r"^\d{5}"), "non_product_codes",
                "postage, fees, manual and bad-debt lines, not product sales")
    df = remove(df, df["price"] <= 0, "zero_or_negative_price",
                "free items and adjustments")
    is_cancel = df["invoice"].str.startswith("C")
    df = remove(df, (df["quantity"] < 0) & ~is_cancel, "negative_qty_not_cancelled",
                "stock adjustments, not sales")
    is_cancel = df["invoice"].str.startswith("C")
    df = remove(df, (df["quantity"] > 0) & is_cancel, "positive_qty_on_cancellation",
                "contradictory rows")

    log.append({"step": "clean_rows", "rows": len(df), "reason": "kept as known-good rows"})
    info = [
        {"step": "info_cancellation_rows", "rows": int(df["invoice"].str.startswith("C").sum()),
         "reason": "kept; real business events, not errors"},
        {"step": "info_missing_customer_id", "rows": int(df["customer_id"].isna().sum()),
         "reason": "kept; guest buyers, sale is still valid"},
    ]
    return df.reset_index(drop=True), pd.DataFrame(log + info)


def main():
    cfg = load_config()
    raw = load_raw(cfg)
    clean, log = build_clean_reference(raw)

    out = path(cfg, "clean_reference")
    out.parent.mkdir(parents=True, exist_ok=True)
    clean.to_pickle(out)
    path(cfg, "exports").mkdir(exist_ok=True)
    log.to_csv(path(cfg, "exports") / "prep_summary.csv", index=False)

    print(log.to_string(index=False))
    print(f"\nDates: {clean['invoice_date'].min()} to {clean['invoice_date'].max()}")


if __name__ == "__main__":
    main()
