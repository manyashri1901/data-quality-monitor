"""Row-level validation rules. Parameters come from config/rules.yaml."""
import pandas as pd


def check_schema(columns, rules):
    """Return a reason if the file's columns differ from the expected ones, else None."""
    expected = rules["expected_columns"]
    missing = [c for c in expected if c not in columns]
    extra = [c for c in columns if c not in expected]
    if not missing and not extra:
        return None
    return f"schema_mismatch: missing {', '.join(missing) or '-'}, unexpected {', '.join(extra) or '-'}"


def validate(df, rules):
    """Check text rows. df needs the expected columns plus source_file and file_date.

    Returns (reason, fails): reason is '' for a passing row, otherwise the failed
    rule names joined by '; '. fails is a True/False table, one column per rule.
    """
    fails = {}
    for col in rules["required"]:
        fails[f"missing_{col}"] = df[col].str.strip() == ""

    numbers = {}
    for col in rules["numeric"]:
        numbers[col] = pd.to_numeric(df[col], errors="coerce")
        fails[f"not_a_number_{col}"] = numbers[col].isna() & (df[col] != "")

    col = rules["date_column"]
    dates = pd.to_datetime(df[col], format=rules["date_format"], errors="coerce")
    fails["bad_date"] = dates.isna() & (df[col] != "")
    fails["date_not_file_day"] = dates.notna() & (dates.dt.normalize() != df["file_date"])

    for col, r in rules["ranges"].items():
        n = numbers[col]
        fails[f"out_of_range_{col}"] = n.notna() & ~n.between(r["min"], r["max"])

    fails["bad_invoice"] = (df["Invoice"] != "") & ~df["Invoice"].str.match(rules["invoice_pattern"])
    is_cancel = df["Invoice"].str.startswith("C")
    qty = numbers["Quantity"]
    fails["sign_mismatch"] = (is_cancel & (qty > 0)) | (~is_cancel & (qty < 0))
    fails["duplicate_row"] = df.duplicated(subset=["source_file"] + rules["expected_columns"], keep="first")

    fails = pd.DataFrame(fails)
    reason = pd.Series("", index=df.index)
    for name in fails.columns:
        reason = reason.where(~fails[name], reason + name + "; ")
    return reason.str.rstrip("; "), fails
