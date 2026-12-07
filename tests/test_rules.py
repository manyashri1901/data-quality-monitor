import pandas as pd

from dqm.config import load_config
from dqm.rules import check_schema, validate

RULES = load_config("rules.yaml")
GOOD = {"Invoice": "536365", "StockCode": "85123A", "Description": "LANTERN", "Quantity": "6",
        "InvoiceDate": "2010-12-01 08:26:00", "Price": "2.55", "Customer ID": "17850",
        "Country": "United Kingdom"}


def run(*changes):
    """Build one good row plus one row per change, all in the same file."""
    rows = [GOOD] + [{**GOOD, **c} for c in changes]
    df = pd.DataFrame(rows).assign(source_file="sales_2010-12-01.csv",
                                   file_date=pd.Timestamp("2010-12-01"))
    reason, _ = validate(df, RULES)
    return list(reason)


def test_good_row_passes_and_missing_customer_is_allowed():
    assert run({"Customer ID": "", "Invoice": "536366"}) == ["", ""]


def test_each_rule_gives_its_reason():
    reasons = run({"Price": ""}, {"Quantity": "6 pcs"}, {"InvoiceDate": "2011-13-45 10:00:00"},
                  {"InvoiceDate": "2011-12-01 08:26:00"}, {"Price": "-2.55"},
                  {"Quantity": "999999"}, {"Invoice": "X1"}, {"Quantity": "-6"})
    assert reasons[1:] == ["missing_Price", "not_a_number_Quantity", "bad_date", "date_not_file_day",
                           "out_of_range_Price", "out_of_range_Quantity", "bad_invoice", "sign_mismatch"]


def test_cancellation_with_negative_quantity_passes():
    assert run({"Invoice": "C536379", "Quantity": "-6"})[1] == ""


def test_only_later_copy_is_a_duplicate():
    assert run({}) == ["", "duplicate_row"]


def test_schema_check():
    assert check_schema(RULES["expected_columns"], RULES) is None
    renamed = [("UnitPrice" if c == "Price" else c) for c in RULES["expected_columns"]]
    assert check_schema(renamed, RULES).startswith("schema_mismatch: missing Price")
