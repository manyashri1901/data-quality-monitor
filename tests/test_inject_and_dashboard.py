from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dqm.inject import inject_row_errors

ROOT = Path(__file__).resolve().parent.parent


def test_duplicate_copy_comes_after_its_original():
    rows = pd.DataFrame({"Invoice": [str(536365 + i) for i in range(50)], "StockCode": "85123A",
                         "Description": "X", "Quantity": 1, "InvoiceDate": "2010-12-01 08:00:00",
                         "Price": 1.0, "Customer ID": "1", "Country": "UK"})
    out = inject_row_errors(rows, rate=1.0, types=["duplicate_row"], rng=np.random.default_rng(0))
    data = out.drop(columns="_error")
    is_copy = out["_error"] == "duplicate_row"
    assert is_copy.sum() == 50
    assert data.duplicated(keep="first").equals(is_copy)   # every copy is the later occurrence


@pytest.mark.skipif(not (ROOT / "exports" / "run_info.json").exists(), reason="run the pipeline first")
def test_dashboard_runs_without_errors():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=60).run()
    assert not app.exception
    assert [m.label for m in app.metric][:3] == ["Rows processed", "Pass rate", "Quarantined rows"]
