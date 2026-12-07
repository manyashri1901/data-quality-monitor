# Data Quality Monitor

A small, local data-quality pipeline for daily sales files. It catches missing values,
duplicates, wrong types, impossible amounts and changed columns. It sends bad rows to a
quarantine table with the reason, and flags unusual days using two methods: a rolling
z-score and an Isolation Forest.

Built with **pandas, DuckDB and scikit-learn**. A **Streamlit** dashboard shows the results.
There is no Spark, Java or paid service.

> **The hosted dashboard does not run the pipeline.** The pipeline runs locally and
> writes small CSV files to `exports/`. The dashboard on Streamlit Community Cloud only
> reads those files.

## Data

[UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii)
(Chen, D. 2019, UCI Machine Learning Repository, licensed
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). It contains about 1.07 million
lines of transactions from a UK online retailer, December 2009 to December 2011.
The raw file is not committed.

**Errors are added on purpose**, so that detection can be measured:

1. `dqm/prepare.py` builds a clean reference set. It removes rows whose status is
   unclear and counts every removal in `exports/prep_summary.csv`:

   | Step | Rows |
   |---|---:|
   | Raw rows | 1,067,371 |
   | Exact duplicates | −34,335 |
   | Non-product codes (postage, fees, bad debt) | −5,980 |
   | Price ≤ 0 | −5,928 |
   | **Clean rows** | **1,021,128** |
   | Cancellations, kept as real events | 17,914 |
   | Missing customer ID, kept (guest buyers) | 226,965 |

2. `dqm/inject.py` splits the clean rows into 604 daily CSV files and injects:
   - **Row errors** into 3% of rows: missing value, duplicate row, wrong type
     (`"6 pcs"`), impossible amount, or a date that isn't the file's day.
   - **Changed columns**: 2 files where `Price` is renamed to `UnitPrice`.
   - **10 unusual days** in the test period, 2 of each type: volume spike (3×),
     partial file (20% of rows), price ×10, corrupt file (40% bad rows), and orders
     merged 5-into-1. The source's last day is excluded because it is already partial.

   The answer keys are written to `data/truth/`. The pipeline never reads that folder;
   only `dqm/evaluate.py` does.

## Architecture

```mermaid
flowchart LR
    A[online_retail_II.xlsx] --> B[prepare.py<br/>clean reference]
    B --> C[inject.py<br/>604 daily CSVs + answer keys]
    C --> D[Bronze<br/>read as text, add file + line no.<br/>schema check]
    D -->|wrong columns| Q[(Quarantine<br/>row + reason)]
    D --> E[Silver<br/>rules from config/rules.yaml]
    E -->|any rule fails| Q
    E --> F[Gold<br/>daily metrics, DuckDB SQL]
    Q --> F
    F --> G[Unusual days<br/>rolling z-score + Isolation Forest]
    G --> H[exports/*.csv]
    Q --> H
    H --> I[Streamlit dashboard / Power BI]
    C -. answer keys .-> J[evaluate.py] --> H
```

| Layer | What it holds |
|---|---|
| Bronze | Every row exactly as sent (all text), plus `source_file`, `line_no` and `file_date`. A file with the wrong columns is rejected whole. |
| Silver | Rows that pass every rule, with proper types and an `is_cancellation` flag. |
| Quarantine | Rows that fail one or more rules, with a `reason` such as `missing_Price; out_of_range_Quantity`. |
| Gold | One row per day: rows received, quarantined and valid, reject share, revenue, orders, average order value, quantity and cancellations (`sql/gold_daily.sql`). |

**Validation rules** live in `config/rules.yaml`: required columns, numeric columns,
date format and file-day check, value ranges, invoice pattern, cancellation sign, and
duplicates. The ML step does not replace any of them.

**Unusual-day detection**, set in `config/rules.yaml`. Both methods use the same five
daily features: rows received, revenue, average order value, quantity and reject share.
- **Rolling z-score (baseline):** compares each day with the previous 8 *same weekdays*,
  using earlier days only. A day is flagged if any feature is more than 3 standard
  deviations away.
- **Isolation Forest:** first divides each feature by its training-period median for the
  same weekday. The scaler and model are fitted on training days only, which are the
  first 70% (up to 2011-05-09), and then score every day. Settings: `contamination=0.03`
  (fixed before testing), `n_estimators=200` and `random_state=42`. Days with no valid
  orders cannot be scored.
- **File calendar:** raises `missing_file` when no file arrives on a weekday that is
  normally open, and `file_on_closed_day` when a file arrives on a weekday that is
  normally closed. Open weekdays are learned from training days only.

## Results (real output of the current run)

Pipeline run: 604 files, **1,027,885 rows**, **36,891 quarantined** (pass rate **96.41%**),
about 7 seconds.

**Row validation against the injected errors**

| Error type | Injected | Caught | Missed |
|---|---:|---:|---:|
| Changed columns (2 files) | 5,239 | 5,239 | 0 |
| Impossible amount | 6,401 | 6,401 | 0 |
| Duplicate row | 6,385 | 6,385 | 0 |
| Date not on file day | 6,298 | 6,298 | 0 |
| Wrong type | 6,296 | 6,296 | 0 |
| Missing value | 6,272 | 6,272 | 0 |
| **Good rows wrongly flagged** | | **0 of 990,994** | |

These numbers are perfect **because the rules were written for exactly the error types
injected, on pre-cleaned data**. They show the rules work as designed. They are not an
estimate of real-world accuracy (see Limitations).

**Unusual days in the test period (182 days, 10 injected)**

| Method | Setting | Flagged | Caught | False alarms | Missed | Precision | Recall |
|---|---|---:|---:|---:|---:|---:|---:|
| Rolling z-score | threshold 3.0 | 39 | 10 | 29 | 0 | 0.26 | 1.00 |
| **Isolation Forest** | **contamination 0.03** | 13 | 7 | 6 | 3 | 0.54 | 0.70 |
| Isolation Forest (sensitivity only) | contamination 0.01 | 5 | 2 | 3 | 8 | 0.40 | 0.20 |
| Isolation Forest (sensitivity only) | contamination 0.05 | 23 | 9 | 14 | 1 | 0.39 | 0.90 |

**Honest reading: neither method wins outright.**
- The z-score caught all 10 injected days but raised 29 false alarms. Most fell in
  September to November 2011, when sales rose before Christmas faster than an 8-week
  window can follow.
- Isolation Forest raised far fewer false alarms but missed 3 injected days: both
  partial files and one corrupt file.
- With only 10 injected days, each day moves recall by 10 points. "False alarms" may
  include days that are genuinely unusual in the real data, because only the injected
  days are labelled.

**File calendar:** 13 `missing_file` alerts, all on UK bank holidays (Easter, early May,
late May, August, and the 2011-04-29 royal wedding), plus 1 `file_on_closed_day`
(Saturday 2009-12-05).

## Setup (Windows, Python 3.12)

```powershell
cd D:\data-quality-monitor
py -3.12 -m venv .venv
$env:PIP_CACHE_DIR='D:\dqm-cache\pip'    # optional: keep pip's cache off C:
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
Download `online_retail_II.xlsx` from the UCI link above into `data\raw\`. Then run:

```powershell
.\.venv\Scripts\python.exe -m dqm.prepare     # clean reference (first run reads Excel, a few minutes)
.\.venv\Scripts\python.exe -m dqm.inject      # daily files + injected errors + answer keys
.\.venv\Scripts\python.exe -m dqm.pipeline    # bronze, silver, quarantine, gold, unusual days, exports
.\.venv\Scripts\python.exe -m dqm.evaluate    # compare with answer keys
.\.venv\Scripts\python.exe -m pytest -q       # 11 tests
.\.venv\Scripts\streamlit.exe run dashboard\app.py
```

## Exports (`exports/`, also usable in Power BI via Get Data > Text/CSV)

`daily_metrics.csv` (gold table with both methods' flags and z-scores), `quarantine.csv`
(about 5 MB, every quarantined row with its reason), `errors_by_rule.csv`,
`monthly_quality.csv`, `calendar_alerts.csv`, `prep_summary.csv`, `eval_*.csv` and
`run_info.json`.

## Deploying the dashboard (free, Streamlit Community Cloud)

1. Push the repo to GitHub, including `exports/`.
2. Go to share.streamlit.io, sign in with GitHub and choose **Create app**.
3. Pick the repo and branch `main`, and set **Main file path** to `dashboard/app.py`.
4. Under **Advanced settings**, choose **Python 3.12**, because the pinned numpy 1.26.4
   has no build for newer Python versions.
5. Click **Deploy**. The app installs only `dashboard/requirements.txt`: streamlit,
   pandas, numpy, pyarrow and plotly. To update the numbers, run the pipeline locally,
   then commit the new `exports/`.

## Limitations

- **The false-positive rate is measured on data I cleaned beforehand**, so it is likely
  better than it would be on raw real data. The real data's own oddities were removed
  before errors were injected.
- The rules were designed alongside the injected error types, so 100% row-level recall
  is expected and says little about errors nobody anticipated.
- Only 10 labelled unusual days, so day-level precision and recall are rough.
- The z-score window doesn't adapt to seasonal growth. Isolation Forest is trained once,
  on data that ends in May 2011.
- Injected unusual days stay in later z-score windows, which slightly widens the window
  for the following weeks.
- Everything is processed in memory with pandas, which is fine for about 1 million rows
  but not for much larger data.
- The hosted dashboard shows the last exported run. It is not live.
