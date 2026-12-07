"""Data Quality Monitor dashboard.

Reads only the small files in exports/ written by the local pandas pipeline.
It does not run the pipeline, Spark or Java.
Run locally: streamlit run dashboard/app.py
"""
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

EXPORTS = Path(__file__).resolve().parent.parent / "exports"
TEAL, RED, GRID, INK = "#0F766E", "#B91C1C", "#E5E7EB", "#374151"

st.set_page_config(page_title="Data Quality Monitor", layout="wide")


@st.cache_data
def load():
    info = json.loads((EXPORTS / "run_info.json").read_text(encoding="utf-8"))
    daily = pd.read_csv(EXPORTS / "daily_metrics.csv", parse_dates=["date"])
    quarantine = pd.read_csv(EXPORTS / "quarantine.csv", dtype=str, keep_default_na=False)
    quarantine["file_date"] = pd.to_datetime(quarantine["file_date"])
    evals = {name: pd.read_csv(EXPORTS / f"{name}.csv") for name in
             ["eval_rows_summary", "eval_rows_by_error_type", "eval_days_methods"]}
    alerts = pd.read_csv(EXPORTS / "calendar_alerts.csv", parse_dates=["date"])
    return info, daily, quarantine, evals, alerts


def line_chart(df, y, title, y_title, flags=None, y_format=None):
    """One teal series; optional red markers on flagged days."""
    fig = go.Figure(go.Scatter(x=df["date"], y=df[y], mode="lines", name=y_title,
                               line=dict(color=TEAL, width=2),
                               hovertemplate="%{x|%d %b %Y}<br>%{y:" + (y_format or ",.0f") + "}<extra></extra>"))
    if flags is not None and flags.any():
        f = df[flags]
        fig.add_trace(go.Scatter(x=f["date"], y=f[y], mode="markers", name="Flagged day",
                                 marker=dict(color=RED, size=8, line=dict(color="white", width=2)),
                                 hovertemplate="Flagged %{x|%d %b %Y}<br>%{y:" + (y_format or ",.0f") + "}<extra></extra>"))
    fig.update_layout(title=dict(text=title, font=dict(size=14, color=INK)), height=280,
                      margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="white", paper_bgcolor="white",
                      showlegend=bool(flags is not None and flags.any()), hovermode="x unified",
                      legend=dict(orientation="h", y=1.12, x=1, xanchor="right"))
    fig.update_xaxes(showgrid=False, linecolor=GRID)
    fig.update_yaxes(title=y_title, gridcolor=GRID, zeroline=False, tickformat=y_format)
    return fig


try:
    info, daily, quarantine, evals, alerts = load()
except FileNotFoundError as e:
    st.error(f"Result files not found ({e.filename}). Run the local pipeline first: "
             "python -m dqm.pipeline, then python -m dqm.evaluate.")
    st.stop()


# ---- Sidebar filters ----------------------------------------------------
st.sidebar.header("Filters")
first, last = daily["date"].min().date(), daily["date"].max().date()
picked = st.sidebar.date_input("File date range", (first, last), min_value=first, max_value=last)
start, end = (picked if len(picked) == 2 else (picked[0], picked[0]))
method = st.sidebar.radio("Unusual-day method", ["Isolation Forest", "Rolling z-score"])
flag_col = "iforest_flag" if method == "Isolation Forest" else "zscore_flag"
st.sidebar.caption(f"Test period starts {info['first_test_day']}. Isolation Forest is trained "
                   "on earlier days only.")

d = daily[(daily["date"].dt.date >= start) & (daily["date"].dt.date <= end)]
q = quarantine[(quarantine["file_date"].dt.date >= start) & (quarantine["file_date"].dt.date <= end)]
# ---- Header -------------------------------------------------------------
st.title("Data Quality Monitor")
st.caption(f"Dataset: {info['dataset']}  ·  Date range: {start:%d %b %Y} to {end:%d %b %Y}  ·  "
           f"Last pipeline run: {info['run_finished']}")
st.caption("Note: errors and unusual days were added to the public dataset on purpose, so detection "
           "can be measured. The pipeline runs locally (pandas, DuckDB, scikit-learn) and exports "
           "small CSV files; this app only reads those files.")

if d.empty:
    st.write("No daily files in the selected date range.")
    st.stop()

# ---- Key numbers --------------------------------------------------------
rows, bad = int(d["rows_received"].sum()), int(d["rows_quarantined"].sum())
c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows processed", f"{rows:,}")
c2.metric("Pass rate", f"{1 - bad / rows:.2%}")
c3.metric("Quarantined rows", f"{bad:,}")
c4.metric("Flagged days", f"{int(d[flag_col].sum()):,}",
          help=f"Days flagged by {method}: volume, revenue, order value, quantity or reject share "
               "looked unusual.")

# ---- Trends -------------------------------------------------------------
st.subheader("Daily trends")
left, right = st.columns(2)
left.plotly_chart(line_chart(d, "rows_received", "Rows received per day", "Rows", d[flag_col]),
                  use_container_width=True, config={"displayModeBar": False})
right.plotly_chart(line_chart(d.assign(pass_rate=1 - d["reject_share"]), "pass_rate",
                              "Pass rate per day", "Pass rate", y_format=".1%"),
                   use_container_width=True, config={"displayModeBar": False})
left.plotly_chart(line_chart(d, "revenue", "Valid sales revenue per day (GBP)", "GBP", d[flag_col]),
                  use_container_width=True, config={"displayModeBar": False})
right.plotly_chart(line_chart(d, "avg_order_value", "Average order value per day (GBP)", "GBP",
                              d[flag_col], y_format=",.2f"),
                   use_container_width=True, config={"displayModeBar": False})

# ---- Errors by rule -----------------------------------------------------
st.subheader("Quarantined rows by rule")
if q.empty:
    st.write("No quarantined rows in the selected date range.")
else:
    rules = (q["reason"].str.split(";").explode().str.strip().str.split(":").str[0]
             .value_counts().sort_values())
    fig = go.Figure(go.Bar(x=rules.values, y=rules.index, orientation="h", marker_color=TEAL,
                           text=[f"{v:,}" for v in rules.values], textposition="outside",
                           hovertemplate="%{y}: %{x:,} rows<extra></extra>"))
    fig.update_layout(height=40 + 28 * len(rules), margin=dict(l=10, r=40, t=10, b=10),
                      plot_bgcolor="white", paper_bgcolor="white", bargap=0.35)
    fig.update_xaxes(title="Rows (a row can fail more than one rule)", gridcolor=GRID)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

# ---- Detection results --------------------------------------------------
st.subheader("Unusual days: rolling z-score vs Isolation Forest")
st.caption(f"Test period from {info['first_test_day']}, 10 unusual days injected. Whole run, not "
           "filtered by date. Isolation Forest contamination 0.03 was fixed before testing; "
           "0.01 and 0.05 are shown only as a sensitivity check.")
methods = evals["eval_days_methods"].rename(columns=lambda c: c.replace("_", " ").capitalize())
st.dataframe(methods, hide_index=True, use_container_width=True,
             column_config={"Precision": st.column_config.NumberColumn(format="%.2f"),
                            "Recall": st.column_config.NumberColumn(format="%.2f")})

st.markdown("**Row validation against injected errors (whole run)**")
by_type = evals["eval_rows_by_error_type"].rename(columns=lambda c: c.replace("_", " ").capitalize())
s = evals["eval_rows_summary"].set_index("metric")["value"]
st.dataframe(by_type, hide_index=True, use_container_width=True,
             column_config={"Recall": st.column_config.NumberColumn(format="%.2f")})
st.caption(f"Good rows wrongly flagged: {int(s['good_rows_wrongly_flagged']):,} of "
           f"{int(s['good_rows']):,}. Errors were injected into a pre-cleaned copy of the data "
           "and the rules target the injected error types, so these numbers are an upper bound, "
           "not a real-world estimate.")

if not alerts.empty:
    a = alerts[(alerts["date"].dt.date >= start) & (alerts["date"].dt.date <= end)]
    st.markdown(f"**File calendar alerts** ({len(a)} in range)")
    st.dataframe(a.assign(date=a["date"].dt.strftime("%Y-%m-%d")), hide_index=True,
                 use_container_width=True)

# ---- Quarantine table ---------------------------------------------------
st.subheader("Quarantined rows")
if q.empty:
    st.write("No quarantined rows in the selected date range.")
else:
    all_rules = sorted(q["reason"].str.split(";").explode().str.strip().str.split(":").str[0].unique())
    chosen = st.multiselect("Rule", all_rules, placeholder="All rules")
    shown = q
    if chosen:
        shown = q[q["reason"].apply(lambda r: any(x in r for x in chosen))]
    shown = shown.assign(file_date=shown["file_date"].dt.strftime("%Y-%m-%d"))
    st.caption(f"{len(shown):,} rows")
    st.dataframe(shown, hide_index=True, use_container_width=True, height=360)
    st.download_button("Download CSV", shown.to_csv(index=False).encode("utf-8"),
                       file_name="quarantined_rows.csv", mime="text/csv")
