"""SignalDesk dashboard. Run: uv run streamlit run app/streamlit_app.py"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signaldesk import backtest, brief, config, db, signals  # noqa: E402

st.set_page_config(page_title="SignalDesk", layout="wide")


@st.cache_data(ttl=600)
def load() -> dict[str, pd.DataFrame]:
    with db.connect() as conn:
        return {
            "clean": db.read(conn, "SELECT * FROM clean_indicators"),
            "signals": db.read(conn, "SELECT * FROM signals"),
            "preds": db.read(conn, "SELECT * FROM backtest_predictions"),
            "metrics": db.read(conn, "SELECT * FROM backtest_metrics"),
        }


data = load()
if data["signals"].empty:
    st.error("No data yet. Run `uv run signaldesk all` first.")
    st.stop()

sig = signals.wide(data["signals"])
growth = backtest.growth_series(data["clean"])

st.title("SignalDesk")
st.caption("Early-warning signals for Indian consumer demand, built only from data public at each date.")
overview, sig_tab, bt_tab, brief_tab = st.tabs(["Overview", "Signals", "Backtest", "Brief"])

with overview:
    latest = sig["cdi"].dropna()
    c1, c2, c3 = st.columns(3)
    if not latest.empty:
        c1.metric("Consumer Demand Index", f"{latest.iloc[-1]:+.2f}",
                  f"{latest.iloc[-1] - latest.iloc[-2]:+.2f} vs last month" if len(latest) > 1 else None)
        c1.caption(f"As of end of {latest.index[-1]}")
    ip = sig.get("inflation_pressure", pd.Series(dtype=float)).dropna()
    if not ip.empty:
        c2.metric("Inflation pressure (z)", f"{ip.iloc[-1]:+.2f}")
    if growth.notna().any():
        g = growth.dropna()
        c3.metric("IIP growth, 3-mo avg", f"{g.iloc[-1]:.1f}%", help=f"Reference month {g.index[-1]}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=latest.index, y=latest.values, name="CDI (as of month end)", yaxis="y1"))
    fig.add_trace(go.Scatter(x=growth.index, y=growth.values, name="IIP growth % (reference month)", yaxis="y2",
                             line=dict(dash="dot")))
    fig.update_layout(height=420, yaxis=dict(title="CDI (z)"),
                      yaxis2=dict(title="IIP growth %", overlaying="y", side="right"),
                      legend=dict(orientation="h", y=1.1), margin=dict(t=30))
    st.plotly_chart(fig, width="stretch")
    st.caption("If the CDI leads, its turns should appear to the left of the matching turns in IIP growth.")

with sig_tab:
    clean = data["clean"]
    choice = st.selectbox("Indicator", list(config.INDICATORS),
                          format_func=lambda k: config.INDICATORS[k].name)
    d = clean[clean["indicator"] == choice].set_index("period")
    ind = config.INDICATORS[choice]
    st.caption(f"Source: {ind.source} · unit: {ind.unit} · assumed release lag: {ind.release_lag_days} days")
    if d.empty:
        st.info("No data for this indicator yet. See data/manual/README.md.")
    else:
        st.line_chart(d[["yoy"]].rename(columns={"yoy": "YoY growth %"}))
        st.line_chart(d[["z"]].rename(columns={"z": "z-score (expanding, past data only)"}))
    st.subheader("Lead-lag: correlation of CDI with future IIP growth")
    cdi = sig["cdi"].dropna()
    lags = {}
    for k in range(0, 13):
        future = growth.reindex([str(pd.Period(p, freq="M") + k) for p in cdi.index]).values
        lags[k] = pd.Series(cdi.values).corr(pd.Series(future))
    st.bar_chart(pd.Series(lags, name="correlation").rename_axis("months ahead"))

with bt_tab:
    scenario = st.radio("Sample", ["ex_covid", "all"], horizontal=True,
                        format_func=lambda s: "Excluding COVID (2020-03 to 2021-12)" if s == "ex_covid" else "All months")
    m = data["metrics"][data["metrics"]["scenario"] == scenario]
    if m.empty:
        st.info("Backtest has not run yet.")
    else:
        table = m.pivot(index="model", columns="metric", values="value")
        st.dataframe(table.style.format("{:.2f}", na_rep="n/a"), width="stretch")
        st.caption(
            f"Walk-forward: at each month end, models are refit on outcomes already published, then asked whether "
            f"IIP growth {config.HORIZON_MONTHS} months ahead will be below its trailing "
            f"{config.MEDIAN_WINDOW}-month median."
        )
        p = data["preds"][(data["preds"]["scenario"] == scenario) & (data["preds"]["model"] == "rule_cdi")]
        if not p.empty:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=p["as_of"], y=p["actual"], name="Slowdown ahead (actual)", line_shape="hv"))
            fig.add_trace(go.Scatter(x=p["as_of"], y=p["warning"] * 0.9, name="CDI rule warning", line_shape="hv"))
            fig.update_layout(height=300, yaxis=dict(tickvals=[0, 1]), legend=dict(orientation="h", y=1.15))
            st.plotly_chart(fig, width="stretch")

with brief_tab:
    reports = sorted(config.REPORTS_DIR.glob("brief_*.html"))
    if reports:
        st.components.v1.html(reports[-1].read_text(encoding="utf-8"), height=1100, scrolling=True)
    else:
        st.info("No brief yet. Run `uv run signaldesk brief`.")
