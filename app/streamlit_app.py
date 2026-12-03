"""SignalDesk dashboard. Run: uv run streamlit run app/streamlit_app.py

Design: a weather bulletin for Indian consumer demand. The page opens with the
outlook, the way a forecast opens with tomorrow's weather, then shows the
evidence and the honest track record.
"""

from __future__ import annotations

import html
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from signaldesk import backtest, config, db, signals  # noqa: E402
from signaldesk.periods import month_end, months_between  # noqa: E402

st.set_page_config(page_title="SignalDesk · India demand outlook", layout="wide")

# ---------------------------------------------------------------- design tokens
INK = "#14213D"       # deep indigo: text, IIP line
MUTED = "#5C6B7A"     # secondary text
FOG = "#EEF2F3"       # page
RULE = "#C9D3DA"      # hairlines, grid
TEAL = "#1F7A8C"      # monsoon teal: the demand index, stronger demand
TURMERIC = "#E0A100"  # warnings, slowdown periods, weaker demand
TURMERIC_TEXT = "#8A5E00"  # turmeric dark enough for text on fog
DISPLAY = "'Barlow Condensed', 'Arial Narrow', sans-serif"
BODY = "'IBM Plex Sans', system-ui, sans-serif"

SHORT_NAMES = {
    "cpi": "Inflation (CPI)",
    "fuel": "Petrol and diesel use",
    "vehicles": "Vehicle sales",
    "credit": "Bank credit",
    "trends": "Spending searches",
}

MODEL_NAMES = {
    "rule_cdi": "Demand index rule",
    "logistic": "Logistic regression",
    "gbm": "Gradient boosting",
    "naive_momentum": "Naive: follow current IIP trend",
}

st.html(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap');
html, body, [class*="st-"], .stMarkdown, .stTabs button {{ font-family: {BODY}; }}
header[data-testid="stHeader"] {{ background: transparent; }}
#MainMenu, footer {{ visibility: hidden; }}
.block-container {{ padding-top: 2.2rem; max-width: 1180px; }}

.sd-mast {{ display:flex; justify-content:space-between; align-items:baseline;
  border-bottom:1px solid {RULE}; padding-bottom:.6rem; margin-bottom:2rem; color:{MUTED}; font-size:.92rem; }}
.sd-mast b {{ font-family:{DISPLAY}; font-weight:700; font-size:1.55rem; letter-spacing:.01em; color:{INK}; }}

.sd-hero {{ display:grid; grid-template-columns: minmax(0,1.15fr) minmax(0,1fr); gap:3rem; align-items:end; margin-bottom:2.6rem; }}
.sd-when {{ color:{MUTED}; font-size:1rem; margin:0 0 .2rem; }}
.sd-word {{ font-family:{DISPLAY}; font-weight:700; line-height:.86; font-size:clamp(4.2rem, 9vw, 7.6rem);
  margin:0; letter-spacing:-.01em; }}
.sd-word.clear {{ color:{TEAL}; }} .sd-word.watch {{ color:{TURMERIC_TEXT}; }} .sd-word.warn {{ color:#B4441F; }}
.sd-why {{ font-size:1.08rem; line-height:1.55; color:{INK}; max-width:34em; margin:1.1rem 0 0; }}

.sd-gauge-title {{ font-size:.95rem; color:{MUTED}; margin-bottom:2rem; }}
.sd-band {{ position:relative; height:16px; border-radius:8px;
  background:linear-gradient(90deg, {TURMERIC} 0%, #F3D98A 30%, #DCE5E9 50%, #9CCBD3 70%, {TEAL} 100%); }}
.sd-tick {{ position:absolute; top:-9px; bottom:-9px; width:2px; background:{INK}; }}
.sd-tick span {{ position:absolute; top:-1.5rem; left:50%; transform:translateX(-50%); white-space:nowrap; font-size:.8rem; color:{INK}; }}
.sd-dot {{ position:absolute; top:50%; width:26px; height:26px; margin:-13px 0 0 -13px; border-radius:50%;
  background:{INK}; border:4px solid {FOG}; box-shadow:0 0 0 1px {INK}; animation:sd-slide 1.1s cubic-bezier(.2,.8,.2,1) both; }}
.sd-dot.prev {{ width:14px; height:14px; margin:-7px 0 0 -7px; background:{FOG}; border:2px solid {INK}; box-shadow:none; animation:none; }}
@keyframes sd-slide {{ from {{ left:50%; }} }}
@media (prefers-reduced-motion: reduce) {{ .sd-dot {{ animation:none; }} }}
.sd-scale {{ display:flex; justify-content:space-between; font-size:.82rem; color:{MUTED}; margin-top:.75rem; }}
.sd-read {{ display:flex; gap:2.2rem; margin-top:1.4rem; }}
.sd-read div {{ font-size:.85rem; color:{MUTED}; }}
.sd-read b {{ display:block; font-family:{DISPLAY}; font-weight:600; font-size:2rem; color:{INK}; line-height:1.05; }}

.sd-h {{ font-family:{DISPLAY}; font-weight:600; font-size:1.7rem; line-height:1.1; color:{INK}; margin:0 0 .35rem; }}
.sd-sub {{ color:{MUTED}; font-size:.95rem; margin:0 0 .6rem; max-width:46em; }}

.sd-table {{ width:100%; border-collapse:collapse; font-size:.95rem; }}
.sd-table th {{ text-align:right; font-weight:500; color:{MUTED}; padding:.45rem .5rem; border-bottom:1px solid {RULE}; font-size:.85rem; }}
.sd-table th:first-child, .sd-table td:first-child {{ text-align:left; }}
.sd-table td {{ text-align:right; padding:.6rem .5rem; border-bottom:1px solid {RULE}; font-variant-numeric:tabular-nums; }}
.sd-table tr.best td {{ font-weight:600; }}
.sd-table tr.best td:first-child {{ box-shadow: inset 3px 0 0 {TEAL}; padding-left:.8rem; }}
.sd-note {{ font-size:.88rem; color:{MUTED}; line-height:1.5; margin-top:.8rem; }}
.sd-note b {{ color:{INK}; font-weight:600; }}

.stTabs [data-baseweb="tab-list"] {{ gap:1.6rem; border-bottom:1px solid {RULE}; }}
.stTabs [data-baseweb="tab"] {{ font-family:{DISPLAY}; font-size:1.2rem; font-weight:600; padding:0 0 .4rem; background:transparent; }}
*:focus-visible {{ outline:2px solid {TEAL} !important; outline-offset:2px; }}

@media (max-width: 820px) {{
  .sd-hero {{ grid-template-columns:1fr; gap:2rem; }}
  .sd-mast {{ flex-direction:column; gap:.2rem; }}
}}
</style>
""")


# ---------------------------------------------------------------- data

@st.cache_data(ttl=600)
def load() -> dict[str, pd.DataFrame]:
    with db.connect() as conn:
        return {
            "clean": db.read(conn, "SELECT * FROM clean_indicators"),
            "signals": db.read(conn, "SELECT * FROM signals"),
            "preds": db.read(conn, "SELECT * FROM backtest_predictions"),
            "metrics": db.read(conn, "SELECT * FROM backtest_metrics"),
        }


def month_name(p: str) -> str:
    return pd.Period(p, freq="M").strftime("%B %Y")


def short_month(p: str) -> str:
    return pd.Period(p, freq="M").strftime("%b %Y")


def to_ts(periods) -> list[pd.Timestamp]:
    return [pd.Period(p, freq="M").to_timestamp() for p in periods]


data = load()
if data["signals"].empty:
    st.error("No data yet. Run `uv run signaldesk all` in the project folder, then reload this page.")
    st.stop()

clean = data["clean"]
sig = signals.wide(data["signals"])
growth = backtest.growth_series(clean)
frame = backtest.build_frame(clean, sig)
live = backtest.live_reading(backtest.BacktestResult(pd.DataFrame(), pd.DataFrame(), [], frame))


def drivers(as_of: str) -> tuple[list[tuple[str, str, float]], list[str]]:
    """Each demand component's latest signed z-score that was public at as_of, and the stale ones."""
    cutoff = month_end(as_of).strftime("%Y-%m-%d")
    out, stale = [], []
    for key, ind in config.INDICATORS.items():
        if not ind.in_cdi:
            continue
        d = clean[(clean.indicator == key) & (clean.release_date <= cutoff)].dropna(subset=["z"])
        if d.empty:
            continue
        last = d.sort_values("period").iloc[-1]
        if months_between(last.period, as_of) > config.MAX_STALENESS_MONTHS:
            stale.append(f"{SHORT_NAMES[key]} (last {short_month(last.period)})")
            continue
        out.append((SHORT_NAMES[key], last.period, ind.demand_sign * float(last.z)))
    return sorted(out, key=lambda x: x[2]), stale


# ---------------------------------------------------------------- masthead + hero

st.html(f"""
<div class="sd-mast"><b>SignalDesk</b>
<span>Early warnings for Indian consumer demand, built only from data public at each date</span></div>
""")

if live:
    cdi, prev, theta = live["cdi"], live["cdi_prev"], live["threshold"]
    if live["warning"]:
        state, word = "warn", "Weakening"
        why = (f"The demand index has been below its slowdown threshold for two months running "
               f"({prev:+.2f}, then {cdi:+.2f}). The rule expects industrial growth to fall below its "
               f"recent norm by {month_name(live['target_period'])}.")
    elif cdi < theta:
        state, word = "watch", "On watch"
        why = (f"The demand index fell to {cdi:+.2f}, just under the slowdown threshold of {theta:+.2f}. "
               f"One more month below it would trigger a slowdown warning for {month_name(live['target_period'])}.")
    else:
        state, word = "clear", "Holding up"
        why = (f"The demand index is {cdi:+.2f}, above the slowdown threshold of {theta:+.2f}. "
               f"No slowdown is expected by {month_name(live['target_period'])}.")

    def pos(v: float) -> float:
        return max(0.0, min(100.0, (v + 2.5) / 5 * 100))

    st.html(f"""
<div class="sd-hero">
  <div>
    <p class="sd-when">Demand outlook, read at the end of {month_name(live['as_of'])}</p>
    <p class="sd-word {state}">{word}</p>
    <p class="sd-why">{html.escape(why)}</p>
  </div>
  <div>
    <div class="sd-gauge-title">Consumer Demand Index, in standard deviations from its usual level</div>
    <div class="sd-band" role="img" aria-label="Index {cdi:+.2f}, threshold {theta:+.2f}, last month {prev:+.2f}">
      <div class="sd-tick" style="left:{pos(theta)}%"><span>Slowdown threshold</span></div>
      <div class="sd-dot prev" style="left:{pos(prev)}%" title="Last month {prev:+.2f}"></div>
      <div class="sd-dot" style="left:{pos(cdi)}%" title="This month {cdi:+.2f}"></div>
    </div>
    <div class="sd-scale"><span>Weaker demand</span><span>Usual</span><span>Stronger demand</span></div>
    <div class="sd-read">
      <div><b>{cdi:+.2f}</b>this month</div>
      <div><b>{prev:+.2f}</b>last month</div>
      <div><b>{theta:+.2f}</b>threshold</div>
    </div>
  </div>
</div>
""")

# ---------------------------------------------------------------- main chart

PLOT_FONT = dict(family="IBM Plex Sans, sans-serif", color=INK, size=13)


def base_layout(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(
        height=height, font=PLOT_FONT, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified",
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="white", font=PLOT_FONT),
    )
    fig.update_xaxes(showgrid=False, linecolor=RULE, ticks="outside", tickcolor=RULE)
    fig.update_yaxes(gridcolor="#D8E0E5", zeroline=False)
    return fig


low = backtest.low_growth(growth).dropna()
runs, start = [], None
for p, v in low.items():
    if v == 1 and start is None:
        start = p
    if v != 1 and start is not None:
        runs.append((start, p))
        start = None
if start is not None:
    runs.append((start, low.index[-1]))

cdi_s = sig["cdi"].dropna()
fig = go.Figure()
for a, b in runs:
    fig.add_vrect(x0=to_ts([a])[0], x1=to_ts([b])[0], fillcolor=TURMERIC, opacity=0.24, line_width=0, layer="below")
fig.add_vrect(x0=to_ts([config.COVID_START])[0], x1=to_ts([config.COVID_END])[0],
              fillcolor=MUTED, opacity=0.08, line_width=0, layer="below")
fig.add_annotation(x=to_ts(["2021-01"])[0], y=0.02, yref="paper", text="COVID, left out<br>of the tests",
                   showarrow=False, font=dict(size=11, color=MUTED), yanchor="bottom", bgcolor=FOG)
fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Industrial growth below its norm",
                         marker=dict(symbol="square", size=12, color=TURMERIC, opacity=0.5)))
fig.add_trace(go.Scatter(x=to_ts(growth.dropna().index), y=growth.dropna().values, name="Industrial growth, % (IIP, 3-month avg)",
                         yaxis="y2", line=dict(color=INK, width=1.4, dash="dot"),
                         hovertemplate="%{y:.1f}%<extra>IIP growth</extra>"))
fig.add_trace(go.Scatter(x=to_ts(cdi_s.index), y=cdi_s.values, name="Consumer Demand Index",
                         line=dict(color=TEAL, width=3), hovertemplate="%{y:+.2f}<extra>Demand index</extra>"))
base_layout(fig, 430)
fig.update_layout(
    xaxis=dict(type="date"),
    yaxis=dict(title="Demand index", range=[-3.2, 3.2], dtick=1, zeroline=True, zerolinecolor=RULE),
    yaxis2=dict(title="IIP growth %", overlaying="y", side="right", range=[-12, 22], dtick=6,
                ticksuffix="%", showgrid=False),
)

st.html('<p class="sd-h">Does the demand index move before industry does?</p>'
        '<p class="sd-sub">Shaded months are when industrial growth ran below its 36-month norm: the slowdowns the '
        'index is trying to warn about. IIP growth during COVID runs off the chart.</p>')
st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

# ---------------------------------------------------------------- drivers + track record

left, right = st.columns([1, 1.15], gap="large")

with left:
    st.html('<p class="sd-h">What is moving the index</p>'
            '<p class="sd-sub">Each component\'s latest reading, in standard deviations. Below zero pulls the index down.</p>')
    drv, stale = drivers(live["as_of"]) if live else ([], [])
    if drv:
        labels = [f"{n}<br><span style='color:{MUTED};font-size:11px'>{short_month(p)} data</span>" for n, p, _ in drv]
        vals = [v for _, _, v in drv]
        bar = go.Figure(go.Bar(
            x=vals, y=labels, orientation="h",
            marker_color=[TEAL if v >= 0 else TURMERIC for v in vals],
            text=[f"{v:+.2f}" for v in vals], textposition="outside", cliponaxis=False,
            hovertemplate="%{x:+.2f}<extra></extra>",
        ))
        span = max(2.0, max(abs(v) for v in vals) + 0.6)
        base_layout(bar, 60 + 70 * len(drv))
        bar.update_layout(hovermode="closest", bargap=0.38, margin=dict(l=10, r=40, t=10, b=10),
                          font=dict(PLOT_FONT, size=14))
        bar.update_xaxes(range=[-span, span], zeroline=True, zerolinecolor=INK, zerolinewidth=1, showgrid=False,
                         showticklabels=False, ticks="")
        bar.update_yaxes(showgrid=False)
        st.plotly_chart(bar, width="stretch", config={"displayModeBar": False})
        if stale:
            st.html(f'<p class="sd-note">Left out this month because no recent release is available yet: '
                    f'{html.escape(", ".join(stale))}.</p>')
    else:
        st.info("No component has been published recently enough to read.")

with right:
    st.html('<p class="sd-h">Track record</p>'
            '<p class="sd-sub">Walk-forward test, July 2020 to December 2025, COVID months left out. '
            'Every model only saw data that was public at each decision date.</p>')
    m = data["metrics"]
    m = m[m.scenario == "ex_covid"].pivot(index="model", columns="metric", values="value")
    if not m.empty:
        best = m.loc[[k for k in MODEL_NAMES if k in m.index], "balanced_accuracy"].idxmax()

        def pct(v):
            return "n/a" if pd.isna(v) else f"{v:.0%}"

        rows = ""
        for key, name in MODEL_NAMES.items():
            if key not in m.index:
                continue
            r = m.loc[key]
            rows += (f"<tr class='{'best' if key == best else ''}'><td>{name}</td>"
                     f"<td>{r['balanced_accuracy']:.2f}</td><td>{pct(r['hit_rate'])}</td>"
                     f"<td>{pct(r['false_alarm_rate'])}</td>"
                     f"<td>{r['episodes_caught']:.0f} of {r['episodes_total']:.0f}</td></tr>")
        reg = m.loc["linear_growth"] if "linear_growth" in m.index else None
        reg_line = ""
        if reg is not None and pd.notna(reg.get("rmse")):
            gain = 1 - reg["rmse"] / reg["naive_rmse"]
            reg_line = (f"<b>Growth forecast:</b> predicting the size of growth three months out, the index-based "
                        f"regression misses by {reg['rmse']:.2f} points on average against {reg['naive_rmse']:.2f} "
                        f"for the naive forecast, <b>{gain:.0%} less error</b>. ")
        st.html(f"""
<table class="sd-table">
<tr><th>Model</th><th>Balanced accuracy</th><th>Hit rate</th><th>False alarms</th><th>Slowdowns caught</th></tr>
{rows}</table>
<p class="sd-note">{reg_line}Balanced accuracy of 0.50 is a coin flip. For calling slowdowns, nothing has yet beaten
simply following the current IIP trend, and with only 3 slowdowns in the test window the differences are not conclusive.</p>
""")

st.html('<div style="height:1.4rem"></div>')

# ---------------------------------------------------------------- deep dive

ind_tab, bt_tab, brief_tab, method_tab = st.tabs(["Indicators", "Backtest detail", "Monthly brief", "How it works"])

with ind_tab:
    c1, c2 = st.columns([1.4, 1], gap="large")
    with c1:
        choice = st.selectbox("Indicator", list(config.INDICATORS), format_func=lambda k: config.INDICATORS[k].name)
        ind = config.INDICATORS[choice]
        d = clean[clean.indicator == choice].dropna(subset=["yoy"])
        st.caption(f"{ind.source}. Assumed to be published {ind.release_lag_days} days after the month ends.")
        if d.empty:
            st.info("No data for this indicator yet. See data/manual/README.md for where to get it.")
        else:
            f2 = go.Figure(go.Scatter(x=to_ts(d.period), y=d.yoy, line=dict(color=TEAL if ind.demand_sign > 0 else TURMERIC_TEXT, width=2),
                                      hovertemplate="%{y:.1f}%<extra></extra>", name="Growth on a year earlier"))
            base_layout(f2, 320)
            f2.update_yaxes(title="% change on a year earlier", ticksuffix="%")
            st.plotly_chart(f2, width="stretch", config={"displayModeBar": False})
    with c2:
        st.html('<p class="sd-h" style="font-size:1.35rem">How far ahead does the index see?</p>'
                '<p class="sd-sub">Correlation between the index and IIP growth that many months later.</p>')
        lags = {}
        for k in range(0, 13):
            fut = growth.reindex([str(pd.Period(p, freq="M") + k) for p in cdi_s.index]).values
            lags[k] = pd.Series(cdi_s.values).corr(pd.Series(fut))
        lag_s = pd.Series(lags)
        peak = int(lag_s.idxmax())
        f3 = go.Figure(go.Bar(x=lag_s.index, y=lag_s.values,
                              marker_color=[TEAL if k == peak else "#9CCBD3" for k in lag_s.index],
                              hovertemplate="%{x} months ahead: %{y:.2f}<extra></extra>"))
        base_layout(f3, 300)
        f3.update_layout(hovermode="closest")
        f3.update_xaxes(title="Months ahead", dtick=2)
        f3.update_yaxes(title="Correlation")
        st.plotly_chart(f3, width="stretch", config={"displayModeBar": False})
        if peak == 0:
            st.caption(f"The link is strongest in the same month (r = {lag_s[0]:.2f}): the index moves with industry "
                       "rather than ahead of it. Its value is speed, since IIP is published about six weeks later.")
        else:
            st.caption(f"Strongest link: {peak} months ahead (r = {lag_s[peak]:.2f}).")

with bt_tab:
    scenario = st.radio("Sample", ["ex_covid", "all"], horizontal=True,
                        format_func=lambda s: "COVID left out" if s == "ex_covid" else "All months")
    p = data["preds"][(data["preds"].scenario == scenario)]
    model = st.selectbox("Model", [k for k in MODEL_NAMES if k in set(p.model)], format_func=MODEL_NAMES.get)
    pm = p[p.model == model].sort_values("as_of")
    if not pm.empty:
        f4 = go.Figure()
        f4.add_trace(go.Scatter(x=to_ts(pm.as_of), y=pm.actual, name="Slowdown actually followed", line_shape="hv",
                                fill="tozeroy", fillcolor="rgba(224,161,0,.22)", line=dict(color=TURMERIC, width=1)))
        f4.add_trace(go.Scatter(x=to_ts(pm.as_of), y=pm.warning * 0.85, name="Model warned", line_shape="hv",
                                line=dict(color=INK, width=2)))
        base_layout(f4, 280)
        f4.update_yaxes(tickvals=[0, 1], ticktext=["No", "Yes"], range=[-0.05, 1.1])
        st.plotly_chart(f4, width="stretch", config={"displayModeBar": False})
        st.caption("Each month is a decision made at that month end about industrial growth three months later.")
    full = data["metrics"][data["metrics"].scenario == scenario].pivot(index="model", columns="metric", values="value")
    full.index = [MODEL_NAMES.get(i, "Growth forecast (regression)") for i in full.index]
    cols = {
        "balanced_accuracy": "Balanced accuracy", "hit_rate": "Hit rate", "false_alarm_rate": "False alarms",
        "precision": "Precision", "episodes_caught": "Slowdowns caught", "episodes_total": "Slowdowns",
        "mean_lead_months": "Avg lead (months)", "rmse": "Forecast error", "naive_rmse": "Naive error",
        "rmse_vs_naive": "Error vs naive", "n": "Decisions",
    }
    full = full[[c for c in cols if c in full.columns]].astype(float)
    whole = {"episodes_caught", "episodes_total", "n"}
    shown = pd.DataFrame({
        cols[c]: full[c].map(lambda v, c=c: "–" if pd.isna(v) else (f"{v:.0f}" if c in whole else f"{v:.2f}"))
        for c in full.columns
    }, index=full.index)
    st.dataframe(shown, width="stretch")

with brief_tab:
    reports = sorted(config.REPORTS_DIR.glob("brief_*.html"))
    if reports:
        st.components.v1.html(reports[-1].read_text(encoding="utf-8"), height=1050, scrolling=True)
    else:
        st.info("No brief yet. Run `uv run signaldesk brief` to write one.")

with method_tab:
    st.markdown(f"""
**The question.** At the end of each month: will industrial growth three months from now be below its recent norm?
Official industrial data (IIP) arrives about six weeks late, so a reliable early read is worth having.

**The inputs.** Google searches for car loans, home loans and holidays; vehicle registrations from Vahan;
non-food bank credit from the RBI; and CPI inflation, which counts against demand. Each is turned into growth on a
year earlier, then scaled against its own history using the median and a robust spread, capped at ±3.

**Keeping the test honest.**
- Every number is stamped with the date it was first published. A decision only sees data out by that day.
- Scaling uses past months only, never later ones.
- The threshold and model weights are refit each month on outcomes already published.
- IIP is what we predict, so it never feeds the index.

**Known limits.** Revised data overwrites first releases. Vahan's state coverage changed over time. Only three
slowdowns fall inside the test window.
""")
