"""Monthly HTML research brief, generated from the database."""

from __future__ import annotations

import html
from datetime import date
from pathlib import Path

import pandas as pd

from . import config, db

MODEL_LABELS = {
    "rule_cdi": "CDI rule (2 months below threshold)",
    "logistic": "Logistic regression",
    "gbm": "Gradient boosting",
    "naive_momentum": "Naive: current IIP momentum",
}


def _fmt(v: float | None, pct: bool = False, digits: int = 2) -> str:
    if v is None or pd.isna(v):
        return "n/a"
    return f"{v:.0%}" if pct else f"{v:.{digits}f}"


def _drivers(conn, as_of: str) -> list[tuple[str, float]]:
    """Each CDI component's latest sign-adjusted z-score known at as_of."""
    cutoff = pd.Period(as_of, freq="M").end_time.strftime("%Y-%m-%d")
    out = []
    for key, ind in config.INDICATORS.items():
        if not ind.in_cdi:
            continue
        row = db.read(
            conn,
            "SELECT period, z FROM clean_indicators WHERE indicator=? AND release_date<=? "
            "AND z IS NOT NULL ORDER BY period DESC LIMIT 1",
            (key, cutoff),
        )
        if not row.empty:
            out.append((f"{ind.name} ({row.period[0]})", ind.demand_sign * float(row.z[0])))
    return sorted(out, key=lambda x: x[1])


def render(live: dict, db_path: Path | None = None) -> str:
    with db.connect(db_path) as conn:
        metrics = db.read(conn, "SELECT * FROM backtest_metrics WHERE scenario='ex_covid'")
        drivers = _drivers(conn, live["as_of"]) if live else []

    if live:
        state = "weakening" if live["warning"] else "holding up"
        headline = f"Consumer demand is {state} (CDI {live['cdi']:+.2f}, previous month {live['cdi_prev']:+.2f})."
        call = (
            f"The CDI rule {'is' if live['warning'] else 'is not'} signalling a slowdown in industrial growth "
            f"by {live['target_period']} (threshold {live['threshold']:+.2f})."
        )
    else:
        headline, call = "Not enough data for a reading yet.", ""

    weakest = [d for d in drivers if d[1] < 0][:2]
    strongest = [d for d in drivers[::-1] if d[1] > 0][:2]
    watch = ", ".join(n for n, _ in weakest) or "no component is below its norm"

    m = metrics.pivot(index="model", columns="metric", values="value") if not metrics.empty else pd.DataFrame()
    rows = ""
    for model, label in MODEL_LABELS.items():
        if model in m.index:
            r = m.loc[model]
            rows += (
                f"<tr><td>{label}</td><td>{_fmt(r.get('hit_rate'), True)}</td>"
                f"<td>{_fmt(r.get('false_alarm_rate'), True)}</td><td>{_fmt(r.get('balanced_accuracy'), True)}</td>"
                f"<td>{_fmt(r.get('episodes_caught'), digits=0)}/{_fmt(r.get('episodes_total'), digits=0)}</td>"
                f"<td>{_fmt(r.get('mean_lead_months'), digits=1)}</td></tr>"
            )
    driver_rows = "".join(
        f"<tr><td>{html.escape(n)}</td><td class='{'neg' if v < 0 else 'pos'}'>{v:+.2f}</td></tr>" for n, v in drivers
    )
    implication = (
        "Investment implication: favour defensives over consumer discretionary until the CDI turns back up."
        if live and live["warning"]
        else "Investment implication: no slowdown signal; consumer-facing sectors are not flagged."
    )

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>SignalDesk brief {live.get('as_of', '')}</title>
<style>
body{{font:15px/1.55 system-ui,sans-serif;max-width:760px;margin:40px auto;padding:0 20px;color:#1b1f24}}
h1{{font-size:22px;margin-bottom:4px}} .muted{{color:#5b6470}} table{{border-collapse:collapse;width:100%;margin:12px 0}}
td,th{{border-bottom:1px solid #e3e6ea;padding:6px 8px;text-align:left}} th{{font-weight:600}}
.neg{{color:#b42318}} .pos{{color:#067647}} .call{{background:#f4f6f8;padding:12px 14px;border-radius:6px}}
</style></head><body>
<h1>SignalDesk monthly brief: {live.get('as_of', 'n/a')}</h1>
<p class="muted">Generated {date.today().isoformat()} from public data available by the end of {live.get('as_of', 'n/a')}.</p>
<p class="call"><strong>{headline}</strong><br>{call}</p>
<h2>What moved</h2>
<p>Weakest components: {html.escape(watch)}. Strongest: {html.escape(', '.join(n for n, _ in strongest) or 'none above norm')}.</p>
<table><tr><th>Component (latest month known)</th><th>Signed z-score</th></tr>{driver_rows}</table>
<h2>Watch next month</h2>
<p>Whether the weakest components recover, and the next IIP release, which confirms or rejects this call.</p>
<p>{implication}</p>
<h2>Track record (walk-forward, COVID months excluded)</h2>
<table><tr><th>Model</th><th>Hit rate</th><th>False alarms</th><th>Balanced acc.</th><th>Slowdowns caught</th><th>Avg lead (months)</th></tr>{rows}</table>
<p class="muted">Every number above uses only data that had been published by each decision date. Not investment advice.</p>
</body></html>"""


def write(live: dict, db_path: Path | None = None) -> Path:
    config.REPORTS_DIR.mkdir(exist_ok=True)
    path = config.REPORTS_DIR / f"brief_{live.get('as_of', 'latest')}.html"
    path.write_text(render(live, db_path), encoding="utf-8")
    return path
