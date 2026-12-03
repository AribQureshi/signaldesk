"""End-to-end steps: fetch -> build -> backtest. Each step reads and writes SQLite."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from . import backtest, config, db, signals
from .loaders import manual, mospi, ppac
from .periods import month_range
from .transform import clean, point_in_time

log = logging.getLogger("signaldesk")


def fetch(db_path: Path | None = None) -> dict[str, int]:
    """Download API sources and load manual CSVs. A failing source is logged, not fatal."""
    counts: dict[str, int] = {}
    with db.connect(db_path) as conn:
        # Manual files first, so API data overrides overlapping months
        for ind in manual.MANUAL_INDICATORS:
            df = manual.load(ind)
            if not df.empty:
                counts[f"{ind} (manual)"] = db.upsert_raw(conn, df, f"manual:{ind}.csv")
        for name, fn, source in (
            ("cpi", mospi.fetch_cpi, "MOSPI API"),
            ("iip", mospi.fetch_iip, "MOSPI API"),
            ("fuel", ppac.fetch_fuel, "PPAC"),
        ):
            try:
                counts[name] = db.upsert_raw(conn, fn(), source)
            except Exception as exc:  # network or format change: keep going with what we have
                log.warning("fetch %s failed: %s", name, exc)
                counts[name] = 0
    return counts


def build(db_path: Path | None = None) -> pd.DataFrame:
    """Raw -> clean indicators -> point-in-time panel -> signals."""
    with db.connect(db_path) as conn:
        raw = db.read(conn, "SELECT indicator, period, value, release_date FROM raw_observations")
        if raw.empty:
            raise RuntimeError("No raw data. Run `signaldesk fetch` first.")
        cleaned = clean(raw)
        db.replace_table(conn, "clean_indicators", cleaned)

        start = min(cleaned["period"])
        end = pd.Timestamp.today().to_period("M").strftime("%Y-%m")
        panel = point_in_time(cleaned, month_range(start, end))
        sig = signals.build(panel)
        db.replace_table(conn, "signals", sig)
    return sig


def run_backtest(db_path: Path | None = None) -> backtest.BacktestResult:
    with db.connect(db_path) as conn:
        cleaned = db.read(conn, "SELECT * FROM clean_indicators")
        sig = db.read(conn, "SELECT * FROM signals")
        result = backtest.run(cleaned, signals.wide(sig))
        preds = result.predictions[
            ["scenario", "model", "as_of", "target_period", "score", "warning", "actual"]
        ]
        db.replace_table(conn, "backtest_predictions", preds)
        db.replace_table(conn, "backtest_metrics", result.metrics)
    return result


def coverage(db_path: Path | None = None) -> pd.DataFrame:
    with db.connect(db_path) as conn:
        cov = db.read(
            conn,
            "SELECT indicator, source, COUNT(*) AS months, MIN(period) AS first, MAX(period) AS last "
            "FROM raw_observations GROUP BY indicator, source ORDER BY indicator",
        )
    cov["in_cdi"] = cov["indicator"].map(lambda k: config.INDICATORS[k].in_cdi)
    return cov
