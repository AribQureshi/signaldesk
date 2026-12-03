"""SQLite storage: raw observations, clean indicators, signals and backtest output."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import pandas as pd

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS raw_observations (
    indicator    TEXT NOT NULL,
    period       TEXT NOT NULL,          -- reference month, YYYY-MM
    value        REAL NOT NULL,
    release_date TEXT NOT NULL,          -- first date the value was public, YYYY-MM-DD
    source       TEXT NOT NULL,
    fetched_at   TEXT NOT NULL,
    PRIMARY KEY (indicator, period)
);

CREATE TABLE IF NOT EXISTS clean_indicators (
    indicator    TEXT NOT NULL,
    period       TEXT NOT NULL,
    value        REAL NOT NULL,
    yoy          REAL,                   -- % change on the same month a year earlier
    z            REAL,                   -- expanding z-score of yoy (past data only)
    release_date TEXT NOT NULL,
    PRIMARY KEY (indicator, period)
);

CREATE TABLE IF NOT EXISTS signals (
    signal       TEXT NOT NULL,
    as_of        TEXT NOT NULL,          -- decision month, YYYY-MM (known at its month end)
    value        REAL,
    n_components INTEGER NOT NULL,
    PRIMARY KEY (signal, as_of)
);

CREATE TABLE IF NOT EXISTS backtest_predictions (
    scenario      TEXT NOT NULL,         -- 'all' or 'ex_covid'
    model         TEXT NOT NULL,
    as_of         TEXT NOT NULL,
    target_period TEXT NOT NULL,
    score         REAL,
    warning       INTEGER NOT NULL,
    actual        INTEGER NOT NULL,
    PRIMARY KEY (scenario, model, as_of)
);

CREATE TABLE IF NOT EXISTS backtest_metrics (
    scenario TEXT NOT NULL,
    model    TEXT NOT NULL,
    metric   TEXT NOT NULL,
    value    REAL,
    PRIMARY KEY (scenario, model, metric)
);
"""


@contextmanager
def connect(path: Path | None = None) -> Iterator[sqlite3.Connection]:
    path = path or config.DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        conn.executescript(SCHEMA)
        yield conn
        conn.commit()
    finally:
        conn.close()


def upsert_raw(conn: sqlite3.Connection, df: pd.DataFrame, source: str) -> int:
    """Insert or replace raw rows. df needs columns indicator, period, value, release_date."""
    if df.empty:
        return 0
    fetched = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = [
        (r.indicator, r.period, float(r.value), r.release_date, source, fetched)
        for r in df.itertuples(index=False)
    ]
    conn.executemany(
        "INSERT OR REPLACE INTO raw_observations VALUES (?, ?, ?, ?, ?, ?)", rows
    )
    return len(rows)


def replace_table(conn: sqlite3.Connection, table: str, df: pd.DataFrame, where: str = "") -> None:
    conn.execute(f"DELETE FROM {table} {where}")
    if not df.empty:
        df.to_sql(table, conn, if_exists="append", index=False)


def read(conn: sqlite3.Connection, sql: str, params: tuple = ()) -> pd.DataFrame:
    return pd.read_sql_query(sql, conn, params=params)
