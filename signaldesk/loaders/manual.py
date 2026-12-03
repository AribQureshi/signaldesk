"""Manual CSV loaders for sources without a usable public API.

Each file lives in data/manual/<indicator>.csv with columns period,value
(period as YYYY-MM). trends.csv may instead be the raw Google Trends export.
"""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

from .. import config
from . import COLUMNS, frame

MANUAL_INDICATORS = ["fuel", "vehicles", "credit", "trends"]


def _normalise_period(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s.astype(str).str.strip(), format="mixed").dt.strftime("%Y-%m")


def parse_simple(text: str) -> dict[str, float]:
    df = pd.read_csv(io.StringIO(text))
    df.columns = [c.strip().lower() for c in df.columns]
    if not {"period", "value"} <= set(df.columns):
        raise ValueError("expected columns: period,value")
    df["period"] = _normalise_period(df["period"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["value"])
    return dict(zip(df["period"], df["value"]))


def parse_google_trends(text: str) -> dict[str, float]:
    """Parse a Google Trends 'Interest over time' CSV; average the search terms."""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.split(",")[0].strip() in ("Month", "Time", "Week"))
    df = pd.read_csv(io.StringIO("\n".join(lines[start:])))
    date_col, term_cols = df.columns[0], list(df.columns[1:])
    vals = df[term_cols].replace("<1", "0.5").apply(pd.to_numeric, errors="coerce")
    monthly = pd.DataFrame({"period": _normalise_period(df[date_col]), "value": vals.mean(axis=1)})
    monthly = monthly.groupby("period")["value"].mean()  # weekly exports roll up to months
    return monthly.dropna().to_dict()


def load(indicator: str, directory: Path | None = None) -> pd.DataFrame:
    path = (directory or config.MANUAL_DIR) / f"{indicator}.csv"
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    text = path.read_text(encoding="utf-8-sig")
    first = text.lstrip().splitlines()[0].lower() if text.strip() else ""
    rows = parse_simple(text) if first.startswith("period") else parse_google_trends(text)
    return frame(indicator, rows)
