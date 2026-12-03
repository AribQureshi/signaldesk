"""Month and release-date helpers. Periods are 'YYYY-MM' strings throughout."""

from __future__ import annotations

import pandas as pd

MONTHS = {
    m: i
    for i, m in enumerate(
        [
            "january", "february", "march", "april", "may", "june",
            "july", "august", "september", "october", "november", "december",
        ],
        start=1,
    )
}


def period(year: int, month: int | str) -> str:
    if isinstance(month, str):
        month = MONTHS[month.strip().lower()]
    return f"{int(year):04d}-{int(month):02d}"


def month_end(p: str) -> pd.Timestamp:
    return pd.Period(p, freq="M").end_time.normalize()


def release_date(p: str, lag_days: int) -> str:
    """Estimated first-publication date: end of the reference month plus the lag."""
    return (month_end(p) + pd.Timedelta(days=lag_days)).strftime("%Y-%m-%d")


def shift(p: str, months: int) -> str:
    return str(pd.Period(p, freq="M") + months)


def months_between(a: str, b: str) -> int:
    """Number of months from a to b (b - a)."""
    return (pd.Period(b, freq="M") - pd.Period(a, freq="M")).n


def month_range(start: str, end: str) -> list[str]:
    return [str(p) for p in pd.period_range(start, end, freq="M")]
