"""Data loaders. Each returns a DataFrame with columns indicator, period, value, release_date."""

from __future__ import annotations

import pandas as pd

from .. import config
from ..periods import release_date

COLUMNS = ["indicator", "period", "value", "release_date"]


def frame(indicator: str, rows: dict[str, float]) -> pd.DataFrame:
    """Build a loader result, stamping each period with its estimated release date."""
    lag = config.INDICATORS[indicator].release_lag_days
    df = pd.DataFrame(
        [(indicator, p, v, release_date(p, lag)) for p, v in sorted(rows.items())],
        columns=COLUMNS,
    )
    return df.dropna(subset=["value"])
