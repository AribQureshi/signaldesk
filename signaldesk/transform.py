"""Cleaning and point-in-time alignment.

Two rules keep the backtest honest:
1. Every statistic for period p uses only periods <= p (expanding windows).
2. A decision made at the end of month t may only use periods whose
   release_date is on or before that day.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .periods import month_end, months_between


def expanding_z(x: pd.Series, min_periods: int = config.Z_MIN_PERIODS,
                robust: bool = config.Z_ROBUST, clip: float | None = config.Z_CLIP) -> pd.Series:
    """z-score of each value against all values up to and including it (never later ones)."""
    if robust:
        def mad(w: np.ndarray) -> float:
            return float(np.nanmedian(np.abs(w - np.nanmedian(w))))
        centre = x.expanding(min_periods=min_periods).median()
        scale = 1.4826 * x.expanding(min_periods=min_periods).apply(mad, raw=True)
    else:
        centre = x.expanding(min_periods=min_periods).mean()
        scale = x.expanding(min_periods=min_periods).std()
    z = (x - centre) / scale.replace(0, np.nan)
    return z.clip(-clip, clip) if clip else z


def clean(raw: pd.DataFrame, z_min_periods: int = config.Z_MIN_PERIODS,
          robust: bool = config.Z_ROBUST, clip: float | None = config.Z_CLIP) -> pd.DataFrame:
    """Raw observations -> one row per indicator and period with yoy growth and z-score."""
    out = []
    for ind, g in raw.groupby("indicator"):
        g = g.sort_values("period").set_index(pd.PeriodIndex(g["period"], freq="M"))
        full = pd.period_range(g.index.min(), g.index.max(), freq="M")
        g = g.reindex(full)
        value = g["value"].astype(float)
        k = config.INDICATORS[ind].smooth_months if ind in config.INDICATORS else 1
        base = value.rolling(k, min_periods=k).sum() if k > 1 else value
        yoy = (base / base.shift(12) - 1.0) * 100.0
        z = expanding_z(yoy, z_min_periods, robust, clip)
        df = pd.DataFrame(
            {
                "indicator": ind,
                "period": [str(p) for p in full],
                "value": value.values,
                "yoy": yoy.values,
                "z": z.values,
                "release_date": g["release_date"].values,
            }
        )
        out.append(df.dropna(subset=["value"]))
    cols = ["indicator", "period", "value", "yoy", "z", "release_date"]
    return pd.concat(out, ignore_index=True)[cols] if out else pd.DataFrame(columns=cols)


def point_in_time(clean_df: pd.DataFrame, as_of: list[str], column: str = "z",
                  max_staleness: int = config.MAX_STALENESS_MONTHS) -> pd.DataFrame:
    """For each decision month, the latest value of each indicator that was public by its month end.

    Returns a DataFrame indexed by as_of with one column per indicator, plus
    '<indicator>__period' columns recording which reference month was used.
    """
    records = []
    by_ind = {ind: g.sort_values("release_date") for ind, g in clean_df.dropna(subset=[column]).groupby("indicator")}
    for t in as_of:
        cutoff = month_end(t).strftime("%Y-%m-%d")
        rec: dict[str, object] = {"as_of": t}
        for ind, g in by_ind.items():
            known = g[g["release_date"] <= cutoff]
            if known.empty:
                continue
            latest = known.sort_values("period").iloc[-1]
            if months_between(latest["period"], t) > max_staleness:
                continue
            rec[ind] = latest[column]
            rec[f"{ind}__period"] = latest["period"]
        records.append(rec)
    return pd.DataFrame(records).set_index("as_of")
