"""Composite signals built from point-in-time indicator z-scores."""

from __future__ import annotations

import pandas as pd

from . import config

MIN_CDI_COMPONENTS = 2


def cdi_components() -> list[str]:
    return [k for k, ind in config.INDICATORS.items() if ind.in_cdi]


def build(panel: pd.DataFrame) -> pd.DataFrame:
    """panel: point-in-time z-scores (index as_of, one column per indicator).

    Returns long-format rows: signal, as_of, value, n_components.
    - cdi: Consumer Demand Index, equal-weighted mean of sign-adjusted z-scores
    - inflation_pressure: CPI inflation z-score (high = prices rising unusually fast)
    - credit_impulse: bank credit growth z-score
    """
    rows = []
    comps = [c for c in cdi_components() if c in panel.columns]
    for t, r in panel.iterrows():
        signed = [config.INDICATORS[c].demand_sign * r[c] for c in comps if pd.notna(r.get(c))]
        n = len(signed)
        rows.append(("cdi", t, sum(signed) / n if n >= MIN_CDI_COMPONENTS else None, n))
        for name, ind in (("inflation_pressure", "cpi"), ("credit_impulse", "credit")):
            v = r.get(ind)
            rows.append((name, t, v if pd.notna(v) else None, int(pd.notna(v))))
    return pd.DataFrame(rows, columns=["signal", "as_of", "value", "n_components"])


def wide(signals_long: pd.DataFrame) -> pd.DataFrame:
    return signals_long.pivot(index="as_of", columns="signal", values="value").sort_index()
