"""Indicator definitions and project paths.

Release lags are *estimated* publication delays, measured in days after the
reference month ends. They are deliberately conservative: assuming data was
public later than it really was can only make the backtest look worse, never
better, so it cannot leak future information.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MANUAL_DIR = DATA_DIR / "manual"
DB_PATH = DATA_DIR / "signaldesk.db"
REPORTS_DIR = ROOT / "reports"


@dataclass(frozen=True)
class Indicator:
    key: str
    name: str
    unit: str
    source: str
    release_lag_days: int
    # +1: faster growth means stronger consumer demand; -1: the opposite.
    demand_sign: int
    in_cdi: bool
    note: str = ""
    # Sum this many months before computing YoY growth (1 = no smoothing)
    smooth_months: int = 1


INDICATORS: dict[str, Indicator] = {
    "cpi": Indicator(
        key="cpi",
        name="CPI (All India, Combined, General)",
        unit="index, 2012=100",
        source="MOSPI API",
        release_lag_days=14,  # released around the 12th of the next month
        demand_sign=-1,  # fast-rising prices squeeze real spending
        in_cdi=True,
    ),
    "iip": Indicator(
        key="iip",
        name="Index of Industrial Production (General)",
        unit="index, 2011-12=100",
        source="MOSPI API",
        # Historically released on the 12th of the second month (~42 days).
        # MOSPI later shortened this; we keep the longer lag throughout.
        release_lag_days=45,
        demand_sign=+1,
        in_cdi=False,  # IIP is the target, never an input
    ),
    "fuel": Indicator(
        key="fuel",
        name="Petrol + diesel consumption (MS + HSD)",
        unit="'000 tonnes",
        source="PPAC",
        release_lag_days=15,
        demand_sign=+1,
        in_cdi=True,
    ),
    "vehicles": Indicator(
        key="vehicles",
        name="Vehicle retail sales (all categories)",
        unit="units",
        source="Vahan dashboard (manual CSV)",
        release_lag_days=10,
        demand_sign=+1,
        in_cdi=True,
        # Diwali moves between October and November; a 3-month sum removes that timing noise
        smooth_months=3,
    ),
    "credit": Indicator(
        key="credit",
        name="Non-food bank credit",
        unit="INR crore",
        source="RBI DBIE (manual CSV)",
        release_lag_days=35,
        demand_sign=+1,
        in_cdi=True,
    ),
    "trends": Indicator(
        key="trends",
        name="Google Trends: spending-intent searches",
        unit="index 0-100",
        source="Google Trends export (manual CSV)",
        release_lag_days=3,
        demand_sign=+1,
        in_cdi=True,
        note="Search for terms such as 'car loan' and 'holiday packages', region India.",
    ),
}

TARGET = "iip"

# Backtest settings
HORIZON_MONTHS = 3  # predict the outcome this many months after the decision month
SMOOTH_MONTHS = 3  # IIP growth is smoothed with a 3-month moving average
MEDIAN_WINDOW = 36  # "slowdown" = growth below its trailing 36-month median
MIN_TRAIN_MONTHS = 48  # first walk-forward fit needs this many labelled months
Z_MIN_PERIODS = 24  # expanding z-scores need two years of history
# Robust z-scores: (x - median) / (1.4826 * MAD), clipped. Chosen because COVID base
# effects (e.g. +400% vehicle growth in 2021) inflate a standard deviation for years.
Z_ROBUST = True
Z_CLIP = 3.0
MAX_STALENESS_MONTHS = 4  # ignore an indicator if its latest release is older
COVID_START, COVID_END = "2020-03", "2021-12"
