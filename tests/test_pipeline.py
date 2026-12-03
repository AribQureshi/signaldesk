"""Tests use small synthetic series. Real results come only from real data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from signaldesk import backtest, config, db, signals
from signaldesk.loaders import frame, manual, mospi, ppac
from signaldesk.periods import month_range, period, release_date, shift
from signaldesk.transform import clean, point_in_time


# ------------------------------------------------------------ periods

def test_period_and_release_date():
    assert period(2025, "December") == "2025-12"
    assert release_date("2025-01", 14) == "2025-02-14"
    assert shift("2024-11", 3) == "2025-02"


# ------------------------------------------------------------ loaders

def test_parse_cpi_keeps_only_all_india_combined_general():
    rows = [
        {"baseyear": "2012", "year": 2025, "month": "March", "sector": "Combined", "group": "General", "index": "190.1"},
        {"baseyear": "2012", "year": 2025, "month": "March", "sector": "Rural", "group": "General", "index": "1"},
        {"baseyear": "2012", "year": 2025, "month": "March", "sector": "Combined", "group": "Food", "index": "1"},
    ]
    assert mospi.parse_cpi(rows) == {"2025-03": 190.1}


def test_parse_ppac_sums_petrol_and_diesel_across_financial_year():
    result = {
        "1": {"title": "MS", "april": 10, "january": 30, "march": ""},
        "2": {"title": "HSD", "april": 5, "january": 7, "march": 9},
        "3": {"title": "LPG", "april": 999},
    }
    out = ppac.parse_year(result, 2024)
    assert out == {"2024-04": 15.0, "2025-01": 37.0}  # March dropped: MS missing


def test_manual_simple_and_google_trends(tmp_path):
    (tmp_path / "credit.csv").write_text("period,value\n2024-01,100\n2024-02,101.5\n")
    df = manual.load("credit", tmp_path)
    assert list(df["period"]) == ["2024-01", "2024-02"]
    assert df["release_date"].iloc[0] == release_date("2024-01", config.INDICATORS["credit"].release_lag_days)

    (tmp_path / "trends.csv").write_text(
        "Category: All categories\n\nMonth,car loan: (India),holiday packages: (India)\n"
        "2024-01,40,<1\n2024-02,60,20\n"
    )
    t = manual.load("trends", tmp_path).set_index("period")["value"]
    assert t["2024-01"] == pytest.approx(20.25)
    assert t["2024-02"] == pytest.approx(40.0)


def test_missing_manual_file_is_empty(tmp_path):
    assert manual.load("vehicles", tmp_path).empty


# ------------------------------------------------------------ leakage

def test_zscore_uses_only_past_data():
    months = month_range("2010-01", "2016-12")
    base = {p: 100 * 1.01 ** i for i, p in enumerate(months)}
    a = clean(frame("fuel", base))
    spiked = dict(base, **{"2016-12": base["2016-12"] * 3})
    b = clean(frame("fuel", spiked))
    # Changing the last month must not change any earlier z-score
    pd.testing.assert_series_equal(a["z"].iloc[:-1].reset_index(drop=True), b["z"].iloc[:-1].reset_index(drop=True))


def test_point_in_time_respects_release_dates():
    df = pd.DataFrame({
        "indicator": ["iip"] * 3,
        "period": ["2024-01", "2024-02", "2024-03"],
        "z": [1.0, 2.0, 3.0],
        "release_date": ["2024-03-12", "2024-04-12", "2024-05-12"],
    })
    pit = point_in_time(df, ["2024-02", "2024-03", "2024-04"])
    assert pd.isna(pit.loc["2024-02"].get("iip"))  # nothing released by Feb 29
    assert pit.loc["2024-03", "iip"] == 1.0
    assert pit.loc["2024-04", "iip"] == 2.0  # March data not out until May


# ------------------------------------------------------------ signals and backtest

def synthetic_raw(seed: int = 0) -> pd.DataFrame:
    """IIP growth follows a slow cycle; fuel and vehicles lead it by 4 months."""
    rng = np.random.default_rng(seed)
    months = month_range("2008-01", "2024-12")
    n = len(months)
    cycle = np.sin(np.arange(n + 4) * 2 * np.pi / 40)
    def level(growth):  # turn a growth path into an index level
        return 100 * np.cumprod(1 + growth / 1200)
    iip = level(6 + 4 * cycle[:n] + rng.normal(0, 0.5, n))
    fuel = level(6 + 4 * cycle[4:n + 4] + rng.normal(0, 0.5, n))
    veh = level(6 + 4 * cycle[4:n + 4] + rng.normal(0, 0.5, n))
    cpi = level(5 + rng.normal(0, 0.3, n))
    parts = [frame(k, dict(zip(months, v))) for k, v in (("iip", iip), ("fuel", fuel), ("vehicles", veh), ("cpi", cpi))]
    return pd.concat(parts, ignore_index=True)


def test_cdi_needs_two_components():
    panel = pd.DataFrame({"fuel": [1.0, 1.0], "cpi": [np.nan, 1.0]}, index=["2024-01", "2024-02"])
    s = signals.build(panel)
    cdi = s[s.signal == "cdi"].set_index("as_of")["value"]
    assert pd.isna(cdi["2024-01"]) and cdi["2024-02"] == pytest.approx(0.0)  # +1 fuel, -1 cpi


def test_episodes():
    low = pd.Series([0, 1, 1, 0, 1, 0, 1, 1, 1], index=month_range("2020-01", "2020-09"), dtype=float)
    assert backtest.episodes(low) == ["2020-02", "2020-07"]


def test_backtest_end_to_end_on_synthetic_leading_data(tmp_path):
    raw = synthetic_raw()
    cleaned = clean(raw)
    panel = point_in_time(cleaned, month_range("2008-01", "2024-12"))
    sig = signals.wide(signals.build(panel))
    result = backtest.run(cleaned, sig)

    m = result.metrics.set_index(["scenario", "model", "metric"])["value"]
    assert m[("all", "rule_cdi", "balanced_accuracy")] > 0.6
    assert m[("all", "logistic", "balanced_accuracy")] > 0.6

    # No prediction may be made before enough published outcomes existed
    first = result.predictions["as_of"].min()
    known = result.frame.dropna(subset=["label"])
    cutoff = pd.Period(first, freq="M").end_time.strftime("%Y-%m-%d")
    assert (known["label_known"] <= cutoff).sum() >= config.MIN_TRAIN_MONTHS

    live = backtest.live_reading(result)
    assert live["as_of"] <= "2024-12"


def test_database_roundtrip(tmp_path):
    path = tmp_path / "t.db"
    with db.connect(path) as conn:
        assert db.upsert_raw(conn, frame("cpi", {"2024-01": 1.0, "2024-02": 2.0}), "test") == 2
        assert db.upsert_raw(conn, frame("cpi", {"2024-02": 3.0}), "test") == 1
        out = db.read(conn, "SELECT period, value FROM raw_observations ORDER BY period")
    assert out["value"].tolist() == [1.0, 3.0]


# ------------------------------------------------------------ robust scaling

def test_robust_z_is_not_squashed_by_one_outlier():
    from signaldesk.transform import expanding_z
    rng = np.random.default_rng(1)
    x = pd.Series(rng.normal(0, 1, 60))
    x.iloc[30] = 400.0  # a COVID-style base effect
    x.iloc[59] = 2.0    # a normal-sized move years later
    robust = expanding_z(x, robust=True, clip=3.0)
    standard = expanding_z(x, robust=False, clip=None)
    assert robust.iloc[30] == 3.0                     # outlier is clipped
    assert robust.iloc[59] > 1.5                      # later move still registers
    assert abs(standard.iloc[59]) < 0.2               # the old method hides it


def test_vehicle_yoy_uses_three_month_sum():
    months = month_range("2020-01", "2021-12")
    vals = {p: 100.0 for p in months}
    vals["2021-11"] = 400.0  # Diwali month spike
    c = clean(frame("vehicles", vals)).set_index("period")
    # (100 + 100 + 400) / 300 - 1 = 100%, not the 300% a single month would show
    assert c.loc["2021-11", "yoy"] == pytest.approx(100.0)
