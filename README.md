# SignalDesk

**Early-warning signals for Indian consumer demand, tested with a leak-free, rules-based backtest.**

Official activity data such as the Index of Industrial Production (IIP) arrives about six
weeks after the month ends. SignalDesk combines faster public indicators (fuel use, vehicle
sales, bank credit, Google searches, inflation) into a **Consumer Demand Index (CDI)** and
asks one question each month:

> Will industrial growth three months from now be below its recent norm?

![SignalDesk dashboard: demand outlook and the index against industrial growth](docs/screenshots/hero.png)

## Results

**CDI built from CPI, Google Trends, Vahan vehicle registrations and RBI non-food bank credit.**
Walk-forward test, decisions 2020-07 to 2025-12, COVID months excluded (41 decisions, 3 slowdown episodes).
Balanced accuracy: 0.50 = coin flip.

| Model | Balanced accuracy | Hit rate | False alarms | Slowdowns caught |
|---|---|---|---|---|
| CDI rule (2 months below threshold) | 0.60 | 33% | 13% | 1/3 |
| Logistic regression | 0.55 | 44% | 35% | 3/3 |
| Gradient boosting | 0.55 | 28% | 17% | 2/3 |
| Naive: current IIP momentum | **0.63** | 61% | 35% | 2/3 |

Growth forecast (linear regression vs. "growth stays where it is"): RMSE 2.73 vs 3.20 pp, **15% lower error**.

**Finding:** no slowdown classifier beats simply extrapolating current IIP momentum. The signals do carry information
about the *size* of future growth: the regression forecast beats the naive forecast in every version tested.
Adding bank credit did not help (credit tends to lag the cycle in India rather than lead it).
With 3 out-of-sample episodes, none of these differences is statistically conclusive.

### One design change, made once and reported both ways

The first version used standard expanding z-scores and raw monthly vehicle sales. Two problems showed up:
COVID base effects (vehicle sales +400% YoY in 2021) inflated the standard deviation for years, and Diwali moving
between October and November made monthly vehicle growth noisy. Version 2 uses robust z-scores
(median / MAD, clipped at ±3) and a 3-month sum for vehicles. No other settings were changed.

| (COVID excluded) | v1: standard z | v2: robust z |
|---|---|---|
| CDI rule balanced accuracy | 0.41 (caught 0/3) | **0.63 (caught 3/3)** |
| Gradient boosting balanced accuracy | 0.66 | 0.63 |
| Regression error vs naive | 32% lower | 18% lower |

Honest read: the fix makes the CDI rule work (it now catches every slowdown, on average 5.3 months before it starts), but it only
ties the naive baseline because of its false alarms, and it costs the regression some accuracy. The sample is small
(3 episodes), so none of this is conclusive. Full metrics: `results/metrics_v1_standard_z.csv`, `results/metrics_v2_robust_z.csv`, `results/metrics_v3_with_credit.csv` (v2 + credit, current).

## Dashboard tour

**What is moving the index, and how every model scored in the walk-forward test**

![Index drivers and model track record](docs/screenshots/drivers-track-record.png)

**Backtest detail:** month by month, when each model warned and when a slowdown actually followed

![Backtest detail tab](docs/screenshots/tab-backtest-detail.png)

**Indicators:** each input's history, and how far ahead the index correlates with industry

![Indicators tab](docs/screenshots/tab-indicators.png)

<details>
<summary>Monthly brief and method page</summary>

![Monthly brief tab](docs/screenshots/tab-monthly-brief.png)

![How it works tab](docs/screenshots/tab-how-it-works.png)

</details>

## How it works

```
MOSPI API (CPI, IIP) ─┐
PPAC API (fuel)       ├─► raw_observations ─► clean_indicators ─► point-in-time panel ─► signals ─► walk-forward backtest
Manual CSVs           ┘     (SQLite)            YoY, expanding z     (release-date aware)    CDI etc.    ─► dashboard + monthly brief
```

1. **ETL.** Loaders pull CPI and IIP from the MOSPI API and fuel consumption from PPAC. Sources without an API are
   loaded from CSVs in `data/manual/`. Every value is stamped with its estimated **release date**.
2. **Clean.** Year-on-year growth, then an **expanding** z-score that uses only past months.
3. **Point in time.** At the end of each month, each indicator contributes only its latest value *already published*
   by that day. IIP, for example, is assumed to appear 45 days after its month ends.
4. **Signals.** CDI = equal-weighted mean of sign-adjusted z-scores (rising prices count against demand).
   Also Inflation Pressure and Credit Impulse.
5. **Backtest.** Outcome: 3-month-average IIP growth, 3 months ahead, below its trailing 36-month median.
   Each month the models are refit on outcomes **already published**, and the CDI threshold is chosen inside
   that training window only.
   - Rule: warn when the CDI is below the threshold for 2 consecutive months.
   - Compared with logistic regression, gradient boosting, a linear regression on growth, and a naive momentum baseline.
   - Reported with and without COVID months (2020-03 to 2021-12).

### Leakage controls

| Risk | Control |
|---|---|
| Using data before it was published | Release-date stamps + point-in-time panel |
| Normalising with future data | Expanding-window z-scores |
| Tuning on the test period | Threshold and weights fitted per walk-forward step |
| Training on outcomes not yet known | A training row is used only after its IIP outcome is released |
| Target leaking into inputs | IIP is the target and never a CDI input |

**Known limitations**
- Sources publish revised values, and we store the latest. A true vintage database would be stricter.
- MOSPI's CPI (2012 base) ends 2025-12 and IIP (2011-12 base) ends 2026-03; newer base-year series are not yet spliced in.
- Bank credit includes the HDFC merger (July 2023). Earlier months are scaled by RBI's July 2023 including/excluding-merger ratio for bank credit (1.043), so growth rates are not inflated by the merger.
- Vahan coverage of states has changed over time, which affects vehicle growth rates.

## Run it

```bash
uv sync
uv run signaldesk all                       # fetch, build, backtest, write the brief
uv run streamlit run app/streamlit_app.py   # dashboard
uv run pytest                               # tests
```

See [`data/manual/README.md`](data/manual/README.md) for the sources you download by hand.

## Layout

```
signaldesk/
  config.py      indicators, release lags, backtest settings
  loaders/       mospi.py, ppac.py, manual.py
  transform.py   YoY, expanding z-scores, point-in-time alignment
  signals.py     CDI, inflation pressure, credit impulse
  backtest.py    outcome, rule, walk-forward, metrics
  brief.py       monthly HTML research brief
  pipeline.py    fetch -> build -> backtest, all in SQLite
app/streamlit_app.py   dashboard: Overview, Signals, Backtest, Brief
tests/                 synthetic-data tests, including leakage checks
```

Not investment advice.
