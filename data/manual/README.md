# Manual data files

Some sources have no public API. Download these once, save them here, and run
`uv run signaldesk all`. Every file is `period,value` with `period` as `YYYY-MM`,
except `trends.csv`, which can be the raw Google Trends export.

The backtest needs **at least two demand indicators besides CPI with history from
about 2013**. The fastest way to unlock it is `trends.csv` (2 minutes).

| File | What | Where to get it | Notes |
|------|------|-----------------|-------|
| `trends.csv` | Google searches showing spending intent | trends.google.com → Explore → terms `car loan`, `home loan`, `holiday packages` → region **India**, time **2012-01-01 to today** → download "Interest over time" CSV | Save the file unchanged. Terms are averaged. |
| `vehicles.csv` | Vehicle registrations, all categories | Vahan dashboard (vahan.parivahan.gov.in/vahan4dashboard) → Y-axis Vehicle Category, X-axis Month Wise, all states, one calendar year at a time; summed across categories | Collected for 2012-2026. |
| `credit.csv` | Non-food bank credit, INR crore | RBI Handbook of Statistics on Indian Economy, table "Scheduled Commercial Banks - Select Aggregates" (monthly), editions 2016, 2018, 2020, 2022 and 2026 stitched (they agree where they overlap) | Months before 2023-07 are multiplied by 1.043 to remove the HDFC merger jump (RBI's including/excluding-merger ratio for bank credit, July 2023). |
| `fuel.csv` | Petrol (MS) + diesel (HSD) consumption, '000 tonnes | ppac.gov.in → Consumption → Products-wise → "Download Historical Report" (free sign-up) | Add the MS and HSD columns for each month. Months from April 2023 also come from the PPAC API automatically; the API value wins where both exist. |

Each value is stamped with an estimated release date (`signaldesk/config.py`,
`release_lag_days`) so the backtest only ever sees data that was public at the time.

`example.template.csv` shows the expected format.
