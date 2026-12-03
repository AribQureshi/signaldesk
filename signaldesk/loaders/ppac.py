"""PPAC petroleum consumption: petrol (MS) + diesel (HSD).

PPAC's public endpoint only serves recent financial years. Older months come
from PPAC's historical Excel (free login required), saved as
data/manual/fuel.csv; see data/manual/README.md.
"""

from __future__ import annotations

from datetime import date

import requests

from ..periods import period
from . import frame

URL = "https://ppac.gov.in/AjaxController/getConsumptionPetroleumProductsData"
PAGE_ID = 43  # the "products-wise consumption" page
FY_MONTHS = [
    ("april", 0), ("may", 0), ("june", 0), ("july", 0), ("august", 0), ("september", 0),
    ("october", 0), ("november", 0), ("december", 0), ("january", 1), ("february", 1), ("march", 1),
]
PRODUCTS = {"MS", "HSD"}
FIRST_API_FY = 2023


def financial_years(today: date | None = None) -> list[int]:
    today = today or date.today()
    current = today.year if today.month >= 4 else today.year - 1
    return list(range(FIRST_API_FY, current + 1))


def parse_year(result: dict | list, fy_start: int) -> dict[str, float]:
    """Sum MS + HSD for each month of one financial year (April to March)."""
    rows = result.values() if isinstance(result, dict) else result
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for row in rows:
        if str(row.get("title", "")).strip() not in PRODUCTS:
            continue
        for month, year_offset in FY_MONTHS:
            v = row.get(month)
            if v in ("", None):
                continue
            p = period(fy_start + year_offset, month)
            totals[p] = totals.get(p, 0.0) + float(v)
            counts[p] = counts.get(p, 0) + 1
    # Only keep months where both products were reported
    return {p: v for p, v in totals.items() if counts[p] == len(PRODUCTS)}


def fetch_fuel(session: requests.Session | None = None):
    s = session or requests.Session()
    out: dict[str, float] = {}
    for fy in financial_years():
        r = s.post(
            URL,
            data={"financialYear": f"{fy}-{fy + 1}", "reportBy": 1, "pageId": PAGE_ID},
            timeout=60,
        )
        r.raise_for_status()
        out.update(parse_year(r.json().get("result", []), fy))
    return frame("fuel", out)
