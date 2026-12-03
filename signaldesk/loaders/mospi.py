"""MOSPI eSankhyiki API: CPI and IIP."""

from __future__ import annotations

import requests

from ..periods import period
from . import frame

BASE = "https://api.mospi.gov.in/api"
PAGE_LIMIT = 200  # the API refuses larger pages


def _fetch_all(endpoint: str, params: dict, session: requests.Session | None = None) -> list[dict]:
    s = session or requests.Session()
    rows: list[dict] = []
    page = 1
    while True:
        r = s.get(f"{BASE}/{endpoint}", params={**params, "limit": PAGE_LIMIT, "page": page}, timeout=60)
        r.raise_for_status()
        body = r.json()
        if "data" not in body:
            raise RuntimeError(f"MOSPI {endpoint}: unexpected response {body}")
        rows.extend(body["data"])
        if page >= int(body.get("meta_data", {}).get("totalPages", 1)):
            return rows
        page += 1


def parse_cpi(rows: list[dict]) -> dict[str, float]:
    out = {}
    for x in rows:
        if x.get("baseyear") == "2012" and x.get("sector") == "Combined" and x.get("group") == "General":
            out[period(x["year"], x["month"])] = float(x["index"])
    return out


def parse_iip(rows: list[dict]) -> dict[str, float]:
    out = {}
    for x in rows:
        if x.get("base_year") == "2011-12" and x.get("category") == "General":
            out[period(x["year"], x["month"])] = float(x["index"])
    return out


def fetch_cpi(session: requests.Session | None = None):
    # sector_code 3 = Combined, state_code 99 = All India, group_code 0 = General index
    rows = _fetch_all("cpi/getCPIIndex", {"sector_code": 3, "state_code": 99, "group_code": 0}, session)
    return frame("cpi", parse_cpi(rows))


def fetch_iip(session: requests.Session | None = None):
    rows = _fetch_all("iip/getIIPMonthly", {"base_year": "2011-12", "type": "General"}, session)
    return frame("iip", parse_iip(rows))
