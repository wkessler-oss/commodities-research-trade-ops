"""US Energy Information Administration history files (public, no API key)."""

from __future__ import annotations

import calendar
from datetime import date

import requests
import xlrd

from ..config import Series
from .http import get

URL = "https://www.eia.gov/dnav/{area}/hist_xls/{series_id}{freq}.xls"


def fetch(session: requests.Session, series: Series) -> bytes:
    url = URL.format(
        area=series.area, series_id=series.series_id, freq=series.frequency[0]
    )
    return get(session, url).content


def parse(content: bytes, series: Series, start: date) -> list[dict]:
    """Return rows of {period_end, value}, after checking the file is what we asked for."""
    book = xlrd.open_workbook(file_contents=content)
    sheet = book.sheet_by_name("Data 1")

    key = sheet.cell_value(1, 1)
    if key != series.series_id:
        raise ValueError(f"expected series {series.series_id}, file contains {key!r}")
    header = str(sheet.cell_value(2, 1)).strip()
    if not header.endswith(f"({series.unit_text})"):
        raise ValueError(f"{series.series_id}: expected unit {series.unit_text!r} in {header!r}")

    rows: dict[str, dict] = {}
    for i in range(3, sheet.nrows):
        raw_date, value = sheet.cell_value(i, 0), sheet.cell_value(i, 1)
        if raw_date == "" or value == "":
            continue
        period = xlrd.xldate_as_datetime(raw_date, book.datemode).date()
        if series.frequency == "monthly":
            # Files date months mid-month; store the period end.
            last = calendar.monthrange(period.year, period.month)[1]
            period = period.replace(day=last)
        if period < start:
            continue
        key = period.isoformat()
        if key in rows:
            raise ValueError(f"{series.series_id}: duplicate period {key}")
        rows[key] = {"period_end": key, "value": float(value)}
    if not rows:
        raise ValueError(f"{series.series_id}: no observations")
    return list(rows.values())
