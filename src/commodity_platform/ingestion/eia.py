"""US Energy Information Administration history files (public, no API key)."""

from __future__ import annotations

import calendar
from datetime import date

import requests
import xlrd

from ..config import Series
from .http import get

URL = "https://www.eia.gov/dnav/{area}/hist_xls/{series_id}{freq}.xls"
# Weekly workbooks hold many series per sheet, side by side.
WORKBOOK_URL = "https://ir.eia.gov/wpsr/{workbook}.xls"


def fetch(session: requests.Session, series: Series) -> bytes:
    if series.workbook:
        return get(session, WORKBOOK_URL.format(workbook=series.workbook)).content
    url = URL.format(
        area=series.area, series_id=series.series_id, freq=series.frequency[0]
    )
    return get(session, url).content


def locate(book, series: Series):
    """Return (sheet, column) holding the series. Row 1 has IDs, row 2 has headers."""
    if not series.workbook:
        sheet = book.sheet_by_name("Data 1")
        key = sheet.cell_value(1, 1)
        if key != series.series_id:
            raise ValueError(f"expected series {series.series_id}, file contains {key!r}")
        return sheet, 1
    # The same ID also appears in 4-week-average sheets; take the weekly values only.
    matches = [
        (sheet, col)
        for sheet in book.sheets()
        if sheet.name.startswith("Data") and sheet.nrows > 3
        for col in range(1, sheet.ncols)
        if sheet.cell_value(1, col) == series.series_id
        and str(sheet.cell_value(2, col)).startswith("Weekly ")
    ]
    if len(matches) != 1:
        raise ValueError(
            f"expected series {series.series_id} once in {series.workbook}, found {len(matches)}"
        )
    return matches[0]


def parse(content: bytes, series: Series, start: date) -> list[dict]:
    """Return rows of {period_end, value}, after checking the file is what we asked for."""
    book = xlrd.open_workbook(file_contents=content)
    return parse_book(book, series, start)


def parse_book(book, series: Series, start: date) -> list[dict]:
    sheet, col = locate(book, series)
    header = str(sheet.cell_value(2, col)).strip()
    if not header.endswith(f"({series.unit_text})"):
        raise ValueError(f"{series.series_id}: expected unit {series.unit_text!r} in {header!r}")

    rows: dict[str, dict] = {}
    for i in range(3, sheet.nrows):
        raw_date, value = sheet.cell_value(i, 0), sheet.cell_value(i, col)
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
