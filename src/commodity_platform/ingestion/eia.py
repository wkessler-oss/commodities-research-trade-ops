"""US Energy Information Administration history files (public, no API key)."""

from __future__ import annotations

import calendar
import io
from datetime import date, datetime

import requests
import xlrd
from openpyxl import load_workbook

from ..config import Series
from .http import get

URL = "https://www.eia.gov/dnav/{area}/hist_xls/{series_id}{freq}.xls"
# Weekly workbooks hold many series per sheet, side by side. In December 2026 EIA
# replaced psw01.xls with psw01.2.xlsx (same layout); the old address is refused.
WORKBOOK_URL = "https://ir.eia.gov/wpsr/{workbook}.2.xlsx"


class _XlsxSheet:
    """An openpyxl sheet behind the few xlrd calls the parser makes."""

    def __init__(self, sheet):
        self.name = sheet.title
        self._rows = [list(r) for r in sheet.iter_rows(values_only=True)]
        self.nrows = len(self._rows)
        self.ncols = max((len(r) for r in self._rows), default=0)

    def cell_value(self, row, col):
        values = self._rows[row]
        value = values[col] if col < len(values) else None
        return "" if value is None else value


class _XlsxBook:
    datemode = 0

    def __init__(self, content: bytes):
        book = load_workbook(io.BytesIO(content), read_only=True, data_only=True)
        self._sheets = [_XlsxSheet(s) for s in book.worksheets]

    def sheets(self):
        return self._sheets

    def sheet_by_name(self, name):
        return next(s for s in self._sheets if s.name == name)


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
    # .xlsx files are zip archives; EIA's history files are still the older .xls.
    book = (_XlsxBook(content) if content[:2] == b"PK"
            else xlrd.open_workbook(file_contents=content))
    return parse_book(book, series, start)


def parse_book(book, series: Series, start: date) -> list[dict]:
    sheet, col = locate(book, series)
    header = str(sheet.cell_value(2, col)).strip()
    # The .xlsx workbooks write units in lower case: "(thousand barrels per day)".
    if not header.lower().endswith(f"({series.unit_text})".lower()):
        raise ValueError(f"{series.series_id}: expected unit {series.unit_text!r} in {header!r}")

    rows: dict[str, dict] = {}
    for i in range(3, sheet.nrows):
        raw_date, value = sheet.cell_value(i, 0), sheet.cell_value(i, col)
        if raw_date == "" or value == "":
            continue
        period = (raw_date.date() if isinstance(raw_date, datetime)
                  else xlrd.xldate_as_datetime(raw_date, book.datemode).date())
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
