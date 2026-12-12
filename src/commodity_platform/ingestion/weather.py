"""Daily heating and cooling degree days from NOAA's Climate Prediction Center (public, no
key).

One file per year and kind, weighted by population over the contiguous US (the CONUS
row), which is how gas demand for heating and for power burn follows the weather. A
degree day is the day's mean temperature below (heating) or above (cooling) 65F. The
files are updated each morning with the day before yesterday, and recent days can be
revised, which the store logs.
"""

from __future__ import annotations

from datetime import date, datetime

import requests

from .http import get

URL = "https://ftp.cpc.ncep.noaa.gov/htdocs/degree_days/weighted/daily_data/{year}/{file}.txt"
FILES = {"HDD": ("Population.Heating", "Daily Heating Degree Days"),
         "CDD": ("Population.Cooling", "Daily Cooling Degree Days")}
REGION = "CONUS"
SERIES = {kind: f"{REGION}_{kind}" for kind in FILES}   # stored series names
# Five years before the platform's history start, so every stored week has a normal.
YEARS_BEFORE = 5
MAX_DEGREE_DAYS = 80        # a CONUS-weighted day has never come near this


def fetch(session: requests.Session, kind: str, year: int) -> str:
    return get(session, URL.format(year=year, file=FILES[kind][0])).text


def parse(text: str, kind: str, year: int) -> list[dict]:
    """Rows of {day, value} for the CONUS row, after checking the file is what we asked
    for: the product, the population weights, the year of every date."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    product = next((line for line in lines if line.startswith("Product:")), "")
    if product != f"Product: {FILES[kind][1]}":
        raise ValueError(f"{kind} {year}: unexpected product {product!r}")
    if "Weights: Population" not in lines:
        raise ValueError(f"{kind} {year}: not population-weighted")
    header = next((line for line in lines if line.startswith("Region|")), None)
    row = next((line for line in lines if line.startswith(f"{REGION}|")), None)
    if header is None or row is None:
        raise ValueError(f"{kind} {year}: no {REGION} row")
    days, values = header.split("|")[1:], row.split("|")[1:]
    if len(days) != len(values) or not days:
        raise ValueError(f"{kind} {year}: {len(days)} dates but {len(values)} values")
    out = []
    for raw_day, raw_value in zip(days, values, strict=True):
        day = datetime.strptime(raw_day, "%Y%m%d").date()
        if day.year != year:
            raise ValueError(f"{kind} {year}: date {day} outside the year")
        value = float(raw_value)
        if not 0 <= value <= MAX_DEGREE_DAYS:
            raise ValueError(f"{kind} {year}: implausible value {value} on {day}")
        out.append({"day": day.isoformat(), "value": value})
    return out


def load(session: requests.Session, kind: str, start: date, today: date) -> list[dict]:
    """Every day from `YEARS_BEFORE` years before `start` to the latest published."""
    rows = []
    for year in range(start.year - YEARS_BEFORE, today.year + 1):
        rows += parse(fetch(session, kind, year), kind, year)
    return rows
