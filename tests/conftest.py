import zlib
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from commodity_platform import db
from commodity_platform.config import load_catalog
from commodity_platform.curves import months


@pytest.fixture
def catalog():
    return load_catalog()


@pytest.fixture
def conn(catalog):
    connection = db.connect(":memory:")
    db.init(connection, catalog)
    yield connection
    connection.close()


@pytest.fixture
def instruments(catalog):
    return {i.symbol: i for i in catalog.instruments}


@pytest.fixture
def all_series(catalog):
    return {s.series_id: s for s in catalog.series}


NOW = datetime(2026, 12, 1, 18, tzinfo=UTC)


def put_series(conn, series_id, values: pd.Series):
    rows = [{"period_end": d.date().isoformat(), "value": float(v)} for d, v in values.items()]
    db.upsert(conn, db.OBSERVATIONS, series_id, rows, NOW)


def put_bars(conn, symbol, close: pd.Series, adj_close: pd.Series | None = None):
    adj = close if adj_close is None else adj_close
    rows = [
        {"trade_date": d.date().isoformat(), "open": c, "high": max(c, 0) * 1.01 + 0.01,
         "low": c * 0.99 - 0.01, "close": c, "adj_close": adj[d], "volume": 1000.0}
        for d, c in close.items()
    ]
    db.upsert(conn, db.DAILY, symbol, rows, NOW)


def _stream(seed_value, name):
    """A random stream per entity, so adding to the catalog leaves the others unchanged."""
    return np.random.default_rng([seed_value, zlib.crc32(name.encode())])


CURVE_STEP = 0.005          # seeded curves: each month 0.5% above the one before
CONTRACTS_FROM = "2026-06-01"


def put_contracts(conn, inst, close: pd.Series, start=CONTRACTS_FROM, step=CURVE_STEP,
                  overrides: dict | None = None):
    """Single contract months for a future: on each session from `start`, the front
    contract settles at the continuous close and each later month `step` above the one
    before. `overrides`: {(contract, day): close} to plant a different settlement."""
    fronts = months.fronts(inst, close.index)
    rows: dict[str, list[dict]] = {}
    for day in close.index[close.index >= pd.Timestamp(start)]:
        for k in range(inst.curve_months):
            month = fronts[day] + pd.DateOffset(months=k)
            c = months.contract_instrument(inst, month).symbol
            price = round(float(close[day]) * (1 + step * k), 4)
            price = (overrides or {}).get((c, day.date().isoformat()), price)
            rows.setdefault(c, []).append({
                "trade_date": day.date().isoformat(), "open": price, "high": price,
                "low": price, "close": price, "volume": 100.0, "root": inst.symbol,
                "delivery": f"{month:%Y-%m}"})
    for c, r in rows.items():
        db.upsert(conn, db.FUTURES, c, r, NOW)


def seed(conn, catalog, seed_value=0):
    """Synthetic history for every catalog entry: enough for every analytic to run."""
    for s in catalog.series:
        if s.category == "futures":
            continue                 # set from the front month below
        rng = _stream(seed_value, s.series_id)
        if s.frequency == "weekly":
            idx = pd.date_range("2018-01-05", "2026-11-27", freq="7D")
        elif s.frequency == "monthly":
            idx = pd.date_range("2018-01-31", "2026-09-30", freq="ME")
        else:
            idx = pd.bdate_range("2018-01-02", "2026-11-30")
        level = 1000 + rng.normal(0, 5, len(idx)).cumsum()
        put_series(conn, s.series_id, pd.Series(np.maximum(level, 1), idx))
    put_degree_days(conn, seed_value)
    sessions = pd.bdate_range("2018-01-02", "2026-11-30")
    for i in catalog.instruments:
        rng = _stream(seed_value, i.symbol)
        close = pd.Series((50 * np.exp(rng.normal(0, 0.01, len(sessions)).cumsum())).round(4),
                          sessions)
        put_bars(conn, i.symbol, close)
        # EIA's contracts 2, 3, ... to its end date, on the same curve as the contracts.
        series = {s.series_id: s for s in catalog.series}
        for k, sid in enumerate(i.nearby_series, start=2):
            ended = pd.Timestamp(series[sid].ended)
            put_series(conn, sid, (close[close.index <= ended] * (1 + CURVE_STEP * (k - 1))
                                   ).round(4))
        if i.contract_symbol:
            put_contracts(conn, i, close)
    return conn


def degree_days(start="2013-01-01", end="2026-11-29", seed_value=0):
    """Seasonal heating and cooling degree days with day-to-day noise."""
    days = pd.date_range(start, end, freq="D")
    season = np.cos(2 * np.pi * (days.day_of_year - 15) / 365.25)    # 1 in mid-January
    hdd = np.clip(15 + 20 * season + _stream(seed_value, "HDD").normal(0, 4, len(days)), 0, 70)
    cdd = np.clip(2 - 10 * season + _stream(seed_value, "CDD").normal(0, 2, len(days)), 0, 40)
    return pd.Series(hdd.round(1), days), pd.Series(cdd.round(1), days)


def put_degree_days(conn, seed_value=0, hdd=None, cdd=None):
    if hdd is None or cdd is None:
        hdd, cdd = degree_days(seed_value=seed_value)
    for series, values in (("CONUS_HDD", hdd), ("CONUS_CDD", cdd)):
        rows = [{"day": d.date().isoformat(), "value": float(v)} for d, v in values.items()]
        db.upsert(conn, db.DEGREE_DAYS, series, rows, NOW)


@pytest.fixture
def seeded(conn, catalog):
    return seed(conn, catalog)


def put_hourly(conn, symbol, start, end, etf, rng, level=50.0):
    """Synthetic hourly bars on weekdays: ETFs in NYSE hours, futures nearly round the clock."""
    rows = []
    for day in pd.bdate_range(start, end):
        if etf:
            local = pd.date_range(day + pd.Timedelta(hours=9, minutes=30), periods=7, freq="h",
                                  tz="America/New_York")
            starts = local.tz_convert("UTC")
        else:
            starts = pd.date_range(day, periods=23, freq="h", tz="UTC")
        for t in starts:
            move = rng.normal(0, 0.003)
            o, c = level, level * (1 + move)
            hi = max(o, c) * (1 + abs(rng.normal(0, 0.002)))
            lo = min(o, c) * (1 - abs(rng.normal(0, 0.002)))
            rows.append({"start_utc": t.strftime("%Y-%m-%dT%H:%M:%SZ"), "open": round(o, 4),
                         "high": round(hi, 4), "low": round(lo, 4), "close": round(c, 4),
                         "volume": 1000.0})
            level = c
    db.upsert(conn, db.HOURLY, symbol, rows, NOW)


@pytest.fixture
def desk_db(conn, catalog):
    """Seeded history plus two months of hourly bars for every instrument."""
    seed(conn, catalog)
    for i in catalog.instruments:
        put_hourly(conn, i.symbol, "2026-10-01", "2026-11-30", i.asset_class == "etf",
                   _stream(3, i.symbol))
    return conn
