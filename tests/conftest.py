from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from commodity_platform import db
from commodity_platform.config import load_catalog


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


def seed(conn, catalog, seed_value=0):
    """Synthetic history for every catalog entry: enough for every analytic to run."""
    rng = np.random.default_rng(seed_value)
    for s in catalog.series:
        if s.frequency == "weekly":
            idx = pd.date_range("2018-01-05", "2026-11-27", freq="7D")
        elif s.frequency == "monthly":
            idx = pd.date_range("2018-01-31", "2026-09-30", freq="ME")
        else:
            idx = pd.bdate_range("2018-01-02", "2026-11-30")
        level = 1000 + rng.normal(0, 5, len(idx)).cumsum()
        put_series(conn, s.series_id, pd.Series(np.maximum(level, 1), idx))
    sessions = pd.bdate_range("2018-01-02", "2026-11-30")
    for i in catalog.instruments:
        close = 50 * np.exp(rng.normal(0, 0.01, len(sessions)).cumsum())
        put_bars(conn, i.symbol, pd.Series(close.round(4), sessions))
    return conn


@pytest.fixture
def seeded(conn, catalog):
    return seed(conn, catalog)
