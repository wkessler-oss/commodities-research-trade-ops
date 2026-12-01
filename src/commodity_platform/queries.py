"""Read API used by analytics, backtests and the dashboard."""

from __future__ import annotations

import sqlite3
from datetime import date

import pandas as pd


def daily_bars(conn: sqlite3.Connection, symbol: str) -> pd.DataFrame:
    return pd.read_sql(
        "SELECT trade_date, open, high, low, close, adj_close, volume FROM daily_bars "
        "WHERE symbol = ? ORDER BY trade_date",
        conn, params=(symbol,), index_col="trade_date", parse_dates=["trade_date"],
    )


def hourly_bars(conn: sqlite3.Connection, symbol: str) -> pd.DataFrame:
    return pd.read_sql(
        "SELECT start_utc, open, high, low, close, volume FROM hourly_bars "
        "WHERE symbol = ? ORDER BY start_utc",
        conn, params=(symbol,), index_col="start_utc", parse_dates=["start_utc"],
    )


def series(
    conn: sqlite3.Connection, series_id: str, as_of: date | None = None
) -> pd.Series:
    """One fundamental series. With `as_of`, only periods already published by that date.

    Values are the latest revision; `as_of` controls timing, not vintage.
    """
    cutoff = (as_of or date.max).isoformat()
    frame = pd.read_sql(
        "SELECT period_end, value FROM observations_pit "
        "WHERE series_id = ? AND available_on <= ? ORDER BY period_end",
        conn, params=(series_id, cutoff), index_col="period_end", parse_dates=["period_end"],
    )
    return frame["value"].rename(series_id)
