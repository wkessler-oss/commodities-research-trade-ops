"""Price analytics: returns that exclude contract rolls, volatility, drawdowns and spreads.

Futures returns compare a contract with itself. A session whose return would span a roll
(see rolls.py) or a non-positive price is dropped, not filled. ETF returns use the
distribution-adjusted close. So a return index here tracks what a holder earned, except
that dropped sessions count as zero return.
"""

from __future__ import annotations

import sqlite3
from datetime import date

import numpy as np
import pandas as pd

from . import queries, rolls
from .config import Catalog, Instrument

TRADING_DAYS = 252
HORIZONS = {"1d": 1, "1w": 5, "1m": 21, "3m": 63, "1y": 252}


def bars_as_of(conn: sqlite3.Connection, symbol: str, as_of: date | None) -> pd.DataFrame:
    bars = queries.daily_bars(conn, symbol)
    return bars if as_of is None else bars[bars.index <= pd.Timestamp(as_of)]


def daily_returns(bars: pd.DataFrame, inst: Instrument) -> pd.Series:
    """Simple daily returns. NaN where no honest return exists."""
    if inst.asset_class == "etf":
        price = bars.adj_close.fillna(bars.close)
        return price.pct_change(fill_method=None).rename(inst.symbol)
    close = bars.close
    returns = close.pct_change(fill_method=None)
    unusable = (close <= 0) | (close.shift() <= 0)
    unusable |= close.index.isin(rolls.roll_sessions(inst.expiry_rule, close.index))
    return returns.mask(unusable).rename(inst.symbol)


def return_index(returns: pd.Series, base: float = 100.0) -> pd.Series:
    return base * (1 + returns.fillna(0)).cumprod()


def realized_vol(returns: pd.Series, window: int) -> pd.Series:
    """Annualized rolling volatility. Needs three quarters of the window to be usable."""
    std = returns.rolling(window, min_periods=int(window * 0.75)).std()
    return std * np.sqrt(TRADING_DAYS)


def drawdown(index: pd.Series) -> pd.Series:
    return index / index.cummax() - 1


def period_return(returns: pd.Series, sessions: int) -> float:
    """Compounded return over the last `sessions` sessions.

    NaN if history is short or every session in the window was dropped.
    """
    window = returns.iloc[-sessions:]
    if len(returns) <= sessions or window.isna().all():
        return np.nan
    return float((1 + window.fillna(0)).prod() - 1)


def summary(conn: sqlite3.Connection, catalog: Catalog, as_of: date | None = None) -> pd.DataFrame:
    """One row per instrument: level, returns, volatility, 52-week range, drawdown."""
    rows = []
    for inst in catalog.instruments:
        bars = bars_as_of(conn, inst.symbol, as_of)
        if bars.empty:
            continue
        ret = daily_returns(bars, inst)
        year = bars.iloc[-TRADING_DAYS:]
        last_year = ret.iloc[-TRADING_DAYS:]
        prior_year_end = ret.index[ret.index.year < ret.index[-1].year]
        ytd = ret[ret.index > prior_year_end[-1]] if len(prior_year_end) else ret.iloc[:0]
        low, high = year.low.min(), year.high.max()
        row = {
            "symbol": inst.symbol,
            "name": inst.name,
            "date": bars.index[-1].date(),
            "close": bars.close.iloc[-1],
            "unit": inst.unit,
        }
        row |= {f"ret_{k}": period_return(ret, n) for k, n in HORIZONS.items()}
        row |= {
            "ret_ytd": float((1 + ytd.fillna(0)).prod() - 1) if len(prior_year_end) else np.nan,
            "vol_20d": realized_vol(ret, 20).iloc[-1],
            "vol_1y": realized_vol(ret, TRADING_DAYS).iloc[-1],
            "low_52w": low,
            "high_52w": high,
            "pct_of_52w_range": (bars.close.iloc[-1] - low) / (high - low) if high > low
            else np.nan,
            "max_drawdown_1y": drawdown(return_index(last_year)).min(),
            "sessions_dropped_1y": int(last_year.isna().sum()),
        }
        rows.append(row)
    return pd.DataFrame(rows).set_index("symbol")


def returns_frame(
    conn: sqlite3.Connection, catalog: Catalog, as_of: date | None = None
) -> pd.DataFrame:
    return pd.concat(
        [daily_returns(bars_as_of(conn, i.symbol, as_of), i) for i in catalog.instruments],
        axis=1,
    )


def correlation(returns: pd.DataFrame, sessions: int = TRADING_DAYS) -> pd.DataFrame:
    """Pairwise correlation over the last `sessions` dates, each pair on dates both traded."""
    recent = returns.iloc[-sessions:]
    return recent.corr(min_periods=int(sessions * 0.75))


GALLONS_PER_BARREL = 42


def _spread(first: pd.Series, second: pd.Series, names: tuple[str, str]) -> pd.DataFrame:
    frame = pd.concat([first.rename(names[0]), second.rename(names[1])], axis=1, join="inner")
    frame["spread"] = frame[names[0]] - frame[names[1]]
    rolling = frame.spread.rolling(TRADING_DAYS, min_periods=200)
    frame["avg_1y"] = rolling.mean()
    frame["z_1y"] = (frame.spread - frame.avg_1y) / rolling.std()
    return frame


def brent_wti_spread(conn: sqlite3.Connection, as_of: date | None = None) -> pd.DataFrame:
    """Brent minus WTI from EIA spot prices, which price the same delivery timing.

    The front-month futures are not used: Brent and WTI expire on different days, so for
    part of each month their front months are different delivery months.
    """
    return _spread(queries.series(conn, "RBRTE", as_of), queries.series(conn, "RWTC", as_of),
                   ("brent", "wti"))


def diesel_crack(conn: sqlite3.Connection, as_of: date | None = None) -> pd.DataFrame:
    """NY Harbor ULSD minus WTI in USD/bbl, from EIA spot prices: the refining margin on
    diesel. Spot, not futures, for the same reason as the Brent-WTI spread: the two
    futures expire on different days."""
    ulsd = queries.series(conn, "EER_EPD2DXL0_PF4_Y35NY_DPG", as_of) * GALLONS_PER_BARREL
    return _spread(ulsd, queries.series(conn, "RWTC", as_of), ("ulsd", "wti"))
