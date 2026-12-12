"""Trading signals from fundamentals and prices, each dated by when it could be known.

A fundamental signal for a week exists from the day EIA has published that week: the
period end plus the series' release lag (`release_lag_days` in the catalog, set a day
later than EIA's usual release). It is acted on at the close of the first session on or
after that day. Values are the latest revision, not the figure first printed.

The rules are fixed and have no fitted parameters: the sign of a reading decides long or
short. They were set before any result was seen.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from .. import fundamentals as fu
from .. import prices, queries
from ..config import Catalog, Instrument

TREND_SESSIONS = 252          # 12-month trend
TREND_MIN = 200               # usable returns needed in that window
SURPRISE_WEEKS = 52           # the weekly surprise is scaled by its own trailing spread
SURPRISE_MIN = 26


@dataclass(frozen=True)
class Market:
    """A commodity's stocks series and the future traded on it."""

    commodity: str
    stocks: str
    symbol: str


MARKETS = (
    Market("crude", "WCESTUS1", "CL"),
    Market("gas", "NW2_EPG0_SWO_R48_BCF", "NG"),
    Market("distillate", "WDISTUS1", "HO"),
)
SIGNALS = {
    "stocks_vs_5y": "Stocks vs five-year average",
    "weekly_surprise": "Weekly change vs normal",
    "trend_12m": "12-month trend",
}


def stock_readings(values: pd.Series, lag_days: int) -> pd.DataFrame:
    """Each weekly report's readings and the date it became public.

    stocks_vs_5y: short when stocks are above their five-year average, long when below.
    weekly_surprise: the week's change against the five-year average change for that
    week, over its trailing 52-week standard deviation. A bigger draw (or smaller build)
    than normal is long. Every input is a value on or before the report's own week, so
    the readings are known once the report is.
    """
    table = fu.seasonal(values, "weekly")
    out = pd.DataFrame(index=table.index)
    out["available_on"] = table.index + pd.Timedelta(days=lag_days)
    out["value"] = table.value
    out["vs_avg_pct"] = table.vs_avg_pct
    surprise = table.change - table.avg_5y_change
    spread = surprise.rolling(SURPRISE_WEEKS, min_periods=SURPRISE_MIN).std()
    out["surprise"] = surprise
    out["surprise_z"] = surprise / spread
    out["stocks_vs_5y"] = -np.sign(out.vs_avg_pct)
    out["weekly_surprise"] = -np.sign(out.surprise_z)
    return out


def on_sessions(readings: pd.DataFrame, column: str,
                sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """The signal at the close of the first session on or after each report is public.

    If two reports become usable at the same session (a late or holiday-delayed
    session), the later report wins. Readings without a value are left out.
    """
    usable = readings.dropna(subset=[column])
    at = sessions.searchsorted(usable.available_on, side="left")
    keep = at < len(sessions)
    frame = pd.DataFrame({
        "session": sessions[at[keep]], "period": usable.index[keep],
        "reading": usable.loc[keep, column].to_numpy(),
    })
    frame = frame.drop_duplicates("session", keep="last").set_index("session")
    return frame


def trend(returns: pd.Series) -> pd.DataFrame:
    """Long after a rising year, short after a falling one, decided at each week's last
    session on the returns up to and including it."""
    filled = returns.fillna(0)
    past = (1 + filled).rolling(TREND_SESSIONS).apply(np.prod, raw=True) - 1
    enough = returns.notna().rolling(TREND_SESSIONS).sum() >= TREND_MIN
    past = past.where(enough)
    last_of_week = returns.index.to_series().groupby(
        returns.index.to_period("W-FRI")).transform("max")
    weekly = past[returns.index == last_of_week.to_numpy()].dropna()
    return pd.DataFrame({"period": weekly.index, "reading": np.sign(weekly).to_numpy(),
                         "trailing_return": weekly.to_numpy()},
                        index=weekly.index.rename("session"))


def decisions(conn: sqlite3.Connection, catalog: Catalog, market: Market,
              as_of: date | None = None) -> dict[str, pd.DataFrame]:
    """Every signal's decisions for one market, on that future's own sessions."""
    series = {s.series_id: s for s in catalog.series}[market.stocks]
    inst = instrument(catalog, market.symbol)
    sessions = prices.bars_as_of(conn, inst.symbol, as_of).index
    readings = stock_readings(queries.series(conn, series.series_id, as_of),
                              series.release_lag_days)
    if as_of is not None:
        readings = readings[readings.available_on <= pd.Timestamp(as_of)]
    returns = prices.daily_returns(prices.bars_as_of(conn, inst.symbol, as_of), inst)
    out = {}
    for column in ("stocks_vs_5y", "weekly_surprise"):
        frame = on_sessions(readings, column, sessions)
        detail = "vs_avg_pct" if column == "stocks_vs_5y" else "surprise_z"
        frame["detail"] = readings.loc[frame.period, detail].to_numpy()
        out[column] = frame
    out["trend_12m"] = trend(returns).rename(columns={"trailing_return": "detail"})
    return out


def instrument(catalog: Catalog, symbol: str) -> Instrument:
    return next(i for i in catalog.instruments if i.symbol == symbol)
