"""Initial margin per futures contract: an estimate, not the exchange's rate.

The exchange sets initial margin per contract and changes it from time to time. Its
rates are not in the free sources this project uses, so this stands in for them: the
99th percentile of absolute two-session price moves over the last 250 sessions, at the
latest price, rounded up to $100 a contract. Like an exchange, it reviews the rate
periodically: on the first session of each month, from prices through the session
before, and the rate holds until the next review.

Two-session moves use returns that do not span a contract roll (prices.py), so a move
across a roll is left out rather than counted as a price change.
"""

from __future__ import annotations

import math
import sqlite3

import numpy as np
import pandas as pd

from .. import prices, queries
from ..config import Catalog, Instrument

WINDOW = 250          # two-session moves in the sample
HORIZON = 2           # sessions a clearing house allows to close out a defaulter
LEVEL = 0.99
ROUND_TO = 100.0      # USD per contract
MIN_MOVES = int(WINDOW * 0.75)
COLUMNS = ["symbol", "effective_from", "price", "move_99", "initial_margin"]


def two_session_moves(returns: pd.Series) -> pd.Series:
    """Compounded return over each pair of consecutive sessions; NaN if either is."""
    return (1 + returns) * (1 + returns.shift()) - 1


def review_days(sessions: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The first session of each month."""
    s = pd.Series(sessions, index=sessions)
    return pd.DatetimeIndex(s.groupby(sessions.to_period("M")).min().to_numpy())


def estimate(moves: pd.Series, close: pd.Series, multiplier: float,
             day: pd.Timestamp) -> tuple[float, float, float]:
    """(price, 99% move, initial margin per contract) set on `day` from the sessions
    before it."""
    past = moves[moves.index < day].dropna().iloc[-WINDOW:]
    if len(past) < MIN_MOVES:
        raise ValueError(f"{close.name}: {len(past)} two-session moves before {day.date()}, "
                         f"need {MIN_MOVES}")
    price = float(close[close.index < day].iloc[-1])
    move = float(np.quantile(past.abs(), LEVEL))
    margin = math.ceil(move * abs(price) * multiplier / ROUND_TO) * ROUND_TO
    return price, move, float(margin)


def for_instrument(bars: pd.DataFrame, inst: Instrument, first: pd.Timestamp,
                   last: pd.Timestamp) -> pd.DataFrame:
    """The rate in force on `first`, and every review up to `last`."""
    sessions = bars.index[bars.index <= last]
    reviews = review_days(sessions)
    current = reviews[reviews <= first]
    if current.empty:
        raise ValueError(f"{inst.symbol}: no session on or before {first.date()}")
    reviews = reviews[reviews >= current[-1]]
    moves = two_session_moves(prices.daily_returns(bars, inst))
    close = bars.close.rename(inst.symbol)
    rows = [(inst.symbol, day, *estimate(moves, close, inst.multiplier, day))
            for day in reviews]
    return pd.DataFrame(rows, columns=COLUMNS)


def schedule(conn: sqlite3.Connection, catalog: Catalog, first: pd.Timestamp,
             last: pd.Timestamp) -> pd.DataFrame:
    """Every future's rate in force from `first` to `last`, one row per review."""
    frames = [for_instrument(queries.daily_bars(conn, i.symbol), i, first, last)
              for i in catalog.instruments if i.asset_class == "future"]
    return pd.concat(frames, ignore_index=True)


def in_force(rates: pd.DataFrame, symbols: pd.Series, days: pd.Series,
             previous: bool = False) -> np.ndarray:
    """Rate per contract for each (symbol, day): the latest review on or before the day.
    With `previous`, the rate before that review instead."""
    out = np.full(len(symbols), np.nan)
    for symbol, table in rates.groupby("symbol"):
        table = table.sort_values("effective_from")
        mask = (symbols == symbol).to_numpy()
        at = np.searchsorted(table.effective_from.to_numpy(),
                             pd.to_datetime(days[mask]).to_numpy(), side="right") - 1
        if previous:
            at = at - 1
        values = table.initial_margin.to_numpy()
        out[mask] = np.where(at >= 0, values[np.clip(at, 0, None)], np.nan)
    return out
