"""Positions and mark-to-market P&L of the simulated desk, from its allocations and real
closing prices.

A position is the sum of an account's signed allocations in an instrument: an ETF, or a
futures contract such as CLF27. Each day it is marked at that day's close. Futures
positions are held to the contract's last trading day, marked at that day's close, and
closed there: the desk does not roll them.

Daily P&L = yesterday's position × the change in mark + today's trades × (close − trade
price), times the contract size. "Held" P&L is the first part only, the P&L of positions
carried overnight, which is what VaR forecasts.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import queries
from ..config import Catalog
from ..trading import blotter, contracts


@dataclass
class Book:
    days: pd.DatetimeIndex
    trades: pd.DataFrame       # allocations with their key and expiry
    marks: pd.DataFrame        # close per day and symbol, carried over holidays
    positions: pd.DataFrame    # one row per day, account and key with a position
    pnl: pd.DataFrame          # one row per day, account and key: total and held P&L


def _expiries(trades: pd.DataFrame, catalog: Catalog,
              conn: sqlite3.Connection) -> dict[str, pd.Timestamp]:
    """Last trading day of each futures contract traded. A trade is in the front contract
    on its trade date, so that date finds it."""
    insts = {i.symbol: i for i in catalog.instruments}
    out = {}
    futures = trades.dropna(subset=["contract"]).drop_duplicates("contract")
    for t in futures.itertuples():
        sessions = queries.daily_bars(conn, t.symbol).index
        out[t.contract] = contracts.front_contract(insts[t.symbol], pd.Timestamp(t.trade_date),
                                                   sessions)[1]
    return out


def build(conn: sqlite3.Connection, catalog: Catalog) -> Book:
    info = blotter.run_info(conn)
    if info is None:
        raise ValueError("no simulated trades: run `cplat simulate` first")
    trades = blotter.trades(conn)
    trades["key"] = trades.contract.fillna(trades.symbol)
    expiry = _expiries(trades, catalog, conn)
    trades["expiry"] = trades.key.map(expiry)
    trades["trade_date"] = pd.to_datetime(trades.trade_date)

    first, last = pd.Timestamp(info["first_date"]), pd.Timestamp(info["last_date"])
    closes = {i.symbol: queries.daily_bars(conn, i.symbol).close for i in catalog.instruments}
    days = sorted({d for c in closes.values() for d in c.index if first <= d <= last})
    days = pd.DatetimeIndex(days)
    marks = pd.DataFrame({s: c.reindex(c.index.union(days)).ffill().reindex(days)
                          for s, c in closes.items()})

    held: dict[tuple[str, str], float] = {}
    meta = trades.drop_duplicates("key").set_index("key")[["symbol", "multiplier", "expiry"]]
    pos_rows, pnl_rows = [], []
    by_day = dict(list(trades.groupby("trade_date")))
    previous = None
    for day in days:
        # Futures past their last trading day were closed at that day's close.
        held = {k: q for k, q in held.items()
                if pd.isna(meta.expiry.get(k[1])) or meta.expiry[k[1]] >= day}
        pnl: dict[tuple[str, str], list[float]] = {}
        for (account, key), qty in held.items():
            m = meta.loc[key]
            move = marks.at[day, m.symbol] - marks.at[previous, m.symbol]
            pnl[(account, key)] = [qty * move * m.multiplier] * 2   # total, held
        for t in by_day.get(day, pd.DataFrame()).itertuples():
            trading = t.signed_quantity * (marks.at[day, t.symbol] - t.price) * t.multiplier
            entry = pnl.setdefault((t.account_id, t.key), [0.0, 0.0])
            entry[0] += trading
            held[(t.account_id, t.key)] = held.get((t.account_id, t.key), 0.0) + \
                t.signed_quantity
        for (account, key), (total, overnight) in pnl.items():
            pnl_rows.append((day, account, key, meta.at[key, "symbol"], total, overnight))
        for (account, key), qty in held.items():
            if qty != 0:
                m = meta.loc[key]
                mark = marks.at[day, m.symbol]
                pos_rows.append((day, account, key, m.symbol, qty, mark,
                                 qty * mark * m.multiplier))
        held = {k: q for k, q in held.items() if q != 0}
        previous = day

    positions = pd.DataFrame(pos_rows, columns=["date", "account_id", "key", "symbol",
                                                "quantity", "mark", "market_value"])
    pnl = pd.DataFrame(pnl_rows, columns=["date", "account_id", "key", "symbol", "pnl",
                                          "held_pnl"])
    return Book(days, trades, marks, positions, pnl)


def desk_daily(book: Book) -> pd.DataFrame:
    """Desk totals per day: net and gross market value, P&L, cumulative P&L, drawdown."""
    pos = book.positions.groupby("date").market_value
    out = pd.DataFrame({"net_value": pos.sum(),
                        "gross_value": pos.apply(lambda v: v.abs().sum())}
                       ).reindex(book.days, fill_value=0.0)
    pnl = book.pnl.groupby("date")[["pnl", "held_pnl"]].sum().reindex(book.days,
                                                                      fill_value=0.0)
    out = out.join(pnl)
    out["cum_pnl"] = out.pnl.cumsum()
    out["drawdown"] = out.cum_pnl - out.cum_pnl.cummax().clip(lower=0)
    return out.rename_axis("date")


def exposures(book: Book, day: pd.Timestamp) -> pd.Series:
    """Desk market value per symbol at the close of `day`."""
    pos = book.positions[book.positions.date == day]
    return pos.groupby("symbol").market_value.sum()


def realized_check(book: Book) -> float:
    """Total P&L worked out trade by trade: each trade from its price to the mark on the
    last day it was held (its contract's last trading day, or the last day). Must equal
    the sum of daily P&L."""
    t = book.trades
    exit_day = t.expiry.where(t.expiry.notna() & (t.expiry < book.days[-1]), book.days[-1])
    # A contract expiring on a non-session day exits at the last session before it.
    exit_day = exit_day.map(lambda d: book.days[book.days <= d][-1])
    exit_mark = np.array([book.marks.at[d, s] for d, s in zip(exit_day, t.symbol,
                                                               strict=True)])
    return float((t.signed_quantity * (exit_mark - t.price) * t.multiplier).sum())
