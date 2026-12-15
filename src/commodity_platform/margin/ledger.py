"""The desk's own margin figures: what it expects the clearing broker's statement to say.

All of the desk's futures clear through one clearing broker; the executing brokers give
the trades up to it. After each session the clearing broker settles every account's
futures in cash:

- Variation margin: the day's mark-to-market on the account's futures, paid or received.
  Positions held overnight earn yesterday's position times the change in settlement
  price; the day's trades earn their quantity times (settlement minus trade price). It is
  the book's daily P&L on futures (risk/book.py). Positive is paid to the account.
- Initial margin: the account's open contracts at the close times the rate per contract
  (rates.py). It is collateral, held by the clearing broker while the positions are open.

The call is the cash that moves the next morning: the change in initial margin less the
variation margin. Positive means the account pays the clearing broker.

Settlement prices are the stored front-month closes, the book's marks. The desk only
trades the front contract and holds it no later than its last trading day
(trading/contracts.py), so the front-month close is that contract's price.

Each statement line is identified by its date, account and contract, which both sides
know, so the line key serves as the reference for reconciliation.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import queries
from ..config import Catalog
from ..risk import book as bk
from ..trading.contracts import MONTH_CODES, contract_code
from . import rates as rt

CLEARER = "FCM-A"
LINE_COLUMNS = ["line_ref", "date", "account_id", "contract", "symbol", "quantity",
                "settle_price", "variation_margin", "initial_margin"]
ACCOUNT_COLUMNS = ["date", "account_id", "variation_margin", "initial_margin", "im_change",
                   "call"]


@dataclass
class Ledger:
    days: pd.DatetimeIndex       # statement dates: sessions of the futures the desk traded
    rates: pd.DataFrame          # rates.COLUMNS
    lines: pd.DataFrame          # LINE_COLUMNS, one per date, account and contract
    accounts: pd.DataFrame       # ACCOUNT_COLUMNS, one per date and account
    trades: pd.DataFrame         # the desk's futures allocations, from the book
    marks: pd.DataFrame          # settlement price per day and symbol
    multipliers: dict[str, float]


def line_ref(day: pd.Timestamp | str, account: str, contract: str) -> str:
    return f"{pd.Timestamp(day).date().isoformat()}|{account}|{contract}"


def accounts_from_lines(lines: pd.DataFrame, days: pd.DatetimeIndex,
                        accounts: list[str]) -> pd.DataFrame:
    """Totals per date and account, the change in initial margin since the previous
    statement date, and the call. Every account on every date, zero where it had none."""
    index = pd.MultiIndex.from_product([days, accounts], names=["date", "account_id"])
    sums = (lines.assign(date=pd.to_datetime(lines.date))
            .groupby(["date", "account_id"])[["variation_margin", "initial_margin"]].sum()
            .reindex(index, fill_value=0.0))
    previous = sums.initial_margin.groupby(level="account_id").shift(fill_value=0.0)
    out = sums.assign(im_change=sums.initial_margin - previous)
    out["call"] = out.im_change - out.variation_margin
    return out.round(2).reset_index()[ACCOUNT_COLUMNS]


def build(conn: sqlite3.Connection, catalog: Catalog, book: bk.Book | None = None) -> Ledger:
    book = book or bk.build(conn, catalog)
    futures = book.trades[book.trades.contract.notna()]
    if futures.empty:
        raise ValueError("the simulated desk has no futures trades")
    insts = {i.symbol: i for i in catalog.instruments}
    symbols = sorted(set(futures.symbol))
    keys = set(futures.key)
    first, last = book.days[0], book.days[-1]
    sessions = {s: queries.daily_bars(conn, s).index for s in symbols}
    sessions = {s: idx[(idx >= first) & (idx <= last)] for s, idx in sessions.items()}
    days = pd.DatetimeIndex(sorted(set().union(*sessions.values())))

    pos = book.positions[book.positions.key.isin(keys)]
    pnl = book.pnl[book.pnl.key.isin(keys)]
    lines = pos[["date", "account_id", "key", "symbol", "quantity"]].merge(
        pnl[["date", "account_id", "key", "symbol", "pnl"]],
        on=["date", "account_id", "key", "symbol"], how="outer")
    lines = lines.fillna({"quantity": 0.0, "pnl": 0.0})
    # A day when only ETFs traded has no statement. Futures did not move on it, so it
    # carries no variation margin.
    lines = lines[lines.date.isin(days)].rename(columns={"key": "contract"})

    schedule = rt.schedule(conn, catalog, days[0], days[-1])
    lines["settle_price"] = [book.marks.at[d, s] for d, s in
                             zip(lines.date, lines.symbol, strict=True)]
    lines["variation_margin"] = lines.pnl.round(2)
    rate = rt.in_force(schedule, lines.symbol, lines.date)
    lines["initial_margin"] = (lines.quantity.abs() * rate).round(2)
    lines["line_ref"] = [line_ref(d, a, c) for d, a, c in
                         zip(lines.date, lines.account_id, lines.contract, strict=True)]
    lines = (lines.sort_values(["date", "account_id", "contract"])
             .reset_index(drop=True)[LINE_COLUMNS])
    accounts = sorted(set(futures.account_id))
    return Ledger(days, schedule, lines, accounts_from_lines(lines, days, accounts),
                  futures, book.marks, {s: insts[s].multiplier for s in symbols})


def futures_pnl(book: bk.Book) -> float:
    """The book's total P&L on futures: what variation margin must add up to."""
    keys = set(book.trades.loc[book.trades.contract.notna(), "key"])
    return float(book.pnl.loc[book.pnl.key.isin(keys), "pnl"].sum())


def next_month(contract: str, symbol: str) -> str:
    """The contract a month after `contract`: CLF27 to CLG27, CLZ26 to CLF27."""
    code = contract[len(symbol):]
    month = pd.Timestamp(year=2000 + int(code[1:]), month=MONTH_CODES.index(code[0]) + 1,
                         day=1)
    return contract_code(symbol, month + pd.DateOffset(months=1))


def previous_session(marks_index: pd.DatetimeIndex, day: pd.Timestamp) -> pd.Timestamp | None:
    earlier = marks_index[marks_index < day]
    return earlier[-1] if len(earlier) else None


def wrong_settlement(line: pd.Series, stale: float, multiplier: float) -> dict:
    """The line priced at a stale settlement. Variation margin moves by the closing
    position times the price difference: held contracts and the day's trades are both
    marked to that price."""
    shift = line.quantity * (line.settle_price - stale) * multiplier
    return {"settle_price": stale, "variation_margin": round(line.variation_margin - shift, 2)}


def without_trade(line: pd.Series, signed_quantity: float, price: float, multiplier: float,
                  rate: float) -> dict:
    """The line without one of the day's trades, as when a give-up is not yet claimed."""
    quantity = line.quantity - signed_quantity
    vm = line.variation_margin - signed_quantity * (line.settle_price - price) * multiplier
    return {"quantity": quantity, "variation_margin": round(vm, 2),
            "initial_margin": round(abs(quantity) * rate, 2)}


def finite(value: float) -> bool:
    return value is not None and not (isinstance(value, float) and np.isnan(value))
