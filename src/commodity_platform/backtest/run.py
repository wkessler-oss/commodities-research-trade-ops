"""Run every signal on every market over a common window, with robustness checks."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from datetime import date

import pandas as pd

from .. import prices
from ..config import Catalog
from ..curves import curve
from . import engine, signals
from .signals import MARKETS, SIGNALS

LATE = 5        # the robustness check acts a week (five sessions) after the decision


@dataclass
class Strategy:
    signal: str
    market: signals.Market
    decisions: pd.DataFrame       # session -> period, reading, detail
    daily: pd.DataFrame           # engine.simulate output
    variants: dict[str, pd.Series]   # net returns: zero cost, double cost, a week late
    long_only: pd.DataFrame | None

    @property
    def name(self) -> str:
        return f"{self.market.symbol} {SIGNALS[self.signal].lower()}"


@dataclass
class Backtest:
    start: pd.Timestamp           # first session every strategy could hold a position
    end: pd.Timestamp
    strategies: list[Strategy]
    # By future: on the sessions skipped around each expiry, the return of a position
    # rolled into contract 2 instead (curves.curve.rolled_returns); NaN where unknown.
    rolled: dict[str, pd.Series] = field(default_factory=dict)


def run(conn: sqlite3.Connection, catalog: Catalog, as_of: date | None = None) -> Backtest:
    built, rolled = [], {}
    for market in MARKETS:
        inst = signals.instrument(catalog, market.symbol)
        bars = prices.bars_as_of(conn, inst.symbol, as_of)
        if bars.empty:
            raise ValueError(f"No {inst.symbol} prices stored: run `cplat refresh`")
        returns, close = prices.daily_returns(bars, inst), bars.close
        rolled[inst.symbol] = curve.rolled_returns(curve.load(conn, inst, as_of))
        for name, frame in signals.decisions(conn, catalog, market, as_of).items():
            if frame.empty:
                raise ValueError(f"{market.symbol} {name}: no signal yet; is enough "
                                 "history stored?")
            built.append((name, market, inst, frame, returns, close))
    strategies = []
    for name, market, inst, frame, returns, close in built:
        reading = frame.reading
        variants = {
            "zero_cost": engine.simulate(reading, returns, close, inst, cost_scale=0.0).net,
            "double_cost": engine.simulate(reading, returns, close, inst,
                                           cost_scale=2.0).net,
            "week_late": engine.simulate(reading, returns, close, inst, delay=LATE).net,
        }
        strategies.append(Strategy(name, market, frame,
                                   engine.simulate(reading, returns, close, inst), variants,
                                   long_only=None))
    # A common window: from the first session at which every strategy holds a position.
    start = max(s.daily.index[s.daily.position != 0][0] for s in strategies)
    for s, (*_, inst, _frame, returns, close) in zip(strategies, built, strict=True):
        s.long_only = engine.long_only(returns, close, inst, start)
    end = min(s.daily.index[-1] for s in strategies)
    return Backtest(start, end, strategies, rolled)


def window(series: pd.Series, bt: Backtest) -> pd.Series:
    """Returns after the common start (the first return a position there earns)."""
    return series[(series.index > bt.start) & (series.index <= bt.end)]


def combined(bt: Backtest, members: list[Strategy]) -> pd.Series:
    """Equal weights in each member's daily net return; a market closed that day adds 0."""
    frame = pd.concat([window(s.daily.net, bt) for s in members], axis=1)
    return frame.fillna(0.0).mean(axis=1)
