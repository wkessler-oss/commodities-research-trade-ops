"""What the Backtests tab shows: the signal backtests, as `cplat backtest` runs them.

Plain DataFrames, no Streamlit, so it is testable. All of it is real data: EIA's weekly
stocks and the futures' prices, each signal used only once it was published.
"""

from __future__ import annotations

import io
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime

import numpy as np
import pandas as pd

from ..backtest import report, run
from ..backtest.signals import SIGNALS
from ..config import Catalog

LONG_ONLY = "Long only"
# Short names, so the chart legend fits on one line.
SHORT = {"stocks_vs_5y": "Stocks vs average", "weekly_surprise": "Weekly change",
         "trend_12m": "Trend"}
T_EVIDENCE = 2.0          # a t-statistic below this is not evidence of an edge


@dataclass
class Backtests:
    bt: run.Backtest | None
    sheets: dict[str, pd.DataFrame]
    error: str | None = None

    def strategy(self, name: str) -> run.Strategy:
        return next(s for s in self.bt.strategies if s.name == name)


def load(conn: sqlite3.Connection, catalog: Catalog, as_of: date | None) -> Backtests:
    """The backtests, or an error message when the data they need is not stored yet."""
    try:
        bt = run.run(conn, catalog, as_of)
    except (ValueError, sqlite3.OperationalError) as exc:
        return Backtests(None, {}, str(exc))
    return Backtests(bt, report.tables(bt))


def headline(b: Backtests) -> dict:
    summary = b.sheets["Summary"]
    single = summary[summary.market != "All"]
    best = single.loc[single.sharpe.idxmax()]
    every = summary[summary.strategy == "All nine, equal weights"].iloc[0]
    return {
        "start": b.bt.start.date(), "end": b.bt.end.date(), "years": every.years,
        "strategies": len(single), "evidence": int((single.t_stat >= T_EVIDENCE).sum()),
        "best": best.strategy, "best_sharpe": best.sharpe, "best_t": best.t_stat,
        "best_long_only": best.long_only_sharpe, "all_sharpe": every.sharpe,
        "all_return": every.ann_return, "all_drawdown": every.max_drawdown,
        "evidence_sharpe": T_EVIDENCE / np.sqrt(every.years),
    }


def sharpe_bars(b: Backtests) -> pd.DataFrame:
    """Each strategy's Sharpe ratio and t-statistic, in report order."""
    summary = b.sheets["Summary"]
    single = summary[summary.market != "All"]
    return single[["strategy", "market", "signal", "sharpe", "t_stat",
                   "long_only_sharpe"]].reset_index(drop=True)


def growth(b: Backtests, symbol: str) -> pd.DataFrame:
    """Growth of 1, net of costs, for each signal on one future and for holding it."""
    columns = {}
    for s in b.bt.strategies:
        if s.market.symbol != symbol:
            continue
        columns[SHORT[s.signal]] = (1 + run.window(s.daily.net, b.bt)).cumprod()
        columns[LONG_ONLY] = (1 + run.window(s.long_only.net, b.bt)).cumprod()
    return pd.DataFrame(columns)[[*(SHORT[k] for k in SIGNALS), LONG_ONLY]]


def position(b: Backtests, name: str) -> pd.DataFrame:
    """The position held, in multiples of capital, from the window's start."""
    s = b.strategy(name)
    held = s.daily.position[(s.daily.index >= b.bt.start) & (s.daily.index <= b.bt.end)]
    return held.rename("Position").to_frame()


def recent_decisions(b: Backtests, name: str, last: int = 12) -> pd.DataFrame:
    d = b.sheets["Decisions"]
    d = d[d.strategy == name].tail(last).iloc[::-1]
    out = d.drop(columns="strategy").reset_index(drop=True)
    out["reading"] = out.reading.map({1.0: "Long", -1.0: "Short", 0.0: "Flat"})
    return out.rename(columns={"detail": "reading_value"})


def strategy_card(b: Backtests, name: str) -> pd.Series:
    """One strategy's statistics and robustness, for a card."""
    summary = b.sheets["Summary"].set_index("strategy").loc[name]
    robust = b.sheets["Robustness"].set_index("strategy").loc[name]
    fields = ["ann_return", "ann_vol", "sharpe", "t_stat", "max_drawdown", "hit_rate",
              "time_long", "time_short", "turnover", "cost_drag", "long_only_sharpe",
              "corr_long_only"]
    return pd.concat([summary[fields], robust.drop("sharpe")])


def by_year(b: Backtests) -> pd.DataFrame:
    return b.sheets["By year"].set_index("strategy")


def workbook(b: Backtests, generated: datetime) -> bytes:
    buffer = io.BytesIO()
    report.to_excel(b.sheets, report.notes(b.bt, generated), buffer)
    return buffer.getvalue()

