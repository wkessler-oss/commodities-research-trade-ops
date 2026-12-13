"""The backtests as tables for the terminal and an Excel workbook."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd

from .. import workbook
from ..curves import curve
from . import engine
from .run import LATE, Backtest, Strategy, combined, window
from .signals import MARKETS, SIGNALS

LABELS = {
    "strategy": "Strategy", "market": "Future", "signal": "Signal", "start": "From",
    "end": "To", "years": "Years", "ann_return": "Return a year", "ann_vol": "Volatility",
    "sharpe": "Sharpe ratio", "t_stat": "t-statistic", "max_drawdown": "Max drawdown",
    "hit_rate": "Weeks up", "time_long": "Time long", "time_short": "Time short",
    "turnover": "Turnover a year (x capital)", "cost_drag": "Costs a year",
    "long_only_sharpe": "Long only: Sharpe", "corr_long_only": "Correlation with long only",
    "zero_cost": "Sharpe, no costs", "double_cost": "Sharpe, double costs",
    "week_late": "Sharpe, a week late", "first_half": "Sharpe, first half",
    "second_half": "Sharpe, second half", "session": "Decided at close of",
    "period": "Data for week ending", "reading": "Signal", "detail": "Reading",
    "position": "Position (x capital)", "week": "Week ending", "equity": "Growth of 1",
    "item": "Item", "detail_is": "Reading is",
    "roll_sessions": "Sessions skipped", "covered": "With contract 2 prices",
    "gap_return": "Return in them, a year", "gap_t": "t-statistic of that return",
    "sharpe_held": "Sharpe, held through rolls",
}
PERCENT = {"ann_return", "ann_vol", "max_drawdown", "hit_rate", "time_long", "time_short",
           "cost_drag", "covered", "gap_return"}
TWO = {"sharpe", "t_stat", "long_only_sharpe", "corr_long_only", "zero_cost", "double_cost",
       "week_late", "first_half", "second_half", "turnover", "position", "years", "equity",
       "sharpe_held", "gap_t"}
AVERAGED = ["time_long", "time_short", "turnover", "cost_drag"]
DETAIL = {"stocks_vs_5y": "stocks vs five-year average",
          "weekly_surprise": "change vs normal, in standard deviations",
          "trend_12m": "return over the last 252 sessions"}


def number_format(column: str) -> str | None:
    if column in PERCENT or column.isdigit():       # year columns hold returns
        return "0.0%"
    if column in TWO:
        return "0.00"
    if column == "detail":
        return "0.000"
    return None


def _row(name: str, market: str, signal: str, net: pd.Series, long_only: pd.Series,
         s: Strategy | None = None, bt: Backtest | None = None) -> dict:
    out = {"strategy": name, "market": market, "signal": signal}
    if s is not None:
        d = s.daily[(s.daily.index > bt.start) & (s.daily.index <= bt.end)]
        out |= engine.stats(net, d.position, d.turnover, d.cost)
    else:
        out |= engine.stats(net)
    out["long_only_sharpe"] = engine.stats(long_only).get("sharpe", np.nan)
    both = pd.concat([net, long_only], axis=1, sort=True).dropna()
    out["corr_long_only"] = both.corr().iloc[0, 1] if len(both) > 2 else np.nan
    return out


def summary(bt: Backtest) -> pd.DataFrame:
    """Every strategy, each signal across the three futures, and all nine together."""
    rows = []
    for s in bt.strategies:
        rows.append(_row(s.name, s.market.symbol, SIGNALS[s.signal],
                         window(s.daily.net, bt), window(s.long_only.net, bt), s, bt))
    long_all = pd.concat([window(s.long_only.net, bt) for s in bt.strategies
                          if s.signal == "trend_12m"], axis=1, sort=True).fillna(0).mean(axis=1)
    singles = pd.DataFrame(rows).set_index("strategy")
    groups = [(f"{label}, all three", label,
               [s for s in bt.strategies if s.signal == signal])
              for signal, label in SIGNALS.items()]
    groups.append(("All nine, equal weights", "All", bt.strategies))
    for name, label, members in groups:
        row = _row(name, "All", label, combined(bt, members), long_all)
        # With equal weights, the combination's costs and turnover are its members'
        # average (before netting), and so is its time long or short.
        mean = singles.loc[[m.name for m in members], AVERAGED].mean()
        rows.append(row | mean.to_dict())
    columns = ["strategy", "market", "signal", "start", "end", "years", "ann_return",
               "ann_vol", "sharpe", "t_stat", "max_drawdown", "hit_rate", "time_long",
               "time_short", "turnover", "cost_drag", "long_only_sharpe", "corr_long_only"]
    return pd.DataFrame(rows).reindex(columns=columns)


def robustness(bt: Backtest) -> pd.DataFrame:
    """How each Sharpe ratio moves with costs, timing and the half of the sample."""
    rows = []
    for s in bt.strategies:
        net = window(s.daily.net, bt)
        middle = net.index[len(net) // 2]
        row = {"strategy": s.name, "sharpe": engine.stats(net)["sharpe"]}
        for key, series in s.variants.items():
            row[key] = engine.stats(window(series, bt))["sharpe"]
        row["first_half"] = engine.stats(net[net.index < middle])["sharpe"]
        row["second_half"] = engine.stats(net[net.index >= middle])["sharpe"]
        rows.append(row)
    return pd.DataFrame(rows)


def by_year(bt: Backtest) -> pd.DataFrame:
    """Calendar-year returns, net of costs."""
    rows = []
    for s in bt.strategies:
        net = window(s.daily.net, bt)
        years = (1 + net).groupby(net.index.year).prod() - 1
        rows.append({"strategy": s.name, **{str(y): v for y, v in years.items()}})
    return pd.DataFrame(rows)


def latest(bt: Backtest) -> pd.DataFrame:
    """Each strategy's most recent decision: what it holds now."""
    rows = []
    for s in bt.strategies:
        last = s.decisions.iloc[-1]
        session = s.decisions.index[-1]
        reading = {1.0: "Long", -1.0: "Short", 0.0: "Flat"}[float(last.reading)]
        rows.append({"strategy": s.name, "session": session.date(),
                     "period": pd.Timestamp(last.period).date(), "reading": reading,
                     "detail": last.detail, "position": s.daily.position.iloc[-1],
                     "detail_is": DETAIL[s.signal]})
    return pd.DataFrame(rows)


def decisions(bt: Backtest) -> pd.DataFrame:
    parts = []
    for s in bt.strategies:
        d = s.decisions[(s.decisions.index > bt.start - pd.Timedelta(days=7))]
        parts.append(pd.DataFrame({
            "strategy": s.name, "session": d.index.date,
            "period": pd.to_datetime(d.period).dt.date.to_numpy(),
            "reading": d.reading.to_numpy(), "detail": d.detail.to_numpy(),
            "position": s.daily.position.reindex(d.index).to_numpy()}))
    return pd.concat(parts, ignore_index=True)


def equity(bt: Backtest) -> pd.DataFrame:
    """Weekly growth of 1, net of costs, for each strategy and its long-only benchmark."""
    parts = []
    for s in bt.strategies:
        for name, net in ((s.name, s.daily.net), (f"{s.market.symbol} long only",
                                                    s.long_only.net)):
            if name.endswith("long only") and s.signal != "trend_12m":
                continue
            curve = (1 + window(net, bt)).cumprod()
            weekly = curve.groupby(curve.index.to_period("W-FRI")).last()
            parts.append(pd.DataFrame({"week": weekly.index.end_time.date, "strategy": name,
                                       "equity": weekly.to_numpy()}))
    return pd.concat(parts, ignore_index=True)


def _gap_row(name: str, daily: pd.DataFrame, rolled: pd.Series, bt: Backtest) -> dict:
    net = window(daily.net, bt)
    held = daily.position.shift(1).reindex(net.index)
    gap = rolled.reindex(net.index.intersection(rolled.index))
    known = gap.dropna()
    earned = held.reindex(known.index) * known
    extra = earned.reindex(net.index).fillna(0.0)
    years = len(net) / engine.TRADING_DAYS
    covered = len(known) / len(gap) if len(gap) else np.nan
    return {"strategy": name, "roll_sessions": len(gap), "covered": covered,
            # Scaled up from the sessions with prices to all of them.
            "gap_return": extra.sum() / years / covered if covered else np.nan,
            # Is that return distinguishable from zero? Over the sessions with prices.
            "gap_t": (earned.mean() / earned.std() * np.sqrt(len(earned))
                      if len(earned) > 2 and earned.std() > 0 else np.nan),
            "ann_return": engine.stats(net).get("ann_return", np.nan),
            "sharpe": engine.stats(net).get("sharpe", np.nan),
            "sharpe_held": engine.stats(net + extra).get("sharpe", np.nan)}


def roll_gap(bt: Backtest) -> pd.DataFrame:
    """What the sessions skipped around each expiry would have added had each position
    rolled into contract 2 instead of stepping aside, where contract 2's price is stored."""
    rows = []
    for s in bt.strategies:
        rows.append(_gap_row(s.name, s.daily, bt.rolled[s.market.symbol], bt))
    for s in bt.strategies:
        if s.signal == "trend_12m":       # one long-only benchmark per future
            rows.append(_gap_row(f"{s.market.symbol} long only", s.long_only,
                                 bt.rolled[s.market.symbol], bt))
    return pd.DataFrame(rows)


def gap_coverage(bt: Backtest) -> str:
    parts = []
    for symbol, rolled in bt.rolled.items():
        known = rolled.dropna()
        known = known[(known.index > bt.start) & (known.index <= bt.end)]
        parts.append(f"{symbol} {curve.spans(known.index)}")
    return "; ".join(parts)


def tables(bt: Backtest) -> dict[str, pd.DataFrame]:
    return {
        "Summary": summary(bt),
        "Robustness": robustness(bt),
        "Roll gap": roll_gap(bt),
        "By year": by_year(bt),
        "Latest signals": latest(bt),
        "Decisions": decisions(bt),
        "Growth of 1": equity(bt),
    }


def notes(bt: Backtest, generated: datetime) -> pd.DataFrame:
    markets = ", ".join(f"{m.commodity} ({m.symbol})" for m in MARKETS)
    rows = [
        ("Data", "Real. Weekly stocks from the US Energy Information Administration; "
         "front-month futures from Yahoo Finance. Values are EIA's latest revisions, not "
         "the figures first published."),
        ("Generated (UTC)", generated.isoformat(timespec="seconds")),
        ("Window", f"{bt.start.date()} to {bt.end.date()}: from the first session at which "
         "all nine strategies hold a position, so they are compared over the same years. "
         "The five-year average needs five years of history from 2010."),
        ("Markets", markets),
        ("Signals", "Stocks vs five-year average: short when stocks are above it, long "
         "when below. Weekly change vs normal: the week's stock change against the "
         "five-year average change for that week, over its trailing 52-week standard "
         "deviation; long after a bigger draw or smaller build than normal. 12-month "
         "trend: long after a rising year, short after a falling one. Only the sign is "
         "used, so nothing is fitted. The rules were fixed before any result was seen."),
        ("Timing", "A weekly report is used from its period end plus the series' release "
         "lag, a day after EIA usually publishes it, at the close of the first session on "
         "or after that day. The trend is decided at each week's last session. A position "
         "earns from the next session."),
        ("Sizing", "Each position targets 10% annual volatility, using the future's "
         "realized volatility over the 63 sessions to the decision, at most 3x capital."),
        ("Returns", "Front-month returns within one contract. A position leaves each "
         "contract three sessions before its last trading day, as the simulated desk does, "
         "and earns nothing on those sessions or the roll session after them."),
        ("Roll gap", "What those skipped sessions would have added had each position "
         "rolled into contract 2 at the same close instead, with the same roll cost. "
         "Contract 2's settlements come from EIA to April 2024 and from stored contracts "
         f"since; with prices: {gap_coverage(bt)}. 'Return in them, a year' scales the "
         "sessions with prices up to all of them; its t-statistic says whether it differs "
         "from zero (below 2: no). 'Sharpe, held through rolls' adds the known sessions "
         "only."),
        ("Costs", "Each unit of turnover pays one tick of slippage plus 0.5 bp, at most 10 "
         "bp. Each roll pays to sell one contract and buy the next."),
        ("Robustness", f"Sharpe ratios with no costs, double costs, acting {LATE} sessions "
         "late, and in each half of the window. A result that comes from timing errors "
         "or luck tends not to survive these."),
        ("Long only", "Always long the same future, sized and costed the same way. The "
         "signal adds something only if it beats this or is uncorrelated with it."),
        ("Statistics", "Sharpe ratio: annual return over annual volatility, no risk-free "
         "rate. t-statistic: Sharpe x sqrt(years); below 2 is not evidence of an edge. "
         "Nine strategies were tested, so one with t near 2 can appear by chance."),
    ]
    return pd.DataFrame(rows, columns=["item", "detail"])


def to_excel(sheets: dict[str, pd.DataFrame], notes_frame: pd.DataFrame,
             path: Path | BinaryIO) -> Path | BinaryIO:
    return workbook.write(sheets, notes_frame, path, LABELS, number_format)


def for_terminal(frame: pd.DataFrame) -> str:
    out = frame.astype(object).where(frame.notna(), "-")
    for column in frame.columns:
        fmt = number_format(str(column))
        if fmt and pd.api.types.is_numeric_dtype(frame[column]):
            spec = {"0.0%": ".1%", "0.00": ".2f", "0.000": ".3f"}[fmt]
            out[column] = frame[column].map(lambda v, s=spec: "-" if pd.isna(v) else f"{v:{s}}")
    return out.rename(columns=lambda c: LABELS.get(c, c)).to_string(index=False)
