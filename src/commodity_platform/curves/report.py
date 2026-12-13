"""The futures curves as tables for the terminal and an Excel workbook."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd

from .. import workbook
from . import curve, months
from .curve import Curves

LABELS = {
    "symbol": "Future", "name": "Name", "date": "Date", "contracts": "Months stored",
    "unit": "Unit", "m1": "Front (M1)", "m2": "M2", "m3": "M3", "m7": "M7", "m13": "M13",
    "m2_vs_m1": "M2 vs front", "m3_vs_m1": "M3 vs front", "m7_vs_m1": "M7 vs front",
    "m13_vs_m1": "M13 vs front", "carry_12m": "Carry, 12 months (long)",
    "roll_yield_1m": "Next roll, annualized (long)", "strip_12m": "12-month strip",
    "front_state": "Front end", "state": "One year out", "contract": "Contract",
    "delivery": "Delivery month", "position": "Position", "price": "Settlement",
    "week_ago": "A week ago", "month_ago": "A month ago", "quarter_ago": "Three months ago",
    "year_ago": "A year ago", "chg_week_ago": "Change on the week",
    "chg_month_ago": "Change on the month", "chg_quarter_ago": "Change on three months",
    "chg_year_ago": "Change on the year", "spread": "Spread", "today": "Latest",
    "pct_of_front": "Share of front", "week": "Week ending", "source_m2": "M2 source",
    "brent": "Brent", "wti": "WTI", "item": "Item", "detail": "Detail",
}
PRICES = {"m1", "m2", "m3", "m7", "m13", "strip_12m", "price", "week_ago", "month_ago",
          "quarter_ago", "year_ago", "chg_week_ago", "chg_month_ago", "chg_quarter_ago",
          "chg_year_ago", "today", "brent", "wti"}
PERCENT = {"m2_vs_m1", "m3_vs_m1", "m7_vs_m1", "m13_vs_m1", "carry_12m", "roll_yield_1m",
           "pct_of_front"}


def number_format(column: str) -> str | None:
    if column in PRICES:
        return "#,##0.00##"          # two decimals for crude, up to four for diesel
    if column in PERCENT:
        return "0.0%"
    return None


def _name(m: curve.Market) -> str:
    return m.inst.name.split(",")[0]


def structure(c: Curves) -> pd.DataFrame:
    rows = [{"name": _name(m), "unit": m.inst.unit, **curve.structure(m)}
            for m in c.markets.values()]
    columns = ["symbol", "name", "date", "unit", "contracts", "m1", "m2", "m13", "m2_vs_m1",
               "m13_vs_m1", "carry_12m", "strip_12m", "front_state", "state"]
    return pd.DataFrame(rows)[columns]


def curves(c: Curves) -> pd.DataFrame:
    parts = []
    for m in c.markets.values():
        frame = curve.moves(m)
        frame.insert(0, "symbol", m.symbol)
        frame["delivery"] = frame.delivery.dt.strftime("%Y-%m")
        parts.append(frame)
    return pd.concat(parts, ignore_index=True)


def spreads(c: Curves) -> pd.DataFrame:
    frame = pd.concat([curve.spreads(m) for m in c.markets.values()], ignore_index=True)
    if "NG" in c.markets:
        m = c.markets["NG"]
        pair = curve.winter_spread(m)
        if pair is not None:
            history = curve.fixed_spread(m, *pair)
            label = f"{months.code(pair[0])}-{months.code(pair[1])} (end of winter)"
            row = {"symbol": "NG", "spread": label,
                   "unit": m.inst.unit, "today": history.iloc[-1],
                   "pct_of_front": history.iloc[-1] / curve.curve_on(m, m.last).iloc[0]}
            for name in ("week_ago", "month_ago"):
                day = curve._on_or_before(history.index, m.last - curve.MOVES[name])
                row[name] = history[day] if day is not None else np.nan
            frame = pd.concat([frame, pd.DataFrame([row])], ignore_index=True)
    return frame[["symbol", "spread", "unit", "today", "week_ago", "month_ago",
                  "pct_of_front"]]


def front_history(c: Curves) -> pd.DataFrame:
    """The front end each week (the week's last session), every future."""
    parts = []
    for m in c.markets.values():
        h = curve.history(m)
        weekly = h.groupby(h.index.to_period("W-FRI")).tail(1)
        weekly = weekly.dropna(subset=["m2", "m13"], how="all")
        out = weekly.reset_index().rename(columns={"trade_date": "date"})
        out.insert(0, "symbol", m.symbol)
        out["date"] = out.date.dt.date
        parts.append(out)
    frame = pd.concat(parts, ignore_index=True)
    return frame[["symbol", "date", "m1", "m2", "m3", "m13", "m2_vs_m1", "m3_vs_m1",
                  "m13_vs_m1", "source_m2"]]


def brent_wti(c: Curves) -> pd.DataFrame:
    frame = curve.brent_wti(c.markets)
    if not frame.empty:
        frame["delivery"] = frame.delivery.dt.strftime("%Y-%m")
    return frame


def tables(c: Curves) -> dict[str, pd.DataFrame]:
    return {
        "Structure": structure(c),
        "Curves": curves(c),
        "Spreads": spreads(c),
        "Brent-WTI by month": brent_wti(c),
        "Front-end history": front_history(c),
    }


def coverage(c: Curves) -> str:
    """Where the history of contract 2 comes from, per future."""
    return ". ".join(f"{m.symbol}: {curve.m2_sources(m)}" for m in c.markets.values()) + "."


def notes(c: Curves, generated: datetime) -> pd.DataFrame:
    rows = [
        ("Data", "Real. Settlements of single NYMEX contract months from Yahoo Finance (the "
         "front month from the stored continuous series where a contract is not stored), "
         "and EIA's daily settlements of contracts 2 and 3 for WTI, Henry Hub and NY "
         "Harbor diesel, which EIA published until 5 April 2024."),
        ("Generated (UTC)", generated.isoformat(timespec="seconds")),
        ("Data as of", str(c.as_of or "latest")),
        ("Positions", "M1 is the front contract: the nearest whose last trading day "
         "(rolls.py) has not passed. M2 is the month after, and so on. Brent's front "
         "contract is two months out: the February contract trades until the end of "
         "December."),
        ("Contango and backwardation", "Contango: later months dearer than the front, "
         f"by more than {curve.FLAT_BAND:.0%}. Backwardation: cheaper. Flat: in between. "
         "'Front end' compares M2 with M1; 'one year out' compares M13, the same calendar "
         "month a year later, so gas's winter premium does not count as contango."),
        ("Carry, 12 months", "M1/M13 - 1: what a long position rolled each month would earn "
         "in a year if the curve kept its shape and level. Positive in backwardation."),
        ("12-month strip", "The average of the first twelve months: the price at which a "
         "producer could hedge the next year evenly."),
        ("Spreads", "Front minus a later month, in price, each on its own session's curve, "
         "so the contracts change at each roll. Positive in backwardation. Gas's "
         "March-April spread is two fixed contracts: the price of gas at the end of "
         "winter against the start of the injection season."),
        ("Brent-WTI by month", "Brent minus WTI for the same delivery month. Brent's "
         "contract for a month stops trading a month before WTI's."),
        ("History", "Contract 2 by source: " + coverage(c) + " No free source the "
         "platform may use covers contract 2 from April 2024 until the stored contracts "
         "reach it, so that stretch is blank. Points further out reach back further: "
         "today's contracts have traded for years."),
        ("Checks", "`cplat check` warns when the continuous series is not the front "
         "contract's settlement (front_contract) and fails when a month of the latest "
         "curve is missing (missing_contract)."),
    ]
    return pd.DataFrame(rows, columns=["item", "detail"])


def to_excel(sheets: dict[str, pd.DataFrame], notes_frame: pd.DataFrame,
             path: Path | BinaryIO) -> Path | BinaryIO:
    return workbook.write(sheets, notes_frame, path, LABELS, number_format)


def decimals(c: Curves) -> dict[str, int]:
    """Decimals each future is quoted in, from its tick: 2 for crude, 3 gas, 4 diesel."""
    return {s: max(0, round(-np.log10(m.inst.tick))) for s, m in c.markets.items()}


def _percent(value: float) -> str:
    return "-" if pd.isna(value) or np.isinf(value) else f"{value:+.1%}"


def for_terminal(frame: pd.DataFrame, places: dict[str, int] | None = None) -> str:
    """Prices in each row's future's own decimals (`places`, by the symbol column)."""
    out = frame.astype(object).where(frame.notna(), "-")
    digits = (frame.symbol.map(places or {}).fillna(2).astype(int) if "symbol" in frame
              else pd.Series(2, index=frame.index))
    for column in frame.columns:
        if not pd.api.types.is_numeric_dtype(frame[column]):
            continue
        if column in PRICES:
            out[column] = [("-" if pd.isna(v) else f"{v:,.{d}f}")
                           for v, d in zip(frame[column], digits, strict=True)]
        elif column in PERCENT:
            out[column] = frame[column].map(_percent)
    return out.rename(columns=lambda c: LABELS.get(c, c)).to_string(index=False)
