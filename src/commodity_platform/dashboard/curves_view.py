"""The futures curves for the dashboard, as plain DataFrames. No Streamlit here."""

from __future__ import annotations

import pandas as pd

from ..curves import curve
from ..curves import report as curves_report
from ..curves.curve import Curves

CURVE_LINES = {"price": "Latest", "month_ago": "A month ago", "year_ago": "A year ago"}
FRONT_END = {"m2_vs_m1": "M2 vs front", "m13_vs_m1": "M13 vs front"}
HISTORY = {"1Y": 1, "3Y": 3, "All": None}      # years of front-end history shown
BRENT_WTI_MONTHS = 6                           # the first months, then the last


def price(value: float, places: int) -> str:
    return "–" if pd.isna(value) else f"{value:,.{places}f}"


def structures(c: Curves) -> dict[str, dict]:
    return {s: curve.structure(m) for s, m in c.markets.items()}


def curve_lines(c: Curves, symbol: str) -> pd.DataFrame:
    """Settlement by delivery month: today, a month ago and a year ago, same contracts."""
    moves = curve.moves(c.markets[symbol]).set_index("delivery")
    return moves[list(CURVE_LINES)].rename(columns=CURVE_LINES)


def front_end(c: Curves, symbol: str, years: int | None = None) -> pd.DataFrame:
    """M2 and M13 against the front, at each week's last session, over the last `years`
    (all if None). Blank where neither contract's settlement is stored."""
    h = curve.history(c.markets[symbol])
    if years is not None:
        h = h[h.index > h.index[-1] - pd.DateOffset(years=years)]
    weekly = h.groupby(h.index.to_period("W-FRI")).tail(1)
    return weekly[list(FRONT_END)].rename(columns=FRONT_END).dropna(how="all")


def spreads(c: Curves, symbol: str) -> pd.DataFrame:
    """Front minus later months, in the future's own decimals."""
    places = curves_report.decimals(c)[symbol]
    frame = curves_report.spreads(c)          # with gas's end-of-winter spread
    frame = frame[frame.symbol == symbol].drop(columns=["symbol", "unit"])
    frame["spread"] = frame.spread.str.replace(" (end of winter)", "", regex=False)
    for column in ("today", "week_ago", "month_ago"):
        frame[column] = frame[column].map(lambda v: price(v, places))
    return frame.reset_index(drop=True)


def brent_wti(c: Curves) -> pd.DataFrame:
    """Brent minus WTI by delivery month, one column a month."""
    frame = curve.brent_wti(c.markets)
    if frame.empty:
        return frame
    if len(frame) > BRENT_WTI_MONTHS + 1:
        frame = pd.concat([frame.iloc[:BRENT_WTI_MONTHS], frame.iloc[[-1]]])
    frame = frame.set_index(frame.delivery.dt.strftime("%b %y"))
    out = frame[["brent", "wti", "spread"]].T.map(lambda v: price(v, 2))
    out.index = ["Brent", "WTI", "Brent − WTI"]
    return out.rename_axis("USD/bbl").reset_index()


def sources(c: Curves, symbol: str) -> str:
    """Where contract 2's history comes from, for a caption."""
    return curve.m2_sources(c.markets[symbol])
