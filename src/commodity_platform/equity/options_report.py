"""The options view as tables for the terminal and an Excel workbook."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import BinaryIO

import pandas as pd

from .. import workbook
from . import options

LABELS = {
    "ticker": "Ticker", "snapshot": "Quotes as of", "spot": "Share price",
    "rate": "Bill rate (continuous)", "next_earnings": "Next earnings day (estimated)",
    "pre_expiry": "Expiry before earnings", "pre_atm": "ATM vol before",
    "post_expiry": "Expiry after earnings", "post_atm": "ATM vol after",
    "expected_move": "Implied earnings move", "expected_move_low": "Implied move, low",
    "expected_move_high": "Implied move, high", "median_past_move": "Median past move",
    "mean_past_move": "Average past move", "past_events": "Past releases",
    "implied_vs_past": "Implied / average past", "post_rr25": "25Δ risk reversal after",
    "expiry": "Expiry", "days": "Days", "forward": "Forward", "atm": "ATM vol",
    "atm_bid": "ATM vol at bid", "atm_ask": "ATM vol at ask",
    "half_spread": "Typical half-spread (vol)", "put25": "25Δ put vol",
    "call25": "25Δ call vol", "rr25": "25Δ risk reversal", "put_skew": "25Δ put - ATM",
    "quotes": "Quotes used", "spans_earnings": "Includes next earnings",
    "strike": "Strike", "option_right": "Right", "log_moneyness": "ln(K/F)",
    "bid_vol": "Vol at bid", "mid_vol": "Vol at mid", "ask_vol": "Vol at ask",
    "fitted_vol": "Fitted vol", "filing_date": "8-K filed", "accepted_at": "Accepted (NY)",
    "timing": "Timing", "reaction_day": "Reaction day", "move": "Move",
    "abs_move": "Size of move", "normal_move": "Ordinary day (median, 60 sessions)",
    "times_normal": "× ordinary day", "volume_ratio": "Volume × usual",
    "offset": "Sessions from earnings",
    "median_abs_move": "Median size of move", "events": "Releases",
    "earnings_day": "Earnings day used", "front_atm": "Nearest expiry ATM vol",
    "check": "Check", "detail": "Detail", "item": "Item",
}
PERCENT = {"rate", "pre_atm", "post_atm", "expected_move", "expected_move_low",
           "expected_move_high", "median_past_move", "mean_past_move", "post_rr25", "atm",
           "atm_bid", "atm_ask", "half_spread", "put25", "call25", "rr25", "put_skew",
           "bid_vol", "mid_vol", "ask_vol", "fitted_vol", "move", "abs_move", "normal_move",
           "median_abs_move", "front_atm"}
TWO = {"spot", "forward", "strike", "implied_vs_past", "times_normal", "volume_ratio"}
THREE = {"log_moneyness"}
WHOLE = {"days", "quotes", "past_events", "events", "offset"}


def number_format(column: str) -> str | None:
    if column in PERCENT:
        return "0.0%"
    if column in TWO:
        return "#,##0.00"
    if column in THREE:
        return "0.000"
    if column in WHOLE:
        return "0"
    return None


def _stack(views: list[options.OptionsView], frame) -> pd.DataFrame:
    parts = [frame(v).assign(ticker=v.company.ticker) for v in views]
    parts = [p for p in parts if len(p)]
    if not parts:
        return pd.DataFrame(columns=["ticker"])
    out = pd.concat(parts, ignore_index=True)
    return out[["ticker", *[c for c in out.columns if c != "ticker"]]]


def tables(views: list[options.OptionsView]) -> dict[str, pd.DataFrame]:
    return {
        "Summary": pd.DataFrame([v.row() for v in views]),
        "Term structure": _stack(views, lambda v: v.term),
        "Smiles": _stack(views, lambda v: v.points[[
            "expiry", "strike", "option_right", "log_moneyness", "bid_vol", "mid_vol",
            "ask_vol", "fitted_vol"]] if len(v.points) else pd.DataFrame()),
        "Earnings moves": _stack(views, lambda v: v.moves),
        "Around earnings": _stack(views, lambda v: v.study),
        "Snapshots": _stack(views, lambda v: v.history),
        "Data checks": pd.DataFrame([f for v in views for f in v.findings],
                                    columns=["ticker", "check", "detail"]),
    }


def notes(generated: datetime) -> pd.DataFrame:
    rows = [
        ("Data", "Option quotes: Nasdaq's public quote API, one snapshot a trading day "
         "when the refresh runs; it keeps no history, so the snapshots start with the first "
         "refresh. Discount rate: the 13-week Treasury bill yield. Earnings dates: the "
         "companies' 8-K filings with results (item 2.02), from the SEC. Share moves: daily "
         "closes. Nothing is simulated."),
        ("Generated (UTC)", generated.isoformat(timespec="seconds")),
        ("Forward", "Each expiry's forward from put-call parity, the median of K + (call - "
         "put) / discount over strikes within 10% of the share price, so dividends are "
         "priced in without being forecast."),
        ("Implied volatility", "Black's, on the forward, from the bid, the ask and the "
         "midpoint of out-of-the-money options only. The options are American; out of the "
         "money the early-exercise premium is small and is ignored."),
        ("Smile", "A quadratic in ln(K/F) fitted to the midpoint vols, each quote weighted "
         "by one over its bid-ask spread in vol, within 2.5 standard deviations of the "
         "forward. ATM: the fit at the forward. 25-delta: read off the fit, never beyond "
         "the quoted strikes. Expiries within 3 days, with too few quotes, or quoted wider "
         "than +/- 12 vol points are left out and listed under Data checks."),
        ("Earnings move", "The expiry after earnings holds the earnings day's variance on "
         "top of the ordinary; the one before holds only the ordinary. With the ordinary "
         "vol the same in both: variance = T_after x (vol_after^2 - vol_before^2). Its "
         "square root times sqrt(2/pi) is the expected size of the move. Low and high: the "
         "after-earnings expiry at its bid vol against the one before at its ask, and the "
         "other way round. If the vol term structure rises for other reasons, the method "
         "overstates the move."),
        ("Next earnings", "Not published by the SEC or the quote source, so estimated: the "
         "release four quarters back plus 52 weeks, at the same time of day."),
        ("Past moves", "Close-to-close move on the first session that could trade on each "
         "release: the filing day if the 8-K was accepted before 4pm New York time, else "
         "the next session. Where a company also files a trading update weeks before its "
         "results, under the same item, only the last filing of the quarter is used."),
        ("Timing check", "Volume on each reaction day over its median in the 60 sessions "
         "before: if the reaction day were wrong, volume would peak on another day."),
        ("Snapshots", "Each stored snapshot measured against the next release as it then "
         "stood: the actual one once it has happened."),
    ]
    return pd.DataFrame(rows, columns=["item", "detail"])


def to_excel(sheets: dict[str, pd.DataFrame], notes_frame: pd.DataFrame,
             path: Path | BinaryIO) -> Path | BinaryIO:
    return workbook.write(sheets, notes_frame, path, LABELS, number_format)


def for_terminal(frame: pd.DataFrame) -> str:
    out = frame.astype(object).where(frame.notna(), "-")
    for column in frame.columns:
        fmt = number_format(str(column))
        if fmt and pd.api.types.is_numeric_dtype(frame[column]) and frame[column].dtype != bool:
            spec = {"0.0%": ".1%", "#,##0.00": ",.2f", "0.000": ".3f", "0": ".0f"}[fmt]
            out[column] = frame[column].map(lambda v, s=spec: "-" if pd.isna(v) else f"{v:{s}}")
    return out.rename(columns=lambda c: LABELS.get(c, c)).to_string(index=False)
