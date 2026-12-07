"""Risk tables for the terminal and an Excel workbook."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd

from .. import workbook
from . import var
from .limits import Limits

LABELS = {
    "stage": "Stage", "at_utc": "At (UTC)", "date": "Date", "check_name": "Check",
    "scope": "Scope", "entity": "Entity", "value": "Value", "limit_value": "Limit",
    "utilization": "Use of limit", "action": "Action", "detail": "Detail",
    "alerts": "Alerts", "first": "First", "last": "Last", "days": "Days",
    "net_value": "Net value (USD)", "gross_value": "Gross value (USD)", "pnl": "P&L (USD)",
    "held_pnl": "P&L on held positions (USD)", "cum_pnl": "Cumulative P&L (USD)",
    "drawdown": "Drawdown (USD)", "var_99": "VaR 99% 1-day (USD)",
    "es_975": "ES 97.5% (USD)", "var_use": "VaR use of limit", "account_id": "Account",
    "key": "Position", "symbol": "Instrument", "quantity": "Quantity", "mark": "Mark",
    "market_value": "Market value (USD)", "net_quantity": "Net quantity",
    "share_of_gross": "Share of gross", "net_limit": "Net position limit",
    "net_use": "Use of limit", "exceptions": "Days loss exceeded VaR",
    "expected": "Expected", "kupiec_p": "Kupiec p-value", "next_held_pnl":
    "Next day P&L on held positions (USD)", "item": "Item", "limit": "Limit",
    "unit": "Unit",
}
PERCENT = {"utilization", "var_use", "share_of_gross", "net_use"}
WHOLE = {"net_value", "gross_value", "pnl", "held_pnl", "cum_pnl", "drawdown", "var_99",
         "es_975", "market_value", "quantity", "net_quantity", "net_limit", "alerts",
         "next_held_pnl", "days", "exceptions"}


def number_format(column: str) -> str | None:
    if column in PERCENT:
        return "0.0%"
    if column in WHOLE:
        return "#,##0"
    if column == "mark":
        return "#,##0.0000"
    if column in ("value", "limit_value", "expected", "kupiec_p"):
        return "#,##0.00"
    return None


def alert_counts(alerts: pd.DataFrame) -> pd.DataFrame:
    if alerts.empty:
        return pd.DataFrame(columns=["stage", "check_name", "action", "alerts", "days"])
    return (alerts.groupby(["stage", "check_name", "action"])
            .agg(alerts=("date", "size"), days=("date", "nunique"), first=("date", "min"),
                 last=("date", "max"))
            .reset_index())


def daily(s: dict[str, pd.DataFrame], limits: Limits) -> pd.DataFrame:
    d = s["daily"].copy()
    d.insert(d.columns.get_loc("var_99") + 1, "var_use", d.var_99 / limits.var_99)
    return d


def exposure(s: dict[str, pd.DataFrame], limits: Limits) -> pd.DataFrame:
    """Desk exposure per instrument at the last close, against its net position limit."""
    pos = s["positions"]
    if pos.empty:
        return pd.DataFrame()
    last = pos[pos.date == pos.date.max()]
    out = last.groupby("symbol").agg(net_quantity=("quantity", "sum"),
                                     net_value=("market_value", "sum"),
                                     gross_value=("market_value", lambda v: v.abs().sum()))
    out["share_of_gross"] = out.gross_value / out.gross_value.sum()
    out["net_limit"] = [limits.net_position.get(sym, np.nan) for sym in out.index]
    out["net_use"] = out.net_quantity.abs() / out.net_limit
    return out.reset_index()


def backtest(s: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Each day's VaR against the next day's P&L on the positions held overnight."""
    d = s["daily"].assign(next_held_pnl=lambda f: f.held_pnl.shift(-1)).iloc[:-1]
    hits = d[-d.next_held_pnl > d.var_99]
    days, exceptions = len(d), len(hits)
    summary = pd.DataFrame([{
        "days": days, "exceptions": exceptions,
        "expected": days * (1 - var.VAR_LEVEL),
        "kupiec_p": var.kupiec(exceptions, days)}])
    return summary, hits[["date", "var_99", "next_held_pnl"]].reset_index(drop=True)


def limits_table(limits: Limits) -> pd.DataFrame:
    rows = [
        ("Warn at", limits.warn_at, "share of a limit", "all"),
        ("Order value", limits.max_order_notional, "USD", "pre-trade, hard"),
        ("Price collar", limits.price_collar, "from the last price", "pre-trade, hard"),
        ("Order / ADV", limits.adv_warn, "of 20-day ADV", "pre-trade, soft"),
        ("VaR 99% 1-day", limits.var_99, "USD", "end of day"),
        ("Gross exposure", limits.gross, "USD", "end of day"),
        ("Daily loss", limits.daily_loss, "USD", "end of day"),
        ("Concentration", limits.concentration, "of gross exposure", "end of day"),
    ]
    for symbol, q in limits.max_order.items():
        rows.append((f"{symbol} order size", q, "contracts or shares", "pre-trade, hard"))
    for symbol, q in limits.net_position.items():
        rows.append((f"{symbol} net position", q, "contracts or shares",
                     "pre-trade soft, end of day"))
    return pd.DataFrame(rows, columns=["item", "limit", "unit", "stage"])


def tables(s: dict[str, pd.DataFrame], limits: Limits) -> dict[str, pd.DataFrame]:
    summary, hits = backtest(s)
    alerts = s["alerts"]
    rejected = alerts[alerts.action == "REJECT"]
    return {
        "Alerts by check": alert_counts(alerts),
        "Exposure": exposure(s, limits),
        "Daily risk": daily(s, limits),
        "VaR backtest": summary,
        "VaR exceptions": hits,
        "Rejected orders": rejected.reset_index(drop=True),
        "Alerts": alerts,
        "Positions": s["positions"][s["positions"].date == s["positions"].date.max()]
        .reset_index(drop=True),
        "Limits": limits_table(limits),
    }


def notes(run: dict, generated: datetime) -> pd.DataFrame:
    rows = [
        ("SIMULATED", "Positions come from the simulated trades. Marks, returns and volumes "
         "are real market data."),
        ("Run", f"Simulation run {run['run_id']}, seed {run['seed']}: trade dates "
         f"{run['first_date']} to {run['last_date']}."),
        ("Generated (UTC)", generated.isoformat(timespec="seconds")),
        ("Pre-trade", "Hard checks (order size, order value, price collar) reject an order "
         "before it is sent. Soft checks (order against ADV, desk net position after the "
         "order) warn. Orders are replayed in arrival order using only earlier fills."),
        ("Bad orders", "The simulation enters a few orders wrong on purpose (extra digits in "
         "the size, a slipped decimal in the limit price) to exercise the hard checks."),
        ("End of day", "VaR, gross exposure, daily loss, net position per instrument and "
         "concentration, after the US close. WARN from the warn-at share of a limit, BREACH "
         "beyond it."),
        ("Positions and P&L", "Signed allocations per account and contract, marked at each "
         "day's close. Futures are held to their last trading day and closed at its close."),
        ("VaR", f"Historical simulation: today's exposures under each of the last "
         f"{var.WINDOW} daily returns. VaR is the 1% loss; ES the average loss beyond 2.5%. "
         "Returns spanning a futures roll count as no move."),
        ("Backtest", "Each day's VaR against the next day's P&L on positions held "
         "overnight. Kupiec's test asks whether the number of exceptions fits 1%."),
        ("Limits", "ETF marks are closing prices, so a dividend shows as a loss. Positions "
         "carry no financing cost."),
    ]
    return pd.DataFrame(rows, columns=["item", "detail"])


def to_excel(sheets: dict[str, pd.DataFrame], notes_frame: pd.DataFrame,
             path: Path | BinaryIO) -> Path | BinaryIO:
    """Write the workbook. Breaches and rejections are shaded."""
    def shade(frame: pd.DataFrame) -> np.ndarray | None:
        if "action" not in frame.columns:
            return None
        return frame.action.isin(["BREACH", "REJECT"]).to_numpy()

    return workbook.write(sheets, notes_frame, path, LABELS, number_format, shade=shade)


def for_terminal(frame: pd.DataFrame) -> str:
    out = frame.copy()
    for column in out.columns:
        fmt = number_format(str(column))
        if not pd.api.types.is_numeric_dtype(out[column]):
            out[column] = out[column].fillna("")
            continue
        spec = {"0.0%": ".1%", "#,##0": ",.0f", "#,##0.0000": ",.4f",
                "#,##0.00": ",.2f"}.get(fmt, ",.2f")
        out[column] = out[column].map(lambda v, s=spec: "-" if pd.isna(v) else f"{v:{s}}")
    return out.rename(columns=lambda c: LABELS.get(c, c)).to_string(index=False)
