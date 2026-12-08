"""What the Risk tab shows: positions, P&L, VaR and the alert log, as `cplat risk` stored
them.

Plain DataFrames, no Streamlit, so it is testable. Positions come from simulated trades;
marks and returns are real. Limits are the ones stored with the risk run, so the tab
judges the run by the limits it was checked against, even if the config has changed.
"""

from __future__ import annotations

import io
import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from ..risk import report
from ..risk import run as risk_run
from ..risk.limits import Limits
from .desk import has_tables

FRACTIONS = {"PRICE_COLLAR", "ADV_SHARE", "CONCENTRATION"}
DOLLARS = {"ORDER_NOTIONAL", "VAR_99", "GROSS_EXPOSURE", "DAILY_LOSS"}
FLAGGED = ["BREACH", "REJECT"]


@dataclass
class Risk:
    run: pd.Series                       # the risk run: id, time, limits used
    limits: Limits
    stored: dict[str, pd.DataFrame]      # alerts, daily, positions as stored
    sheets: dict[str, pd.DataFrame]      # the workbook's tables


def load(conn: sqlite3.Connection) -> Risk | None:
    """The stored risk run, or None if `cplat risk` has not run on this desk."""
    if not has_tables(conn):
        return None
    stored = risk_run.stored(conn)
    if stored is None:
        return None
    run = stored["run"].iloc[0]
    limits = Limits(**json.loads(run.limits))
    return Risk(run, limits, stored, report.tables(stored, limits))


def daily(r: Risk) -> pd.DataFrame:
    d = r.stored["daily"]
    return d.set_index(pd.to_datetime(d.date)).drop(columns="date")


def headline(r: Risk) -> dict[str, float]:
    d = daily(r)
    last = d.iloc[-1]
    alerts = r.stored["alerts"]
    eod = alerts[alerts.stage == "END_OF_DAY"]
    breach = eod[eod.action == "BREACH"]
    return {
        "date": d.index[-1].date().isoformat(), "gross": last.gross_value,
        "gross_use": last.gross_value / r.limits.gross, "net": last.net_value,
        "var": last.var_99, "var_use": last.var_99 / r.limits.var_99,
        "cum_pnl": last.cum_pnl, "drawdown": last.drawdown,
        "breaches": len(breach), "breach_days": breach.date.nunique(),
        # An order can fail more than one hard check: count orders, not alerts.
        "rejected": alerts[alerts.action == "REJECT"].entity.nunique(),
    }


def var_lines(r: Risk) -> pd.DataFrame:
    d = daily(r)
    return pd.DataFrame({"VaR 99%": d.var_99, "ES 97.5%": d.es_975})


def pnl_lines(r: Risk) -> pd.DataFrame:
    d = daily(r)
    return pd.DataFrame({"Cumulative P&L": d.cum_pnl, "Drawdown": d.drawdown})


def backtest(r: Risk) -> pd.DataFrame:
    """Each day's P&L on positions held overnight against the VaR at the previous close.
    The same comparison as the workbook's backtest, dated by the day of the P&L."""
    d = daily(r)
    out = pd.DataFrame({"pnl": d.held_pnl, "var": d.var_99.shift(1)}).iloc[1:]
    return out.assign(exception=-out.pnl > out["var"])


def show_value(check: str, value: float) -> str:
    """An alert's value or limit in its own unit."""
    if pd.isna(value):
        return ""
    if check in FRACTIONS:
        return f"{value:.2%}" if abs(value) < 0.01 else f"{value:.1%}"
    if check in DOLLARS:
        return f"${value:,.0f}"
    return f"{value:,.0f}"


def alert_log(alerts: pd.DataFrame, stages: list[str], checks: list[str],
              actions: list[str]) -> pd.DataFrame:
    """The alert log filtered, latest first, with each value and limit in its unit."""
    keep = (alerts.stage.isin(stages) & alerts.check_name.isin(checks)
            & alerts.action.isin(actions))
    out = alerts[keep].sort_values(["at_utc", "check_name"], ascending=[False, True])
    return out.assign(
        value=[show_value(c, v) for c, v in zip(out.check_name, out.value, strict=True)],
        limit_value=[show_value(c, v) for c, v in zip(out.check_name, out.limit_value,
                                                      strict=True)],
    ).reset_index(drop=True)


def exposure(r: Risk) -> pd.DataFrame:
    return r.sheets["Exposure"]


def positions_on(r: Risk, day: str) -> pd.DataFrame:
    p = r.stored["positions"]
    return (p[p.date == day].drop(columns="date")
            .sort_values(["symbol", "key", "account_id"]).reset_index(drop=True))


def limits_shown(r: Risk) -> pd.DataFrame:
    """The limits table, each limit in its own unit."""
    out = r.sheets["Limits"].copy()

    def show(limit: float, unit: str) -> str:
        if unit == "USD":
            return f"${limit:,.0f}"
        if unit.startswith(("share", "from", "of")):
            return f"{limit:.1%}"
        return f"{limit:,.0f}"
    out["limit"] = [show(v, u) for v, u in zip(out.limit, out.unit, strict=True)]
    return out


def workbook(r: Risk, sim_run: dict, generated: datetime) -> bytes:
    """The same workbook `cplat risk` writes, as bytes for a download."""
    buffer = io.BytesIO()
    report.to_excel(r.sheets, report.notes(sim_run, generated), buffer)
    return buffer.getvalue()
