"""What the Risk tab's margin section shows, as `cplat margin` stored it.

Plain DataFrames, no Streamlit, so it is testable. Positions and the clearing broker's
statements are simulated; settlement prices are real; initial margin rates are estimates.
"""

from __future__ import annotations

import io
import sqlite3
from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from ..margin import report
from ..margin import run as margin_run
from .desk import has_tables


@dataclass
class Margin:
    run: pd.Series
    stored: dict[str, pd.DataFrame]
    score: pd.DataFrame
    sheets: dict[str, pd.DataFrame]


def load(conn: sqlite3.Connection) -> Margin | None:
    """The stored margin run, or None if `cplat margin` has not run on this desk."""
    if not has_tables(conn):
        return None
    stored = margin_run.stored(conn)
    if stored is None:
        return None
    days = [pd.Timestamp(d) for d in sorted(set(stored["calls"].date))]
    score = margin_run.score(conn, days, stored["breaks"])
    return Margin(stored["run"].iloc[0], stored, score, report.tables(stored, score))


def headline(m: Margin) -> dict:
    desk = report.desk_daily(m.stored)
    last = desk.iloc[-1]
    breaks = m.stored["breaks"]
    totals = m.score[["expected", "found"]].sum()
    return {
        "date": last.date, "initial_margin": last.initial_margin,
        "peak": desk.initial_margin.max(), "call": last.call, "fcm_call": last.fcm_call,
        "difference": last.difference, "variation_margin": last.variation_margin,
        "open_breaks": int((breaks.status == "OPEN").sum()), "breaks": len(breaks),
        "disputed": len(m.sheets["Disputed calls"]), "account_days": len(m.stored["calls"]),
        "found": int(totals.found), "expected": int(totals.expected),
    }


def initial_margin_lines(m: Margin) -> pd.DataFrame:
    """Initial margin per account, one column each, by date."""
    calls = m.stored["calls"]
    wide = calls.pivot(index="date", columns="account_id", values="initial_margin")
    wide.index = pd.to_datetime(wide.index)
    return wide.rename_axis(columns=None)


def accounts(m: Margin) -> list[str]:
    return sorted(set(m.stored["calls"].account_id))


def workbook(m: Margin, sim_run: dict, generated: datetime) -> bytes:
    """The same workbook `cplat margin` writes, as bytes for a download."""
    buffer = io.BytesIO()
    report.to_excel(m.sheets, report.notes(m.stored, sim_run, generated), buffer)
    return buffer.getvalue()
