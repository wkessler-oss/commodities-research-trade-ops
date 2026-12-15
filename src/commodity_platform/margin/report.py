"""Margin tables for the terminal and an Excel workbook."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd

from .. import workbook
from ..recon import report as recon_report
from . import rates as rt

LABELS = {
    **recon_report.LABELS,
    "alloc_id": "Desk line", "trade_date": "Statement date", "line_ref": "Line",
    "date": "Date", "account_id": "Account", "contract": "Contract", "symbol": "Future",
    "quantity": "Position (contracts)", "settle_price": "Settlement price",
    "variation_margin": "Variation margin (USD)", "initial_margin": "Initial margin (USD)",
    "im_change": "Change in initial margin (USD)", "call": "Desk's call (USD)",
    "fcm_call": "Clearing broker's call (USD)",
    "difference": "Difference (theirs - desk)", "effective_from": "In force from",
    "price": "Price at review", "move_99": "99% two-session move",
    "peak_initial_margin": "Peak initial margin (USD)",
    "cum_variation_margin": "Variation margin to date (USD)",
    "calls_paid": "Net paid to the clearing broker to date (USD)",
    "disputed_days": "Days the calls disagreed", "days": "Statement dates",
}
USD = {"variation_margin", "initial_margin", "im_change", "call", "fcm_call",
       "peak_initial_margin", "cum_variation_margin", "calls_paid"}
CATEGORY_NOTES = [
    ("MISSING_AT_FCM", "The desk expects a line (it held or traded the contract that "
     "day) that the clearing broker's statement does not have, as at the cutoff."),
    ("NOT_ON_BLOTTER", "The statement has a line for a position the desk does not hold."),
    ("QUANTITY, SETTLE_PRICE, VARIATION_MARGIN, INITIAL_MARGIN", "The line is on both "
     "sides but that figure differs: position exactly, settlement price exactly, cash to "
     "the cent."),
]
DISPUTE = 0.01                   # USD: calls further apart than this disagree


def summary(s: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Per account and for the desk: the last statement, and totals to date."""
    calls = s["calls"]
    last = calls[calls.date == calls.date.max()].set_index("account_id")
    by = calls.groupby("account_id")
    out = pd.DataFrame({
        "initial_margin": last.initial_margin, "variation_margin": last.variation_margin,
        "call": last.call, "fcm_call": last.fcm_call, "difference": last.difference,
        "peak_initial_margin": by.initial_margin.max(),
        "cum_variation_margin": by.variation_margin.sum(),
        "calls_paid": by.call.sum(),
        "disputed_days": by.difference.apply(lambda d: int((d.abs() > DISPUTE).sum())),
    })
    desk = calls.groupby("date")[["initial_margin", "variation_margin", "call", "fcm_call",
                                  "difference"]].sum()
    total = out.sum(numeric_only=True)
    total["peak_initial_margin"] = desk.initial_margin.max()
    total["disputed_days"] = int((desk.difference.abs() > DISPUTE).sum())
    out.loc["Desk"] = total
    return out.rename_axis("account_id").reset_index()


def desk_daily(s: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Desk totals per statement date."""
    return (s["calls"].groupby("date")[["variation_margin", "initial_margin", "im_change",
                                        "call", "fcm_call", "difference"]].sum()
            .reset_index())


def disputed(s: dict[str, pd.DataFrame]) -> pd.DataFrame:
    c = s["calls"]
    return (c[c.difference.abs() > DISPUTE].sort_values(["date", "account_id"],
                                                         ascending=[False, True])
            .reset_index(drop=True))


def rates_table(s: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return s["rates"].sort_values(["symbol", "effective_from"]).reset_index(drop=True)


def tables(s: dict[str, pd.DataFrame], score: pd.DataFrame | None = None
           ) -> dict[str, pd.DataFrame]:
    lines = s["lines"]
    out = {
        "Summary": summary(s),
        "Desk by day": desk_daily(s),
        "Disputed calls": disputed(s),
        "Calls": s["calls"].sort_values(["date", "account_id"], ascending=[False, True])
        .reset_index(drop=True),
        "Breaks by category": recon_report.by_category(s),
        "Open breaks": recon_report.open_items(s),
        "All breaks": s["breaks"].drop(columns=["last_seen_on"]),
        "Lines (last date)": lines[lines.date == lines.date.max()].drop(columns="line_ref")
        .reset_index(drop=True),
        "Margin rates": rates_table(s),
    }
    if score is not None:
        out["Engine check"] = score
    return out


def notes(s: dict[str, pd.DataFrame], sim_run: dict, generated: datetime) -> pd.DataFrame:
    run = s["run"].iloc[0]
    rows = [
        ("SIMULATED", "Positions come from the simulated trades. The clearing broker's "
         "statements are synthetic, with errors injected on purpose. Settlement prices are "
         "real. Initial margin rates are this project's estimate, not the exchange's."),
        ("Run", f"Simulation run {sim_run['run_id']}, seed {sim_run['seed']}. Statement "
         f"dates {run.first_date} to {run.last_date} ({run.days} dates), clearing broker "
         f"{run.clearer}."),
        ("Generated (UTC)", generated.isoformat(timespec="seconds")),
        ("Variation margin", "Each day's mark-to-market on an account's futures, settled in "
         "cash: positions held overnight times the change in settlement price, plus the "
         "day's trades times settlement less trade price. Positive is paid to the account. "
         "It adds up to the desk's futures P&L in the risk workbook."),
        ("Initial margin", f"Open contracts at the close times a rate per contract: the "
         f"{rt.LEVEL:.0%} largest absolute two-session price move over the last "
         f"{rt.WINDOW} sessions, at the latest price, rounded up to ${rt.ROUND_TO:,.0f}. "
         "Reviewed on the first session of each month. The exchange's actual rates are not "
         "in the free sources used here; real rates also give credit for offsetting "
         "positions, which this leaves out."),
        ("Call", "Change in initial margin less variation margin, paid the next morning. "
         "Positive: the account pays the clearing broker."),
        ("Settlement prices", "The stored front-month closes, the same marks as the risk "
         "workbook. The desk only holds the front contract."),
        ("Cutoff", "Each statement date is reconciled with the statements as received by "
         "06:00 UTC the next day. A wrong line stays a break until its correction arrives."),
        ("Clearing broker's call", "Worked out from its own lines as received by the "
         "cutoff: its initial margin less its previous statement's, less its variation "
         f"margin. Calls more than ${DISPUTE:.2f} apart are disputed."),
        ("Matching", "A statement line is identified by its date, account and contract, "
         "which both sides know. Settlement price and position must match exactly, cash "
         "to the cent."),
        *CATEGORY_NOTES,
        ("Engine check", "Simulation only: the breaks reported against those the injected "
         "errors must cause, matched on category, line, open day and resolve day."),
    ]
    return pd.DataFrame(rows, columns=["item", "detail"])


def number_format(column: str) -> str | None:
    if column in USD:
        return "#,##0.00"
    if column == "settle_price":
        return "#,##0.0000"
    if column == "move_99":
        return "0.0%"
    if column in ("price", "difference"):   # a difference can be in USD or a price
        return "#,##0.00##"
    if column in ("median_days_to_resolve",):
        return "0.0"
    return None


def _shade(frame: pd.DataFrame) -> np.ndarray | None:
    if "difference" in frame.columns and "fcm_call" in frame.columns:
        return (frame.difference.abs() > DISPUTE).to_numpy()
    if "status" in frame.columns:
        return frame.status.eq("OPEN").to_numpy()
    return None


def to_excel(sheets: dict[str, pd.DataFrame], notes_frame: pd.DataFrame,
             path: Path | BinaryIO) -> Path | BinaryIO:
    """Write the workbook. Disputed calls and open breaks are shaded."""
    return workbook.write(sheets, notes_frame, path, LABELS, number_format, shade=_shade)


def _short(value: float) -> str:
    """Two to four decimals, as the workbook shows them."""
    if pd.isna(value):
        return "-"
    text = f"{value:,.4f}"
    return text[:-2] + text[-2:].rstrip("0")


def for_terminal(frame: pd.DataFrame) -> str:
    out = frame.copy()
    for column in out.columns:
        fmt = number_format(str(column))
        if column in USD:
            out[column] = out[column].map(lambda v: "-" if pd.isna(v) else f"{v:,.2f}")
        elif fmt == "#,##0.00##":
            out[column] = out[column].map(_short)
        elif fmt == "0.0%":
            out[column] = out[column].map(lambda v: "-" if pd.isna(v) else f"{v:.1%}")
        elif fmt == "0.0" or (pd.api.types.is_float_dtype(out[column]) and not fmt):
            out[column] = out[column].map(lambda v: "-" if pd.isna(v) else f"{v:,.1f}"
                                          if v != int(v) else f"{v:,.0f}")
        elif fmt:
            out[column] = out[column].map(lambda v: "-" if pd.isna(v) else f"{v:,.4f}")
        elif not pd.api.types.is_numeric_dtype(out[column]) or out[column].isna().all():
            out[column] = out[column].astype(object).where(out[column].notna(), "")
    return out.rename(columns=lambda c: LABELS.get(c, c)).to_string(index=False)
