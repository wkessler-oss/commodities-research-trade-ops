"""Break rates, aging and open items, for the terminal and an Excel workbook."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

# Age in recon days (US settlement days, plus any other day the desk traded).
AGING = [(0, 1, "0-1 days"), (2, 3, "2-3 days"), (4, 5, "4-5 days"), (6, 10, "6-10 days"),
         (11, None, "over 10 days")]
STALE_AFTER = 5   # open items older than this are highlighted
LABELS = {
    "source": "Source", "counterparty": "Counterparty", "category": "Category",
    "kind": "Kind", "break_id": "Break", "alloc_id": "Desk trade", "ext_ref": "Their ref",
    "trade_date": "Trade date", "field": "Field", "desk_value": "Desk value",
    "cpty_value": "Their value", "difference": "Difference (theirs - desk)",
    "opened_on": "Opened", "last_seen_on": "Last seen", "resolved_on": "Resolved",
    "age_days": "Age (days)", "status": "Status", "trades": "Trades",
    "clean_first_time": "Clean on first recon", "trades_with_break": "Trades with a break",
    "breaks": "Breaks raised", "open_breaks": "Open breaks",
    "open_over_5": f"Open over {STALE_AFTER} days",
    "median_days_to_resolve": "Median days to resolve", "exceptions": "Exceptions raised",
    "open_exceptions": "Open exceptions", "raised": "Raised", "open": "Open",
    "resolved": "Resolved", "oldest_open": "Oldest open (days)",
    "missing": "Missing at counterparty", "data_breaks": "Field and record errors",
    "breaks_per_100": "Breaks per 100 trades", "total": "Total", "month": "Month",
    "new_trades": "New trades", "new_with_break": "Broke on first recon",
    "first_recon_break_rate": "First-recon break rate", "opened": "Opened",
    "avg_open_breaks": "Average open breaks", "recon_date": "Recon date",
    "expected": "Expected", "reported": "Reported", "found": "Found exactly",
    "missed": "Missed", "unexplained": "Reported without cause", "share": "Share",
    "first_recon": "First recon",
}
CATEGORY_NOTES = [
    ("MISSING_AT_BROKER / _CUSTODIAN", "The desk has the trade; the counterparty's file does "
     "not, as at the cutoff. Includes confirmations that arrive late."),
    ("NOT_ON_BLOTTER", "The counterparty has a trade the desk does not: an unknown reference, "
     "or a record without one that matches no open desk trade."),
    ("DUPLICATE", "A second record quoting a desk trade already matched."),
    ("ACCOUNT, INSTRUMENT, SIDE, QUANTITY, PRICE, AMOUNT, TRADE_DATE, SETTLE_DATE, STATUS",
     "Matched, but that field differs beyond tolerance."),
    ("SETTLEMENT_FAIL (exception)", "Both sides show a failed settlement not yet settled."),
    ("UNSETTLED_PAST_DUE (exception)", "Still pending after its settlement date."),
]


def bucket(age: pd.Series) -> pd.Series:
    labels = pd.Series("", index=age.index)
    for low, high, label in AGING:
        labels[(age >= low) & ((age <= high) if high is not None else True)] = label
    return labels


def _median_resolve(frame: pd.DataFrame) -> float:
    done = frame[frame.status == "RESOLVED"].age_days
    return float(done.median()) if len(done) else np.nan


def summary(s: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for source, trades in s["trades"].groupby("source"):
        b = s["breaks"][s["breaks"].source == source]
        brk, exc = b[b.kind == "break"], b[b.kind == "exception"]
        is_open = brk.status == "OPEN"
        rows.append({
            "source": source, "trades": len(trades),
            "clean_first_time": trades.clean_first_time.mean(),
            "trades_with_break": trades.ever_broken.mean(), "breaks": len(brk),
            "open_breaks": int(is_open.sum()),
            "open_over_5": int((is_open & (brk.age_days > STALE_AFTER)).sum()),
            "median_days_to_resolve": _median_resolve(brk), "exceptions": len(exc),
            "open_exceptions": int((exc.status == "OPEN").sum()),
        })
    return pd.DataFrame(rows)


def by_category(s: dict[str, pd.DataFrame]) -> pd.DataFrame:
    b = s["breaks"]
    if b.empty:
        return pd.DataFrame(columns=["source", "category", "kind", "raised", "open"])
    rows = []
    for (source, category, kind), g in b.groupby(["source", "category", "kind"]):
        open_ = g[g.status == "OPEN"]
        rows.append({"source": source, "category": category, "kind": kind,
                     "raised": len(g), "open": len(open_), "resolved": len(g) - len(open_),
                     "median_days_to_resolve": _median_resolve(g),
                     "oldest_open": open_.age_days.max() if len(open_) else np.nan})
    return (pd.DataFrame(rows).sort_values(["source", "kind", "raised"],
                                           ascending=[True, True, False])
              .reset_index(drop=True))


def by_counterparty(s: dict[str, pd.DataFrame]) -> pd.DataFrame:
    b = s["breaks"][s["breaks"].kind == "break"]
    missing = b.category.str.startswith("MISSING_AT_")
    rows = []
    for (source, cpty), trades in s["trades"].groupby(["source", "counterparty"]):
        mine = (b.source == source) & (b.counterparty == cpty)
        rows.append({
            "source": source, "counterparty": cpty, "trades": len(trades),
            "clean_first_time": trades.clean_first_time.mean(),
            "missing": int((mine & missing).sum()), "data_breaks": int((mine & ~missing).sum()),
            "breaks_per_100": 100 * mine.sum() / len(trades),
            "open": int((mine & (b.status == "OPEN")).sum()),
        })
    return pd.DataFrame(rows)


def aging(s: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Open breaks and exceptions by age bucket."""
    labels = [a[2] for a in AGING]
    open_ = s["breaks"][s["breaks"].status == "OPEN"]
    if open_.empty:
        return pd.DataFrame(columns=["source", "category", "kind", *labels, "total"])
    table = (open_.assign(bucket=bucket(open_.age_days))
             .pivot_table(index=["source", "category", "kind"], columns="bucket",
                          values="break_id", aggfunc="count", fill_value=0)
             .reindex(columns=labels, fill_value=0))
    table["total"] = table.sum(axis=1)
    return table.reset_index().rename_axis(columns=None)


def time_to_resolve(s: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Resolved breaks and exceptions by how long they stayed open."""
    labels = [a[2] for a in AGING]
    done = s["breaks"][s["breaks"].status == "RESOLVED"]
    if done.empty:
        return pd.DataFrame(columns=["source", "kind", *labels, "total"])
    table = (done.assign(bucket=bucket(done.age_days))
             .pivot_table(index=["source", "kind"], columns="bucket", values="break_id",
                          aggfunc="count", fill_value=0)
             .reindex(columns=labels, fill_value=0))
    table["total"] = table.sum(axis=1)
    return table.reset_index().rename_axis(columns=None)


def monthly(s: dict[str, pd.DataFrame]) -> pd.DataFrame:
    d = s["daily"].assign(month=lambda f: f.recon_date.str[:7])
    out = d.groupby(["month", "source"]).agg(
        new_trades=("new_trades", "sum"), new_with_break=("new_with_break", "sum"),
        opened=("opened", "sum"), resolved=("resolved", "sum"),
        avg_open_breaks=("open_breaks", "mean")).reset_index()
    out.insert(4, "first_recon_break_rate", out.new_with_break / out.new_trades.where(
        out.new_trades > 0))
    return out


ITEM_COLUMNS = ["break_id", "source", "counterparty", "category", "kind", "alloc_id",
                "ext_ref", "trade_date", "field", "desk_value", "cpty_value", "difference",
                "opened_on", "age_days"]


def open_items(s: dict[str, pd.DataFrame]) -> pd.DataFrame:
    b = s["breaks"]
    return (b[b.status == "OPEN"].sort_values(["age_days", "break_id"],
                                              ascending=[False, True])[ITEM_COLUMNS]
            .reset_index(drop=True))


def tables(s: dict[str, pd.DataFrame], score: pd.DataFrame | None = None
           ) -> dict[str, pd.DataFrame]:
    out = {
        "Summary": summary(s), "By category": by_category(s),
        "By counterparty": by_counterparty(s), "Aging (open)": aging(s),
        "Time to resolve": time_to_resolve(s), "Monthly": monthly(s),
        "Open items": open_items(s),
        "All breaks": s["breaks"].drop(columns=["last_seen_on"]),
        "Daily": s["daily"],
    }
    if score is not None:
        out["Engine check"] = score
    return out


def notes(s: dict[str, pd.DataFrame], generated: datetime) -> pd.DataFrame:
    run = s["run"].iloc[0]
    rows = [
        ("SIMULATED", "Trades, broker confirmations and custodian records are synthetic, "
         "with errors injected on purpose. Prices come from real market data."),
        ("Recon days", f"{run.first_date} to {run.last_date} ({run.days} days)"),
        ("Generated (UTC)", generated.isoformat(timespec="seconds")),
        ("Cutoff", "Each recon day uses the files as received by 06:00 UTC the next day."),
        ("Sources", "Broker confirmations for every trade. The custodian's settlement "
         "report for ETF trades, which settle delivery versus payment."),
        ("Matching", "On the desk's reference first, then records without one on "
         "counterparty, account, instrument, side, trade date and quantity."),
        ("Tolerances", "Price 0.0001 (brokers confirm average prices to 4 decimals); "
         "cash amount 0.01; quantity exact; text fields exact."),
        ("Break vs exception", "A break is a disagreement with the counterparty. An "
         "exception is a problem both sides agree on that still needs action."),
        ("Age", "Recon days from the day a break opened to the day it was resolved, or to "
         "the last recon day if open. 0 means opened on the last recon day."),
        ("Break rate", "Clean on first recon: share of trades with no break on the first day "
         "they were reconciled. Trades with a break: share with a break on any day."),
        *CATEGORY_NOTES,
    ]
    rows.append(("Engine check", "Simulation only: the engine's breaks against those the "
                 "injected errors and lifecycle events must cause, matched on category, "
                 "trade, open day and resolve day."))
    return pd.DataFrame(rows, columns=["item", "detail"])


def _format_for(column: str) -> str | None:
    if column in ("clean_first_time", "trades_with_break", "first_recon_break_rate", "share"):
        return "0.0%"
    if column == "difference":
        return "#,##0.0000"
    if column in ("median_days_to_resolve", "avg_open_breaks", "breaks_per_100"):
        return "0.0"
    if column == "oldest_open":
        return "0"
    return None


HEADER = PatternFill("solid", fgColor="E2E8F0")
STALE = PatternFill("solid", fgColor="FDE2E1")


def to_excel(sheets: dict[str, pd.DataFrame], notes_frame: pd.DataFrame,
             path: Path | BinaryIO) -> Path | BinaryIO:
    """Write the workbook to a file, or to a buffer (for a download)."""
    if isinstance(path, Path):
        path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        notes_frame.rename(columns=str.title).to_excel(writer, sheet_name="Notes", index=False)
        sheet = writer.sheets["Notes"]
        sheet.column_dimensions["A"].width = 34
        sheet.column_dimensions["B"].width = 110
        for row in sheet.iter_rows(min_row=2):
            row[1].alignment = Alignment(wrap_text=True, vertical="top")
            row[0].alignment = Alignment(vertical="top")
        sheet["A2"].font = sheet["B2"].font = Font(bold=True, color="B42318")
        _header(sheet)
        for name, frame in sheets.items():
            out = frame.rename(columns=lambda c: LABELS.get(c, c))
            out.to_excel(writer, sheet_name=name, index=False)
            _format(writer.sheets[name], frame)
    return path


def _header(sheet) -> None:
    for cell in sheet[1]:
        cell.font, cell.fill = Font(bold=True), HEADER
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    sheet.freeze_panes = "A2"


def _format(sheet, frame: pd.DataFrame) -> None:
    _header(sheet)
    if len(frame):
        sheet.auto_filter.ref = sheet.dimensions
    for i, column in enumerate(frame.columns, start=1):
        letter = get_column_letter(i)
        # Room for the longest value, and for the header on at most two lines.
        label = len(LABELS.get(column, column))
        values = frame[column].astype(str).str.len().head(500).tolist()
        longest = max([label if label <= 16 else (label + 1) // 2, *values])
        sheet.column_dimensions[letter].width = max(9, min(40, round(longest * 1.1) + 2))
        number_format = _format_for(column)
        if number_format:
            for cell in sheet[letter][1:]:
                cell.number_format = number_format
    if "age_days" in frame.columns:  # highlight stale open items
        is_open = frame.status.eq("OPEN") if "status" in frame.columns else True
        stale = (is_open & (frame.age_days > STALE_AFTER)).to_numpy()
        for row_number in np.flatnonzero(stale) + 2:
            for cell in sheet[int(row_number)]:
                cell.fill = STALE


def for_terminal(frame: pd.DataFrame) -> str:
    out = frame.copy()
    for column in out.columns:
        fmt = _format_for(column)
        if fmt == "0.0%":
            out[column] = out[column].map(lambda v: "-" if pd.isna(v) else f"{v:.1%}")
        elif fmt in ("0.0", "0"):
            digits = 1 if fmt == "0.0" else 0
            out[column] = out[column].map(lambda v, d=digits: "-" if pd.isna(v) else f"{v:.{d}f}")
        elif fmt:
            out[column] = out[column].map(lambda v: "" if pd.isna(v) else f"{v:,.4f}")
        elif not pd.api.types.is_numeric_dtype(out[column]) or out[column].isna().all():
            out[column] = out[column].astype(object).where(out[column].notna(), "")
    return out.rename(columns=lambda c: LABELS.get(c, c)).to_string(index=False)

