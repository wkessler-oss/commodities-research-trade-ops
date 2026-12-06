"""What the Trades and Breaks tabs show: the simulated desk and its reconciliation.

Plain DataFrames, no Streamlit, so it is testable. Everything here is read from the store
as `cplat simulate` and `cplat reconcile` left it, and all of it is simulated.
"""

from __future__ import annotations

import io
import sqlite3
from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from ..recon import check, report
from ..recon import run as recon_run
from ..trading import blotter

SOURCES = {"BROKER": "Broker", "CUSTODIAN": "Custodian"}
AWAITING = {"ALLOCATED"}                  # allocated, not yet confirmed by the broker
RECORD_COLUMNS = ["source", "counterparty", "ext_ref", "version", "received_utc",
                  "superseded_utc", "cancelled", "client_ref", "account_id", "symbol",
                  "contract", "side", "quantity", "price", "amount", "trade_date",
                  "settle_date", "settle_status"]


@dataclass
class Desk:
    """One cached read of the simulated desk, and its reconciliation if one has run."""

    run: dict
    trades: pd.DataFrame        # allocations: the blotter
    orders: pd.DataFrame
    status: pd.DataFrame        # orders and allocations by state
    events: pd.DataFrame        # the lifecycle audit trail
    recon: dict[str, pd.DataFrame] | None = None
    sheets: dict[str, pd.DataFrame] | None = None   # the workbook's tables
    records: pd.DataFrame | None = None             # counterparty records, every version


def has_tables(conn: sqlite3.Connection) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='sim_runs'"
                        ).fetchone() is not None


def load(conn: sqlite3.Connection) -> Desk | None:
    """The desk as stored, or None if nothing has been simulated."""
    if not has_tables(conn) or (info := blotter.run_info(conn)) is None:
        return None
    desk = Desk(info, blotter.trades(conn), blotter.orders(conn),
                blotter.status_summary(conn), blotter.events(conn))
    stored = recon_run.stored(conn)
    if stored is not None:
        days = sorted(set(stored["daily"].recon_date))
        score = check.score(conn, days, stored["breaks"])
        desk.recon = {**stored, "score": score}
        desk.sheets = report.tables(stored, score)
        desk.records = pd.read_sql(
            f"SELECT {', '.join(RECORD_COLUMNS)} FROM cpty_records ORDER BY record_id", conn)
    return desk


# --- trades ---------------------------------------------------------------------------


def headline(desk: Desk) -> dict[str, float]:
    t, o = desk.trades, desk.orders
    return {
        "orders": len(o),
        "fill_rate": o.filled.sum() / o.quantity.sum() if len(o) else float("nan"),
        "notional": t.notional.sum(),
        "awaiting_confirmation": int(t.status.isin(AWAITING).sum()),
        "failed_open": int((t.status == "FAILED").sum()),
    }


def weekly_notional(trades: pd.DataFrame, symbols: list[str]) -> pd.DataFrame:
    """Gross traded value per week (ending Friday) and instrument, in catalog order."""
    if trades.empty:
        return pd.DataFrame(columns=symbols)
    week = pd.to_datetime(trades.trade_date).dt.to_period("W-FRI").dt.end_time.dt.normalize()
    wide = trades.groupby([week.rename("week"), "symbol"]).notional.sum().unstack(fill_value=0)
    return wide.reindex(columns=[s for s in symbols if s in wide.columns])


def lifecycle_table(status: pd.DataFrame) -> pd.DataFrame:
    """Orders and allocations by state, in lifecycle order."""
    order = ["NEW", "PARTIALLY_FILLED", "FILLED", "CANCELLED", "ALLOCATED", "CONFIRMED",
             "FAILED", "SETTLED", "CLEARED"]
    out = status.assign(rank=status.status.map({s: i for i, s in enumerate(order)}))
    return (out.sort_values(["entity", "rank"], ascending=[False, True])
               .drop(columns="rank").reset_index(drop=True))


def by_instrument(orders: pd.DataFrame) -> pd.DataFrame:
    return orders.groupby("symbol").agg(
        orders=("order_id", "size"),
        limit_orders=("order_type", lambda t: int((t == "LIMIT").sum())),
        cancelled=("status", lambda s: int((s == "CANCELLED").sum())),
        fill_rate=("fill_rate", "mean"),
    ).reset_index()


def filter_trades(trades: pd.DataFrame, symbols: list[str], statuses: list[str],
                  accounts: list[str]) -> pd.DataFrame:
    keep = (trades.symbol.isin(symbols) & trades.status.isin(statuses)
            & trades.account_id.isin(accounts))
    return trades[keep].sort_values(["trade_date", "alloc_id"], ascending=False)


def order_of(alloc_id: str) -> str:
    return alloc_id.rsplit("-A", 1)[0]


def trail(desk: Desk, order_id: str) -> pd.DataFrame:
    """Every lifecycle event for an order and its allocations, in time order."""
    e = desk.events
    mine = e[(e.entity_id == order_id) | e.entity_id.str.startswith(f"{order_id}-A")]
    return mine.sort_values("at_utc", kind="stable").reset_index(drop=True)


# --- breaks ---------------------------------------------------------------------------


def label(category: str) -> str:
    """MISSING_AT_BROKER -> Missing at broker."""
    return category.replace("_", " ").capitalize()


def break_headline(desk: Desk) -> dict[str, float]:
    b, t = desk.recon["breaks"], desk.recon["trades"]
    is_open, brk = b.status == "OPEN", b.kind == "break"
    clean = t.groupby("source").clean_first_time.mean()
    return {
        "open_breaks": int((is_open & brk).sum()),
        "stale": int((is_open & brk & (b.age_days > report.STALE_AFTER)).sum()),
        "clean_broker": clean.get("BROKER", float("nan")),
        "clean_custodian": clean.get("CUSTODIAN", float("nan")),
        "open_exceptions": int((is_open & ~brk).sum()),
    }


def open_over_time(daily: pd.DataFrame) -> pd.DataFrame:
    """Open breaks per source and open exceptions, per recon day."""
    d = daily.assign(recon_date=pd.to_datetime(daily.recon_date))
    wide = d.pivot_table(index="recon_date", columns="source", values="open_breaks",
                         aggfunc="sum")
    wide = wide.rename(columns=lambda s: f"{SOURCES.get(s, s)} breaks")
    wide["Exceptions"] = d.groupby("recon_date").open_exceptions.sum()
    return wide.rename_axis(None, axis=1)


def category_counts(breaks: pd.DataFrame) -> pd.DataFrame:
    """Breaks raised per category and source, readable labels, biggest first."""
    b = breaks[breaks.kind == "break"]
    out = (b.groupby(["category", "source"]).size().rename("raised").reset_index()
           .assign(label=lambda f: f.category.map(label),
                   source=lambda f: f.source.map(SOURCES)))
    total = out.groupby("label").raised.transform("sum")
    return out.assign(total=total).sort_values(["total", "label"], ascending=[False, True])


def open_items(desk: Desk, sources: list[str]) -> pd.DataFrame:
    items = desk.sheets["Open items"]
    return items[items.source.isin(sources)].reset_index(drop=True)


def records_for(desk: Desk, row: pd.Series) -> pd.DataFrame:
    """The counterparty's records behind a break: its own record's versions, or for a
    missing record, any record quoting the trade (one that arrived later, say)."""
    r = desk.records
    mine = r.source == row.source
    hits = pd.Series(False, index=r.index)
    if isinstance(row.ext_ref, str):
        hits |= r.ext_ref == row.ext_ref
    if isinstance(row.alloc_id, str):
        hits |= r.client_ref == row.alloc_id
    found = r[mine & hits].drop(columns="source").dropna(axis=1, how="all")
    return found.reset_index(drop=True)


def workbook(desk: Desk, generated: datetime) -> bytes:
    """The same workbook `cplat reconcile` writes, as bytes for a download."""
    buffer = io.BytesIO()
    report.to_excel(desk.sheets, report.notes(desk.recon, generated), buffer)
    return buffer.getvalue()
