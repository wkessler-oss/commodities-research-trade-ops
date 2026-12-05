"""Run the reconciliation for every day of the simulated desk and store the results.

Each recon day D is run as of a cutoff of 06:00 UTC the next morning, after the
overnight files have arrived. It takes every trade allocated by the cutoff and the
counterparty records as they stood at the cutoff. Broker confirmations cover every
trade; the custodian report covers ETF trades, which settle delivery versus payment.

Recon days are US settlement days plus any other day the desk traded. The last one is
the latest day whose cutoff has passed by the simulation's clock.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import db
from ..trading import blotter, contracts, statements
from . import engine

CUTOFF = pd.Timedelta(hours=30)  # 06:00 UTC the next calendar day
RECON_TABLES = ["recon_daily", "recon_trades", "recon_breaks", "recon_runs"]


def cutoff(day: pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(day, tz="UTC") + CUTOFF


def stamp(ts: pd.Timestamp) -> str:
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def recon_days(trade_dates: pd.Series, clock: pd.Timestamp) -> list[pd.Timestamp]:
    first = pd.Timestamp(trade_dates.min())
    days = set(contracts.settlement_days(first, clock.tz_localize(None).normalize()))
    days |= set(pd.to_datetime(trade_dates.unique()))
    return sorted(d for d in days if cutoff(d) <= clock)


def desk_trades(conn: sqlite3.Connection) -> pd.DataFrame:
    trades = statements.desk_allocations(conn)
    trades["instrument"] = trades.contract.fillna(trades.symbol)
    trades["amount"] = (trades.quantity * trades.price * trades.multiplier).round(2)
    return trades


def desk_view(trades: pd.DataFrame, source: str, at: pd.Timestamp) -> pd.DataFrame:
    """The desk's side as of `at`: allocated trades, with settlement status then."""
    when = stamp(at)
    view = trades[trades.allocated_utc <= when]
    if source == "CUSTODIAN":
        view = view[view.method == "DVP"].assign(counterparty=statements.CUSTODIAN)
    else:
        view = view.assign(counterparty=view.broker)
    settled = view.settled_utc.notna() & (view.settled_utc <= when)
    failed = view.failed_utc.notna() & (view.failed_utc <= when)
    status = np.select([settled, failed], ["SETTLED", "FAILED"], "PENDING")
    return view.assign(settle_status=status)


@dataclass
class Result:
    recon_run_id: int
    days: list[pd.Timestamp]
    daily_breaks: pd.DataFrame   # one row per break per recon day
    breaks: pd.DataFrame         # episodes, with break_id
    trades: pd.DataFrame         # each trade's first reconciliation per source
    daily: pd.DataFrame          # counts per recon day and source


def reconcile_all(conn: sqlite3.Connection) -> Result:
    """Reconcile every recon day against both sources and store the results."""
    info = blotter.run_info(conn)
    if info is None:
        raise ValueError("no simulated trades: run `cplat simulate` first")
    clock = pd.Timestamp(info["clock_utc"])
    trades = desk_trades(conn)
    days = recon_days(trades.trade_date, clock) if len(trades) else []
    if not days:
        raise ValueError("no recon day has reached its cutoff yet")

    rows, seen = [], []
    for source, spec in engine.SPECS.items():
        records = statements.load(conn, source)
        for day in days:
            at = cutoff(day)
            desk = desk_view(trades, source, at)
            found = engine.reconcile(desk, statements.as_received(records, stamp(at)), spec)
            rows.append(found.breaks.assign(recon_date=day))
            if source == "CUSTODIAN":
                rows.append(engine.settlement_exceptions(desk, day).assign(recon_date=day))
            seen.append(desk[["alloc_id", "counterparty", "trade_date"]]
                        .assign(source=source, recon_date=day))
    daily_breaks = pd.concat([r for r in rows if len(r)], ignore_index=True)
    seen = pd.concat(seen, ignore_index=True)

    episodes = engine.episodes(daily_breaks, days)
    episodes.insert(0, "break_id", [f"BRK{i + 1:05d}" for i in range(len(episodes))])
    per_trade = _trades(seen, daily_breaks)
    daily = _daily(seen, per_trade, daily_breaks, episodes, days)

    with conn:
        for table in RECON_TABLES:
            conn.execute(f"DELETE FROM {table}")
        run_id = conn.execute(
            "INSERT INTO recon_runs (sim_run_id, created_at, first_date, last_date, days) "
            "VALUES (?,?,?,?,?)", (info["run_id"], db.stamp(db.utcnow()), _iso(days[0]),
                                   _iso(days[-1]), len(days))).lastrowid
        _store(conn, "recon_breaks", episodes.assign(recon_run_id=run_id))
        _store(conn, "recon_trades", per_trade.assign(recon_run_id=run_id))
        _store(conn, "recon_daily", daily.assign(recon_run_id=run_id))
    return Result(run_id, days, daily_breaks, episodes, per_trade, daily)


def _iso(day) -> str | None:
    return None if pd.isna(day) else pd.Timestamp(day).date().isoformat()


def _store(conn: sqlite3.Connection, table: str, frame: pd.DataFrame) -> None:
    out = frame.copy()
    for column in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[column]):
            out[column] = out[column].map(_iso)
    out = out.astype(object).where(out.notna(), None)
    columns = ", ".join(out.columns)
    conn.executemany(f"INSERT INTO {table} ({columns}) VALUES ({','.join('?' * out.shape[1])})",
                     out.itertuples(index=False, name=None))


def _trades(seen: pd.DataFrame, daily_breaks: pd.DataFrame) -> pd.DataFrame:
    """Each trade's first recon day per source, and whether it broke then or ever."""
    first = seen.sort_values("recon_date").drop_duplicates(["source", "alloc_id"])
    broke = daily_breaks[(daily_breaks.kind == "break") & daily_breaks.alloc_id.notna()]
    on_first = broke.merge(first[["source", "alloc_id", "recon_date"]],
                           on=["source", "alloc_id", "recon_date"])
    keys_first = set(zip(on_first.source, on_first.alloc_id, strict=True))
    keys_ever = set(zip(broke.source, broke.alloc_id, strict=True))
    pairs = list(zip(first.source, first.alloc_id, strict=True))
    return pd.DataFrame({
        "source": first.source.to_numpy(), "alloc_id": first.alloc_id.to_numpy(),
        "counterparty": first.counterparty.to_numpy(),
        "trade_date": first.trade_date.to_numpy(), "first_recon": first.recon_date.to_numpy(),
        "clean_first_time": [int(k not in keys_first) for k in pairs],
        "ever_broken": [int(k in keys_ever) for k in pairs],
    }).sort_values(["source", "alloc_id"]).reset_index(drop=True)


def _daily(seen, per_trade, daily_breaks, episodes, days) -> pd.DataFrame:
    index = pd.MultiIndex.from_product([days, list(engine.SPECS)],
                                       names=["recon_date", "source"])

    def count(frame, by):
        return frame.groupby(by).size().reindex(index, fill_value=0).to_numpy()

    new = per_trade.rename(columns={"first_recon": "recon_date"})
    kind = daily_breaks.kind
    return pd.DataFrame({
        "trades": count(seen, ["recon_date", "source"]),
        "new_trades": count(new, ["recon_date", "source"]),
        "new_with_break": count(new[new.clean_first_time == 0], ["recon_date", "source"]),
        "open_breaks": count(daily_breaks[kind == "break"], ["recon_date", "source"]),
        "open_exceptions": count(daily_breaks[kind == "exception"], ["recon_date", "source"]),
        "opened": count(episodes.rename(columns={"opened_on": "recon_date"}),
                        ["recon_date", "source"]),
        "resolved": count(episodes.dropna(subset=["resolved_on"])
                          .rename(columns={"resolved_on": "recon_date"}),
                          ["recon_date", "source"]),
    }, index=index).reset_index()


def stored(conn: sqlite3.Connection) -> dict[str, pd.DataFrame] | None:
    """The latest stored results, or None if reconciliation has not been run."""
    run = pd.read_sql("SELECT * FROM recon_runs ORDER BY recon_run_id DESC LIMIT 1", conn)
    if run.empty:
        return None
    out = {"run": run}
    for name in ("breaks", "trades", "daily"):
        out[name] = pd.read_sql(f"SELECT * FROM recon_{name}", conn).drop(
            columns=["recon_run_id", "simulated"])
    return out
