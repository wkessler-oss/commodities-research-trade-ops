"""Work out the desk's margin, reconcile the clearing broker's statements, store both.

Each statement date D is reconciled as of 06:00 UTC the next morning, like the trade
reconciliation (recon/run.py): every desk line dated D or earlier against the statement
lines as they stood then. A line wrong on D stays a break until its correction arrives.

The calls are compared too. The clearing broker's call for an account on D is worked out
from its own lines as received by that cutoff: the change in its initial margin since the
previous statement, less its variation margin. A wrong or missing line shows up as a
difference in cash.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import db
from ..config import Catalog
from ..recon import engine
from ..recon.run import cutoff, stamp
from ..trading import blotter, statements
from . import ledger as lg
from . import statement as st

MARGIN_TABLES = ["margin_breaks", "margin_calls", "margin_lines", "margin_runs"]
FAR = "9999-12-31T00:00:00Z"
MATCH = [*engine.KEY, "opened_on", "resolved_on"]
CALL_COLUMNS = [*lg.ACCOUNT_COLUMNS, "fcm_call", "difference"]


@dataclass
class Result:
    margin_run_id: int
    ledger: lg.Ledger
    days: list[pd.Timestamp]       # recon days: statement dates whose cutoff has passed
    daily_breaks: pd.DataFrame
    breaks: pd.DataFrame           # episodes, with break_id
    calls: pd.DataFrame            # CALL_COLUMNS
    score: pd.DataFrame


def desk_view(lines: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    """The desk's lines dated `day` or earlier, in the engine's column names."""
    view = lines[lines.date <= day]
    return view.assign(alloc_id=view.line_ref, counterparty=lg.CLEARER,
                       instrument=view.contract,
                       trade_date=view.date.dt.date.astype(str))


def fcm_calls(received: pd.DataFrame, days: list[pd.Timestamp],
              accounts: list[str]) -> pd.DataFrame:
    """The clearing broker's call per account on the last of `days`, from its lines as
    received: its initial margin less its previous statement's, less variation margin."""
    lines = received.assign(date=pd.to_datetime(received.statement_date))
    lines = lines[lines.date.isin(days[-2:])]
    out = lg.accounts_from_lines(lines, pd.DatetimeIndex(days[-2:]), accounts)
    return out[out.date == days[-1]]


def reconcile(led: lg.Ledger, records: pd.DataFrame, clock: pd.Timestamp
              ) -> tuple[list[pd.Timestamp], pd.DataFrame, pd.DataFrame]:
    days = [d for d in led.days if cutoff(d) <= clock]
    if not days:
        raise ValueError("no statement date has reached its cutoff yet")
    accounts = sorted(set(led.accounts.account_id))
    rows, calls = [], []
    for i, day in enumerate(days):
        at = stamp(cutoff(day))
        received = statements.as_received(records, at)
        found = engine.reconcile(desk_view(led.lines, day), received, st.SPEC)
        rows.append(found.breaks.assign(recon_date=day))
        calls.append(fcm_calls(received, days[max(0, i - 1): i + 1], accounts))
    daily = pd.concat(rows, ignore_index=True)
    theirs = pd.concat(calls, ignore_index=True)[["date", "account_id", "call"]]
    mine = led.accounts[led.accounts.date.isin(days)]
    joined = mine.merge(theirs.rename(columns={"call": "fcm_call"}),
                        on=["date", "account_id"], how="left")
    joined["difference"] = (joined.fcm_call - joined.call).round(2)
    return days, daily, joined[CALL_COLUMNS]


def windows(conn: sqlite3.Connection) -> pd.DataFrame:
    """Each break a correct reconciliation must raise, from the injections alone, as a
    time window [start, end)."""
    inj = pd.read_sql("SELECT * FROM fcm_injections", conn)
    category = np.select(
        [inj.error.eq("MISSING"), inj.error.eq("UNKNOWN_POSITION")],
        [st.SPEC.missing, "NOT_ON_BLOTTER"],
        inj.field.map(st.CATEGORY).fillna("").to_numpy())
    return pd.DataFrame({
        "source": st.SOURCE, "category": category,
        "alloc_id": inj.line_ref,
        "ext_ref": inj.ext_ref.where(~inj.error.eq("MISSING")),
        "start": inj.injected_utc, "end": inj.corrected_utc.fillna(FAR)})


def score(conn: sqlite3.Connection, days: list[pd.Timestamp],
          breaks: pd.DataFrame) -> pd.DataFrame:
    """Per category: breaks expected from the injections, reported, found exactly (same
    line, same open and resolve dates), missed, and reported without cause."""
    w = windows(conn)
    rows = []
    for day in days:
        at = stamp(cutoff(day))
        rows.append(w[(w.start <= at) & (at < w.end)][engine.KEY].assign(recon_date=day))
    expected = engine.episodes(pd.concat(rows, ignore_index=True), days)

    def keyed(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame[MATCH].copy()
        for c in ("alloc_id", "ext_ref"):
            out[c] = out[c].fillna("")
        for c in ("opened_on", "resolved_on"):
            out[c] = pd.to_datetime(out[c]).astype("datetime64[ns]")
        return out

    both = keyed(expected).merge(keyed(breaks), how="outer", on=MATCH, indicator=True)
    both["expected"] = both._merge != "right_only"
    both["reported"] = both._merge != "left_only"
    both["found"] = both._merge == "both"
    both["missed"] = both._merge == "left_only"
    both["unexplained"] = both._merge == "right_only"
    columns = ["expected", "reported", "found", "missed", "unexplained"]
    if both.empty:
        return pd.DataFrame(columns=["category", *columns])
    return both.groupby("category")[columns].sum().reset_index()


def run(conn: sqlite3.Connection, catalog: Catalog) -> Result:
    info = blotter.run_info(conn)
    if info is None:
        raise ValueError("no simulated trades: run `cplat simulate` first")
    clock = pd.Timestamp(info["clock_utc"])
    led = lg.build(conn, catalog)
    days, daily, calls = reconcile(led, st.load(conn), clock)
    episodes = engine.episodes(daily, days)
    episodes.insert(0, "break_id", [f"MRG{i + 1:05d}" for i in range(len(episodes))])
    found = score(conn, days, episodes)
    lines = led.lines[led.lines.date <= days[-1]]
    with conn:
        for table in [*MARGIN_TABLES, "margin_rates"]:
            conn.execute(f"DELETE FROM {table}")
        run_id = conn.execute(
            "INSERT INTO margin_runs (sim_run_id, created_at, first_date, last_date, days, "
            "clearer) VALUES (?,?,?,?,?,?)",
            (info["run_id"], db.stamp(db.utcnow()), _iso(days[0]), _iso(days[-1]),
             len(days), lg.CLEARER)).lastrowid
        _store(conn, "margin_rates", led.rates)
        _store(conn, "margin_lines", lines.assign(margin_run_id=run_id))
        _store(conn, "margin_calls", calls.assign(margin_run_id=run_id))
        _store(conn, "margin_breaks", episodes.assign(margin_run_id=run_id))
    return Result(run_id, led, days, daily, episodes, calls, found)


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


def stored(conn: sqlite3.Connection) -> dict[str, pd.DataFrame] | None:
    """The latest stored margin run, or None if `cplat margin` has not run."""
    run_ = pd.read_sql("SELECT * FROM margin_runs ORDER BY margin_run_id DESC LIMIT 1", conn)
    if run_.empty:
        return None
    out = {"run": run_, "rates": pd.read_sql("SELECT * FROM margin_rates", conn)}
    for name in ("lines", "calls", "breaks"):
        out[name] = pd.read_sql(f"SELECT * FROM margin_{name}", conn).drop(
            columns=["margin_run_id", "simulated"])
    return out
