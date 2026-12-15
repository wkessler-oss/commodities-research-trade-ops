"""Run the risk checks over the simulated desk and store the alert log.

Pre-trade: every order is replayed in arrival order. Hard checks must reject exactly the
orders the simulator rejected; soft checks warn using only what was known at arrival:
the desk's fills before it, and volume from earlier sessions.

End of day: positions, P&L and VaR from book.py and var.py, checked against the desk
limits. Every check that fires is one alert row.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import db, prices, queries
from ..config import Catalog
from ..execution.tca import adv
from ..trading import blotter
from . import book as bk
from . import pretrade, stress, var
from .limits import Limits
from .limits import load as load_limits

RISK_TABLES = ["risk_stress_path", "risk_stress_symbols", "risk_stress", "risk_positions",
               "risk_daily", "risk_alerts", "risk_runs"]
EOD_HOUR = "T22:00:00Z"          # end-of-day checks run after the US close
ALERT_COLUMNS = ["stage", "at_utc", "date", "check_name", "scope", "entity", "value",
                 "limit_value", "utilization", "action", "detail"]


@dataclass
class Result:
    risk_run_id: int
    alerts: pd.DataFrame
    daily: pd.DataFrame
    positions: pd.DataFrame
    replay_mismatches: list[str]     # orders whose rejection the replay disagrees with
    stressed: stress.Result | None = None


def _alert(stage: str, at: str, scope: str, entity: str, found: dict) -> dict:
    return {"stage": stage, "at_utc": at, "date": at[:10], "check_name": found["check"],
            "scope": scope, "entity": entity, "value": found["value"],
            "limit_value": found["limit"],
            "utilization": found["value"] / found["limit"] if found["limit"] else np.nan,
            "action": found["action"], "detail": found["detail"]}


def pre_trade(conn: sqlite3.Connection, catalog: Catalog, book: bk.Book,
              limits: Limits) -> tuple[list[dict], list[str]]:
    insts = {i.symbol: i for i in catalog.instruments}
    daily = {s: queries.daily_bars(conn, s) for s in insts}
    expiry = book.trades.drop_duplicates("key").set_index("key").expiry
    orders = blotter.orders(conn).sort_values(["arrival_utc", "order_id"])
    fills = blotter.executions(conn).merge(
        blotter.orders(conn)[["order_id", "contract"]], on="order_id")
    fills["signed"] = np.where(fills.side == "BUY", 1, -1) * fills.quantity
    fills["key"] = fills.contract.fillna(fills.symbol)
    fills["expiry"] = fills.key.map(expiry)
    alerts, mismatches = [], []
    for o in orders.itertuples():
        inst = insts[o.symbol]
        limit_price = None if pd.isna(o.limit_price) else o.limit_price
        failed = pretrade.hard_checks(o.symbol, o.quantity, limit_price, o.arrival_price,
                                      inst.multiplier, limits)
        if bool(failed) != (o.status == "REJECTED"):
            mismatches.append(o.order_id)
        if failed:
            alerts += [_alert("PRE_TRADE", o.arrival_utc, "order", o.order_id, f)
                       for f in failed]
            continue
        day = pd.Timestamp(o.trade_date)
        # The desk's net position from fills before arrival, in contracts still trading.
        mine = fills[(fills.symbol == o.symbol) & (fills.exec_utc < o.arrival_utc)
                     & (fills.expiry.isna() | (fills.expiry >= day))]
        sign = 1 if o.side == "BUY" else -1
        found = pretrade.soft_checks(o.symbol, sign * o.quantity, float(mine.signed.sum()),
                                     adv(daily[o.symbol], day), limits)
        alerts += [_alert("PRE_TRADE", o.arrival_utc, "order", o.order_id, f) for f in found]
    return alerts, mismatches


def end_of_day(book: bk.Book, daily: pd.DataFrame, limits: Limits) -> list[dict]:
    alerts = []
    net = (book.positions.groupby(["date", "symbol"]).quantity.sum().unstack()
           .reindex(book.days).fillna(0.0))
    gross_by = (book.positions.assign(g=book.positions.market_value.abs())
                .groupby(["date", "symbol"]).g.sum().unstack().reindex(book.days).fillna(0.0))

    def level(value: float, limit: float) -> str | None:
        if value > limit:
            return "BREACH"
        return "WARN" if value >= limits.warn_at * limit else None

    for day, row in daily.iterrows():
        at = day.date().isoformat() + EOD_HOUR
        checks = [
            ("VAR_99", "desk", "DESK", row.var_99, limits.var_99,
             f"1-day 99% VaR ${row.var_99:,.0f} against ${limits.var_99:,.0f}"),
            ("GROSS_EXPOSURE", "desk", "DESK", row.gross_value, limits.gross,
             f"gross ${row.gross_value:,.0f} against ${limits.gross:,.0f}"),
            ("DAILY_LOSS", "desk", "DESK", max(0.0, -row.pnl), limits.daily_loss,
             f"P&L ${row.pnl:,.0f} against a loss limit of ${limits.daily_loss:,.0f}"),
        ]
        for symbol, limit in limits.net_position.items():
            q = net.at[day, symbol] if symbol in net.columns else 0.0
            checks.append(("NET_POSITION", "instrument", symbol, abs(q), limit,
                           f"desk net {q:+,.0f} against {limit:,.0f}"))
        gross = gross_by.loc[day]
        if gross.sum() >= limits.concentration_min_gross:
            share = gross.max() / gross.sum()
            checks.append(("CONCENTRATION", "instrument", gross.idxmax(), share,
                           limits.concentration,
                           f"{gross.idxmax()} is {share:.0%} of gross exposure"))
        for name, scope, entity, value, limit, detail in checks:
            action = level(value, limit)
            if action:
                alerts.append(_alert("END_OF_DAY", at, scope, entity, {
                    "check": name, "value": value, "limit": limit, "action": action,
                    "detail": detail}))
    return alerts


def daily_risk(conn: sqlite3.Connection, catalog: Catalog, book: bk.Book) -> pd.DataFrame:
    out = bk.desk_daily(book)
    returns = prices.returns_frame(conn, catalog)
    measures = [var.var_es(var.scenarios(bk.exposures(book, day), returns, day))
                for day in book.days]
    out["var_99"] = [m[0] for m in measures]
    out["es_975"] = [m[1] for m in measures]
    return out


def run(conn: sqlite3.Connection, catalog: Catalog, limits: Limits | None = None,
        scenarios: stress.Scenarios | None = None) -> Result:
    info = blotter.run_info(conn)
    if info is None:
        raise ValueError("no simulated trades: run `cplat simulate` first")
    limits = limits or load_limits()
    book = bk.build(conn, catalog)
    daily = daily_risk(conn, catalog, book)
    pre, mismatches = pre_trade(conn, catalog, book, limits)
    alerts = pd.DataFrame(pre + end_of_day(book, daily, limits), columns=ALERT_COLUMNS)
    scenarios = scenarios or stress.load(catalog=catalog)
    inputs = stress.inputs(conn, catalog, scenarios)
    stressed = stress.run(book.positions, inputs)
    alerts = alerts.sort_values(["at_utc", "stage", "check_name", "entity"],
                                kind="stable").reset_index(drop=True)
    positions = book.positions.assign(date=book.positions.date.dt.date.astype(str))
    with conn:
        for table in RISK_TABLES:
            conn.execute(f"DELETE FROM {table}")
        run_id = conn.execute(
            "INSERT INTO risk_runs (sim_run_id, created_at, limits, stress) VALUES (?,?,?,?)",
            (info["run_id"], db.stamp(db.utcnow()), json.dumps(limits.as_dict()),
             stress.to_json(scenarios))).lastrowid
        _store(conn, "risk_alerts", alerts.assign(risk_run_id=run_id))
        _store(conn, "risk_daily", daily.reset_index().assign(
            date=lambda f: f.date.dt.date.astype(str), risk_run_id=run_id))
        _store(conn, "risk_positions", positions.assign(risk_run_id=run_id))
        _store(conn, "risk_stress", _dated(stressed.summary, "date", "worst_on")
               .assign(risk_run_id=run_id))
        _store(conn, "risk_stress_symbols", _dated(stressed.by_symbol, "date")
               .assign(risk_run_id=run_id))
        _store(conn, "risk_stress_path", _dated(stressed.path, "day")
               .assign(risk_run_id=run_id))
        conn.execute("DELETE FROM stress_moves")
        _store(conn, "stress_moves", stress.scenario_moves(inputs)
               .rename(columns={"end": "end_move"}))
    return Result(run_id, alerts, daily, book.positions, mismatches, stressed)


def _dated(frame: pd.DataFrame, *columns: str) -> pd.DataFrame:
    out = frame.copy()
    for c in columns:
        out[c] = pd.to_datetime(out[c]).dt.date.astype(str).where(out[c].notna(), None)
    return out


def _store(conn: sqlite3.Connection, table: str, frame: pd.DataFrame) -> None:
    out = frame.astype(object).where(frame.notna(), None)
    columns = ", ".join(out.columns)
    conn.executemany(f"INSERT INTO {table} ({columns}) VALUES ({','.join('?' * out.shape[1])})",
                     out.itertuples(index=False, name=None))


def stored(conn: sqlite3.Connection) -> dict[str, pd.DataFrame] | None:
    run = pd.read_sql("SELECT * FROM risk_runs ORDER BY risk_run_id DESC LIMIT 1", conn)
    if run.empty:
        return None
    out = {"run": run}
    for name in ("alerts", "daily", "positions", "stress", "stress_symbols", "stress_path"):
        out[name] = pd.read_sql(f"SELECT * FROM risk_{name}", conn).drop(
            columns=["risk_run_id", "simulated"])
    out["stress_moves"] = pd.read_sql("SELECT * FROM stress_moves", conn)
    return out
