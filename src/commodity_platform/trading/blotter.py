"""Read views of the simulated desk: the trade blotter, orders and lifecycle status."""

from __future__ import annotations

import sqlite3

import pandas as pd

BLOTTER_SQL = """
SELECT a.alloc_id, a.order_id, a.trade_date, a.settle_date, a.account_id, o.symbol,
       o.contract, o.side, a.quantity, a.price, i.multiplier, i.unit,
       a.quantity * a.price * i.multiplier AS notional,
       CASE o.side WHEN 'BUY' THEN 1 ELSE -1 END * a.quantity AS signed_quantity,
       o.broker, o.trader, a.method, a.status, a.broker_ref, a.confirmed_utc, a.settled_utc,
       a.simulated
FROM allocations a
JOIN orders o USING (order_id)
JOIN instruments i ON i.symbol = o.symbol
ORDER BY a.trade_date, a.alloc_id
"""

ORDERS_SQL = """
SELECT o.order_id, o.trade_date, o.symbol, o.contract, o.side, o.order_type, o.quantity,
       o.limit_price, o.arrival_utc, o.arrival_price, o.broker, o.trader, o.status,
       coalesce(sum(e.quantity), 0) AS filled,
       sum(e.quantity * e.price) / sum(e.quantity) AS avg_price,
       count(e.exec_id) AS fills, min(e.exec_utc) AS first_fill_utc,
       max(e.exec_utc) AS last_fill_utc, o.simulated
FROM orders o LEFT JOIN executions e USING (order_id)
GROUP BY o.order_id
ORDER BY o.trade_date, o.order_id
"""


def trades(conn: sqlite3.Connection) -> pd.DataFrame:
    """Allocation-level trades: what each account bought or sold, and where it stands."""
    return pd.read_sql(BLOTTER_SQL, conn)


def orders(conn: sqlite3.Connection) -> pd.DataFrame:
    """Block orders with their fills: filled quantity, average price, fill count."""
    frame = pd.read_sql(ORDERS_SQL, conn)
    frame["fill_rate"] = frame.filled / frame.quantity
    return frame


def executions(conn: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql(
        "SELECT e.*, o.symbol, o.side FROM executions e JOIN orders o USING (order_id) "
        "ORDER BY e.exec_utc", conn)


def events(conn: sqlite3.Connection, entity_id: str | None = None) -> pd.DataFrame:
    sql = "SELECT entity, entity_id, state, at_utc, detail FROM lifecycle_events"
    params: tuple = ()
    if entity_id:
        sql += " WHERE entity_id = ? OR entity_id LIKE ?"
        params = (entity_id, f"{entity_id}-A%")
    return pd.read_sql(sql + " ORDER BY event_id", conn, params=params)


def by_instrument(orders: pd.DataFrame) -> pd.DataFrame:
    """Orders per instrument. Fill rate is by quantity, over the orders that were sent: a
    rejected order never reached a broker."""
    sent = orders[orders.status != "REJECTED"]
    fill = (sent.groupby("symbol").filled.sum() / sent.groupby("symbol").quantity.sum())
    return orders.groupby("symbol").agg(
        orders=("order_id", "size"),
        limit_orders=("order_type", lambda t: int((t == "LIMIT").sum())),
        cancelled=("status", lambda s: int((s == "CANCELLED").sum())),
        rejected=("status", lambda s: int((s == "REJECTED").sum())),
    ).assign(fill_rate=fill).reset_index()


def status_summary(conn: sqlite3.Connection) -> pd.DataFrame:
    """How many orders and allocations are in each state."""
    return pd.read_sql(
        "SELECT 'order' AS entity, status, count(*) AS n FROM orders GROUP BY status "
        "UNION ALL SELECT 'allocation', status, count(*) FROM allocations GROUP BY status "
        "ORDER BY entity DESC, n DESC", conn)


def run_info(conn: sqlite3.Connection) -> dict | None:
    row = conn.execute("SELECT run_id, created_at, seed, first_date, last_date, clock_utc "
                       "FROM sim_runs ORDER BY run_id DESC LIMIT 1").fetchone()
    if row is None:
        return None
    keys = ["run_id", "created_at", "seed", "first_date", "last_date", "clock_utc"]
    return dict(zip(keys, tuple(row), strict=True))
