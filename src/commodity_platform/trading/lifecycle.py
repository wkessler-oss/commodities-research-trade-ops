"""Trade lifecycle: the allowed states, and a ledger that enforces them.

Order:       NEW -> PARTIALLY_FILLED -> FILLED, or -> CANCELLED (unfilled rest, done for day)
             REJECTED                     (failed a hard pre-trade check; never sent)
Allocation:  ALLOCATED -> CONFIRMED -> SETTLED                    (ETFs, delivery vs payment)
                                    -> FAILED -> SETTLED          (late settlement)
                                    -> CLEARED                    (futures, at the clearing house)

Every change goes through `Ledger`, which rejects an illegal move, a fill beyond the order
size, an allocation that does not add up to the fills, or a time earlier than the
previous event. Each accepted change is written to `lifecycle_events`.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

ORDER_MOVES = {
    None: {"NEW", "REJECTED"},
    "NEW": {"PARTIALLY_FILLED", "FILLED", "CANCELLED"},
    "PARTIALLY_FILLED": {"PARTIALLY_FILLED", "FILLED", "CANCELLED"},
    "FILLED": set(),
    "CANCELLED": set(),
    "REJECTED": set(),
}
ALLOCATION_MOVES = {
    None: {"ALLOCATED"},
    "ALLOCATED": {"CONFIRMED"},
    "CONFIRMED": {"SETTLED", "FAILED", "CLEARED"},
    "FAILED": {"SETTLED"},
    "SETTLED": set(),
    "CLEARED": set(),
}
# Final state for each settlement method.
FINAL = {"DVP": "SETTLED", "CLEARED": "CLEARED"}
QTY_TOLERANCE = 1e-9


class LifecycleError(ValueError):
    """A change the lifecycle does not allow."""


@dataclass(frozen=True)
class Order:
    order_id: str
    run_id: int
    symbol: str
    contract: str | None
    side: str
    quantity: float
    order_type: str
    limit_price: float | None
    trader: str
    broker: str
    trade_date: str
    arrival_utc: str
    arrival_price: float


@dataclass(frozen=True)
class Allocation:
    alloc_id: str
    order_id: str
    account_id: str
    quantity: float
    price: float
    trade_date: str
    settle_date: str
    method: str


class Ledger:
    """Applies lifecycle changes to the store. Use inside one transaction."""

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        self.state: dict[tuple[str, str], str | None] = {}
        self.last_at: dict[tuple[str, str], str] = {}
        self.order_qty: dict[str, float] = {}
        self.filled: dict[str, float] = {}
        self.notional: dict[str, float] = {}
        self.allocated: dict[str, float] = {}
        self.method: dict[str, str] = {}

    def _move(self, entity: str, entity_id: str, state: str, at: str,
              detail: str | None = None) -> None:
        key = (entity, entity_id)
        current = self.state.get(key)
        moves = ORDER_MOVES if entity == "order" else ALLOCATION_MOVES
        if state not in moves[current]:
            raise LifecycleError(f"{entity} {entity_id}: {current} -> {state} not allowed")
        if key in self.last_at and at < self.last_at[key]:
            raise LifecycleError(f"{entity} {entity_id}: {state} at {at} is before "
                                 f"{self.last_at[key]}")
        self.state[key], self.last_at[key] = state, at
        table, id_col = ("orders", "order_id") if entity == "order" else ("allocations",
                                                                         "alloc_id")
        self.conn.execute(f"UPDATE {table} SET status = ? WHERE {id_col} = ?",
                          (state, entity_id))
        self.conn.execute(
            "INSERT INTO lifecycle_events (entity, entity_id, state, at_utc, detail) "
            "VALUES (?,?,?,?,?)", (entity, entity_id, state, at, detail))

    def _insert(self, o: Order, status: str) -> None:
        if (o.order_type == "LIMIT") != (o.limit_price is not None):
            raise LifecycleError(f"order {o.order_id}: limit price must match order type")
        self.conn.execute(
            "INSERT INTO orders (order_id, run_id, symbol, contract, side, quantity, "
            "order_type, limit_price, trader, broker, trade_date, arrival_utc, "
            "arrival_price, status) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (o.order_id, o.run_id, o.symbol, o.contract, o.side, o.quantity, o.order_type,
             o.limit_price, o.trader, o.broker, o.trade_date, o.arrival_utc,
             o.arrival_price, status))

    def new_order(self, o: Order) -> None:
        self._insert(o, "NEW")
        self.order_qty[o.order_id] = o.quantity
        self.filled[o.order_id] = self.notional[o.order_id] = 0.0
        self._move("order", o.order_id, "NEW", o.arrival_utc)

    def reject(self, o: Order, reason: str) -> None:
        """An order that failed a hard pre-trade check: recorded, never sent."""
        self._insert(o, "REJECTED")
        self._move("order", o.order_id, "REJECTED", o.arrival_utc, reason)

    def fill(self, order_id: str, exec_id: str, at: str, quantity: float,
             price: float) -> None:
        filled = self.filled[order_id] + quantity
        if quantity <= 0 or filled > self.order_qty[order_id] + QTY_TOLERANCE:
            raise LifecycleError(f"order {order_id}: fill of {quantity} exceeds the order")
        self.conn.execute(
            "INSERT INTO executions (exec_id, order_id, exec_utc, quantity, price) "
            "VALUES (?,?,?,?,?)", (exec_id, order_id, at, quantity, price))
        self.filled[order_id] = filled
        self.notional[order_id] += quantity * price
        done = abs(filled - self.order_qty[order_id]) <= QTY_TOLERANCE
        self._move("order", order_id, "FILLED" if done else "PARTIALLY_FILLED", at,
                   f"{quantity:g} @ {price:g}")

    def cancel_rest(self, order_id: str, at: str, reason: str) -> None:
        rest = self.order_qty[order_id] - self.filled[order_id]
        self._move("order", order_id, "CANCELLED", at, f"{rest:g} unfilled: {reason}")

    def average_price(self, order_id: str) -> float:
        return self.notional[order_id] / self.filled[order_id]

    def allocate(self, a: Allocation, at: str) -> None:
        if self.state[("order", a.order_id)] not in {"FILLED", "CANCELLED"}:
            raise LifecycleError(f"order {a.order_id}: allocate only once it is done")
        total = self.allocated.get(a.order_id, 0.0) + a.quantity
        if a.quantity <= 0 or total > self.filled[a.order_id] + QTY_TOLERANCE:
            raise LifecycleError(f"order {a.order_id}: allocations exceed the fills")
        self.conn.execute(
            "INSERT INTO allocations (alloc_id, order_id, account_id, quantity, price, "
            "trade_date, settle_date, method, status) VALUES (?,?,?,?,?,?,?,?,'ALLOCATED')",
            (a.alloc_id, a.order_id, a.account_id, a.quantity, a.price, a.trade_date,
             a.settle_date, a.method))
        self.allocated[a.order_id] = total
        self.method[a.alloc_id] = a.method
        self._move("allocation", a.alloc_id, "ALLOCATED", at, a.account_id)

    def check_fully_allocated(self, order_id: str) -> None:
        if abs(self.allocated.get(order_id, 0.0) - self.filled[order_id]) > QTY_TOLERANCE:
            raise LifecycleError(f"order {order_id}: allocated "
                                 f"{self.allocated.get(order_id, 0.0):g} of "
                                 f"{self.filled[order_id]:g} filled")

    def confirm(self, alloc_id: str, at: str, broker_ref: str) -> None:
        self._move("allocation", alloc_id, "CONFIRMED", at, broker_ref)
        self.conn.execute("UPDATE allocations SET broker_ref = ?, confirmed_utc = ? "
                          "WHERE alloc_id = ?", (broker_ref, at, alloc_id))

    def fail(self, alloc_id: str, at: str, reason: str) -> None:
        if self.method[alloc_id] != "DVP":
            raise LifecycleError(f"allocation {alloc_id}: only DVP settlement can fail")
        self._move("allocation", alloc_id, "FAILED", at, reason)

    def settle(self, alloc_id: str, at: str) -> None:
        state = FINAL[self.method[alloc_id]]
        self._move("allocation", alloc_id, state, at)
        self.conn.execute("UPDATE allocations SET settled_utc = ? WHERE alloc_id = ?",
                          (at, alloc_id))
