"""Simulated trading desk: synthetic orders filled against real intraday prices.

What is simulated: the orders, their sizes and timing, which accounts they are allocated
to, and the operations events after execution. What is real: every price. An order
arrives during the US day session at the open of a stored hourly bar, and each fill is
priced inside the high-low range of a stored hourly bar at or after arrival.

The run is deterministic for a given seed and stored data. It replaces any earlier
simulated data. Events later than the clock (the end of the latest stored bar) are not
recorded, so recent trades are still working, unconfirmed or unsettled, as on a real desk.
The brokers' and custodian's records of the same trades, with injected errors, are built
at the end of the run (statements.py).
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass
from datetime import datetime, time

import numpy as np
import pandas as pd

from .. import db, queries
from ..config import Catalog, Instrument
from ..margin import statement as fcm_statement
from ..risk import pretrade
from ..risk.limits import Limits
from ..risk.limits import load as load_limits
from . import contracts, statements
from .lifecycle import Allocation, Ledger, Order

ACCOUNTS = [
    ("ACC-ELS", "Energy long/short fund", "Discretionary energy"),
    ("ACC-MAC", "Global macro fund", "Macro"),
    ("ACC-IDX", "Commodity index sleeve", "Index replication"),
]
TRADERS = ["TRD-01", "TRD-02", "TRD-03"]
BROKERS = ["BRK-A", "BRK-B", "BRK-C"]
# Day session in which orders arrive and work: (time zone, open, close).
SESSIONS = {
    "future": ("America/Chicago", time(8, 0), time(13, 30)),
    "etf": ("America/New_York", time(9, 30), time(16, 0)),
}
LOT = {"future": 1, "etf": 100}          # contracts / shares per lot
LOTS = {"future": (1, 40), "etf": (5, 300)}
SETTLE_HOUR_UTC = 15                     # DVP settlement time on the settlement date
# Deleted in this order on each run; reconciliation results go with the trades they cover.
SIMULATED_TABLES = ["margin_breaks", "margin_calls", "margin_lines", "margin_runs",
                    "fcm_injections", "fcm_records",
                    "risk_stress_path", "risk_stress_symbols", "risk_stress",
                    "risk_positions", "risk_daily", "risk_alerts", "risk_runs",
                    "recon_daily", "recon_trades", "recon_breaks", "recon_runs",
                    "cpty_injections", "cpty_records", "order_injections",
                    "lifecycle_events", "allocations", "executions", "orders", "accounts",
                    "sim_runs"]


@dataclass(frozen=True)
class Params:
    seed: int = 7
    sessions: int = 126                  # about six months
    orders_per_session: float = 5.0
    limit_share: float = 0.3             # share of orders with a limit price
    limit_offset_max: float = 0.005      # how far from arrival a limit may sit
    late_confirm_rate: float = 0.05      # confirmed the next settlement day
    missing_confirm_rate: float = 0.01   # never confirmed by the broker
    settle_fail_rate: float = 0.03       # DVP settlement fails, then settles late
    # Counterparty records (statements.py)
    broker_error_rate: float = 0.03      # confirmations with a wrong field, before the
                                         # broker's quality multiplier
    no_reference_rate: float = 0.02      # confirmations that omit the desk's reference
    duplicate_rate: float = 0.005        # confirmations sent twice
    unknown_trade_rate: float = 0.02     # per broker and session: another client's trade
    custodian_error_rate: float = 0.03   # settlement records with an error
    # Clearing broker's margin statements (margin/statement.py)
    fcm_error_rate: float = 0.03         # statement lines with an error
    fcm_unknown_rate: float = 0.03       # per statement: a position that is not the desk's
    fcm_rate_lag_rate: float = 0.5       # per margin review: one future keeps its old rate
    # Orders entered wrong on purpose, to exercise the pre-trade checks: per session.
    bad_order_rate: float = 0.05


@dataclass(frozen=True)
class Bar:
    start: pd.Timestamp
    end: pd.Timestamp
    open: float
    high: float
    low: float
    close: float = float("nan")
    volume: float = float("nan")


def stamp(ts: pd.Timestamp) -> str:
    return db.stamp(ts.to_pydatetime())


def session_bars(hourly: pd.DataFrame, inst: Instrument) -> dict[pd.Timestamp, list[Bar]]:
    """Traded hourly bars inside the day session, keyed by local trade date."""
    tz, open_, close = SESSIONS[inst.asset_class]
    if hourly.empty:
        return {}
    starts = pd.to_datetime(hourly.index, utc=True)
    local = starts.tz_convert(tz)
    keep = ((local.time >= open_) & (local.time < close) & (hourly.volume.fillna(0) > 0)
            & hourly[["open", "high", "low"]].notna().all(axis=1)).to_numpy()
    # A bar ends at the next bar's start: on short sessions the source's bars can be
    # half-hourly or offset by 30 minutes.
    next_start = pd.Series(starts, index=starts).shift(-1).to_numpy()
    out: dict[pd.Timestamp, list[Bar]] = {}
    for start, nxt, loc, row in zip(starts[keep], next_start[keep], local[keep],
                                    hourly[keep].itertuples(), strict=True):
        day = pd.Timestamp(loc.date())
        close_utc = pd.Timestamp(datetime.combine(loc.date(), close), tz=tz).tz_convert("UTC")
        end = min(start + pd.Timedelta(hours=1), close_utc)
        if not pd.isna(nxt):
            end = min(end, pd.Timestamp(nxt))
        out.setdefault(day, []).append(Bar(start, end, row.open, row.high, row.low,
                                           row.close, row.volume))
    return out


def tick_price(value: float, low: float, high: float, tick: float) -> float:
    """`value` on the tick grid, kept inside [low, high] where the grid allows."""
    lo, hi = np.ceil(low / tick - 1e-9) * tick, np.floor(high / tick + 1e-9) * tick
    price = round(value / tick) * tick
    if lo <= hi:
        price = min(max(price, lo), hi)
    return round(price, 10)


def split_lots(total: int, weights: np.ndarray) -> list[int]:
    """Integer lots in proportion to `weights` that sum exactly to `total`."""
    raw = total * weights / weights.sum()
    lots = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - lots))[: total - lots.sum()]:
        lots[i] += 1
    return lots.tolist()


def _clock(hourly: dict[str, pd.DataFrame]) -> pd.Timestamp:
    ends = [pd.to_datetime(h.index, utc=True).max() + pd.Timedelta(hours=1)
            for h in hourly.values() if not h.empty]
    if not ends:
        raise ValueError("no hourly bars stored: run `cplat refresh` first")
    return max(ends)


def simulate(conn: sqlite3.Connection, catalog: Catalog, params: Params = Params(),
             clock: pd.Timestamp | None = None,
             limits: Limits | None = None) -> dict[str, int]:
    """Replace the simulated desk with a fresh deterministic run. Returns row counts."""
    rng = np.random.default_rng(params.seed)
    bad_rng = np.random.default_rng([params.seed, 3])   # bad orders: their own stream
    limits = limits or load_limits()
    insts = {i.symbol: i for i in catalog.instruments}
    hourly = {s: queries.hourly_bars(conn, s) for s in insts}
    clock = clock or _clock(hourly)
    bars = {s: session_bars(hourly[s], insts[s]) for s in insts}
    sessions = {s: queries.daily_bars(conn, s).index for s in insts}
    blocked = {s: set(contracts.blocked_sessions(i, sessions[s])) for s, i in insts.items()}

    # Completed sessions only: the session in progress has no daily bar yet.
    completed = {d for s in insts for d in bars[s]
                 if d in sessions[s] and d <= clock.tz_localize(None).normalize()}
    days = sorted(completed)[-params.sessions:]
    if not days:
        raise ValueError("no intraday bars in the day session to simulate against")

    with conn:
        for table in SIMULATED_TABLES:
            conn.execute(f"DELETE FROM {table}")
        run_id = conn.execute(
            "INSERT INTO sim_runs (created_at, seed, first_date, last_date, clock_utc, params) "
            "VALUES (?,?,?,?,?,?)",
            (db.stamp(db.utcnow()), params.seed, days[0].date().isoformat(),
             days[-1].date().isoformat(), stamp(clock), json.dumps(asdict(params))),
        ).lastrowid
        conn.executemany("INSERT INTO accounts (account_id, name, strategy) VALUES (?,?,?)",
                         ACCOUNTS)
        ledger = Ledger(conn)
        for day in days:
            eligible = [s for s in insts if day in bars[s] and day in sessions[s]
                        and day not in blocked[s]]
            count = rng.poisson(params.orders_per_session) if eligible else 0
            for seq in range(count):
                inst = insts[eligible[rng.integers(len(eligible))]]
                _one_order(ledger, rng, params, run_id, inst, day, seq, bars[inst.symbol][day],
                           sessions[inst.symbol], clock, limits)
            if eligible and bad_rng.random() < params.bad_order_rate:
                inst = insts[eligible[bad_rng.integers(len(eligible))]]
                _bad_order(ledger, bad_rng, run_id, inst, day, count, bars[inst.symbol][day],
                           sessions[inst.symbol], clock, limits)
        statements.generate(conn, params, clock)
        if conn.execute("SELECT 1 FROM allocations JOIN orders USING (order_id) "
                        "WHERE contract IS NOT NULL LIMIT 1").fetchone():
            fcm_statement.generate(conn, catalog, params, clock)
    counts = {t: conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
              for t in ["orders", "executions", "allocations", "lifecycle_events",
                        "cpty_records", "cpty_injections", "order_injections",
                        "fcm_records", "fcm_injections"]}
    return {"run_id": run_id, **counts}


def _one_order(ledger: Ledger, rng: np.random.Generator, p: Params, run_id: int,
               inst: Instrument, day: pd.Timestamp, seq: int, day_bars: list[Bar],
               sessions: pd.DatetimeIndex, clock: pd.Timestamp, limits: Limits) -> None:
    kind = inst.asset_class
    first = int(rng.integers(len(day_bars)))
    arrival_bar = day_bars[first]
    arrival = arrival_bar.start + pd.Timedelta(seconds=int(rng.integers(0, 120)))
    if arrival > clock:
        return
    side = "BUY" if rng.random() < 0.5 else "SELL"
    lots = int(rng.integers(LOTS[kind][0], LOTS[kind][1] + 1))
    limit = None
    if rng.random() < p.limit_share:
        offset = arrival_bar.open * rng.uniform(0, p.limit_offset_max)
        raw = arrival_bar.open - offset if side == "BUY" else arrival_bar.open + offset
        limit = round(round(raw / inst.tick) * inst.tick, 10)
    contract = (contracts.front_contract(inst, day, sessions)[0]
                if inst.expiry_rule else None)
    order_id = f"ORD-{day:%Y%m%d}-{seq + 1:03d}"
    broker = BROKERS[rng.integers(len(BROKERS))]
    order = Order(
        order_id, run_id, inst.symbol, contract, side, lots * LOT[kind],
        "LIMIT" if limit is not None else "MARKET", limit,
        TRADERS[rng.integers(len(TRADERS))], broker,
        day.date().isoformat(), stamp(arrival), arrival_bar.open,
    )
    failed = pretrade.hard_checks(inst.symbol, order.quantity, limit, arrival_bar.open,
                                  inst.multiplier, limits)
    if failed:
        ledger.reject(order, "; ".join(f["detail"] for f in failed))
        return
    ledger.new_order(order)

    # Work the order over the next few bars of the session.
    working = day_bars[first: first + int(rng.integers(1, 5))]
    child_lots = split_lots(lots, rng.dirichlet(np.ones(len(working))))
    last_fill = arrival
    for k, (bar, n) in enumerate(zip(working, child_lots, strict=True)):
        if n == 0:
            continue
        low, high = bar.low, bar.high
        if limit is not None:
            low, high = (low, min(high, limit)) if side == "BUY" else (max(low, limit), high)
            if low > high:
                continue  # the limit was not reachable in this bar
        start = max(bar.start, last_fill)
        at = start + (bar.end - start) * rng.uniform(0.05, 0.95)
        if at > clock:
            break
        price = tick_price(rng.uniform(low, high), low, high, inst.tick)
        ledger.fill(order_id, f"{order_id}-E{k + 1}", stamp(at.floor("s")), n * LOT[kind],
                    price)
        last_fill = at.floor("s")

    filled_lots = round(ledger.filled[order_id] / LOT[kind])
    session_end = day_bars[-1].end
    if filled_lots < lots:
        if session_end > clock:
            return  # still working at the clock
        ledger.cancel_rest(order_id, stamp(session_end), "done for day")
        if filled_lots == 0:
            return
    done = last_fill if filled_lots == lots else session_end
    _allocate_and_settle(ledger, rng, p, inst, order_id, side, broker, day, filled_lots,
                         done, clock)


def _bad_order(ledger: Ledger, rng: np.random.Generator, run_id: int, inst: Instrument,
               day: pd.Timestamp, seq: int, day_bars: list[Bar], sessions: pd.DatetimeIndex,
               clock: pd.Timestamp, limits: Limits) -> None:
    """An order entered wrong, as a hard pre-trade check must catch it: a size far past the
    order limit (extra digits), or a limit price with a slipped decimal point."""
    kind = inst.asset_class
    bar = day_bars[int(rng.integers(len(day_bars)))]
    arrival = bar.start + pd.Timedelta(seconds=int(rng.integers(0, 120)))
    if arrival > clock:
        return
    side = "BUY" if rng.random() < 0.5 else "SELL"
    lots = int(rng.integers(LOTS[kind][0], LOTS[kind][1] + 1))
    if rng.random() < 0.5:
        error = "SIZE"
        lot = LOT[kind]
        quantity = float(np.ceil(limits.max_order[inst.symbol] * rng.uniform(1.5, 10) / lot)
                         * lot)
        limit = None
        detail = f"size {quantity:,.0f} entered; order limit {limits.max_order[inst.symbol]:,.0f}"
    else:
        error = "PRICE"
        quantity = float(lots * LOT[kind])
        slip = 10.0 if rng.random() < 0.5 else 0.1
        limit = round(round(bar.open * slip / inst.tick) * inst.tick, 10)
        detail = f"limit {limit:g} entered for a price near {bar.open:g}"
    contract = (contracts.front_contract(inst, day, sessions)[0]
                if inst.expiry_rule else None)
    order = Order(f"ORD-{day:%Y%m%d}-{seq + 1:03d}", run_id, inst.symbol, contract, side,
                  quantity, "LIMIT" if limit is not None else "MARKET", limit,
                  TRADERS[rng.integers(len(TRADERS))], BROKERS[rng.integers(len(BROKERS))],
                  day.date().isoformat(), stamp(arrival), bar.open)
    failed = pretrade.hard_checks(inst.symbol, quantity, limit, bar.open, inst.multiplier,
                                  limits)
    if not failed:
        raise AssertionError(f"bad order {order.order_id} passed the hard checks")
    ledger.reject(order, "; ".join(f["detail"] for f in failed))
    ledger.conn.execute("INSERT INTO order_injections (order_id, error, detail) "
                        "VALUES (?,?,?)", (order.order_id, error, detail))


def _allocate_and_settle(ledger: Ledger, rng: np.random.Generator, p: Params,
                         inst: Instrument, order_id: str, side: str, broker: str,
                         day: pd.Timestamp, filled_lots: int, done: pd.Timestamp,
                         clock: pd.Timestamp) -> None:
    kind = inst.asset_class
    alloc_at = done + pd.Timedelta(minutes=int(rng.integers(5, 31)))
    if alloc_at > clock:
        return
    accounts = rng.choice(len(ACCOUNTS), size=int(rng.integers(1, 4)), replace=False)
    lots = split_lots(filled_lots, rng.dirichlet(np.ones(len(accounts))))
    price = round(ledger.average_price(order_id), 6)
    method = "DVP" if kind == "etf" else "CLEARED"
    settle = (contracts.securities_settle_date(day) if kind == "etf"
              else contracts.add_settlement_days(day, 1))  # variation margin T+1
    allocs = []
    for k, (a, n) in enumerate(zip(accounts, lots, strict=True)):
        if n == 0:
            continue
        alloc = Allocation(f"{order_id}-A{k + 1}", order_id, ACCOUNTS[a][0], n * LOT[kind],
                           price, day.date().isoformat(), settle.date().isoformat(), method)
        ledger.allocate(alloc, stamp(alloc_at))
        allocs.append(alloc)
    ledger.check_fully_allocated(order_id)

    settle_at = pd.Timestamp(settle, tz="UTC") + pd.Timedelta(hours=SETTLE_HOUR_UTC)
    for alloc in allocs:
        draw = rng.random()
        if draw < p.missing_confirm_rate:
            continue  # the broker never confirms: an exception for reconciliation
        if draw < p.missing_confirm_rate + p.late_confirm_rate:
            # Next settlement day, before that day's settlement cutoff.
            next_day = contracts.add_settlement_days(day, 1)
            confirm_at = (pd.Timestamp(next_day, tz="UTC") + pd.Timedelta(hours=12)
                          + pd.Timedelta(minutes=int(rng.integers(0, 150))))
        else:
            confirm_at = alloc_at + pd.Timedelta(minutes=int(rng.integers(10, 121)))
        if confirm_at > clock:
            continue
        ledger.confirm(alloc.alloc_id, stamp(confirm_at),
                       f"{broker}-{int(rng.integers(10**6, 10**7))}")

        if alloc.method == "CLEARED":
            cleared_at = confirm_at + pd.Timedelta(minutes=int(rng.integers(1, 11)))
            if cleared_at <= clock:
                ledger.settle(alloc.alloc_id, stamp(cleared_at))
            continue
        if settle_at > clock or confirm_at > settle_at:
            continue  # not yet due, or confirmed too late to settle on time
        if rng.random() < p.settle_fail_rate:
            reason = ("counterparty did not deliver securities" if side == "BUY"
                      else "counterparty did not pay")
            ledger.fail(alloc.alloc_id, stamp(settle_at), reason)
            late = contracts.add_settlement_days(settle, int(rng.integers(1, 4)))
            late_at = pd.Timestamp(late, tz="UTC") + pd.Timedelta(hours=SETTLE_HOUR_UTC)
            if late_at <= clock:
                ledger.settle(alloc.alloc_id, stamp(late_at))
        else:
            ledger.settle(alloc.alloc_id, stamp(settle_at))
