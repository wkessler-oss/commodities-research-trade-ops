"""Simulated counterparty records: each broker's trade confirmations and the custodian's
settlement report, with errors injected on purpose.

Built from the simulated blotter after each run, so they are simulated too.

- **Broker confirmations.** One record per allocation the broker confirmed, arriving when
  the ledger shows the confirmation. Prices are the average price to 4 decimals.
- **Custodian settlement report.** One record per ETF allocation instructed for delivery
  versus payment, arriving minutes after allocation. Its status follows the ledger:
  PENDING, then FAILED or SETTLED.

Each record is kept as versions: a correction, a status change or a cancellation arrives
as a new version and supersedes the last. `as_received` gives the file as it stood at any
moment. Every injected error is also written to `cpty_injections` with when it was
corrected, so the reconciliation engine can be scored against the truth.
"""

from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd

from . import contracts

CUSTODIAN = "CUS-A"
# Error-rate multiplier per broker: one careful, one average, one careless.
BROKER_QUALITY = {"BRK-A": 1.0, "BRK-B": 0.5, "BRK-C": 2.5}
BROKER_ERRORS = {"PRICE": 0.3, "QUANTITY": 0.2, "TRADE_DATE": 0.15, "SETTLE_DATE": 0.15,
                 "ACCOUNT": 0.1, "SIDE": 0.1}
CUSTODIAN_ERRORS = {"MISSING": 0.3, "AMOUNT": 0.25, "QUANTITY": 0.2, "SETTLE_DATE": 0.15,
                    "STATUS": 0.1}
ERROR_FIELD = {"PRICE": "price", "QUANTITY": "quantity", "TRADE_DATE": "trade_date",
               "SETTLE_DATE": "settle_date", "ACCOUNT": "account_id", "SIDE": "side",
               "AMOUNT": "amount", "STATUS": "settle_status"}
# Settlement days a counterparty takes to correct an error, cancel a record or send a
# missing one: mostly a day or two, sometimes weeks.
FIX_DAYS = [1, 1, 1, 1, 2, 2, 2, 3, 3, 4, 5, 6, 8, 10, 15]
RECORD_FIELDS = ["client_ref", "account_id", "symbol", "contract", "side", "quantity",
                 "price", "amount", "trade_date", "settle_date", "settle_status", "cancelled"]
DESK_SQL = """
SELECT a.alloc_id, a.account_id, a.quantity, a.price, a.trade_date, a.settle_date,
       a.method, a.broker_ref, a.confirmed_utc, o.broker, o.symbol, o.contract, o.side,
       i.tick, i.multiplier,
       (SELECT min(at_utc) FROM lifecycle_events e WHERE e.entity = 'allocation'
          AND e.entity_id = a.alloc_id AND e.state = 'ALLOCATED') AS allocated_utc,
       (SELECT min(at_utc) FROM lifecycle_events e WHERE e.entity = 'allocation'
          AND e.entity_id = a.alloc_id AND e.state = 'FAILED') AS failed_utc,
       (SELECT min(at_utc) FROM lifecycle_events e WHERE e.entity = 'allocation'
          AND e.entity_id = a.alloc_id AND e.state = 'SETTLED') AS settled_utc
FROM allocations a JOIN orders o USING (order_id) JOIN instruments i ON i.symbol = o.symbol
ORDER BY a.alloc_id
"""


def desk_allocations(conn: sqlite3.Connection) -> pd.DataFrame:
    """Every allocation with its order details and lifecycle times."""
    return pd.read_sql(DESK_SQL, conn)


def _ts(value: str | None) -> pd.Timestamp | None:
    return pd.Timestamp(value).tz_convert("UTC") if isinstance(value, str) else None


def _stamp(ts: pd.Timestamp) -> str:
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def _later(rng: np.random.Generator, at: pd.Timestamp, days: int | None = None) -> pd.Timestamp:
    """A working-hours time some settlement days after `at`."""
    n = days if days is not None else int(rng.choice(FIX_DAYS))
    day = contracts.add_settlement_days(at.tz_localize(None).normalize(), n)
    return (pd.Timestamp(day, tz="UTC") + pd.Timedelta(hours=13)
            + pd.Timedelta(minutes=int(rng.integers(0, 240))))


def _versions(source: str, counterparty: str, ext_ref: str, base: dict,
              received: pd.Timestamp, changes: list[tuple[pd.Timestamp, dict]],
              clock: pd.Timestamp, fields: list[str] = RECORD_FIELDS) -> list[tuple]:
    """Rows for one record: a first version, then one per change, up to the clock.
    Changes due before the record arrives are already in its first version."""
    if received > clock:
        return []
    state = dict(base)
    changes = sorted(changes, key=lambda c: c[0])
    for at, change in changes:
        if at <= received:
            state.update(change)
    stamps, states = [received], [dict(state)]
    for at, change in changes:
        if received < at <= clock:
            state.update(change)
            stamps.append(at)
            states.append(dict(state))
    rows = []
    for v, (at, s) in enumerate(zip(stamps, states, strict=True)):
        superseded = _stamp(stamps[v + 1]) if v + 1 < len(stamps) else None
        rows.append((source, counterparty, ext_ref, v + 1, _stamp(at), superseded,
                     *[s[f] for f in fields]))
    return rows


def _wrong(rng: np.random.Generator, error: str, row, true: dict, lot: int):
    """A plausible wrong value for one field."""
    if error == "PRICE":
        ticks = int(rng.integers(1, 6)) * (1 if rng.random() < 0.5 else -1)
        return round(true["price"] + ticks * row.tick, 4)
    if error == "AMOUNT":
        ticks = int(rng.integers(1, 4)) * (1 if rng.random() < 0.5 else -1)
        return round(true["amount"] + ticks * row.tick * true["quantity"] * row.multiplier, 2)
    if error == "QUANTITY":
        change = lot * int(rng.integers(1, 4))
        return true["quantity"] + change if rng.random() < 0.5 or true["quantity"] <= change \
            else true["quantity"] - change
    if error in ("TRADE_DATE", "SETTLE_DATE"):
        field = ERROR_FIELD[error]
        return contracts.add_settlement_days(pd.Timestamp(true[field]), 1).date().isoformat()
    if error == "ACCOUNT":
        others = sorted({"ACC-ELS", "ACC-MAC", "ACC-IDX"} - {true["account_id"]})
        return others[int(rng.integers(len(others)))]
    if error == "SIDE":
        return "SELL" if true["side"] == "BUY" else "BUY"
    raise ValueError(error)


def _pick(rng: np.random.Generator, weights: dict[str, float],
          exclude: set[str] = frozenset()) -> str:
    names = [k for k in weights if k not in exclude]
    p = np.array([weights[k] for k in names])
    return names[int(rng.choice(len(names), p=p / p.sum()))]


def generate(conn: sqlite3.Connection, params, clock: pd.Timestamp) -> dict[str, int]:
    """Write broker and custodian records and their injected errors for the current run."""
    rng = np.random.default_rng([params.seed, 2])  # independent of the desk's draws
    desk = desk_allocations(conn)
    records: list[tuple] = []
    injections: list[tuple] = []

    def inject(source, counterparty, ext_ref, alloc_id, error, field, desk_value,
               injected_value, injected_at, corrected_at):
        corrected = _stamp(corrected_at) if corrected_at is not None and \
            corrected_at <= clock else None
        injections.append((source, counterparty, ext_ref, alloc_id, error, field,
                           None if desk_value is None else str(desk_value),
                           None if injected_value is None else str(injected_value),
                           _stamp(injected_at), corrected))

    # Broker confirmations.
    for row in desk[desk.confirmed_utc.notna()].itertuples():
        lot = 100 if row.method == "DVP" else 1
        true = {"client_ref": row.alloc_id, "account_id": row.account_id, "symbol": row.symbol,
                "contract": row.contract, "side": row.side, "quantity": row.quantity,
                "price": round(row.price, 4), "amount": None, "trade_date": row.trade_date,
                "settle_date": row.settle_date, "settle_status": None, "cancelled": 0}
        received = _ts(row.confirmed_utc)
        quality = BROKER_QUALITY[row.broker]
        draw = rng.random()
        error_rate = params.broker_error_rate * quality
        base, changes = dict(true), []
        if draw < error_rate:
            error = _pick(rng, BROKER_ERRORS)
            field = ERROR_FIELD[error]
            base[field] = _wrong(rng, error, row, true, lot)
            fixed = _later(rng, received)
            changes.append((fixed, {field: true[field]}))
            inject("BROKER", row.broker, row.broker_ref, row.alloc_id, error, field,
                   true[field], base[field], received, fixed)
        elif draw < error_rate + params.no_reference_rate:
            base["client_ref"] = None
            inject("BROKER", row.broker, row.broker_ref, row.alloc_id, "NO_REFERENCE",
                   "client_ref", row.alloc_id, None, received, None)
        elif draw < error_rate + params.no_reference_rate + params.duplicate_rate * quality:
            dup_ref, dup_at = f"{row.broker_ref}-D", received + pd.Timedelta(
                minutes=int(rng.integers(1, 31)))
            cancel = _later(rng, dup_at)
            records += _versions("BROKER", row.broker, dup_ref, true, dup_at,
                                 [(cancel, {"cancelled": 1})], clock)
            if dup_at <= clock:
                inject("BROKER", row.broker, dup_ref, row.alloc_id, "DUPLICATE", None, None,
                       None, dup_at, cancel)
        records += _versions("BROKER", row.broker, row.broker_ref, base, received, changes,
                             clock)

    # Trades booked to the desk's accounts in error, carrying another client's reference.
    days = sorted(desk.trade_date.unique())
    for day in days:
        todays = desk[desk.trade_date == day]
        for broker, quality in BROKER_QUALITY.items():
            if rng.random() >= params.unknown_trade_rate * quality:
                continue
            template = todays.iloc[int(rng.integers(len(todays)))]
            ext_ref = f"{broker}-U{len(injections):05d}"
            at = (pd.Timestamp(day, tz="UTC") + pd.Timedelta(hours=22)
                  + pd.Timedelta(minutes=int(rng.integers(0, 60))))
            base = {"client_ref": f"XC-{int(rng.integers(10**5, 10**6))}",
                    "account_id": ["ACC-ELS", "ACC-MAC", "ACC-IDX"][int(rng.integers(3))],
                    "symbol": template.symbol, "contract": template.contract,
                    "side": "BUY" if rng.random() < 0.5 else "SELL",
                    "quantity": template.quantity, "price": round(template.price, 4),
                    "amount": None, "trade_date": day, "settle_date": template.settle_date,
                    "settle_status": None, "cancelled": 0}
            cancel = _later(rng, at)
            records += _versions("BROKER", broker, ext_ref, base, at,
                                 [(cancel, {"cancelled": 1})], clock)
            if at <= clock:
                inject("BROKER", broker, ext_ref, None, "UNKNOWN_TRADE", None, None,
                       base["client_ref"], at, cancel)

    # Custodian settlement report, for trades settling delivery versus payment.
    for n, row in enumerate(desk[desk.method == "DVP"].itertuples()):
        ext_ref = f"{CUSTODIAN}-{n + 1:06d}"
        amount = round(row.quantity * row.price * row.multiplier, 2)
        true = {"client_ref": row.alloc_id, "account_id": row.account_id, "symbol": row.symbol,
                "contract": None, "side": row.side, "quantity": row.quantity, "price": None,
                "amount": amount, "trade_date": row.trade_date,
                "settle_date": row.settle_date, "settle_status": "PENDING", "cancelled": 0}
        instructed = _ts(row.allocated_utc) + pd.Timedelta(minutes=int(rng.integers(1, 11)))
        status = [(at, {"settle_status": s}) for at, s in
                  ((_ts(row.failed_utc), "FAILED"), (_ts(row.settled_utc), "SETTLED"))
                  if at is not None]
        status.sort(key=lambda c: c[0])
        base, changes, received = dict(true), list(status), instructed
        if rng.random() < params.custodian_error_rate:
            error = _pick(rng, CUSTODIAN_ERRORS, set() if status else {"STATUS"})
            if error == "MISSING":
                # The instruction is lost and sent again some days later.
                received = _later(rng, instructed)
                inject("CUSTODIAN", CUSTODIAN, ext_ref, row.alloc_id, "MISSING", None, None,
                       None, instructed, received)
            elif error == "STATUS":
                # The custodian reports its first status change late.
                (first_at, first), rest = status[0], status[1:]
                delayed = _later(rng, first_at)
                if rest and delayed >= rest[0][0]:
                    delayed, changes = rest[0][0], rest  # overtaken by the next change
                else:
                    changes = [(delayed, first), *rest]
                inject("CUSTODIAN", CUSTODIAN, ext_ref, row.alloc_id, "STATUS",
                       "settle_status", first["settle_status"], "PENDING", first_at, delayed)
            else:
                field = ERROR_FIELD[error]
                base[field] = _wrong(rng, error, row, true, 100)
                fixed = _later(rng, instructed)
                changes.append((fixed, {field: true[field]}))
                inject("CUSTODIAN", CUSTODIAN, ext_ref, row.alloc_id, error, field,
                       true[field], base[field], instructed, fixed)
        records += _versions("CUSTODIAN", CUSTODIAN, ext_ref, base, received, changes, clock)

    conn.executemany(
        f"INSERT INTO cpty_records (source, counterparty, ext_ref, version, received_utc, "
        f"superseded_utc, {', '.join(RECORD_FIELDS)}) VALUES ({','.join('?' * 18)})", records)
    conn.executemany(
        "INSERT INTO cpty_injections (source, counterparty, ext_ref, alloc_id, error, field, "
        "desk_value, injected_value, injected_utc, corrected_utc) VALUES (?,?,?,?,?,?,?,?,?,?)",
        injections)
    return {"cpty_records": len(records), "cpty_injections": len(injections)}


def load(conn: sqlite3.Connection, source: str) -> pd.DataFrame:
    """Every version of every record from one source."""
    frame = pd.read_sql("SELECT * FROM cpty_records WHERE source = ? ORDER BY record_id",
                        conn, params=(source,))
    frame["instrument"] = frame.contract.fillna(frame.symbol)
    return frame


def as_received(records: pd.DataFrame, at: str) -> pd.DataFrame:
    """The file as the desk held it at `at` (UTC stamp): the live version of each record."""
    live = (records.received_utc <= at) & (records.superseded_utc.isna()
                                            | (records.superseded_utc > at))
    return records[live & (records.cancelled == 0)]
