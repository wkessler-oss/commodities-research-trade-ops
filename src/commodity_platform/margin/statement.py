"""The clearing broker's daily margin statement, simulated, with errors injected on purpose.

One line per account and contract the desk held or traded that session: closing
position, settlement price, variation margin and initial margin. The statement for a
session arrives overnight, before the 06:00 UTC reconciliation cutoff. It is built from
the desk's own ledger, so a line is right unless an error was injected:

- SETTLE_PRICE: the contract priced at the previous session's settlement. Variation
  margin is wrong too, unless the account closed the position that day.
- GIVE_UP: one of the day's trades is missing, as when a give-up has not been claimed.
  Position, variation margin and usually initial margin are wrong.
- MISSING: the line is left out and sent later.

Two errors hit a whole statement rather than one line:

- RATE: on the session a new margin rate starts, every line in one future still carries
  the old rate.
- UNKNOWN_POSITION: a line for a position the desk does not have (another client's, in
  the next contract month) is booked to one of its accounts, and withdrawn later.

Each wrong line is corrected later as a new version of the same line. Every injected
error is written to fcm_injections with when it was corrected, so the reconciliation can
be scored.

Everything here is simulated. The settlement prices are real.
"""

from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd

from ..config import Catalog
from ..recon import engine
from ..trading import statements
from . import ledger as lg
from . import rates as rt

SOURCE = "FCM"
FIELDS = ["client_ref", "statement_date", "account_id", "contract", "symbol", "quantity",
          "settle_price", "variation_margin", "initial_margin", "cancelled"]
ERRORS = {"SETTLE_PRICE": 0.4, "GIVE_UP": 0.4, "MISSING": 0.2}
ARRIVAL = pd.Timedelta(hours=25)          # 01:00 UTC the next calendar day, plus up to 4h
ARRIVAL_SPREAD_MINUTES = 240
# The engine's comparison for each statement field, so an injection is only recorded
# where the engine is meant to see a difference.
SPEC = engine.Spec(SOURCE, (
    engine.Check("quantity", "QUANTITY", 1e-6),
    engine.Check("settle_price", "SETTLE_PRICE", 1e-6),
    engine.Check("variation_margin", "VARIATION_MARGIN", 0.01),
    engine.Check("initial_margin", "INITIAL_MARGIN", 0.01),
), match_keys=("account_id", "instrument", "trade_date"))
TOLERANCE = {c.field: c.tolerance for c in SPEC.checks}
CATEGORY = {c.field: c.category for c in SPEC.checks}


def arrival(day: pd.Timestamp, rng: np.random.Generator) -> pd.Timestamp:
    return (pd.Timestamp(day, tz="UTC") + ARRIVAL
            + pd.Timedelta(minutes=int(rng.integers(0, ARRIVAL_SPREAD_MINUTES))))


def differs(field: str, a, b) -> bool:
    return abs(float(a) - float(b)) > TOLERANCE[field] + engine.NUMBER_SLACK


def _applicable(line: pd.Series, led: lg.Ledger, traded: pd.DataFrame) -> dict[str, float]:
    """The line errors that would change something on this line, with their weights."""
    out = {"MISSING": ERRORS["MISSING"]}
    previous = lg.previous_session(led.marks.index, line.date)
    if previous is not None and line.settle_price != led.marks.at[previous, line.symbol]:
        out["SETTLE_PRICE"] = ERRORS["SETTLE_PRICE"]
    if len(traded):
        out["GIVE_UP"] = ERRORS["GIVE_UP"]
    return out


def generate(conn: sqlite3.Connection, catalog: Catalog, params, clock: pd.Timestamp,
             led: lg.Ledger | None = None) -> dict[str, int]:
    """Write the clearing broker's statements and their injected errors for the current
    simulated run."""
    rng = np.random.default_rng([params.seed, 4])   # independent of the other draws
    led = led or lg.build(conn, catalog)
    lines = led.lines.copy()
    reviews = set(zip(led.rates.symbol, led.rates.effective_from, strict=True))
    before = rt.in_force(led.rates, lines.symbol, lines.date, previous=True)
    lines["rate_before"] = [b if (s, d) in reviews else np.nan
                            for s, d, b in zip(lines.symbol, lines.date, before, strict=True)]
    lines["rate"] = rt.in_force(led.rates, lines.symbol, lines.date)
    trades = led.trades.assign(trade_date=pd.to_datetime(led.trades.trade_date))
    by_line = dict(list(trades.groupby(["trade_date", "account_id", "key"])))
    records: list[tuple] = []
    injections: list[tuple] = []

    def inject(ext_ref, ref, error, field, desk_value, wrong_value, at, corrected):
        fixed = statements._stamp(corrected) if corrected is not None and \
            corrected <= clock else None
        injections.append((ext_ref, ref, error, field,
                           None if desk_value is None else str(desk_value),
                           None if wrong_value is None else str(wrong_value),
                           statements._stamp(at), fixed))

    for day, todays in lines.groupby("date"):
        received = arrival(day, rng)
        # On the session a new rate starts, the old rate may stay on one future's lines.
        changed = sorted(todays.loc[todays.rate_before.notna(), "symbol"].unique())
        stale_rate = (changed[int(rng.integers(len(changed)))]
                      if changed and rng.random() < params.fcm_rate_lag_rate else None)
        rate_fixed = statements._later(rng, received) if stale_rate else None
        for n, line in enumerate(todays.itertuples(index=False)):
            line = pd.Series(line._asdict())
            ext_ref = f"{lg.CLEARER}-{day:%Y%m%d}-{n + 1:04d}"
            true = {"client_ref": line.line_ref, "statement_date": day.date().isoformat(),
                    "account_id": line.account_id, "contract": line.contract,
                    "symbol": line.symbol, "quantity": line.quantity,
                    "settle_price": line.settle_price,
                    "variation_margin": line.variation_margin,
                    "initial_margin": line.initial_margin, "cancelled": 0}
            base, changes, at = dict(true), [], received
            traded = by_line.get((day, line.account_id, line.contract), pd.DataFrame())
            if line.symbol == stale_rate and line.quantity != 0:
                wrong = round(abs(line.quantity) * line.rate_before, 2)
                base["initial_margin"] = wrong
                changes.append((rate_fixed, {"initial_margin": true["initial_margin"]}))
                if differs("initial_margin", wrong, true["initial_margin"]):
                    inject(ext_ref, line.line_ref, "RATE", "initial_margin",
                           true["initial_margin"], wrong, received, rate_fixed)
            elif rng.random() < params.fcm_error_rate:
                error = statements._pick(rng, _applicable(line, led, traded))
                mult = led.multipliers[line.symbol]
                if error == "MISSING":
                    at = statements._later(rng, received)
                    inject(ext_ref, line.line_ref, error, None, None, None, received, at)
                else:
                    if error == "SETTLE_PRICE":
                        stale = led.marks.at[lg.previous_session(led.marks.index, day),
                                             line.symbol]
                        wrong = lg.wrong_settlement(line, stale, mult)
                    else:
                        t = traded.iloc[int(rng.integers(len(traded)))]
                        wrong = lg.without_trade(line, t.signed_quantity, t.price, mult,
                                                 line.rate)
                    fixed = statements._later(rng, received)
                    base.update(wrong)
                    changes.append((fixed, {f: true[f] for f in wrong}))
                    for field, value in wrong.items():
                        if differs(field, value, true[field]):
                            inject(ext_ref, line.line_ref, error, field, true[field], value,
                                   received, fixed)
            records += statements._versions(SOURCE, lg.CLEARER, ext_ref, base, at, changes,
                                            clock, FIELDS)

        # Now and then, a position that is not the desk's, booked to one of its accounts.
        if rng.random() < params.fcm_unknown_rate:
            records += _unknown(rng, led, todays, day, received, clock, inject)

    conn.executemany(
        f"INSERT INTO fcm_records (source, counterparty, ext_ref, version, received_utc, "
        f"superseded_utc, {', '.join(FIELDS)}) VALUES ({','.join('?' * (6 + len(FIELDS)))})",
        records)
    conn.executemany(
        "INSERT INTO fcm_injections (ext_ref, line_ref, error, field, desk_value, "
        "injected_value, injected_utc, corrected_utc) VALUES (?,?,?,?,?,?,?,?)", injections)
    return {"fcm_records": len(records), "fcm_injections": len(injections)}


def _unknown(rng, led: lg.Ledger, todays: pd.DataFrame, day: pd.Timestamp,
             received: pd.Timestamp, clock: pd.Timestamp, inject) -> list[tuple]:
    accounts = sorted(set(led.accounts.account_id))
    account = accounts[int(rng.integers(len(accounts)))]
    held = set(todays.loc[todays.account_id == account, "contract"])
    fronts = todays.drop_duplicates("contract")
    template = fronts.iloc[int(rng.integers(len(fronts)))]
    contract = lg.next_month(template.contract, template.symbol)
    if contract in held:
        return []
    quantity = float(int(rng.integers(1, 21)) * (1 if rng.random() < 0.5 else -1))
    previous = lg.previous_session(led.marks.index, day)
    # Priced like the front month: only the line's presence matters to the desk.
    move = 0.0 if previous is None else (template.settle_price
                                         - led.marks.at[previous, template.symbol])
    ext_ref = f"{lg.CLEARER}-{day:%Y%m%d}-U{int(rng.integers(100, 1000))}"
    at = received + pd.Timedelta(minutes=int(rng.integers(1, 30)))
    if at > clock:
        return []
    base = {"client_ref": lg.line_ref(day, account, contract),
            "statement_date": day.date().isoformat(), "account_id": account,
            "contract": contract, "symbol": template.symbol, "quantity": quantity,
            "settle_price": template.settle_price,
            "variation_margin": round(quantity * move * led.multipliers[template.symbol], 2),
            "initial_margin": round(abs(quantity) * template.rate, 2), "cancelled": 0}
    withdrawn = statements._later(rng, at)
    inject(ext_ref, None, "UNKNOWN_POSITION", None, None, base["client_ref"], at, withdrawn)
    return statements._versions(SOURCE, lg.CLEARER, ext_ref, base, at,
                                [(withdrawn, {"cancelled": 1})], clock, FIELDS)


def load(conn: sqlite3.Connection) -> pd.DataFrame:
    """Every version of every statement line, in the engine's column names."""
    frame = pd.read_sql("SELECT * FROM fcm_records ORDER BY record_id", conn)
    return frame.assign(instrument=frame.contract, trade_date=frame.statement_date)
