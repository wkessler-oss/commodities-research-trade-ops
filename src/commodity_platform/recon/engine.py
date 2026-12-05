"""Reconciliation engine: match the desk's trades to a counterparty's records and
classify every difference.

Matching runs in two passes. First on reference: the counterparty record quotes the
desk's allocation id. Records without a reference are then matched on their economics:
counterparty, account, instrument, side, trade date and quantity. Whatever is left is
missing on one side. Matched pairs are compared field by field, numbers within an
absolute tolerance, and each difference is one break.

A break is a disagreement between the desk and a counterparty. An exception is a problem
both agree on, such as a failed settlement, which still needs someone to act on it.

The engine is pure: it takes two tables and returns results, so each rule is testable on
a handful of rows. `run.py` feeds it one day at a time.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

# What identifies one break from day to day.
KEY = ["source", "category", "alloc_id", "ext_ref"]
BREAK_COLUMNS = ["source", "counterparty", "category", "kind", "alloc_id", "ext_ref",
                 "trade_date", "field", "desk_value", "cpty_value", "difference"]
MATCH_KEYS = ("counterparty", "account_id", "instrument", "side", "trade_date", "quantity")
NUMBER_SLACK = 1e-9


@dataclass(frozen=True)
class Check:
    field: str
    category: str
    tolerance: float | None = None   # absolute, for numbers; None compares exactly


@dataclass(frozen=True)
class Spec:
    source: str
    checks: tuple[Check, ...]
    match_keys: tuple[str, ...] = MATCH_KEYS

    @property
    def missing(self) -> str:
        return f"MISSING_AT_{self.source}"


# Brokers confirm the average price to 4 decimals, so up to 0.00005 is rounding.
BROKER = Spec("BROKER", (
    Check("account_id", "ACCOUNT"),
    Check("instrument", "INSTRUMENT"),
    Check("side", "SIDE"),
    Check("quantity", "QUANTITY", 1e-6),
    Check("price", "PRICE", 1e-4),
    Check("trade_date", "TRADE_DATE"),
    Check("settle_date", "SETTLE_DATE"),
))
# The custodian settles cash to the cent.
CUSTODIAN = Spec("CUSTODIAN", (
    Check("account_id", "ACCOUNT"),
    Check("instrument", "INSTRUMENT"),
    Check("side", "SIDE"),
    Check("quantity", "QUANTITY", 1e-6),
    Check("amount", "AMOUNT", 0.01),
    Check("trade_date", "TRADE_DATE"),
    Check("settle_date", "SETTLE_DATE"),
    Check("settle_status", "STATUS"),
))
SPECS = {s.source: s for s in (BROKER, CUSTODIAN)}
EXCEPTIONS = {
    "SETTLEMENT_FAIL": "settlement failed and has not yet settled",
    "UNSETTLED_PAST_DUE": "still pending after its settlement date",
}


@dataclass(frozen=True)
class Recon:
    pairs: pd.DataFrame    # alloc_id, ext_ref, how ("reference" or "economics")
    breaks: pd.DataFrame   # BREAK_COLUMNS


def _text(value) -> str | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, float | np.floating):
        return format(float(value), ".10g")
    return str(value)


def _break(source: str, category: str, desk: pd.Series | None, cpty: pd.Series | None,
           field: str | None = None, kind: str = "break") -> dict:
    either = desk if desk is not None else cpty
    row = {
        "source": source, "counterparty": either["counterparty"], "category": category,
        "kind": kind,
        "alloc_id": desk["alloc_id"] if desk is not None else None,
        "ext_ref": cpty["ext_ref"] if cpty is not None else None,
        "trade_date": either["trade_date"], "field": field,
        "desk_value": None, "cpty_value": None, "difference": np.nan,
    }
    if field is not None:
        a = desk[field] if desk is not None else None
        b = cpty[field] if cpty is not None else None
        row["desk_value"], row["cpty_value"] = _text(a), _text(b)
        if isinstance(a, float | int) and isinstance(b, float | int):
            row["difference"] = float(b) - float(a)
    return row


def _differs(a: pd.Series, b: pd.Series, tolerance: float | None) -> pd.Series:
    if tolerance is None:
        return a.fillna("").astype(str) != b.fillna("").astype(str)
    a, b = pd.to_numeric(a), pd.to_numeric(b)
    one_missing = a.isna() != b.isna()
    return one_missing | ((a - b).abs() > tolerance + NUMBER_SLACK)


def reconcile(desk: pd.DataFrame, cpty: pd.DataFrame, spec: Spec) -> Recon:
    """Match `desk` (one row per allocation) to `cpty` (one row per counterparty record).

    desk needs alloc_id plus the spec's fields; cpty needs ext_ref, client_ref,
    received_utc plus the same fields. Breaks come back in BREAK_COLUMNS.
    """
    desk = desk.set_index("alloc_id", drop=False)
    needed = ["ext_ref", "client_ref", "received_utc", *spec.match_keys,
              *(c.field for c in spec.checks)]
    cpty = (cpty.reindex(columns=list(dict.fromkeys([*cpty.columns, *needed])))
            .sort_values(["received_utc", "ext_ref"]).reset_index(drop=True))
    ref = cpty.client_ref.fillna("").astype(str)
    rows: list[dict] = []
    pairs: list[tuple[str, str, str]] = []

    # Pass 1: on reference. A second record for the same allocation is a duplicate.
    quoted = cpty[ref.isin(desk.index)]
    repeat = quoted.client_ref.duplicated()
    pairs += [(r.client_ref, r.ext_ref, "reference") for r in quoted[~repeat].itertuples()]
    for _, r in quoted[repeat].iterrows():
        rows.append(_break(spec.source, "DUPLICATE", desk.loc[r.client_ref], r))
    # A reference the desk does not know is someone else's trade.
    for _, r in cpty[ref.ne("") & ~ref.isin(desk.index)].iterrows():
        rows.append(_break(spec.source, "NOT_ON_BLOTTER", None, r))

    # Pass 2: records without a reference, on economics, one to one.
    taken = {p[0] for p in pairs}
    keys = list(spec.match_keys)
    for _, r in cpty[ref.eq("")].iterrows():
        open_desk = desk[~desk.index.isin(taken)]
        same = (open_desk[keys].astype(str) == r[keys].astype(str).to_numpy()).all(axis=1)
        candidates = open_desk[same]
        if "price" in candidates and pd.notna(r.get("price")):
            candidates = candidates.iloc[np.argsort((candidates.price - r.price).abs()
                                                    .to_numpy(), kind="stable")]
        if candidates.empty:
            rows.append(_break(spec.source, "NOT_ON_BLOTTER", None, r))
            continue
        alloc_id = candidates.index[0]
        pairs.append((alloc_id, r.ext_ref, "economics"))
        taken.add(alloc_id)

    for alloc_id in desk.index[~desk.index.isin(taken)]:
        rows.append(_break(spec.source, spec.missing, desk.loc[alloc_id], None))

    # Field by field on matched pairs.
    pair_frame = pd.DataFrame(pairs, columns=["alloc_id", "ext_ref", "how"])
    if len(pair_frame):
        left = desk.loc[pair_frame.alloc_id].reset_index(drop=True)
        right = (cpty.drop_duplicates("ext_ref", keep="last").set_index("ext_ref")
                 .loc[pair_frame.ext_ref].reset_index())
        for check in spec.checks:
            bad = _differs(left[check.field], right[check.field], check.tolerance)
            for i in np.flatnonzero(bad.to_numpy()):
                rows.append(_break(spec.source, check.category, left.iloc[i], right.iloc[i],
                                   check.field))
    breaks = pd.DataFrame(rows, columns=BREAK_COLUMNS)
    return Recon(pair_frame, breaks)


def settlement_exceptions(desk: pd.DataFrame, recon_date: pd.Timestamp,
                          source: str = "CUSTODIAN") -> pd.DataFrame:
    """Trades the desk itself shows as failed, or still pending after settlement date."""
    status, due = desk.settle_status, pd.to_datetime(desk.settle_date) <= recon_date
    rows = [_break(source, category, r, None, kind="exception")
            for category, mask in (("SETTLEMENT_FAIL", status.eq("FAILED")),
                                   ("UNSETTLED_PAST_DUE", status.eq("PENDING") & due))
            for _, r in desk[mask].iterrows()]
    return pd.DataFrame(rows, columns=BREAK_COLUMNS)


def episodes(daily: pd.DataFrame, days: Sequence[pd.Timestamp]) -> pd.DataFrame:
    """Collapse daily break rows into breaks with an open date, a resolve date and an age.

    A break is the same break on consecutive recon days. It is resolved on the first recon
    day it is no longer reported. Age counts recon days: to resolution, or to the last
    day if still open. Reported again after a gap, it is a new break.
    """
    columns = [*BREAK_COLUMNS, "opened_on", "last_seen_on", "resolved_on", "age_days",
               "status"]
    if daily.empty:
        return pd.DataFrame(columns=columns)
    position = {pd.Timestamp(d): i for i, d in enumerate(days)}
    d = daily.reindex(columns=[*BREAK_COLUMNS, "recon_date"])
    d = d.assign(pos=d.recon_date.map(position))
    keys = d[KEY].fillna("")
    d = d.assign(_k=keys.agg("|".join, axis=1)).sort_values(["_k", "pos"], kind="stable")
    start = (d._k != d._k.shift()) | (d.pos != d.pos.shift() + 1)
    d["episode"] = start.cumsum()
    first = d.drop_duplicates("episode", keep="first").set_index("episode")
    last = d.drop_duplicates("episode", keep="last").set_index("episode")
    out = last[BREAK_COLUMNS].copy()
    out["opened_on"] = first.recon_date
    out["last_seen_on"] = last.recon_date
    is_open = last.pos == len(days) - 1
    out["resolved_on"] = [pd.NaT if o else days[p + 1] for o, p in zip(is_open, last.pos,
                                                                         strict=True)]
    out["age_days"] = (last.pos + (~is_open).astype(int) - first.pos).astype(int)
    out["status"] = np.where(is_open, "OPEN", "RESOLVED")
    return (out.sort_values(["opened_on", "source", "category", "alloc_id", "ext_ref"],
                            na_position="first", kind="stable")
               .reset_index(drop=True)[columns])
