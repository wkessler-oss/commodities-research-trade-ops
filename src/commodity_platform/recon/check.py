"""Score the reconciliation engine against what the simulation did on purpose.

The simulation knows every error it injected and every lifecycle exception it caused,
and when each was corrected. From those alone (never from the engine) this module works
out which breaks a correct engine must report on each recon day, then compares them,
break by break, with what the engine reported: same category, same trade or record,
same open date, same resolve date.

Only possible in a simulation. A production engine has no answer key.
"""

from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd

from . import engine
from .run import cutoff, desk_trades, stamp

# Which break each injected error should produce. NO_REFERENCE should produce none: the
# record is matched on its economics instead.
EXPECTED = {
    ("BROKER", "PRICE"): "PRICE", ("BROKER", "QUANTITY"): "QUANTITY",
    ("BROKER", "TRADE_DATE"): "TRADE_DATE", ("BROKER", "SETTLE_DATE"): "SETTLE_DATE",
    ("BROKER", "ACCOUNT"): "ACCOUNT", ("BROKER", "SIDE"): "SIDE",
    ("BROKER", "DUPLICATE"): "DUPLICATE", ("BROKER", "UNKNOWN_TRADE"): "NOT_ON_BLOTTER",
    ("CUSTODIAN", "MISSING"): "MISSING_AT_CUSTODIAN", ("CUSTODIAN", "AMOUNT"): "AMOUNT",
    ("CUSTODIAN", "QUANTITY"): "QUANTITY", ("CUSTODIAN", "SETTLE_DATE"): "SETTLE_DATE",
    ("CUSTODIAN", "STATUS"): "STATUS",
}
FAR = "9999-12-31T00:00:00Z"
MATCH = [*engine.KEY, "opened_on", "resolved_on"]


def windows(conn: sqlite3.Connection) -> pd.DataFrame:
    """Each break a correct engine must raise, as a time window [start, end), plus the
    first recon day it can apply to."""
    inj = pd.read_sql("SELECT * FROM cpty_injections", conn)
    inj["category"] = [EXPECTED.get(k) for k in zip(inj.source, inj.error, strict=True)]
    inj = inj.dropna(subset=["category"])
    field_breaks = ~inj.category.isin(["MISSING_AT_CUSTODIAN"])
    out = [pd.DataFrame({
        "source": inj.source, "category": inj.category, "alloc_id": inj.alloc_id,
        "ext_ref": inj.ext_ref.where(field_breaks), "start": inj.injected_utc,
        "end": inj.corrected_utc.fillna(FAR), "from_day": "",
    })]
    t = desk_trades(conn)
    dvp = t[t.method == "DVP"]
    out.append(pd.DataFrame({  # confirmation not yet received
        "source": "BROKER", "category": "MISSING_AT_BROKER", "alloc_id": t.alloc_id,
        "ext_ref": None, "start": t.allocated_utc, "end": t.confirmed_utc.fillna(FAR),
        "from_day": ""}))
    failed = dvp.dropna(subset=["failed_utc"])
    out.append(pd.DataFrame({
        "source": "CUSTODIAN", "category": "SETTLEMENT_FAIL", "alloc_id": failed.alloc_id,
        "ext_ref": None, "start": failed.failed_utc, "end": failed.settled_utc.fillna(FAR),
        "from_day": ""}))
    end = np.fmin(dvp.failed_utc.fillna(FAR).to_numpy(), dvp.settled_utc.fillna(FAR).to_numpy())
    out.append(pd.DataFrame({
        "source": "CUSTODIAN", "category": "UNSETTLED_PAST_DUE", "alloc_id": dvp.alloc_id,
        "ext_ref": None, "start": dvp.allocated_utc, "end": end, "from_day": dvp.settle_date}))
    return pd.concat(out, ignore_index=True)


def expected_daily(conn: sqlite3.Connection, days: list[pd.Timestamp]) -> pd.DataFrame:
    w = windows(conn)
    rows = []
    for day in days:
        at, iso = stamp(cutoff(day)), day.date().isoformat()
        hit = w[(w.start <= at) & (at < w.end) & (w.from_day <= iso)]
        rows.append(hit[engine.KEY].assign(recon_date=day))
    return pd.concat(rows, ignore_index=True)


def score(conn: sqlite3.Connection, days: list[pd.Timestamp],
          breaks: pd.DataFrame) -> pd.DataFrame:
    """Per source and category: breaks expected, reported, found exactly, missed, and
    reported without cause. `breaks` are the engine's, as returned or as stored.

    A record sent without the desk's reference must match on its economics; if it did
    not, it shows here as a missing and an unknown trade."""
    days = [pd.Timestamp(d) for d in days]
    expected = engine.episodes(expected_daily(conn, days), days)

    def keyed(frame):
        out = frame[MATCH].copy()
        for c in ("alloc_id", "ext_ref"):
            out[c] = out[c].fillna("")
        for c in ("opened_on", "resolved_on"):
            out[c] = pd.to_datetime(out[c]).astype("datetime64[ns]")
        return out

    both = keyed(expected).merge(keyed(breaks), how="outer", on=MATCH, indicator=True)
    both["found"] = both._merge == "both"
    both["missed"] = both._merge == "left_only"
    both["unexplained"] = both._merge == "right_only"
    both["expected"] = both._merge != "right_only"
    both["reported"] = both._merge != "left_only"
    return (both.groupby(["source", "category"])[["expected", "reported", "found", "missed",
                                                  "unexplained"]].sum().reset_index())
