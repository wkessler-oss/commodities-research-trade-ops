"""SQLite storage: schema, catalog sync, and revision-tracking upserts."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from .config import Catalog

SCHEMA = Path(__file__).with_name("schema.sql")
REL_TOLERANCE = 1e-9
MIN_COVERAGE = 0.9


@dataclass(frozen=True)
class Dataset:
    """How one fact table is keyed and which columns count as revisable."""

    table: str
    entity_col: str
    period_col: str
    tracked: tuple[str, ...]
    untracked: tuple[str, ...] = ()
    guard_truncation: bool = True


DAILY = Dataset(
    "daily_bars",
    "symbol",
    "trade_date",
    ("open", "high", "low", "close", "volume"),
    # Restated back through history on every ETF distribution, so not logged.
    untracked=("adj_close",),
)
# The source serves a rolling two-year window, so old rows legitimately drop out.
HOURLY = Dataset(
    "hourly_bars",
    "symbol",
    "start_utc",
    ("open", "high", "low", "close", "volume"),
    guard_truncation=False,
)
OBSERVATIONS = Dataset("observations", "series_id", "period_end", ("value",))
# A fact is keyed by its filing, so a changed value under the same key is a revision.
SEC_FACTS = Dataset(
    "sec_facts", "ticker", "fact_key", ("val",),
    untracked=("taxonomy", "tag", "unit", "period_start", "period_end", "form",
               "fiscal_year", "fiscal_period", "accn", "filed"),
)
# Keyed by filing too. Only the latest 10-K is fetched, so earlier ones are not resent:
# no truncation guard.
SEC_FILING_FACTS = Dataset(
    "sec_filing_facts", "ticker", "fact_key", ("val",),
    untracked=("tag", "unit", "axis", "member", "period_start", "period_end", "accn",
               "filed"),
    guard_truncation=False,
)
EQUITY_DAILY = Dataset(
    "equity_bars", "ticker", "trade_date", ("open", "high", "low", "close", "volume"),
    untracked=("adj_close",),
)
# The SEC lists a company's latest thousand or so filings, so old 8-Ks drop out of the
# list as new ones arrive: no truncation guard.
EARNINGS = Dataset(
    "earnings_releases", "ticker", "accn", (),
    untracked=("filing_date", "accepted_at", "items"),
    guard_truncation=False,
)
# A snapshot is the chain as it stood when fetched; a later fetch the same day replaces
# it and is not a revision. Only today's snapshot is sent, so no truncation guard.
OPTION_QUOTES = Dataset(
    "option_quotes", "ticker", "quote_key", (),
    untracked=("snapshot_date", "fetched_at", "underlying", "expiry", "option_right",
               "strike", "bid", "ask", "last", "volume", "open_interest"),
    guard_truncation=False,
)
# One futures contract month. The source serves a contract's whole history while it
# trades, so the truncation guard applies.
FUTURES = Dataset(
    "futures_bars", "contract", "trade_date", ("open", "high", "low", "close", "volume"),
    untracked=("root", "delivery"),
)
# NOAA revises recent days, so a changed value is a revision.
DEGREE_DAYS = Dataset("degree_days", "series", "day", ("value",))
RATE_DAILY = Dataset(
    "rate_bars", "series", "trade_date", ("open", "high", "low", "close"),
    untracked=("volume", "adj_close"),
)


class TruncatedResponse(ValueError):
    """The source returned far less history than is already stored."""


def utcnow() -> datetime:
    return datetime.now(UTC)


def stamp(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def connect(path: Path | str) -> sqlite3.Connection:
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


SIMULATED_MARK = "CHECK (simulated = 1)"


def drop_stale_simulated(conn: sqlite3.Connection, schema: str) -> bool:
    """Drop every simulated table if any one's stored definition differs from the schema.

    Simulated tables hold nothing that `cplat simulate` cannot rebuild, so a schema change
    to them is applied by dropping and recreating them. Real data is never touched.
    """
    stored = dict(conn.execute("SELECT name, sql FROM sqlite_master WHERE type = 'table'"))
    simulated = [n for n, sql in stored.items() if SIMULATED_MARK in (sql or "")]
    expected = " ".join(schema.replace("IF NOT EXISTS ", "").split())
    stale = [n for n in simulated if " ".join(stored[n].split()) not in expected]
    if not stale:
        return False
    conn.execute("PRAGMA foreign_keys = OFF")
    with conn:
        for name in simulated:
            conn.execute(f"DROP TABLE {name}")
    conn.execute("PRAGMA foreign_keys = ON")
    return True


def init(conn: sqlite3.Connection, catalog: Catalog) -> None:
    schema = SCHEMA.read_text()
    conn.executescript(schema)
    if drop_stale_simulated(conn, schema):
        conn.executescript(schema)
    with conn:
        conn.executemany(
            """INSERT INTO instruments VALUES (?,?,?,?,?,?,?,?)
               ON CONFLICT (symbol) DO UPDATE SET source_symbol=excluded.source_symbol,
               name=excluded.name, asset_class=excluded.asset_class,
               commodity=excluded.commodity, unit=excluded.unit,
               multiplier=excluded.multiplier, tick=excluded.tick""",
            [
                (i.symbol, i.source_symbol, i.name, i.asset_class, i.commodity, i.unit,
                 i.multiplier, i.tick)
                for i in catalog.instruments
            ],
        )
        conn.executemany(
            """INSERT INTO series VALUES (?,?,?,?,?,?,?)
               ON CONFLICT (series_id) DO UPDATE SET name=excluded.name,
               commodity=excluded.commodity, category=excluded.category,
               frequency=excluded.frequency, unit=excluded.unit,
               release_lag_days=excluded.release_lag_days""",
            [
                (s.series_id, s.name, s.commodity, s.category, s.frequency, s.unit,
                 s.release_lag_days)
                for s in catalog.series
            ],
        )


def _differs(old: float | str | None, new: float | str | None) -> bool:
    if old is None or new is None:
        return old is not new
    if isinstance(old, str) or isinstance(new, str):
        return old != new
    return abs(old - new) > REL_TOLERANCE * max(abs(old), abs(new), 1.0)


def upsert(
    conn: sqlite3.Connection,
    ds: Dataset,
    entity: str,
    rows: Iterable[Mapping[str, object]],
    now: datetime,
) -> tuple[int, int]:
    """Insert new rows and update changed ones; return (inserted, revised).

    Runs in one transaction. Each changed tracked field is written to `revisions`
    before being overwritten, so the previous value is never lost.
    """
    rows = list(rows)
    cols = ds.tracked + ds.untracked
    stored = {
        r[ds.period_col]: r
        for r in conn.execute(f"SELECT * FROM {ds.table} WHERE {ds.entity_col} = ?", (entity,))
    }
    if ds.guard_truncation and len(rows) < MIN_COVERAGE * len(stored):
        raise TruncatedResponse(f"{entity}: fetched {len(rows)} rows, have {len(stored)}")

    ts = stamp(now)
    inserted = revised = 0
    with conn:
        for row in rows:
            period = row[ds.period_col]
            old = stored.get(period)
            if old is None:
                names = (ds.entity_col, ds.period_col, *cols, "first_seen_at", "updated_at")
                conn.execute(
                    f"INSERT INTO {ds.table} ({', '.join(names)}) "
                    f"VALUES ({', '.join('?' * len(names))})",
                    (entity, period, *(row[c] for c in cols), ts, ts),
                )
                inserted += 1
                continue
            changed = [c for c in cols if _differs(old[c], row[c])]
            if not changed:
                continue
            conn.execute(
                f"UPDATE {ds.table} SET {', '.join(f'{c} = ?' for c in changed)}, updated_at = ? "
                f"WHERE {ds.entity_col} = ? AND {ds.period_col} = ?",
                (*(row[c] for c in changed), ts, entity, period),
            )
            logged = [c for c in changed if c in ds.tracked]
            for c in logged:
                conn.execute(
                    "INSERT INTO revisions (dataset, entity, period, field, old_value, "
                    "new_value, detected_at) VALUES (?,?,?,?,?,?,?)",
                    (ds.table, entity, period, c, old[c], row[c], ts),
                )
            revised += bool(logged)
    return inserted, revised
