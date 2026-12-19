"""Run every ingestion job, recording success or failure for each."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

import requests

from .. import db
from ..config import Catalog, Instrument
from ..curves import months
from . import eia, market, options, sec, weather
from .http import make_session


@dataclass
class Result:
    dataset: str
    entity: str
    fetched: int = 0
    inserted: int = 0
    revised: int = 0
    error: str | None = None
    best_effort: bool = False       # a failure here does not fail the refresh


Job = tuple[db.Dataset, str, Callable[[], list[dict]]]
EXCHANGE = ZoneInfo("America/New_York")
# Unofficial sources that may refuse automated clients without notice. Their failure is
# reported but does not fail the refresh, and once one cannot be reached, the rest of that
# source is skipped for the run rather than waiting out every timeout.
BEST_EFFORT = {db.OPTION_QUOTES.table}
UNREACHABLE = (requests.ConnectionError, requests.Timeout)
SKIPPED = "Skipped: the source could not be reached earlier in this run"


def jobs(catalog: Catalog, session: requests.Session, now: datetime) -> Iterator[Job]:
    start = catalog.history_start
    for s in catalog.series:
        yield db.OBSERVATIONS, s.series_id, lambda s=s: eia.parse(
            eia.fetch(session, s), s, start
        )
    for i in catalog.instruments:
        yield db.DAILY, i.symbol, lambda i=i: market.parse_daily(
            market.fetch_daily(session, i, start, now), i, start, now
        )
        yield db.HOURLY, i.symbol, lambda i=i: market.parse_hourly(
            market.fetch_hourly(session, i), i, now
        )
    for i in catalog.instruments:
        if not i.contract_symbol:
            continue
        for month in months.listed(i, now.astimezone(EXCHANGE).date(), i.curve_months):
            c = months.contract_instrument(i, month)
            yield db.FUTURES, c.symbol, lambda c=c, r=i.symbol, m=month: (
                market.parse_contract(market.fetch_daily(session, c, start, now), c, r, m,
                                      start, now))
    for kind, series in weather.SERIES.items():
        yield db.DEGREE_DAYS, series, lambda k=kind: weather.load(
            session, k, start, now.date())
    if catalog.companies:
        rate = options.RATE
        yield db.RATE_DAILY, rate.symbol, lambda: market.parse_daily(
            market.fetch_daily(session, rate, start, now), rate, start, now
        )
    for c in catalog.companies:
        yield db.SEC_FACTS, c.ticker, lambda c=c: sec.parse(sec.fetch(session, c), c)
        yield db.EARNINGS, c.ticker, lambda c=c: sec.parse_releases(
            sec.fetch_submissions(session, c), c
        )
        if sec.has_contact():       # the SEC archive requires a contact
            yield db.SEC_FILING_FACTS, c.ticker, lambda c=c: sec.load_filing(session, c)
        shares = equity_instrument(c.ticker, c.name)
        yield db.EQUITY_DAILY, c.ticker, lambda s=shares: market.parse_daily(
            market.fetch_daily(session, s, start, now), s, start, now
        )
        yield db.OPTION_QUOTES, c.ticker, lambda c=c: options.parse(
            options.fetch(session, c.ticker, now), c.ticker, now
        )


def equity_instrument(ticker: str, name: str) -> Instrument:
    """A company's shares, described as the price source expects."""
    return Instrument(symbol=ticker, source_symbol=ticker, name=f"{name} shares",
                      asset_class="equity", commodity="equity", unit="USD/share",
                      multiplier=1, tick=0.01)


def run(conn: sqlite3.Connection, job_list: Iterator[Job] | list[Job]) -> Iterator[Result]:
    """Run jobs independently: one bad source never blocks or corrupts the others."""
    unreachable: set[str] = set()
    for dataset, entity, load in job_list:
        started = db.utcnow()
        result = Result(dataset.table, entity, best_effort=dataset.table in BEST_EFFORT)
        try:
            if dataset.table in unreachable:
                raise _Skipped(SKIPPED)
            rows = load()
            result.fetched = len(rows)
            result.inserted, result.revised = db.upsert(conn, dataset, entity, rows, started)
        except _Skipped as exc:
            result.error = str(exc)
        except Exception as exc:  # noqa: BLE001 - every failure must reach the run log
            result.error = f"{type(exc).__name__}: {exc}"
            if result.best_effort and isinstance(exc, UNREACHABLE):
                unreachable.add(dataset.table)
        with conn:
            conn.execute(
                "INSERT INTO ingestion_runs (dataset, entity, started_at, finished_at, status, "
                "fetched, inserted, revised, error) VALUES (?,?,?,?,?,?,?,?,?)",
                (dataset.table, entity, db.stamp(started), db.stamp(db.utcnow()),
                 "failed" if result.error else "ok", result.fetched, result.inserted,
                 result.revised, result.error),
            )
        yield result


class _Skipped(Exception):
    pass


def refresh(conn: sqlite3.Connection, catalog: Catalog) -> Iterator[Result]:
    db.init(conn, catalog)
    yield from run(conn, jobs(catalog, make_session(), db.utcnow()))
