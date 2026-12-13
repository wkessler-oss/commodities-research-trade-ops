"""Daily and hourly bars from the Yahoo Finance chart endpoint.

The endpoint is unofficial. The futures instruments are front-month continuous and not
roll-adjusted. Single contract months (the curve) are served only while they trade; their
daily closes are the exchange's settlements, which change even on days without a trade.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import requests

from ..config import Instrument
from .http import get

URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
FIELDS = ("open", "high", "low", "close", "volume")


def fetch_daily(session: requests.Session, inst: Instrument, start: date, now: datetime) -> dict:
    begin = int(datetime(start.year, start.month, start.day, tzinfo=UTC).timestamp())
    return get(
        session,
        URL.format(symbol=inst.source_symbol),
        period1=begin,
        period2=int(now.timestamp()),
        interval="1d",
    ).json()


def fetch_hourly(session: requests.Session, inst: Instrument) -> dict:
    return get(
        session, URL.format(symbol=inst.source_symbol), range="730d", interval="1h"
    ).json()


def _rows(payload: dict, inst: Instrument, interval: str):
    """Yield (epoch, bar, adj_close), skipping filler rows that carry no close."""
    chart = payload["chart"]
    if chart.get("error"):
        raise ValueError(f"{inst.symbol}: source error {chart['error']}")
    result = chart["result"][0]
    meta = result["meta"]
    if meta["symbol"] != inst.source_symbol:
        raise ValueError(f"expected {inst.source_symbol}, source returned {meta['symbol']}")
    if meta["currency"] != "USD":
        raise ValueError(f"{inst.symbol}: unexpected currency {meta['currency']}")
    if meta["dataGranularity"] != interval:
        # The source silently downsamples some long ranges.
        raise ValueError(f"{inst.symbol}: asked for {interval}, got {meta['dataGranularity']}")
    quote = result["indicators"]["quote"][0]
    adjusted = result["indicators"].get("adjclose", [{}])[0].get("adjclose")
    for i, epoch in enumerate(result.get("timestamp", [])):
        if quote["close"][i] is None:
            continue
        # Prices arrive as float32; rounding removes noise that would look like revisions.
        bar = {f: None if quote[f][i] is None else round(quote[f][i], 4) for f in FIELDS}
        adj = adjusted[i] if adjusted else None
        yield epoch, bar, None if adj is None else round(adj, 4)


def parse_daily(payload: dict, inst: Instrument, start: date, now: datetime) -> list[dict]:
    """Return completed daily sessions. The current session is always excluded."""
    tz = ZoneInfo(payload["chart"]["result"][0]["meta"]["exchangeTimezoneName"]) if (
        payload["chart"].get("result")
    ) else UTC
    today = now.astimezone(tz).date()
    rows: dict[str, dict] = {}
    for epoch, bar, adj in _rows(payload, inst, "1d"):
        day = datetime.fromtimestamp(epoch, tz).date()
        if start <= day < today:
            key = day.isoformat()
            if key in rows:
                raise ValueError(f"{inst.symbol}: duplicate daily bar {key}")
            rows[key] = {"trade_date": key, **bar, "adj_close": adj}
    if not rows:
        raise ValueError(f"{inst.symbol}: no daily bars")
    return list(rows.values())


def parse_hourly(payload: dict, inst: Instrument, now: datetime) -> list[dict]:
    """Return completed hourly bars, dropping the live bar and off-grid quote snapshots."""
    rows: dict[str, dict] = {}
    for epoch, bar, _ in _rows(payload, inst, "1h"):
        begin = datetime.fromtimestamp(epoch, UTC)
        if epoch % 1800 or begin + timedelta(hours=1) > now:
            continue
        key = begin.strftime("%Y-%m-%dT%H:%M:%SZ")
        rows[key] = {"start_utc": key, **bar}
    if not rows:
        raise ValueError(f"{inst.symbol}: no hourly bars")
    return list(rows.values())


def parse_contract(payload: dict, inst: Instrument, root: str, month: date, start: date,
                   now: datetime) -> list[dict]:
    """Completed daily sessions of one contract month, tagged with its future and month.

    `inst` is the contract (curves.months.contract_instrument), `root` the future's symbol.
    """
    rows = parse_daily(payload, inst, start, now)
    return [{**r, "root": root, "delivery": f"{month:%Y-%m}"} for r in rows]
