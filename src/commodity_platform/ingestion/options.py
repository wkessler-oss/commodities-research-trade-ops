"""Option chains on the modeled companies' shares, from Nasdaq's public quote API.

The API is unofficial and gives quotes only as they stand now, with no history and no
implied volatility. So each refresh stores the chain as one snapshot, and the history
builds up a trading day at a time. Implied volatilities are computed from the quotes in
`equity.options`.
"""

from __future__ import annotations

import re
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import requests

from ..config import Instrument
from .http import get

URL = "https://api.nasdaq.com/api/quote/{ticker}/option-chain"
NEW_YORK = ZoneInfo("America/New_York")
OPEN = time(9, 30)
HORIZON_DAYS = 400              # expiries out to about thirteen months
# The 13-week Treasury bill yield (discount basis, percent), to discount option payoffs.
RATE_SERIES = "IRX"
RATE = Instrument(symbol=RATE_SERIES, source_symbol="^IRX",
                  name="13-week Treasury bill yield", asset_class="rate", commodity="rate",
                  unit="percent", multiplier=1, tick=0.001)
_LAST = re.compile(r"\$([\d,]+(?:\.\d+)?)")


def snapshot_date(now: datetime) -> date:
    """The trading day the quotes belong to: today in New York once the market has opened,
    else the weekday before. Exchange holidays are not known, so a fetch on one is filed
    under that day, with the previous session's quotes."""
    local = now.astimezone(NEW_YORK)
    day = local.date()
    if local.time() < OPEN:
        day -= timedelta(days=1)
    while day.weekday() >= 5:
        day -= timedelta(days=1)
    return day


def fetch(session: requests.Session, ticker: str, now: datetime) -> dict:
    today = now.astimezone(NEW_YORK).date()
    return get(session, URL.format(ticker=ticker), assetclass="stocks", limit=10000,
               fromdate=today.isoformat(),
               todate=(today + timedelta(days=HORIZON_DAYS)).isoformat(),
               excode="oprac", callput="callput", money="all", type="all").json()


def _number(text: str | None) -> float | None:
    if text is None:
        return None
    text = text.strip().replace(",", "")
    if text in ("", "--", "N/A"):
        return None
    return float(text)


def parse(payload: dict, ticker: str, now: datetime) -> list[dict]:
    """One row per expiry, strike and right (call or put), filed under today's snapshot."""
    data = payload.get("data")
    if not data or not data.get("table") or not data["table"].get("rows"):
        status = (payload.get("status") or {}).get("bCodeMessage")
        raise ValueError(f"{ticker}: no option chain ({status or 'empty response'})")
    found = _LAST.search(data.get("lastTrade") or "")
    if not found:
        raise ValueError(f"{ticker}: no underlying price in {data.get('lastTrade')!r}")
    underlying = float(found.group(1).replace(",", ""))
    snap = snapshot_date(now).isoformat()
    fetched = now.astimezone(ZoneInfo("UTC")).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows: dict[str, dict] = {}
    expiry = None
    for r in data["table"]["rows"]:
        if r.get("expirygroup"):
            expiry = datetime.strptime(r["expirygroup"], "%B %d, %Y").date().isoformat()
            continue
        strike = _number(r.get("strike"))
        if expiry is None or strike is None:
            raise ValueError(f"{ticker}: option row without an expiry or strike: {r}")
        for right, side in (("C", "c_"), ("P", "p_")):
            key = f"{snap}:{expiry}:{right}:{strike:.3f}"
            rows[key] = {
                "quote_key": key, "snapshot_date": snap, "fetched_at": fetched,
                "underlying": underlying, "expiry": expiry, "option_right": right,
                "strike": strike, "bid": _number(r.get(side + "Bid")),
                "ask": _number(r.get(side + "Ask")), "last": _number(r.get(side + "Last")),
                "volume": _number(r.get(side + "Volume")),
                "open_interest": _number(r.get(side + "Openinterest")),
            }
    quoted = sum(r["bid"] is not None and r["ask"] is not None for r in rows.values())
    if not quoted:
        raise ValueError(f"{ticker}: {len(rows)} options but none with a bid and an ask")
    return list(rows.values())
