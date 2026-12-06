"""Execution quality: what each simulated order cost against real market benchmarks.

The orders and fills are simulated; every benchmark comes from stored market data. Costs
are in basis points of the benchmark, signed so that a positive number is a cost: buying
above it, or selling below it.

- **Arrival.** The open of the hourly bar the order arrived in: the price when the
  decision was made. The standard measure of what trading cost.
- **Interval VWAP.** Volume-weighted average of the hourly bars the order worked in,
  from its arrival to its last fill, each bar at its typical price (high + low + close)/3.
  Measures the trading against the market at the same time.
- **Day VWAP** over the day session, and the **close**, the day's settlement or closing
  price, a post-trade check.
- **Range position.** Where the average price sits in the high-low range of the bars it
  worked in: 0 the best price available, 1 the worst.
- **Implementation shortfall.** Cost against arrival on what was filled, plus the move
  to the close on what was not, over the whole order at arrival: the price of not
  finishing. Limit orders trade cheaper but miss more.
- **Participation.** Quantity filled over the market's volume in the same bars, and order
  size against average daily volume.

Bars are hourly, so the interval benchmarks cover whole hours even for an order that
worked for minutes.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import queries
from ..config import Catalog
from ..trading import blotter
from ..trading.simulate import SESSIONS, Bar, session_bars

ADV_SESSIONS = 20
OUTLIER_Z = 3.5          # robust z-score (median and MAD) beyond which a cost is flagged
HIGH_PARTICIPATION = 0.2
PCT_ADV_BUCKETS = [(0.0, 0.001, "under 0.1% of ADV"), (0.001, 0.01, "0.1-1% of ADV"),
                   (0.01, np.inf, "over 1% of ADV")]
DONE = {"FILLED", "CANCELLED"}


@dataclass
class Market:
    """Real market data for the instruments the desk traded."""

    bars: dict[str, dict[pd.Timestamp, list[Bar]]]   # day-session hourly bars by day
    daily: dict[str, pd.DataFrame]


def load_market(conn: sqlite3.Connection, catalog: Catalog) -> Market:
    insts = {i.symbol: i for i in catalog.instruments}
    return Market(
        bars={s: session_bars(queries.hourly_bars(conn, s), i) for s, i in insts.items()},
        daily={s: queries.daily_bars(conn, s) for s in insts},
    )


def vwap(bars: list[Bar]) -> float:
    """Volume-weighted typical price, (high + low + close) / 3, of the bars."""
    volume = np.array([b.volume for b in bars], float)
    typical = np.array([(b.high + b.low + b.close) / 3 for b in bars], float)
    return float((typical * volume).sum() / volume.sum()) if volume.sum() > 0 else np.nan


def cost_bps(side: int, price: float, benchmark: float) -> float:
    """Positive when the price is worse than the benchmark for that side."""
    return side * (price - benchmark) / benchmark * 1e4


def interval(day_bars: list[Bar], start: pd.Timestamp, end: pd.Timestamp) -> list[Bar]:
    """The bars an order worked in: those that end after it arrived and start by its
    last fill."""
    return [b for b in day_bars if b.end > start and b.start <= end]


def adv(daily: pd.DataFrame, day: pd.Timestamp, sessions: int = ADV_SESSIONS) -> float:
    """Average daily volume over the sessions before `day`, so it was known that morning."""
    before = daily.volume[daily.index < day].tail(sessions)
    return float(before.mean()) if len(before) else np.nan


def order_costs(conn: sqlite3.Connection, catalog: Catalog,
                market: Market | None = None) -> pd.DataFrame:
    """One row per finished order (filled, or cancelled at the close) with its costs."""
    market = market or load_market(conn, catalog)
    mult = {i.symbol: i.multiplier for i in catalog.instruments}
    orders = blotter.orders(conn)
    rows = []
    for o in orders[orders.status.isin(DONE)].itertuples():
        day = pd.Timestamp(o.trade_date)
        side = 1 if o.side == "BUY" else -1
        daily = market.daily[o.symbol]
        close = float(daily.close.get(day, np.nan))
        day_bars = market.bars[o.symbol].get(day, [])
        row = {
            "order_id": o.order_id, "trade_date": o.trade_date, "symbol": o.symbol,
            "side": o.side, "order_type": o.order_type, "broker": o.broker,
            "trader": o.trader, "quantity": o.quantity, "filled": o.filled,
            "fill_rate": o.filled / o.quantity, "arrival_price": o.arrival_price,
            "avg_price": o.avg_price, "day_vwap": vwap(day_bars), "close": close,
            "adv": adv(daily, day),
        }
        row["pct_adv"] = o.quantity / row["adv"] if row["adv"] else np.nan
        arrival_value = o.arrival_price * o.quantity * mult[o.symbol]
        unfilled = o.quantity - o.filled
        missed = side * (close - o.arrival_price) * unfilled * mult[o.symbol]
        if o.filled > 0:
            start, end = pd.Timestamp(o.arrival_utc), pd.Timestamp(o.last_fill_utc)
            worked = interval(day_bars, start, end)
            low = min(b.low for b in worked)
            high = max(b.high for b in worked)
            volume = sum(b.volume for b in worked)
            spent = side * (o.avg_price - o.arrival_price) * o.filled * mult[o.symbol]
            row |= {
                "interval_vwap": vwap(worked), "interval_low": low, "interval_high": high,
                "bars": len(worked), "minutes": (end - start).total_seconds() / 60,
                "market_volume": volume,
                "participation": o.filled / volume if volume > 0 else np.nan,
                "notional": o.avg_price * o.filled * mult[o.symbol],
                "arrival_bps": cost_bps(side, o.avg_price, o.arrival_price),
                "interval_vwap_bps": cost_bps(side, o.avg_price, vwap(worked)),
                "day_vwap_bps": cost_bps(side, o.avg_price, row["day_vwap"]),
                "close_bps": cost_bps(side, o.avg_price, close),
                "range_position": ((o.avg_price - low if side == 1 else high - o.avg_price)
                                   / (high - low) if high > low else np.nan),
                "arrival_cost_usd": spent,
            }
        else:
            spent = 0.0
        row["arrival_value"] = arrival_value
        row["shortfall_usd"] = spent + missed
        row["shortfall_bps"] = (spent + missed) / arrival_value * 1e4
        rows.append(row)
    columns = ["order_id", "trade_date", "symbol", "side", "order_type", "broker", "trader",
               "quantity", "filled", "fill_rate", "arrival_price", "avg_price",
               "interval_vwap", "day_vwap", "close", "interval_low", "interval_high", "bars",
               "minutes", "market_volume", "participation", "adv", "pct_adv", "notional",
               "arrival_bps", "interval_vwap_bps", "day_vwap_bps", "close_bps",
               "range_position", "shortfall_bps", "arrival_value", "arrival_cost_usd",
               "shortfall_usd"]
    return pd.DataFrame(rows).reindex(columns=columns)


def size_bucket(pct_adv: pd.Series) -> pd.Series:
    out = pd.Series("", index=pct_adv.index)
    for low, high, label in PCT_ADV_BUCKETS:
        out[(pct_adv >= low) & (pct_adv < high)] = label
    return out


def _weighted(values: pd.Series, weights: pd.Series) -> float:
    ok = values.notna() & weights.notna() & (weights > 0)
    return float(np.average(values[ok], weights=weights[ok])) if ok.any() else np.nan


def summary(costs: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    """Costs per group. Execution costs are weighted by filled notional, shortfall by the
    order's value at arrival, so large orders count for more."""
    groups = [("All", costs)] if by is None else list(costs.groupby(by))
    rows = []
    for key, g in groups:
        filled = g[g.filled > 0]
        rows.append({
            "group": key, "orders": len(g), "filled_orders": len(filled),
            "fill_rate": g.filled.sum() / g.quantity.sum() if len(g) else np.nan,
            "notional": filled.notional.sum(),
            "arrival_bps": _weighted(filled.arrival_bps, filled.notional),
            "interval_vwap_bps": _weighted(filled.interval_vwap_bps, filled.notional),
            "day_vwap_bps": _weighted(filled.day_vwap_bps, filled.notional),
            "close_bps": _weighted(filled.close_bps, filled.notional),
            "shortfall_bps": _weighted(g.shortfall_bps, g.arrival_value),
            "beat_vwap": (filled.interval_vwap_bps < 0).mean() if len(filled) else np.nan,
            "range_position": filled.range_position.median(),
            "participation": filled.participation.median(),
            "arrival_cost_usd": filled.arrival_cost_usd.sum(),
            "shortfall_usd": g.shortfall_usd.sum(),
        })
    out = pd.DataFrame(rows)
    return out.rename(columns={"group": by or "group"})


def outliers(costs: pd.DataFrame, z: float = OUTLIER_Z) -> pd.DataFrame:
    """Orders that traded far from the market at the time, or took a large share of it.

    The first rule scores cost against interval VWAP, which takes out the market's own
    move, against the instrument's usual by a robust z-score: distance from the median
    over the median absolute deviation, scaled to match a standard deviation.
    """
    rows = []
    filled = costs[costs.filled > 0]
    for symbol, g in filled.groupby("symbol"):
        median = g.interval_vwap_bps.median()
        mad = (g.interval_vwap_bps - median).abs().median()
        if mad == 0 or np.isnan(mad):
            continue
        score = 0.6745 * (g.interval_vwap_bps - median) / mad
        for o, s in zip(g.itertuples(), score, strict=True):
            if abs(s) > z:
                rows.append({"order_id": o.order_id, "symbol": symbol, "side": o.side,
                             "rule": "cost vs interval VWAP", "value": o.interval_vwap_bps,
                             "typical": median, "score": s, "notional": o.notional})
    for o in filled[filled.participation > HIGH_PARTICIPATION].itertuples():
        rows.append({"order_id": o.order_id, "symbol": o.symbol, "side": o.side,
                     "rule": "participation", "value": o.participation,
                     "typical": filled[filled.symbol == o.symbol].participation.median(),
                     "score": np.nan, "notional": o.notional})
    columns = ["order_id", "symbol", "side", "rule", "value", "typical", "score", "notional"]
    return pd.DataFrame(rows, columns=columns)


def liquidity(costs: pd.DataFrame, market: Market, catalog: Catalog) -> pd.DataFrame:
    """Per instrument: how much trades, how far it moves in an hour, and how big the
    desk's orders were against that, over the days the desk traded."""
    days = pd.to_datetime(costs.trade_date)
    first, last = days.min(), days.max()
    rows = []
    for inst in catalog.instruments:
        s = inst.symbol
        bars = [b for d, bs in market.bars[s].items() if first <= d <= last for b in bs]
        mine = costs[costs.symbol == s]
        if not bars or mine.empty:
            continue
        rng = [(b.high - b.low) / ((b.high + b.low) / 2) * 1e4 for b in bars]
        rows.append({
            "symbol": s, "unit": "contracts" if inst.asset_class == "future" else "shares",
            "adv": adv(market.daily[s], last + pd.Timedelta(days=1)),
            "hourly_volume": float(np.median([b.volume for b in bars])),
            "hourly_range_bps": float(np.median(rng)),
            "orders": len(mine), "median_order": mine.quantity.median(),
            "median_pct_adv": mine.pct_adv.median(), "max_pct_adv": mine.pct_adv.max(),
            "median_participation": mine.participation.median(),
            "max_participation": mine.participation.max(),
        })
    return pd.DataFrame(rows)


def volume_profile(market: Market, catalog: Catalog, first: pd.Timestamp,
                   last: pd.Timestamp) -> pd.DataFrame:
    """Share of each instrument's day-session volume by local hour of the bar's start."""
    out = {}
    for inst in catalog.instruments:
        tz = SESSIONS[inst.asset_class][0]
        bars = [b for d, bs in market.bars[inst.symbol].items() if first <= d <= last
                for b in bs]
        if not bars:
            continue
        hours = pd.Series([b.volume for b in bars],
                          index=[b.start.tz_convert(tz).strftime("%H:00") for b in bars])
        by_hour = hours.groupby(level=0).sum()
        out[inst.symbol] = by_hour / by_hour.sum()
    return pd.DataFrame(out).rename_axis("hour").sort_index()
