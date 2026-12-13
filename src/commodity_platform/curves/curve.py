"""Each future's curve: its shape today, how it has moved, and the history of its front.

Prices are settlements. Positions along the curve count from the front contract, the
nearest one whose last trading day has not passed: M1 is the front, M2 the next month,
and so on.

Sources, all real:
- the front month: its own stored settlement where there is one, otherwise the stored
  continuous series (daily_bars), from 2010. The two should agree; the quality check
  `front_contract` reports sessions where the continuous series has moved to another
  contract early, as the source's Brent series did on 11 December 2026;
- single contract months (futures_bars): every contract trading when the store is
  refreshed, with its history back to its listing. Expired contracts stay stored, but
  the source served none that had expired before the first refresh;
- EIA's settlements of contracts 2 and 3 for WTI, Henry Hub and diesel, from 2010 to
  5 April 2024, when EIA stopped publishing them.

So the front end of the curve (M2, M3) has a gap from April 2024 until the first stored
contracts reached it, and Brent's front end starts there. Points further out (M13)
reach back further, because today's contracts were already trading a year ago.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from .. import prices, queries, rolls
from ..config import Catalog, Instrument
from ..trading import contracts
from . import months

FLAT_BAND = 0.01              # within 1% of the front counts as flat
POINTS = (2, 3, 7, 13)        # curve positions compared with the front
STRIP_MONTHS = 12             # a calendar strip: the average of the first twelve months
MOVES = {"week_ago": pd.DateOffset(weeks=1), "month_ago": pd.DateOffset(months=1),
         "quarter_ago": pd.DateOffset(months=3), "year_ago": pd.DateOffset(years=1)}
SOURCES = {"front": "Front month", "contracts": "Stored contracts", "eia": "EIA"}


@dataclass
class Market:
    inst: Instrument
    front: pd.Series              # continuous front-month settlement, by session
    contracts: pd.DataFrame       # session x contract month: settlements
    fronts: pd.Series             # session -> front contract month
    eia: dict[int, pd.Series]     # curve position -> EIA's settlements of that contract

    @property
    def symbol(self) -> str:
        return self.inst.symbol

    @property
    def last(self) -> pd.Timestamp:
        return self.front.index[-1]


def curve_instruments(catalog: Catalog) -> list[Instrument]:
    return [i for i in catalog.instruments if i.contract_symbol]


def contract_table(conn: sqlite3.Connection, root: str, as_of: date | None) -> pd.DataFrame:
    cutoff = (as_of or date.max).isoformat()
    raw = pd.read_sql(
        "SELECT trade_date, delivery, close FROM futures_bars WHERE root = ? "
        "AND trade_date <= ?", conn, params=(root, cutoff), parse_dates=["trade_date"])
    if raw.empty:
        return pd.DataFrame(index=pd.DatetimeIndex([], name="trade_date"))
    raw["delivery"] = pd.to_datetime(raw.delivery + "-01")
    return raw.pivot(index="trade_date", columns="delivery", values="close").sort_index()


def load(conn: sqlite3.Connection, inst: Instrument, as_of: date | None = None) -> Market:
    bars = prices.bars_as_of(conn, inst.symbol, as_of)
    if bars.empty:
        raise ValueError(f"No {inst.symbol} prices stored: run `cplat refresh`")
    front = bars.close.rename(inst.symbol)
    eia = {k: queries.series(conn, sid, as_of)
           for k, sid in enumerate(inst.nearby_series, start=2)}
    return Market(inst, front, contract_table(conn, inst.symbol, as_of),
                  months.fronts(inst, front.index), eia)


def load_all(conn: sqlite3.Connection, catalog: Catalog,
             as_of: date | None = None) -> dict[str, Market]:
    return {i.symbol: load(conn, i, as_of) for i in curve_instruments(catalog)}


def _positions(m: Market) -> pd.DataFrame:
    """Every stored settlement on a session of the continuous series, with its curve
    position."""
    if m.contracts.empty:
        return pd.DataFrame(columns=["trade_date", "delivery", "close", "position"])
    table = m.contracts.reindex(m.front.index)
    long = table.stack().rename("close").reset_index()
    long.columns = ["trade_date", "delivery", "close"]
    front = m.fronts.reindex(long.trade_date).to_numpy()
    front = pd.DatetimeIndex(front)
    delivery = pd.DatetimeIndex(long.delivery)
    long["position"] = ((delivery.year - front.year) * 12
                        + (delivery.month - front.month) + 1)
    return long[long.position >= 1]


def nearby(m: Market, k: int, positions: pd.DataFrame | None = None) -> pd.DataFrame:
    """The settlement at curve position k on each session, and where it came from.
    Stored contracts come first. The continuous series fills the front, and EIA the
    second and third contracts, on sessions they do not cover."""
    long = _positions(m) if positions is None else positions
    stored = long[long.position == k].set_index("trade_date").close
    out = pd.DataFrame({"price": stored.reindex(m.front.index)})
    out["source"] = np.where(out.price.notna(), SOURCES["contracts"], None)
    fill = m.front if k == 1 else m.eia.get(k)
    if fill is not None:
        fill = fill.reindex(m.front.index)
        use = out.price.isna() & fill.notna()
        out.loc[use, "price"] = fill[use]
        out.loc[use, "source"] = SOURCES["front" if k == 1 else "eia"]
    return out


def curve_on(m: Market, day: pd.Timestamp) -> pd.Series:
    """The curve on a session: settlement by contract month, from the front month on.
    A front contract not stored that session (its last days are not requested) takes
    the continuous series' price."""
    if day not in m.front.index:
        raise ValueError(f"{m.symbol}: {day.date()} is not a stored session")
    first = m.fronts[day]
    row = (m.contracts.loc[day] if day in m.contracts.index
           else pd.Series(dtype=float, index=pd.DatetimeIndex([])))
    row = row[row.index >= first].dropna()
    if first not in row.index:
        row[first] = m.front[day]
    return row.sort_index().rename(m.symbol)


def spans(days: pd.DatetimeIndex, gap_days: int = 90) -> str:
    """Stretches of dates, split where none fall for more than `gap_days`: "Jan 2010 to
    Apr 2024 and Oct 2026 to Dec 2026"."""
    if days.empty:
        return "none"
    days = days.sort_values()
    breaks = np.flatnonzero((days[1:] - days[:-1]) > pd.Timedelta(days=gap_days))
    starts = [days[0], *days[breaks + 1]]
    ends = [*days[breaks], days[-1]]
    return " and ".join(f"{a:%b %Y}" if f"{a:%b %Y}" == f"{b:%b %Y}" else
                        f"{a:%b %Y} to {b:%b %Y}" for a, b in zip(starts, ends, strict=True))


def _on_or_before(index: pd.DatetimeIndex, day: pd.Timestamp) -> pd.Timestamp | None:
    at = index.searchsorted(day, side="right") - 1
    return index[at] if at >= 0 else None


def moves(m: Market) -> pd.DataFrame:
    """Today's curve against the same contract months a week, a month, three months and
    a year ago (the last session on or before each date). A month that was not trading
    yet, or not stored, is blank."""
    today = curve_on(m, m.last)
    out = pd.DataFrame({"delivery": today.index, "contract": [
        contracts.contract_code(m.symbol, d) for d in today.index], "price": today.values})
    for name, offset in MOVES.items():
        day = _on_or_before(m.front.index, m.last - offset)
        then = curve_on(m, day) if day is not None else pd.Series(dtype=float)
        out[name] = then.reindex(today.index).to_numpy()
        out[f"chg_{name}"] = out.price - out[name]
    out.insert(1, "position", np.arange(1, len(out) + 1))
    return out


def state(spread: float) -> str:
    """Contango when later months are dearer than the front, backwardation when cheaper."""
    if pd.isna(spread):
        return "Unknown"
    if spread > FLAT_BAND:
        return "Contango"
    if spread < -FLAT_BAND:
        return "Backwardation"
    return "Flat"


def structure(m: Market) -> dict:
    """The shape of the latest curve.

    later_vs_front: each point's premium over the front (positive in contango).
    carry_12m: what a long position rolled monthly earns over a year if the curve keeps
    its shape: M1/M13 - 1, since each month's roll buys at the next point and sells at the
    one before. It compares the same calendar month, so seasonality cancels.
    """
    curve = curve_on(m, m.last).to_numpy()
    point = {k: curve[k - 1] if len(curve) >= k else np.nan for k in (1, *POINTS)}
    out = {"symbol": m.symbol, "date": m.last.date(), "contracts": len(curve),
           "m1": point[1]}
    for k in POINTS:
        out[f"m{k}"] = point[k]
        out[f"m{k}_vs_m1"] = point[k] / point[1] - 1
    out["carry_12m"] = point[1] / point[13] - 1
    out["roll_yield_1m"] = (point[1] / point[2] - 1) * 12
    out["strip_12m"] = curve[:STRIP_MONTHS].mean() if len(curve) >= STRIP_MONTHS else np.nan
    out["front_state"] = state(out["m2_vs_m1"])
    out["state"] = state(out["m13_vs_m1"])
    return out


def history(m: Market) -> pd.DataFrame:
    """The front end on every session: M1, M2, M3 and M13, and each against M1."""
    long = _positions(m)
    first = nearby(m, 1, long).price
    out = pd.DataFrame({"m1": first})
    for k in (2, 3, 13):
        point = nearby(m, k, long)
        out[f"m{k}"] = point.price
        out[f"m{k}_vs_m1"] = point.price / first - 1
        if k == 2:
            out["source_m2"] = point.source
    return out


def m2_sources(m: Market, h: pd.DataFrame | None = None) -> str:
    """Where contract 2's history comes from: "EIA Jan 2010 to Apr 2024; stored
    contracts Oct 2026 to Dec 2026"."""
    h = history(m) if h is None else h
    parts = [f"{label} {spans(h.index[h.source_m2 == SOURCES[key]])}"
             for key, label in (("eia", "EIA"), ("contracts", "stored contracts"))
             if (h.source_m2 == SOURCES[key]).any()]
    return "; ".join(parts) or "none stored"


def spreads(m: Market) -> pd.DataFrame:
    """Calendar spreads, front minus later point, in price: positive in backwardation.
    Today, a week ago and a month ago, each on its own session's curve."""
    long = _positions(m)
    points = {k: nearby(m, k, long).price for k in (1, *POINTS)}
    rows = []
    for k in POINTS:
        spread = points[1] - points[k]
        row = {"symbol": m.symbol, "spread": f"M1-M{k}", "unit": m.inst.unit,
               "today": spread.iloc[-1], "pct_of_front": spread.iloc[-1] / points[1].iloc[-1]}
        for name in ("week_ago", "month_ago"):
            day = _on_or_before(m.front.index, m.last - MOVES[name])
            row[name] = spread.get(day, np.nan) if day is not None else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def fixed_spread(m: Market, near: pd.Timestamp, far: pd.Timestamp) -> pd.Series:
    """Two named contract months, near minus far, on every session both settled."""
    if near not in m.contracts or far not in m.contracts:
        return pd.Series(dtype=float)
    out = (m.contracts[near] - m.contracts[far]).dropna()
    return out.rename(f"{contracts.contract_code(m.symbol, near)}-"
                      f"{contracts.contract_code(m.symbol, far)}")


def winter_spread(m: Market) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """The next March and April contracts both on the curve: the gas market's bet on
    how tight storage gets at the end of winter."""
    curve = curve_on(m, m.last)
    for month in curve.index:
        april = month + pd.DateOffset(months=1)
        if month.month == 3 and april in curve.index:
            return month, april
    return None


def brent_wti(markets: dict[str, Market]) -> pd.DataFrame:
    """Brent minus WTI for the same delivery month, on the latest session both settled.
    Brent's contract for a month stops trading a month before WTI's."""
    if "BZ" not in markets or "CL" not in markets:
        return pd.DataFrame()
    bz, cl = markets["BZ"], markets["CL"]
    day = min(bz.last, cl.last)
    b, w = curve_on(bz, _on_or_before(bz.front.index, day)), curve_on(
        cl, _on_or_before(cl.front.index, day))
    both = pd.concat([b.rename("brent"), w.rename("wti")], axis=1).dropna()
    both["spread"] = both.brent - both.wti
    both.index.name = "delivery"
    out = both.reset_index()
    out.insert(0, "date", day.date())
    return out


def rolled_returns(m: Market, sessions: pd.DatetimeIndex | None = None) -> pd.Series:
    """Returns a position earns in the sessions the backtests skip around each expiry,
    had it rolled into contract 2 at the close three sessions before expiry instead of
    stepping aside. NaN where contract 2's settlement is not stored.

    Before and on the last trading day the position is in contract 2; after it, that
    contract is the front month. Each return compares one contract with itself.
    """
    sessions = m.front.index if sessions is None else sessions
    blocked = contracts.blocked_sessions(m.inst, sessions)
    long = _positions(m)
    second, front = nearby(m, 2, long).price, nearby(m, 1, long).price
    out = pd.Series(np.nan, index=blocked, name=m.symbol)
    for expiry in rolls.expiries(m.inst.expiry_rule, sessions):
        i = sessions.get_loc(expiry)
        for p in range(max(1, i - contracts.NO_TRADE_BEFORE_EXPIRY),
                       min(len(sessions), i + rolls.UNUSABLE_SESSIONS[m.inst.expiry_rule] + 1)):
            day, before = sessions[p], sessions[p - 1]
            if day not in out.index:
                continue
            now = second.get(day) if p <= i else front.get(day)
            then = second.get(before) if p - 1 <= i else front.get(before)
            if now is not None and then is not None and then > 0:
                out[day] = now / then - 1
    return out


@dataclass
class Curves:
    as_of: date | None
    markets: dict[str, Market]

    @property
    def last(self) -> pd.Timestamp:
        return max(m.last for m in self.markets.values())


def run(conn: sqlite3.Connection, catalog: Catalog, as_of: date | None = None) -> Curves:
    markets = load_all(conn, catalog, as_of)
    if not markets:
        raise ValueError("No futures in the catalog have a contract_symbol")
    for m in markets.values():
        if m.last not in m.contracts.index:
            raise ValueError(f"No {m.symbol} contract months stored for {m.last.date()}: "
                             "run `cplat refresh`")
    return Curves(as_of, markets)
