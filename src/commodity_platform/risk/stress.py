"""Stress tests: the desk's positions revalued under past shocks and made-up curve moves.

VaR answers what a normal bad day costs. Stress tests ask what an extreme one would,
using scenarios in config/stress.toml.

- **Historical replays.** Real price moves over a past window, applied to today's
  positions one session at a time. A futures position moves like the contract that held
  its place on the curve then: the front month like the front month, the second like
  the second. Settlements of the second and third contracts come from the stored
  contract months, or from EIA's series to April 2024 (curves/curve.py). Later months
  move like the third, and a month with no history then moves like the nearest one
  before it. On the session after an expiry the front month is a new contract, so its
  move is measured from that contract's settlement the day before, which was the second
  month's. A move that cannot be measured like for like counts as none, and is counted
  as a gap. ETFs move by their distribution-adjusted returns.
- **Curve shocks.** Each futures contract moves by its place on the curve or its
  delivery month. ETFs that hold a future move like its front month.

The result for each scenario is the desk's worst point along the replay (for a shock,
its only point) and where it ended.
"""

from __future__ import annotations

import json
import sqlite3
import tomllib
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .. import prices, queries, rolls
from ..config import ROOT, Catalog
from ..curves import curve as cv
from ..trading.contracts import contract_month

STRESS_PATH = ROOT / "config" / "stress.toml"
MAX_POSITION = 3          # curve positions with their own history
TILT_SPAN = 13            # a tilt runs from the front month to the 13th
KINDS = {"parallel", "tilt", "months"}


@dataclass(frozen=True)
class Historical:
    name: str
    start: date
    end: date
    moves: str                      # "return" or "price"
    note: str = ""
    kind: str = "historical"


@dataclass(frozen=True)
class CurveShock:
    name: str
    kind: str                       # "parallel", "tilt" or "months"
    size: float = 0.0
    near: float = 0.0
    far: float = 0.0
    months: dict[int, float] = field(default_factory=dict)
    futures: tuple[str, ...] = ()   # empty: every future
    note: str = ""

    def move(self, symbol: str, position: int, delivery: pd.Timestamp) -> float:
        """The fractional move of one contract."""
        if self.futures and symbol not in self.futures:
            return 0.0
        if self.kind == "parallel":
            return self.size
        if self.kind == "tilt":
            share = min(max(position - 1, 0), TILT_SPAN - 1) / (TILT_SPAN - 1)
            return self.near + (self.far - self.near) * share
        return self.months.get(delivery.month, 0.0)

    def describe(self) -> str:
        if self.kind == "parallel":
            return f"every month {self.size:+.0%}"
        if self.kind == "tilt":
            return f"front month {self.near:+.0%}, 13th month {self.far:+.0%}"
        moves = ", ".join(f"{pd.Timestamp(2000, m, 1):%b} {v:+.0%}"
                          for m, v in sorted(self.months.items()))
        return moves


@dataclass(frozen=True)
class Scenarios:
    historical: tuple[Historical, ...]
    curve: tuple[CurveShock, ...]
    etf_follows: dict[str, str]

    @property
    def all(self) -> list[Historical | CurveShock]:
        return [*self.historical, *self.curve]


def load(path: Path = STRESS_PATH, catalog: Catalog | None = None) -> Scenarios:
    raw = tomllib.loads(path.read_text())
    historical = []
    for h in raw.get("historical", []):
        if h["moves"] not in ("return", "price"):
            raise ValueError(f"{h['name']}: moves must be 'return' or 'price'")
        if not isinstance(h["start"], date) or not h["start"] < h["end"]:
            raise ValueError(f"{h['name']}: start must be a date before end")
        historical.append(Historical(h["name"], h["start"], h["end"], h["moves"],
                                     " ".join(h.get("note", "").split())))
    curve = []
    for c in raw.get("curve", []):
        if c["kind"] not in KINDS:
            raise ValueError(f"{c['name']}: kind must be one of {sorted(KINDS)}")
        months = {int(k): float(v) for k, v in c.get("months", {}).items()}
        if any(not 1 <= m <= 12 for m in months):
            raise ValueError(f"{c['name']}: months are 1 to 12")
        curve.append(CurveShock(c["name"], c["kind"], float(c.get("size", 0)),
                                float(c.get("near", 0)), float(c.get("far", 0)), months,
                                tuple(c.get("futures", ())),
                                " ".join(c.get("note", "").split())))
    names = [s.name for s in [*historical, *curve]]
    if len(set(names)) != len(names):
        raise ValueError("scenario names must be unique")
    follows = dict(raw.get("etf_follows", {}))
    if catalog is not None:
        futures = {i.symbol for i in catalog.instruments if i.asset_class == "future"}
        etfs = {i.symbol for i in catalog.instruments if i.asset_class == "etf"}
        for c in curve:
            if set(c.futures) - futures:
                raise ValueError(f"{c.name}: unknown futures {sorted(set(c.futures) - futures)}")
        for etf, fut in follows.items():
            if etf not in etfs or fut not in futures:
                raise ValueError(f"etf_follows: {etf} = {fut} is not an ETF and a future")
    return Scenarios(tuple(historical), tuple(curve), follows)


def from_json(text: str) -> Scenarios:
    """Scenarios as stored with a risk run (risk/run.py)."""
    raw = json.loads(text)
    historical = tuple(Historical(h["name"], date.fromisoformat(h["start"]),
                                  date.fromisoformat(h["end"]), h["moves"], h["note"])
                       for h in raw["historical"])
    curve = tuple(CurveShock(c["name"], c["kind"], c["size"], c["near"], c["far"],
                             {int(k): v for k, v in c["months"].items()},
                             tuple(c["futures"]), c["note"]) for c in raw["curve"])
    return Scenarios(historical, curve, raw["etf_follows"])


def to_json(scenarios: Scenarios) -> str:
    return json.dumps({"historical": [asdict(h) for h in scenarios.historical],
                       "curve": [asdict(c) for c in scenarios.curve],
                       "etf_follows": scenarios.etf_follows}, default=str)


def describe(s: Historical | CurveShock) -> str:
    if isinstance(s, Historical):
        unit = "dollar price changes" if s.moves == "price" else "percentage moves"
        return f"{s.start} to {s.end}, {unit}"
    where = ", ".join(s.futures) if s.futures else "every future"
    return f"{where}: {s.describe()}"


# --- historical moves -----------------------------------------------------------------


def daily_moves(levels: dict[int, pd.Series], k: int, roll_days: pd.DatetimeIndex,
                mode: str) -> pd.Series:
    """Daily move of curve position k, like for like: on a roll session, from the next
    position's settlement the day before, which was the same contract. NaN where it
    cannot be measured, or for a return, to or from a price at or below zero."""
    now = levels[k]
    before = now.shift()
    after_roll = now.index.isin(roll_days)
    nxt = levels.get(k + 1)
    before = before.where(~after_roll, nxt.shift() if nxt is not None else np.nan)
    if mode == "price":
        return now - before
    return (now / before - 1).where((before > 0) & (now > 0))


def position_levels(m: cv.Market) -> dict[int, pd.Series]:
    long = cv._positions(m)
    return {k: cv.nearby(m, k, long).price for k in range(1, MAX_POSITION + 2)}


@dataclass
class Replay:
    """Cumulative moves through a replay, one column per instrument and curve position
    (futures) or per ETF, by session. Price changes or fractional returns as `mode`."""
    scenario: Historical
    cumulative: pd.DataFrame
    gaps: pd.Series                 # sessions with no like-for-like move, per column
    fallback: dict[str, int]        # column -> the position whose moves it borrowed


def historical_path(markets: dict[str, cv.Market], etf_returns: dict[str, pd.Series],
                    s: Historical) -> Replay:
    start, end = pd.Timestamp(s.start), pd.Timestamp(s.end)
    columns, gaps, fallback = {}, {}, {}
    for symbol, m in markets.items():
        levels = position_levels(m)
        roll_days = rolls.roll_sessions(m.inst.expiry_rule, m.front.index)
        window = m.front.index[(m.front.index > start) & (m.front.index <= end)]
        borrowed = None
        for k in range(1, MAX_POSITION + 1):
            moves = daily_moves(levels, k, roll_days, s.moves).reindex(window)
            if moves.isna().all() and borrowed is not None:
                moves, source = borrowed
                fallback[f"{symbol}{k}"] = source
            else:
                borrowed = (moves, k)
            columns[f"{symbol}{k}"] = moves
            gaps[f"{symbol}{k}"] = int(moves.isna().sum())
    for symbol, r in etf_returns.items():
        moves = r[(r.index > start) & (r.index <= end)]
        columns[symbol] = moves
        gaps[symbol] = int(moves.isna().sum())
    frame = pd.DataFrame(columns).sort_index()
    for c in frame.columns:
        mode = s.moves if c not in etf_returns else "return"
        filled = frame[c].fillna(0.0)       # no move on a gap, or a holiday elsewhere
        frame[c] = filled.cumsum() if mode == "price" else (1 + filled).cumprod() - 1
    if frame.empty:
        raise ValueError(f"{s.name}: no stored prices between {s.start} and {s.end}")
    return Replay(s, frame, pd.Series(gaps), fallback)


# --- revaluation ----------------------------------------------------------------------


@dataclass
class Inputs:
    scenarios: Scenarios
    markets: dict[str, cv.Market]
    paths: dict[str, Replay]
    multipliers: dict[str, float]
    etfs: set[str]


def inputs(conn: sqlite3.Connection, catalog: Catalog,
           scenarios: Scenarios | None = None) -> Inputs:
    scenarios = scenarios or load(catalog=catalog)
    markets = cv.load_all(conn, catalog)
    etfs = {i.symbol for i in catalog.instruments if i.asset_class == "etf"}
    etf_returns = {i.symbol: prices.daily_returns(queries.daily_bars(conn, i.symbol), i)
                   for i in catalog.instruments if i.symbol in etfs}
    paths = {s.name: historical_path(markets, etf_returns, s) for s in scenarios.historical}
    return Inputs(scenarios, markets, paths,
                  {i.symbol: i.multiplier for i in catalog.instruments}, etfs)


def curve_positions(positions: pd.DataFrame, markets: dict[str, cv.Market]) -> pd.DataFrame:
    """Each futures position's delivery month and place on the curve that day."""
    out = positions.copy()
    is_future = out.symbol.isin(markets)
    delivery, position = [], []
    for row in out.itertuples():
        if row.symbol not in markets:
            delivery.append(pd.NaT)
            position.append(0)
            continue
        m = markets[row.symbol]
        month = contract_month(row.key, row.symbol)
        fronts = m.fronts[m.fronts.index <= row.date]
        front = fronts.iloc[-1] if len(fronts) else month
        delivery.append(month)
        position.append((month.year - front.year) * 12 + month.month - front.month + 1)
    out["delivery"] = delivery
    out["position"] = np.where(is_future, position, 0)
    return out


def _value_moves(pos: pd.DataFrame, moves: pd.DataFrame, modes: dict[str, str],
                 multipliers: dict[str, float]) -> pd.DataFrame:
    """P&L of each position (columns) at each step of `moves` (rows). Each position
    reads the column named in pos.column."""
    out = {}
    for i, row in enumerate(pos.itertuples()):
        path = moves[row.column] if row.column in moves else pd.Series(0.0, moves.index)
        if modes.get(row.column, "return") == "price":
            out[i] = row.quantity * multipliers[row.symbol] * path
        else:
            out[i] = row.market_value * path
    return pd.DataFrame(out, index=moves.index)


def historical_on(pos: pd.DataFrame, path: Replay, multipliers: dict[str, float]
                  ) -> pd.DataFrame:
    """P&L per position (columns) at each session of a replay."""
    pos = pos.assign(column=[s if p == 0 else f"{s}{min(p, MAX_POSITION)}"
                             for s, p in zip(pos.symbol, pos.position, strict=True)])
    modes = {c: path.scenario.moves for c in path.cumulative.columns if c[-1].isdigit()}
    return _value_moves(pos, path.cumulative, modes, multipliers)


def shock_moves(pos: pd.DataFrame, s: CurveShock, follows: dict[str, str],
                markets: dict[str, cv.Market]) -> np.ndarray:
    """The fractional move of each position under a curve shock."""
    out = np.zeros(len(pos))
    for i, row in enumerate(pos.itertuples()):
        if row.position > 0:
            out[i] = s.move(row.symbol, row.position, row.delivery)
        elif row.symbol in follows:
            fut = follows[row.symbol]
            fronts = markets[fut].fronts
            front = fronts[fronts.index <= row.date]
            if len(front):
                out[i] = s.move(fut, 1, front.iloc[-1])
    return out


@dataclass
class Result:
    summary: pd.DataFrame    # date, scenario, kind, pnl_worst, worst_on, pnl_end,
                             # futures_worst, gross_after
    by_symbol: pd.DataFrame  # date, scenario, symbol, pnl (at the worst point)
    path: pd.DataFrame       # last date only: scenario, day, pnl


def run(positions: pd.DataFrame, x: Inputs) -> Result:
    """Every scenario on every day's closing positions."""
    pos_all = curve_positions(positions, x.markets)
    rows, symbol_rows, path_rows = [], [], []
    last = pos_all.date.max() if len(pos_all) else None
    for day, pos in pos_all.groupby("date"):
        pos = pos.reset_index(drop=True)
        is_future = pos.position.to_numpy() > 0
        for s in x.scenarios.all:
            if isinstance(s, Historical):
                each = historical_on(pos, x.paths[s.name], x.multipliers)
                total = each.sum(axis=1)
                step = total.idxmin()
                at = each.loc[step]
                worst_on, end = step, float(total.iloc[-1])
                if day == last:
                    path_rows += [(s.name, d, float(v)) for d, v in total.items()]
            else:
                move = shock_moves(pos, s, x.scenarios.etf_follows, x.markets)
                at = pd.Series(pos.market_value.to_numpy() * move)
                worst_on, end = pd.NaT, float(at.sum())
            after = (pos.market_value + at.to_numpy()).abs().sum()
            rows.append((day, s.name, s.kind, float(at.sum()), worst_on, end,
                         float(at[is_future].sum()), float(after)))
            for symbol, v in at.groupby(pos.symbol.to_numpy()).sum().items():
                symbol_rows.append((day, s.name, symbol, float(v)))
    summary = pd.DataFrame(rows, columns=["date", "scenario", "kind", "pnl_worst",
                                          "worst_on", "pnl_end", "futures_worst",
                                          "gross_after"])
    return Result(summary,
                  pd.DataFrame(symbol_rows, columns=["date", "scenario", "symbol", "pnl"]),
                  pd.DataFrame(path_rows, columns=["scenario", "day", "pnl"]))


def scenario_moves(x: Inputs) -> pd.DataFrame:
    """What each scenario does to each instrument: for a replay, the front month's (or
    ETF's) move at the end and at its extremes, and the gaps; for a curve shock, the
    move of the 1st, 2nd, 3rd, 6th and 12th months."""
    rows = []
    for s in x.scenarios.historical:
        p = x.paths[s.name]
        for column in p.cumulative.columns:
            symbol, k = (column[:-1], int(column[-1])) if column[-1].isdigit() else (column, 0)
            if k > 1:
                continue
            c = p.cumulative[column]
            mode = s.moves if k else "return"
            rows.append({"scenario": s.name, "symbol": symbol, "measure": mode,
                         "end": c.iloc[-1], "low": c.min(), "high": c.max(),
                         "gaps": int(p.gaps[column]), "sessions": len(c)})
    for s in x.scenarios.curve:
        for symbol, m in x.markets.items():
            front = m.fronts.iloc[-1]
            row = {"scenario": s.name, "symbol": symbol, "measure": "return"}
            for k in (1, 2, 3, 6, 12):
                month = front + pd.DateOffset(months=k - 1)
                row[f"m{k}"] = s.move(symbol, k, month)
            rows.append(row)
    return pd.DataFrame(rows)


def shocked_curve(m: cv.Market, s: CurveShock, day: pd.Timestamp | None = None
                  ) -> pd.DataFrame:
    """A future's curve on a session, before and after a shock."""
    day = day or m.last
    now = cv.curve_on(m, day)
    front = m.fronts[day]
    position = [(d.year - front.year) * 12 + d.month - front.month + 1 for d in now.index]
    move = [s.move(m.symbol, k, d) for k, d in zip(position, now.index, strict=True)]
    return pd.DataFrame({"now": now.to_numpy(), "shocked": now.to_numpy() * (1 + np.array(move))},
                        index=now.index)
