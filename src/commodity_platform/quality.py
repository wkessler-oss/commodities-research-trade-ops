"""Data-quality controls. Findings are reported and logged; data is never altered.

error   = the stored data is wrong or missing, and downstream numbers cannot be trusted
warning = unusual but possibly real, so a person should look
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, datetime

import numpy as np
import pandas as pd

from . import db, fundamentals, queries
from .config import Catalog, Instrument, Series
from .curves import curve
from .ingestion import weather
from .trading import contracts

JUMP_WINDOW, JUMP_LIMIT = 60, 8.0
FLAT_RUN = 5
PRICE_STALE_DAYS = 5
SLACK_DAYS = {"daily": 5, "weekly": 4, "monthly": 10}
PERIOD_DAYS = {"daily": 1, "weekly": 7, "monthly": 31}
OHLC_TOLERANCE = 1e-6
# The computed crude balance must match EIA's published residual in recent weeks.
# Rounding in EIA's own tables leaves up to about 2 kb/d.
RECONCILE_WEEKS, RECONCILE_LIMIT = 52, 5.0

# (component, total) pairs reported in the same unit
NEVER_EXCEEDS = [
    ("W_EPC0_SAX_YCUOK_MBBL", "WCESTUS1"),
    ("WDISTP11", "WDISTUS1"),
    ("N9133US2", "N9130US2"),
    ("N3010US2", "N9140US2"),
    ("N3020US2", "N9140US2"),
    ("N3035US2", "N9140US2"),
    ("N3045US2", "N9140US2"),
]


@dataclass(frozen=True)
class Finding:
    check: str
    severity: str
    entity: str
    period: str | None
    detail: str


def _day(ts: pd.Timestamp) -> str:
    return ts.strftime("%Y-%m-%d")


def check_prices(bars: pd.DataFrame, inst: Instrument, today: date) -> Iterator[Finding]:
    sym = inst.symbol
    if bars.empty:
        yield Finding("no_data", "error", sym, None, "no daily bars stored")
        return

    age = (pd.Timestamp(today) - bars.index[-1]).days
    if age > PRICE_STALE_DAYS:
        yield Finding("stale", "error", sym, _day(bars.index[-1]), f"latest bar is {age} days old")

    top = bars[["open", "close", "low"]].max(axis=1)
    bottom = bars[["open", "close", "high"]].min(axis=1)
    bad = bars[(bars.high < top - OHLC_TOLERANCE) | (bars.low > bottom + OHLC_TOLERANCE)]
    for ts, r in bad.iterrows():
        yield Finding("ohlc", "warning", sym, _day(ts),
                      f"open/close outside range: O{r.open} H{r.high} L{r.low} C{r.close}")

    if not inst.allow_negative:
        for ts, r in bars[(bars[["open", "high", "low", "close"]] <= 0).any(axis=1)].iterrows():
            yield Finding("nonpositive", "error", sym, _day(ts), f"L{r.low} C{r.close}")

    for ts in bars.index[bars.index.day_of_week >= 5]:
        yield Finding("weekend", "warning", sym, _day(ts), "bar dated on a weekend")

    for ts in bars.index[bars.volume.fillna(0) <= 0]:
        yield Finding("zero_volume", "warning", sym, _day(ts), "price without volume")

    # Compare each move with the typical move over the *previous* window, so a bad
    # print cannot hide by inflating its own yardstick. Differences, not returns:
    # crude has traded through zero.
    move = bars.close.diff()
    typical = move.abs().rolling(JUMP_WINDOW).median().shift(1).clip(lower=inst.tick)
    score = move.abs() / typical
    for ts in score.index[score > JUMP_LIMIT]:
        yield Finding("jump", "warning", sym, _day(ts),
                      f"move {move[ts]:+.3f} is {score[ts]:.1f}x the typical daily move")

    run = bars.close.groupby((bars.close != bars.close.shift()).cumsum()).transform("size")
    flat = bars[run >= FLAT_RUN]
    if not flat.empty:
        yield Finding("flat", "warning", sym, _day(flat.index[-1]),
                      f"{len(flat)} bars in runs of {FLAT_RUN}+ identical closes")


def check_calendar(frames: dict[str, pd.DataFrame]) -> Iterator[Finding]:
    """Flag a missing day when every same-calendar peer traded (no holiday table needed)."""
    frames = {k: f for k, f in frames.items() if not f.empty}
    if len(frames) < 3:
        return
    for sym, frame in frames.items():
        peers = [set(f.index) for s, f in frames.items() if s != sym]
        expected = set.intersection(*peers)
        for ts in sorted(d for d in expected - set(frame.index) if d >= frame.index[0]):
            yield Finding("missing_day", "warning", sym, _day(ts), "all peers traded")


def check_spot(bars: pd.DataFrame, spot: pd.Series, inst: Instrument) -> Iterator[Finding]:
    """Compare the futures close with an independently sourced spot price."""
    joined = pd.concat([bars.close, spot.rename("spot")], axis=1, join="inner")
    joined = joined[joined.spot > 0]
    gap = (joined.close / joined.spot - 1).abs()
    for ts in gap.index[gap > inst.spot_tolerance]:
        yield Finding("spot_gap", "warning", inst.symbol, _day(ts),
                      f"close {joined.close[ts]:.2f} vs spot {joined.spot[ts]:.2f} "
                      f"({gap[ts]:.0%} apart)")


def check_series(values: pd.Series, s: Series, today: date) -> Iterator[Finding]:
    sid = s.series_id
    if values.empty:
        yield Finding("no_data", "error", sid, None, "no observations stored")
        return
    last = values.index[-1]
    age = (pd.Timestamp(today) - last).days
    limit = PERIOD_DAYS[s.frequency] + s.release_lag_days + SLACK_DAYS[s.frequency]
    if s.ended is not None:
        # A discontinued series is not stale, but new values mean the source resumed.
        if last > pd.Timestamp(s.ended):
            yield Finding("resumed", "warning", sid, _day(last),
                          f"values after its end date {s.ended}: update `ended`")
    elif age > limit:
        yield Finding("stale", "error", sid, _day(last), f"{age} days old, limit {limit}")

    if s.frequency == "weekly":
        expected = pd.date_range(values.index[0], last, freq="7D")
    elif s.frequency == "monthly":
        expected = pd.date_range(values.index[0], last, freq="ME")
    else:
        expected = values.index  # spot prices follow a trading calendar
    for ts in expected.difference(values.index):
        yield Finding("missing_period", "error", sid, _day(ts), f"no {s.frequency} value")
    for ts in values.index.difference(expected):
        yield Finding("off_calendar", "warning", sid, _day(ts), "unexpected period date")

    if s.category in {"stocks", "supply", "demand"}:
        for ts in values.index[values < 0]:
            yield Finding("negative", "error", sid, _day(ts), f"value {values[ts]}")
    if s.unit == "pct":
        for ts in values.index[values > 100]:
            yield Finding("over_100pct", "warning", sid, _day(ts), f"value {values[ts]}")


def check_never_exceeds(small: pd.Series, large: pd.Series) -> Iterator[Finding]:
    joined = pd.concat([small, large], axis=1, join="inner")
    for ts, (a, b) in zip(joined.index, joined.to_numpy(), strict=True):
        if a > b:
            yield Finding("component_exceeds_total", "error", str(small.name), _day(ts),
                          f"{a:g} > {large.name} {b:g}")


def check_crude_balance(balance: pd.DataFrame) -> Iterator[Finding]:
    """A break here means a component series is wrong, missing or misaligned."""
    recent = balance.difference_vs_eia.dropna().iloc[-RECONCILE_WEEKS:]
    for ts in recent.index[recent.abs() > RECONCILE_LIMIT]:
        yield Finding("balance_break", "error", "crude_balance", _day(ts),
                      f"computed unaccounted crude is {recent[ts]:+.1f} kb/d from EIA's")


def check_distillate_balance(balance: pd.DataFrame) -> Iterator[Finding]:
    """Weekly distillate demand is derived from the other series, so the balance must
    close to rounding; a residual means one of them is wrong or misaligned."""
    recent = balance.residual.dropna().iloc[-RECONCILE_WEEKS:]
    for ts in recent.index[recent.abs() > RECONCILE_LIMIT]:
        yield Finding("balance_break", "error", "distillate_balance", _day(ts),
                      f"distillate balance is off by {recent[ts]:+.1f} kb/d")


DEGREE_DAYS_STALE = 6          # published with a two-day lag; allow a missed update or two


def check_degree_days(values: pd.Series, series: str, today: date) -> Iterator[Finding]:
    """Daily degree days: present, current, and with no day missing."""
    if values.empty:
        yield Finding("no_data", "error", series, None, "no degree days stored")
        return
    age = (pd.Timestamp(today) - values.index[-1]).days
    if age > DEGREE_DAYS_STALE:
        yield Finding("stale", "error", series, _day(values.index[-1]),
                      f"{age} days old, limit {DEGREE_DAYS_STALE}")
    expected = pd.date_range(values.index[0], values.index[-1], freq="D")
    for ts in expected.difference(values.index):
        yield Finding("missing_period", "error", series, _day(ts), "no daily value")


def check_front_contract(m: curve.Market) -> Iterator[Finding]:
    """The continuous series must be the front contract's own settlement. A difference
    means the source moved the series to another contract early (or late), so a return
    across the switch is a roll, not a price move, and the desk's contract labels are
    off for those sessions."""
    long = curve._positions(m)
    if long.empty:
        return
    by_day = long.set_index(["trade_date", "position"]).close
    front = long[long.position == 1].set_index("trade_date").close
    joined = pd.concat([front.rename("contract"), m.front.rename("series")], axis=1,
                       join="inner", sort=True)
    gap = (joined.contract - joined.series).abs()
    for ts in gap.index[gap > m.inst.tick / 2]:
        series = joined.series[ts]
        other = [k for k in (2, 3) if abs(by_day.get((ts, k), np.nan) - series)
                 <= m.inst.tick / 2]
        where = f", which is contract M{other[0]}'s" if other else ""
        yield Finding("front_contract", "warning", m.symbol, _day(ts),
                      f"continuous close {series:g}{where}; the front contract "
                      f"{contracts.contract_code(m.symbol, m.fronts[ts])} settled "
                      f"{joined.contract[ts]:g}")


def check_curve(m: curve.Market) -> Iterator[Finding]:
    """Every month of the stored curve has a settlement on the latest session. The two
    ends are left out: the front's last sessions are not requested, and a new month
    joins the far end only when the request window moves."""
    if m.contracts.empty:
        yield Finding("no_data", "error", m.symbol, None, "no contract months stored")
        return
    first = m.fronts[m.last]
    stored = (m.contracts.loc[m.last].dropna().index if m.last in m.contracts.index
              else pd.DatetimeIndex([]))
    expected = pd.date_range(first + pd.DateOffset(months=1),
                             periods=m.inst.curve_months - 2, freq="MS")
    for month in expected.difference(stored):
        yield Finding("missing_contract", "error",
                      contracts.contract_code(m.symbol, month), _day(m.last),
                      "no settlement on the latest session")


def degree_days(conn: sqlite3.Connection, series: str) -> pd.Series:
    frame = pd.read_sql("SELECT day, value FROM degree_days WHERE series = ? ORDER BY day",
                        conn, params=(series,), index_col="day", parse_dates=["day"])
    return frame["value"]


def collect(conn: sqlite3.Connection, catalog: Catalog, today: date) -> list[Finding]:
    found: list[Finding] = []
    data = {s.series_id: queries.series(conn, s.series_id) for s in catalog.series}
    for s in catalog.series:
        found += check_series(data[s.series_id], s, today)
    for small, large in NEVER_EXCEEDS:
        if small in data and large in data:
            found += check_never_exceeds(data[small], data[large])
    found += check_crude_balance(fundamentals.crude_balance(conn))
    found += check_distillate_balance(fundamentals.distillate_balance(conn))
    for series in weather.SERIES.values():
        found += check_degree_days(degree_days(conn, series), series, today)

    bars = {i.symbol: queries.daily_bars(conn, i.symbol) for i in catalog.instruments}
    for i in catalog.instruments:
        found += check_prices(bars[i.symbol], i, today)
        if i.spot_series:
            found += check_spot(bars[i.symbol], data[i.spot_series], i)
    found += check_calendar(bars)
    for i in curve.curve_instruments(catalog):
        if bars[i.symbol].empty:
            continue
        market = curve.load(conn, i)
        found += check_front_contract(market)
        found += check_curve(market)
    return found


def run(conn: sqlite3.Connection, catalog: Catalog, now: datetime) -> list[Finding]:
    findings = collect(conn, catalog, now.date())
    with conn:
        run_id = conn.execute(
            "INSERT INTO quality_runs (ran_at) VALUES (?)", (db.stamp(now),)
        ).lastrowid
        conn.executemany(
            "INSERT INTO quality_findings (run_id, check_name, severity, entity, period, detail) "
            "VALUES (?,?,?,?,?,?)",
            [(run_id, f.check, f.severity, f.entity, f.period, f.detail) for f in findings],
        )
    return findings


def summarize(findings: list[Finding]) -> pd.DataFrame:
    columns = ["severity", "check", "entity", "count", "latest"]
    if not findings:
        return pd.DataFrame(columns=columns)
    frame = pd.DataFrame([vars(f) for f in findings])
    grouped = frame.groupby(["severity", "check", "entity"])["period"]
    out = grouped.agg(count="size", latest=lambda p: p.dropna().max() if p.notna().any() else "")
    return out.reset_index()[columns]
