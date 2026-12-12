"""Fundamentals: stocks against their five-year range, and crude, gas and distillate
balances.

Every function takes `as_of`, so a backtest sees only what was published by that date.
"""

from __future__ import annotations

import sqlite3
from datetime import date

import numpy as np
import pandas as pd

from . import queries
from .config import Catalog, Series

YEARS = 5
# Widest gap between stored observations that a same-date value may be interpolated across.
MAX_GAP = {"daily": pd.Timedelta(days=7), "weekly": pd.Timedelta(days=10),
           "monthly": pd.Timedelta(0)}

# Headline series for the snapshot tables.
WEEKLY_SNAPSHOT = [
    "WCESTUS1", "W_EPC0_SAX_YCUOK_MBBL", "WCSSTUS1", "NW2_EPG0_SWO_R48_BCF",
    "WCRFPUS2", "WCRIMUS2", "WCREXUS2", "WCRRIUS2", "WPULEUS3",
    "WDISTUS1", "WDISTP11", "WDIRPUS2", "WDIIMUS2", "WDIEXUS2", "WDIUPUS2",
]
MONTHLY_SNAPSHOT = [
    "N9070US2", "N9140US2", "N3010US2", "N3020US2", "N3035US2", "N3045US2",
    "N9133US2", "N9130US2", "N9100US2", "N5020US2",
]
CRUDE_WEEKLY = {
    "production": "WCRFPUS2",
    "transfers": "W_EPC0_TVP_NUS_MBBLD",
    "imports": "WCRIMUS2",
    "exports": "WCREXUS2",
    "refinery_input": "WCRRIUS2",
    "commercial_stocks": "WCESTUS1",
    "spr_stocks": "WCSSTUS1",
    "eia_unaccounted": "WCRAUUS2",
}
DISTILLATE_WEEKLY = {
    "production": "WDIRPUS2",
    "imports": "WDIIMUS2",
    "exports": "WDIEXUS2",
    "product_supplied": "WDIUPUS2",
    "stocks": "WDISTUS1",
}
DEMAND_WEEKS = 4        # days of supply use four-week average demand, as EIA's do
GAS_MONTHLY = {
    "dry_production": "N9070US2",
    "imports": "N9100US2",
    "exports": "N9130US2",
    "consumption": "N9140US2",
    "working_gas": "N5020US2",
}
# Transfers were first published in November 2023. Before then EIA counted none.
ZERO_BEFORE_FIRST = {"W_EPC0_TVP_NUS_MBBLD"}


def same_date_in_past(values: pd.Series, years_back: int, frequency: str) -> pd.Series:
    """Each observation's value `years_back` years earlier, on the same calendar date.

    Weekly dates move by a weekday each year, so the earlier value is interpolated
    between the two observations around that date. Monthly periods match exactly.
    """
    values = values.dropna().sort_index()
    out = pd.Series(np.nan, index=values.index, name=values.name)
    if values.empty:
        return out
    target = values.index - pd.DateOffset(years=years_back)
    if frequency == "monthly":
        target = target + pd.offsets.MonthEnd(0)  # 28 Feb 2026 -> 29 Feb 2024
    right = values.index.searchsorted(target, side="left")
    for i, (t, r) in enumerate(zip(target, right, strict=True)):
        if r < len(values) and values.index[r] == t:
            out.iloc[i] = values.iloc[r]
            continue
        if r == 0 or r == len(values):
            continue
        before, after = values.index[r - 1], values.index[r]
        if after - before > MAX_GAP[frequency]:
            continue
        weight = (t - before) / (after - before)
        out.iloc[i] = values.iloc[r - 1] + weight * (values.iloc[r] - values.iloc[r - 1])
    return out


def seasonal(values: pd.Series, frequency: str, years: int = YEARS) -> pd.DataFrame:
    """Value against the same date in each of the previous `years` years.

    The range uses prior years only, never the current one. A date without all
    `years` comparisons gets no average, so a partial history cannot pass as complete.
    """
    past = pd.concat(
        [same_date_in_past(values, k, frequency).rename(k) for k in range(1, years + 1)], axis=1
    )
    complete = past.notna().all(axis=1)
    frame = pd.DataFrame({"value": values.dropna().sort_index()})
    frame["year_ago"] = past[1]
    frame["avg_5y"] = past.mean(axis=1).where(complete)
    frame["min_5y"] = past.min(axis=1).where(complete)
    frame["max_5y"] = past.max(axis=1).where(complete)
    frame["vs_avg"] = frame.value - frame.avg_5y
    frame["vs_avg_pct"] = frame.vs_avg / frame.avg_5y
    frame["vs_year_ago"] = frame.value - frame.year_ago
    frame["change"] = frame.value.diff()
    frame["avg_5y_change"] = frame.avg_5y.diff()
    return frame


def _per_day(values: pd.Series, frequency: str) -> pd.Series:
    """Monthly totals as daily rates, so months of different length compare fairly."""
    if frequency != "monthly":
        return values
    return values / values.index.days_in_month


def display_unit(unit: str, category: str, frequency: str) -> tuple[float, str, bool]:
    """(divisor, display unit, per day?) that turns a stored unit into a readable one."""
    if unit == "mmcf":
        return (1000.0, "bcf", False) if category == "stocks" else (1000.0, "bcf/d", True)
    if unit == "kbbl" and frequency == "monthly" and category != "stocks":
        return 1.0, "kbbl/d", True
    return 1.0, unit, False


def display_series(
    conn: sqlite3.Connection, s: Series, as_of: date | None = None
) -> tuple[pd.Series, str]:
    """A series in its readable unit (bcf, bcf/d, kbbl/d), with that unit."""
    divisor, unit, per_day = display_unit(s.unit, s.category, s.frequency)
    values = queries.series(conn, s.series_id, as_of)
    if per_day:
        values = _per_day(values, s.frequency)
    return values / divisor, unit


def snapshot(
    conn: sqlite3.Connection, catalog: Catalog, series_ids: list[str],
    as_of: date | None = None,
) -> pd.DataFrame:
    """Latest published value of each series against last year and the five-year range."""
    meta = {s.series_id: s for s in catalog.series}
    rows = []
    for sid in series_ids:
        s = meta[sid]
        values, unit = display_series(conn, s, as_of)
        if values.empty:
            continue
        table = seasonal(values, s.frequency)
        last = table.iloc[-1]
        rows.append({
            "series_id": sid, "name": s.name, "period": table.index[-1].date(), "unit": unit,
            "value": last.value, "change": last.change,
            "avg_5y_change": last.avg_5y_change, "year_ago": last.year_ago,
            "vs_year_ago": last.vs_year_ago, "avg_5y": last.avg_5y, "vs_avg": last.vs_avg,
            "vs_avg_pct": last.vs_avg_pct, "min_5y": last.min_5y, "max_5y": last.max_5y,
        })
    return pd.DataFrame(rows).set_index("series_id")


def _load(conn: sqlite3.Connection, ids: dict[str, str], as_of: date | None) -> pd.DataFrame:
    columns = {}
    for name, sid in ids.items():
        columns[name] = queries.series(conn, sid, as_of)
    frame = pd.concat(columns, axis=1).sort_index()
    for name, sid in ids.items():
        if sid in ZERO_BEFORE_FIRST:
            first = columns[name].first_valid_index()
            before = frame.index < first if first is not None else slice(None)
            frame.loc[before, name] = 0.0
    return frame


def crude_balance(conn: sqlite3.Connection, as_of: date | None = None) -> pd.DataFrame:
    """Weekly US crude balance in kbbl/d, laid out as EIA's weekly balance sheet.

    unaccounted = actual stock change - (supply - disposition). EIA publishes the same
    figure as "unaccounted for crude"; `check` compares the two.
    """
    f = _load(conn, CRUDE_WEEKLY, as_of)
    flows = ["production", "transfers", "imports", "exports", "refinery_input"]
    f = f.dropna(subset=[*flows, "commercial_stocks", "spr_stocks"])
    out = f[flows].copy()
    out["implied_stock_change"] = (
        f.production + f.transfers + f.imports - f.exports - f.refinery_input
    )
    total = f.commercial_stocks + f.spr_stocks
    # Stock change per day over the week. After a missing week the flows no longer cover
    # the stock change, so that row gets none.
    days = f.index.to_series().diff().dt.days
    out["actual_stock_change"] = (total.diff() / 7).where(days == 7)
    out["unaccounted"] = out.actual_stock_change - out.implied_stock_change
    out["eia_unaccounted"] = f.eia_unaccounted
    out["difference_vs_eia"] = out.unaccounted - out.eia_unaccounted
    return out.iloc[1:]


def distillate_balance(conn: sqlite3.Connection, as_of: date | None = None) -> pd.DataFrame:
    """Weekly US distillate balance in kbbl/d, with stocks in kbbl and days of supply.

    EIA does not measure weekly demand: product supplied is what is left after output,
    trade and the stock change. So the residual here should be rounding only, and a
    larger one means a series is wrong or misaligned (`check` tests it).
    days_of_supply: stocks over four-week average product supplied.
    """
    f = _load(conn, DISTILLATE_WEEKLY, as_of).dropna()
    out = f[["production", "imports", "exports", "product_supplied"]].copy()
    out["net_exports"] = f.exports - f.imports
    out["implied_stock_change"] = f.production + f.imports - f.exports - f.product_supplied
    days = f.index.to_series().diff().dt.days
    out["actual_stock_change"] = (f.stocks.diff() / 7).where(days == 7)
    out["residual"] = out.actual_stock_change - out.implied_stock_change
    out["stocks"] = f.stocks
    demand = f.product_supplied.rolling(DEMAND_WEEKS).mean()
    weekly = days.rolling(DEMAND_WEEKS - 1).max() == 7
    out["days_of_supply"] = (f.stocks / demand).where(weekly)
    return out.iloc[1:]


def gas_balance(conn: sqlite3.Connection, as_of: date | None = None) -> pd.DataFrame:
    """Monthly US gas balance in bcf/d.

    residual = actual working gas change - (production + imports - exports - consumption).
    It holds EIA's balancing item, supplemental fuels and base gas changes, and is not
    reconciled to a published figure.
    """
    f = _load(conn, GAS_MONTHLY, as_of).dropna()
    per_day = f.div(f.index.days_in_month, axis=0) / 1000
    out = per_day[["dry_production", "imports", "exports", "consumption"]].copy()
    out["net_imports"] = out.imports - out.exports
    out["implied_storage_change"] = (
        out.dry_production + out.net_imports - out.consumption
    )
    # The stock change is over the month, so it uses the current month's length.
    consecutive = f.index.to_series().shift() + pd.offsets.MonthEnd(1) == f.index
    out["actual_storage_change"] = (
        f.working_gas.diff() / f.index.days_in_month / 1000
    ).where(consecutive)
    out["residual"] = out.actual_storage_change - out.implied_storage_change
    return out.iloc[1:]
