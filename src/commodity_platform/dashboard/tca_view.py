"""What the Execution tab shows: the cost of each simulated order against real market
benchmarks, as `cplat execution` works it out.

Plain DataFrames, no Streamlit, so it is testable. The orders and fills are simulated;
the bars, volumes and closes are real.
"""

from __future__ import annotations

import io
import sqlite3
from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from .. import queries
from ..config import Catalog
from ..execution import report, tca
from ..trading import blotter
from ..trading.simulate import SESSIONS, session_bars
from .desk import has_tables

# Grouping shown in the costs chart -> (workbook sheet, its key column).
GROUPINGS = {"Order type": ("By order type", "order_type"),
             "Instrument": ("By instrument", "symbol"),
             "Broker": ("By broker", "broker"), "Trader": ("By trader", "trader"),
             "Order size": ("By size", "size")}
# The benchmarks the chart compares, in the order they are read.
BENCHMARKS = {"arrival_bps": "vs arrival", "interval_vwap_bps": "vs interval VWAP",
              "shortfall_bps": "Shortfall"}
SIZE_ORDER = [label for _, _, label in tca.PCT_ADV_BUCKETS]


@dataclass
class Execution:
    run: dict
    sheets: dict[str, pd.DataFrame]     # the workbook's tables; "Orders" has the costs
    orders: pd.DataFrame                # the blotter's orders: arrival time, limit price
    fills: pd.DataFrame


def load(conn: sqlite3.Connection, catalog: Catalog) -> Execution | None:
    """Execution quality of the stored desk, or None if nothing has been simulated."""
    if not has_tables(conn) or (info := blotter.run_info(conn)) is None:
        return None
    return Execution(info, report.tables(conn, catalog), blotter.orders(conn),
                     blotter.executions(conn))


def headline(x: Execution) -> dict[str, float]:
    s = x.sheets["Summary"].iloc[0]
    return {"orders": int(s.orders), "filled_orders": int(s.filled_orders),
            "notional": s.notional, "arrival_bps": s.arrival_bps,
            "interval_vwap_bps": s.interval_vwap_bps, "shortfall_bps": s.shortfall_bps,
            "beat_vwap": s.beat_vwap, "outliers": x.sheets["Outliers"].order_id.nunique()}


def grouped(x: Execution, grouping: str) -> tuple[pd.DataFrame, str]:
    """The summary for one grouping, in a readable order, and its key column."""
    sheet, key = GROUPINGS[grouping]
    out = x.sheets[sheet]
    if key == "size":
        out = out.assign(rank=out[key].map(SIZE_ORDER.index)).sort_values("rank")
        out = out.drop(columns="rank")
    return out.reset_index(drop=True), key


def costs_long(summary: pd.DataFrame, key: str) -> pd.DataFrame:
    """One row per group and benchmark, for the grouped bar chart."""
    long = summary.melt(key, list(BENCHMARKS), var_name="benchmark", value_name="bps")
    return long.assign(group=long[key].astype(str),
                       benchmark=long.benchmark.map(BENCHMARKS)).dropna(subset=["bps"])


def scatter(x: Execution) -> pd.DataFrame:
    """Filled orders: cost against interval VWAP and size against ADV, outliers marked."""
    o = x.sheets["Orders"]
    filled = o[(o.filled > 0) & (o.pct_adv > 0)]
    flagged = set(x.sheets["Outliers"].order_id)
    return filled.assign(outlier=filled.order_id.isin(flagged))[
        ["order_id", "symbol", "side", "order_type", "pct_adv", "participation",
         "interval_vwap_bps", "notional", "outlier"]].reset_index(drop=True)


def outliers(x: Execution) -> pd.DataFrame:
    """The outlier list with its value and the instrument's median as text: the cost rule
    is in basis points, the participation rule a share of volume."""
    out = x.sheets["Outliers"].copy()
    is_cost = (out.rule != "participation").tolist()

    def show(values: pd.Series) -> list[str]:
        return [f"{v:+.1f} bps" if cost else f"{v:.1%}"
                for v, cost in zip(values, is_cost, strict=True)]
    return out.assign(value=show(out.value), typical=show(out.typical))


def filter_orders(orders: pd.DataFrame, symbols: list[str], types: list[str]) -> pd.DataFrame:
    keep = orders.symbol.isin(symbols) & orders.order_type.isin(types)
    return orders[keep].sort_values(["trade_date", "order_id"], ascending=False)


def local(stamps: pd.Series, tz: str) -> pd.Series:
    """UTC times as the exchange's wall-clock time, without a zone, so a chart shows them
    as they are rather than in the viewer's own zone."""
    return pd.to_datetime(stamps, utc=True).dt.tz_convert(tz).dt.tz_localize(None)


def fills_of(x: Execution, order_id: str) -> pd.DataFrame:
    f = x.fills[x.fills.order_id == order_id]
    return f[["exec_id", "exec_utc", "quantity", "price"]].reset_index(drop=True)


@dataclass
class OrderDay:
    bars: pd.DataFrame       # the day-session hourly bars, exchange local time
    fills: pd.DataFrame      # the order's fills, with local time in `at`
    levels: pd.DataFrame     # arrival, limit, interval VWAP, average fill
    start: pd.Timestamp      # arrival, local
    end: pd.Timestamp        # last fill, or arrival if nothing filled, local
    tz: str


def order_day(conn: sqlite3.Connection, catalog: Catalog, x: Execution,
              order_id: str) -> OrderDay:
    """Everything needed to draw one order against its day's market."""
    order = x.orders.set_index("order_id").loc[order_id]
    costs = x.sheets["Orders"].set_index("order_id")
    cost = costs.loc[order_id] if order_id in costs.index else None
    inst = next(i for i in catalog.instruments if i.symbol == order.symbol)
    tz = SESSIONS[inst.asset_class][0]
    bars = session_bars(queries.hourly_bars(conn, order.symbol), inst).get(
        pd.Timestamp(order.trade_date), [])
    frame = pd.DataFrame([vars(b) for b in bars],
                         columns=["start", "end", "open", "high", "low", "close", "volume"])
    frame["start"], frame["end"] = local(frame.start, tz), local(frame.end, tz)
    fills = fills_of(x, order_id)
    fills["at"] = local(fills.exec_utc, tz)
    levels = [("Arrival", order.arrival_price), ("Limit", order.limit_price),
              ("Interval VWAP", None if cost is None else cost.interval_vwap),
              ("Average fill", order.avg_price)]
    levels = pd.DataFrame([(n, v) for n, v in levels if pd.notna(v)],
                          columns=["level", "price"])
    start = local(pd.Series([order.arrival_utc]), tz).iloc[0]
    end = fills["at"].max() if len(fills) else start
    return OrderDay(frame, fills, levels, start, end, tz)


def workbook(x: Execution, generated: datetime) -> bytes:
    """The same workbook `cplat execution` writes, as bytes for a download."""
    buffer = io.BytesIO()
    report.to_excel(x.sheets, report.notes(x.run, generated), buffer)
    return buffer.getvalue()
