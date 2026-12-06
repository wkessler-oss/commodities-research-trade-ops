"""Execution quality tables for the terminal and an Excel workbook."""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd

from .. import workbook
from ..config import Catalog
from . import tca

LABELS = {
    "group": "Group", "symbol": "Instrument", "order_type": "Order type", "broker": "Broker",
    "trader": "Trader", "size": "Order size", "orders": "Orders",
    "filled_orders": "Filled orders", "fill_rate": "Fill rate",
    "notional": "Filled notional (USD)", "arrival_bps": "vs arrival (bps)",
    "interval_vwap_bps": "vs interval VWAP (bps)", "day_vwap_bps": "vs day VWAP (bps)",
    "close_bps": "vs close (bps)", "shortfall_bps": "Shortfall (bps)",
    "beat_vwap": "Beat interval VWAP", "range_position": "Range position",
    "participation": "Participation", "arrival_cost_usd": "Cost vs arrival (USD)",
    "shortfall_usd": "Shortfall (USD)", "order_id": "Order", "trade_date": "Trade date",
    "side": "Side", "quantity": "Quantity", "filled": "Filled",
    "arrival_price": "Arrival price", "avg_price": "Average price",
    "interval_vwap": "Interval VWAP", "day_vwap": "Day VWAP", "close": "Close",
    "interval_low": "Interval low", "interval_high": "Interval high", "bars": "Bars",
    "minutes": "Minutes working", "market_volume": "Market volume", "adv": "ADV 20d",
    "pct_adv": "Order / ADV", "arrival_value": "Value at arrival (USD)", "rule": "Rule",
    "value": "Value", "typical": "Instrument median", "score": "Robust z",
    "unit": "Volume unit", "hourly_volume": "Median hourly volume",
    "hourly_range_bps": "Median hourly range (bps)", "median_order": "Median order",
    "median_pct_adv": "Median order / ADV", "max_pct_adv": "Largest order / ADV",
    "median_participation": "Median participation",
    "max_participation": "Largest participation", "hour": "Hour (local)",
}
PERCENT = {"fill_rate", "beat_vwap"}
SMALL_PERCENT = {"participation", "pct_adv", "median_pct_adv", "max_pct_adv",
                 "median_participation", "max_participation"}
PRICES = {"arrival_price", "avg_price", "interval_vwap", "day_vwap", "close", "interval_low",
          "interval_high"}
WHOLE = {"orders", "filled_orders", "bars", "notional", "arrival_cost_usd", "shortfall_usd",
         "arrival_value", "market_volume", "adv", "hourly_volume", "quantity", "filled",
         "median_order", "minutes"}


def number_format(column: str) -> str | None:
    if column in PERCENT:
        return "0.0%"
    if column in SMALL_PERCENT:
        return "0.00%"
    if column.endswith("_bps") or column in ("score", "typical"):
        return "0.0"
    if column in PRICES:
        return "#,##0.0000"
    if column in WHOLE:
        return "#,##0"
    if column in ("range_position", "value"):
        return "0.00"
    return None


def tables(conn: sqlite3.Connection, catalog: Catalog) -> dict[str, pd.DataFrame]:
    market = tca.load_market(conn, catalog)
    costs = tca.order_costs(conn, catalog, market)
    costs.insert(costs.columns.get_loc("pct_adv") + 1, "size", tca.size_bucket(costs.pct_adv))
    days = pd.to_datetime(costs.trade_date)
    by_hour = tca.volume_profile(market, catalog, days.min(), days.max())
    return {
        "Summary": tca.summary(costs),
        "By order type": tca.summary(costs, "order_type"),
        "By instrument": tca.summary(costs, "symbol"),
        "By broker": tca.summary(costs, "broker"),
        "By trader": tca.summary(costs, "trader"),
        "By size": tca.summary(costs, "size"),
        "Outliers": tca.outliers(costs),
        "Liquidity": tca.liquidity(costs, market, catalog),
        "Volume by hour": by_hour.reset_index(),
        "Orders": costs,
    }


def notes(run: dict, generated: datetime) -> pd.DataFrame:
    rows = [
        ("SIMULATED", "Orders and fills are synthetic. Every benchmark (arrival, VWAP, "
         "ranges, closes, volumes) is real market data."),
        ("Orders", f"Simulation run {run['run_id']}, seed {run['seed']}: trade dates "
         f"{run['first_date']} to {run['last_date']}. Filled and cancelled orders; orders "
         "still working at the clock are left out."),
        ("Generated (UTC)", generated.isoformat(timespec="seconds")),
        ("Sign", "Costs are in basis points of the benchmark. Positive is a cost: bought "
         "above it or sold below it."),
        ("Arrival", "Open of the hourly bar the order arrived in."),
        ("Interval VWAP", "Volume-weighted typical price, (high + low + close) / 3, of the "
         "hourly bars from arrival to the last fill. Whole bars, so it covers whole hours."),
        ("Day VWAP, close", "The same over the day session; the day's settlement or close."),
        ("Range position", "Where the average price sits in the high-low range of the bars "
         "worked in: 0 the best price available, 1 the worst."),
        ("Shortfall", "Cost against arrival on the filled part, plus the move from arrival "
         "to the close on the unfilled part, over the order's value at arrival."),
        ("Weights", "Group costs are weighted by filled notional; shortfall by value at "
         "arrival."),
        ("Participation", "Quantity filled over market volume in the bars worked in. Order "
         "/ ADV: order size over the average daily volume of the 20 sessions before."),
        ("Outliers", f"Cost against interval VWAP more than {tca.OUTLIER_Z:g} robust "
         "standard deviations (median absolute deviation × 1.4826) from the instrument's "
         f"median; or participation over {tca.HIGH_PARTICIPATION:.0%}."),
        ("Limits", "Simulated fills are drawn evenly through each bar's range, so they have "
         "no market impact and no broker or trader skill: differences between brokers or "
         "traders here are noise."),
    ]
    return pd.DataFrame(rows, columns=["item", "detail"])


def to_excel(sheets: dict[str, pd.DataFrame], notes_frame: pd.DataFrame,
             path: Path | BinaryIO) -> Path | BinaryIO:
    """Write the workbook. Outlier orders are shaded on the Orders sheet."""
    flagged = set(sheets["Outliers"].order_id)

    def shade(frame: pd.DataFrame) -> np.ndarray | None:
        if "arrival_bps" not in frame.columns or "order_id" not in frame.columns:
            return None
        return frame.order_id.isin(flagged).to_numpy()

    return workbook.write(sheets, notes_frame, path, LABELS, number_format, shade=shade)


def for_terminal(frame: pd.DataFrame) -> str:
    out = frame.copy()
    for column in out.columns:
        fmt = number_format(str(column))
        if not pd.api.types.is_numeric_dtype(out[column]):
            out[column] = out[column].fillna("")
            continue
        spec = {"0.0%": ".1%", "0.00%": ".2%", "0.0": ".1f", "#,##0.0000": ",.4f",
                "#,##0": ",.0f", "0.00": ".2f"}.get(fmt, ",.2f")
        out[column] = out[column].map(lambda v, s=spec: "-" if pd.isna(v) else f"{v:{s}}")
    return out.rename(columns=lambda c: LABELS.get(c, c)).to_string(index=False)
