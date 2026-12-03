"""Readable tables: labels, signs, percentages and decimals chosen from the numbers' size.

Formatting goes through a pandas Styler, so the dashboard still sorts on the raw values.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from pandas.io.formats.style import Styler

from .. import reports

LABELS = {
    # prices
    "symbol": "Symbol", "name": "Name", "date": "Date", "close": "Close", "unit": "Unit",
    "ret_1d": "1d", "ret_1w": "1w", "ret_1m": "1m", "ret_3m": "3m", "ret_1y": "1y",
    "ret_ytd": "YTD", "vol_20d": "Vol 20d", "vol_1y": "Vol 1y", "low_52w": "52w low",
    "high_52w": "52w high", "pct_of_52w_range": "Place in 52w range",
    "max_drawdown_1y": "Max drawdown 1y", "sessions_dropped_1y": "Roll sessions dropped 1y",
    # fundamentals
    "series_id": "EIA series", "period": "Period", "value": "Latest", "change": "Change",
    "vs_year_ago": "vs year ago", "avg_5y": "5y avg", "vs_avg": "vs 5y avg",
    "vs_avg_pct": "vs 5y avg %", "min_5y": "5y min", "max_5y": "5y max",
    "production": "Production", "transfers": "Transfers to crude supply",
    "imports": "Imports", "exports": "Exports", "refinery_input": "Refinery input",
    "implied_stock_change": "Implied stock change", "actual_stock_change": "Actual stock change",
    "unaccounted": "Unaccounted (computed)", "eia_unaccounted": "Unaccounted (EIA published)",
    "difference_vs_eia": "Computed − published", "dry_production": "Dry production",
    "consumption": "Consumption", "net_imports": "Net imports",
    "implied_storage_change": "Implied storage change",
    "actual_storage_change": "Actual storage change", "residual": "Residual",
    # data quality
    "severity": "Severity", "check_name": "Check", "entity": "Entity", "count": "Count",
    "latest": "Latest period", "detail": "Detail", "dataset": "Dataset",
    "latest_period": "Latest stored", "last_attempt": "Last attempt",
    "last_attempt_at": "Attempted (UTC)", "last_success": "Last success (UTC)",
    "error": "Error", "detected_at": "Detected (UTC)", "field": "Field",
    "old_value": "Old", "new_value": "New",
}
# Fields that are changes or differences, so their sign matters.
SIGNED = {
    "change", "implied_stock_change", "actual_stock_change", "unaccounted", "eia_unaccounted",
    "difference_vs_eia", "net_imports", "implied_storage_change", "actual_storage_change",
    "residual",
}
# Prices keep their quoted precision rather than being rounded by size.
PRICES = {"close", "low_52w", "high_52w"}
EMPTY = "–"
STAMP = re.compile(r"^(\d{4}-\d\d-\d\d)T(\d\d:\d\d)(:\d\d)?Z?$")


def decimals(values: np.ndarray) -> int:
    """Fewer decimals for bigger numbers: 422,194 / 108.7 / 7.46."""
    finite = np.abs(values[np.isfinite(values)])
    top = finite.max() if finite.size else 0.0
    return 0 if top >= 1000 else 1 if top >= 100 else 2


def number_format(field: str, scale: np.ndarray, integer: bool = False,
                  prices: np.ndarray | None = None) -> str:
    """Format for one field. `scale` sets the decimals; `prices` sets them for a price."""
    signed = field.startswith(reports.SIGNED_PREFIXES) or field in SIGNED
    sign = "+" if signed else ""
    if reports.is_percent(field):
        return f"{{:{sign}.1%}}"
    if integer:
        return f"{{:{sign},.0f}}"
    if field in PRICES:
        values = scale if prices is None else prices
        finite = values[np.isfinite(values)]
        return "{:,.3f}" if finite.size and np.abs(finite).max() < 10 else "{:,.2f}"
    return f"{{:{sign},.{decimals(scale)}f}}"


def styled(frame: pd.DataFrame, rows_are_fields: bool = False,
           scale_by_row: bool = False) -> Styler:
    """Label, sign and round a table for display.

    rows_are_fields: a transposed table whose rows are the measures (a balance sheet).
    scale_by_row: rows hold different units, so each row picks its own decimals.
    """
    frame = frame.copy()
    fields = [str(r) for r in frame.index]
    if rows_are_fields:
        frame.index = pd.Index([LABELS.get(f, f) for f in fields], name=frame.index.name)
        scale_by_row = True
    if frame.index.name:
        frame = frame.reset_index()
    else:
        frame = frame.reset_index(drop=True)
    names = [str(c) for c in frame.columns]
    frame.columns = [LABELS.get(c, c) for c in names]
    numeric = [i for i, c in enumerate(frame.columns)
               if pd.api.types.is_numeric_dtype(frame.iloc[:, i])]
    for i, _ in enumerate(frame.columns):
        if i not in numeric:
            col = frame.iloc[:, i].astype(object)
            col = col.map(lambda v: STAMP.sub(r"\1 \2", v) if isinstance(v, str) else v)
            frame.iloc[:, i] = col.where(col.notna(), "")
    labels = list(frame.columns)
    styler = frame.style
    if not numeric:
        return styler
    if not scale_by_row:
        formats = {
            labels[i]: number_format(
                names[i], frame.iloc[:, i].to_numpy(float),
                integer=pd.api.types.is_integer_dtype(frame.iloc[:, i]))
            for i in numeric
        }
        return styler.format(formats, na_rep=EMPTY)
    integer = {i: pd.api.types.is_integer_dtype(frame.iloc[:, i]) for i in numeric}
    for r in range(len(frame)):
        row_values = frame.iloc[r, numeric].to_numpy(float)
        plain = [frame.iloc[r, i] for i in numeric
                 if not reports.is_percent(names[i]) and not integer[i]]
        scale = np.asarray(plain, float) if plain else row_values
        prices = np.asarray([frame.iloc[r, i] for i in numeric if names[i] in PRICES], float)
        formats = {
            labels[i]: number_format(fields[r] if rows_are_fields else names[i], scale,
                                     integer=integer[i] and not rows_are_fields,
                                     prices=prices if prices.size else None)
            for i in numeric
        }
        styler = styler.format(formats, subset=pd.IndexSlice[[frame.index[r]], :],
                               na_rep=EMPTY)
    return styler
