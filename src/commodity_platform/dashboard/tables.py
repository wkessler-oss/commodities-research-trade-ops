"""Readable tables: labels, signs, percentages and decimals chosen from the numbers' size.

Formatting goes through a pandas Styler, so the dashboard still sorts on the raw values.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from pandas.io.formats.style import Styler

from .. import reports
from ..recon import report as recon_report

LABELS = {
    # reconciliation, as in its workbook
    **recon_report.LABELS,
    # simulated desk
    "order_id": "Order", "alloc_id": "Allocation", "account_id": "Account",
    "contract": "Contract", "side": "Side", "quantity": "Quantity", "price": "Price",
    "notional": "Notional (USD)", "broker": "Broker", "trader": "Trader",
    "method": "Settles", "settle_date": "Settle date", "broker_ref": "Broker ref",
    "confirmed_utc": "Confirmed (UTC)", "settled_utc": "Settled (UTC)",
    "order_type": "Type", "limit_price": "Limit", "arrival_utc": "Arrived (UTC)",
    "arrival_price": "Arrival price", "filled": "Filled", "avg_price": "Average price",
    "fills": "Fills", "fill_rate": "Fill rate", "orders": "Orders",
    "limit_orders": "Limit orders", "cancelled": "Cancelled", "rejected": "Rejected",
    "n": "Count",
    "entity_id": "ID", "state": "State", "at_utc": "At (UTC)", "version": "Version",
    "received_utc": "Received (UTC)", "superseded_utc": "Replaced (UTC)",
    "client_ref": "Our ref, as quoted", "amount": "Cash amount",
    "settle_status": "Settlement status", "multiplier": "Multiplier",
    "signed_quantity": "Signed quantity", "first_fill_utc": "First fill (UTC)",
    "last_fill_utc": "Last fill (UTC)", "exec_id": "Fill", "exec_utc": "At (UTC)",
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
    "product_supplied": "Product supplied", "net_exports": "Net exports",
    "stocks": "Stocks, kbbl", "days_of_supply": "Days of supply",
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
    "difference_vs_eia", "net_imports", "net_exports", "implied_storage_change",
    "actual_storage_change", "residual", "signed_quantity",
    # options: a risk reversal and a move have a direction
    "rr25", "post_rr25", "move",
}
# Prices keep their quoted precision rather than being rounded by size.
PRICES = {"close", "low_52w", "high_52w"}
# Average and arrival prices of simulated trades: four decimals, as brokers confirm them.
TRADE_PRICES = {"price", "avg_price", "arrival_price", "limit_price", "interval_vwap",
                "day_vwap", "interval_low", "interval_high", "mark"}
PERCENTS = {"fill_rate", "clean_first_time", "trades_with_break", "first_recon_break_rate",
            "share", "beat_vwap", "utilization", "var_use", "share_of_gross", "net_use",
            "move_99", "daily_loss_use", "gross_use", "m1", "m2", "m3", "m6", "m12",
            # company models
            "fcf_yield", "implied_vs_today", "realization", "production_tax_rate",
            "tax_rate", "minority_share", "sales_error", "ebitda_error",
            "naive_ebitda_error",
            # options
            "rate", "pre_atm", "post_atm", "expected_move", "expected_move_low",
            "expected_move_high", "median_past_move", "mean_past_move", "post_rr25", "atm",
            "atm_bid", "atm_ask", "half_spread", "put25", "call25", "rr25", "put_skew",
            "move", "abs_move", "normal_move", "median_abs_move", "front_atm",
            # backtests
            "ann_return", "ann_vol", "hit_rate", "time_long", "time_short", "cost_drag",
            # storage forecast
            "vs_five_year",
            # futures curves
            "pct_of_front", "m2_vs_m1", "m13_vs_m1", "carry_12m"}
# Shares of market volume are often well under 1%, so they keep two decimals.
SMALL_PERCENTS = {"participation", "pct_adv", "median_pct_adv", "max_pct_adv",
                  "median_participation", "max_participation"}
WHOLE = {"quantity", "filled", "signed_quantity", "oldest_open", "multiplier",
         "net_quantity", "net_limit", "median_order", "bars", "minutes", "days", "quotes",
         "past_events"}
ONE_DECIMAL = {"median_days_to_resolve", "avg_open_breaks", "breaks_per_100", "pe",
               "ev_ebitda", "median_ev_ebitda", "days_of_supply"}
TWO_DECIMALS = {"range_position", "kupiec_p", "score", "share_price", "eps", "fcf_per_share",
                "model_elasticity", "beta", "beta_r2", "fit_r2", "realized_price",
                "unit_cash_cost", "unit_dda", "sales_fixed", "sales_slope", "ebitda_fixed",
                "ebitda_slope", "float_check", "implied_vs_past", "times_normal",
                "volume_ratio", "forward", "spot", "turnover"}
# Storage forecast: bcf and degree days to one decimal, signed where they are changes.
BCF = {"actual", "forecast", "avg_5y_change", "error", "naive_error", "bias", "hdd_dev",
       "cdd_dev"}
BCF_SIZES = {"mae", "rmse", "all_weeks", "withdrawal", "injection"}
# Backtest ratios: two decimals, with a sign, since below zero is the point.
SIGNED_TWO = {"sharpe", "t_stat", "long_only_sharpe", "corr_long_only", "zero_cost",
              "double_cost", "week_late", "first_half", "second_half", "position",
              "reading_value"}
# Benchmark prices in the company models: three decimals, since gas is quoted in them.
BENCHMARK_PRICES = {"benchmark_price", "benchmark_price_avg", "implied_benchmark",
                    "fcf_breakeven", "dividend_breakeven"}
STALE = "rgba(236, 70, 71, 0.16)"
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
    if field == "year":
        return "{:.0f}"
    if field in BENCHMARK_PRICES:
        return "{:,.3f}"
    if reports.is_percent(field) or field in PERCENTS:
        return f"{{:{sign}.1%}}"
    if field in SMALL_PERCENTS:
        return "{:.2%}"
    if field == "hourly_range_bps":     # a range has no sign
        return "{:,.1f}"
    if field.endswith("_bps"):          # costs in basis points: the sign is the point
        return "{:+,.1f}"
    if field in BCF:
        return "{:+,.1f}"
    if field in BCF_SIZES:
        return "{:,.1f}"
    if field in SIGNED_TWO:
        return "{:+,.2f}"
    if field.isdigit() and len(field) == 4:     # a calendar year's return
        return "{:+.1%}"
    if field in TWO_DECIMALS:
        return "{:,.2f}"
    if field in WHOLE:
        return f"{{:{sign},.0f}}"
    if field in ONE_DECIMAL:
        return "{:,.1f}"
    if field == "difference":
        return "{:+,.4f}"
    if field in TRADE_PRICES:
        return "{:,.4f}"
    if integer:
        return f"{{:{sign},.0f}}"
    if field in PRICES:
        values = scale if prices is None else prices
        finite = values[np.isfinite(values)]
        return "{:,.3f}" if finite.size and np.abs(finite).max() < 10 else "{:,.2f}"
    return f"{{:{sign},.{decimals(scale)}f}}"


def styled(frame: pd.DataFrame, rows_are_fields: bool = False,
           scale_by_row: bool = False, labels: dict[str, str] | None = None) -> Styler:
    """Label, sign and round a table for display.

    rows_are_fields: a transposed table whose rows are the measures (a balance sheet).
    scale_by_row: rows hold different units, so each row picks its own decimals.
    labels: column labels for this table, over the shared ones (a workbook's own).
    """
    names_for = LABELS if labels is None else {**LABELS, **labels}
    frame = frame.copy()
    fields = [str(r) for r in frame.index]
    if rows_are_fields:
        frame.index = pd.Index([names_for.get(f, f) for f in fields], name=frame.index.name)
        scale_by_row = True
    if frame.index.name:
        frame = frame.reset_index()
    else:
        frame = frame.reset_index(drop=True)
    names = [str(c) for c in frame.columns]
    frame.columns = [names_for.get(c, c) for c in names]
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


def highlight(styler: Styler, rows, colour: str = STALE) -> Styler:
    """Shade the rows where `rows` is true (positional, as `styled` numbers them)."""
    flags = np.asarray(rows, bool)
    return styler.apply(
        lambda r: [f"background-color: {colour}" if flags[r.name] else ""] * len(r), axis=1)


def card(row: pd.Series, labels: dict[str, str] | None = None) -> pd.DataFrame:
    """One record as label/value pairs, formatted as text, with empty fields left out.
    Streamlit shows a missing number as "None", so a single record reads better this way."""
    names_for = LABELS if labels is None else {**LABELS, **labels}
    items = []
    for field, value in row.items():
        if value is None or value == "" or (isinstance(value, float) and np.isnan(value)):
            continue
        field = str(field)
        if isinstance(value, int | float | np.number) and not isinstance(value, bool):
            # Prices and other named fields are formatted before `integer` is read.
            whole = float(value).is_integer()
            text = number_format(field, np.array([float(value)]), integer=whole).format(value)
        else:
            text = STAMP.sub(r"\1 \2", str(value))
        items.append((names_for.get(field, field), text))
    return pd.DataFrame(items, columns=["Item", "Value"])
