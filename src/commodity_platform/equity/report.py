"""Company model tables for the terminal and an Excel workbook."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd

from .. import workbook
from . import model

LABELS = {
    "ticker": "Ticker", "name": "Company", "benchmark": "Benchmark",
    "share_date": "Share price date", "share_price": "Share price",
    "benchmark_date": "Benchmark date", "benchmark_price": "Benchmark price",
    "shares": "Shares outstanding", "shares_on": "Shares as of", "debt": "Debt (USD)",
    "cash": "Cash (USD)", "minority_interest": "Minority interest (USD)",
    "balance_on": "Balance sheet as of", "market_cap": "Market cap (USD)",
    "ev": "Enterprise value (USD)", "ebitda": "EBITDA (USD)", "eps": "EPS (USD)",
    "pe": "P/E", "fcf_yield": "FCF yield", "ev_ebitda": "EV/EBITDA",
    "fcf_breakeven": "FCF breakeven price", "dividend_breakeven": "Dividend breakeven price",
    "median_ev_ebitda": "Median EV/EBITDA, last 5 year ends",
    "implied_benchmark": "Benchmark implied at median multiple",
    "implied_vs_today": "Implied vs today", "model_elasticity": "Model: equity % per 1%",
    "beta": "Market: equity % per 1%", "beta_r2": "R²", "beta_sessions": "Sessions",
    "year": "Year", "production": "Production", "realization": "Realization",
    "production_tax_rate": "Production tax rate", "unit_cash_cost": "Cash cost per unit",
    "unit_dda": "Depletion per unit", "interest": "Interest paid (USD)",
    "tax_rate": "Tax rate", "minority_share": "Minority share of profit",
    "capex": "Capex (USD)", "dividends": "Dividends (USD)", "sales": "Sales (USD)",
    "hedges_removed": "Hedging gains removed (USD)", "unit_sales": "Sales per unit",
    "production_tax": "Production tax (USD)", "operating_income": "Operating income (USD)",
    "dda": "DD&A (USD)", "impairments": "Impairments (USD)", "pretax": "Pre-tax income (USD)",
    "income_tax": "Income tax (USD)", "net_income": "Net income (USD)",
    "profit_loss": "Profit incl. minority (USD)", "minority_income": "Minority profit (USD)",
    "diluted_shares": "Diluted shares", "price": "Price", "multiple": "× today's price",
    "ebit": "EBIT (USD)", "fcf": "FCF (USD)", "fcf_to_equity": "FCF to shareholders (USD)",
    "fcf_per_share": "FCF per share (USD)", "predicted_sales": "Predicted sales (USD)",
    "sales_error": "Sales error", "predicted_ebitda": "Predicted EBITDA (USD)",
    "ebitda_error": "EBITDA error", "naive_ebitda_error": "Last year's EBITDA, error",
    "naive_ebitda": "Last year's EBITDA (USD)",
    "float_check": "Price × shares / public float", "used": "Used", "check": "Check",
    "detail": "Detail", "item": "Item", "method": "Method",
    "sales_fixed": "Sales, fixed part", "sales_slope": "Sales per $1 of benchmark",
    "ebitda_fixed": "EBITDA, fixed part", "ebitda_slope": "EBITDA per $1 of benchmark",
    "secondary_benchmark": "Other benchmark",
    "secondary_ebitda_slope": "EBITDA per $1 of other benchmark (USD)",
    "fit_r2": "Fit R²", "sales_source": "Sales from", "product": "Product",
    "unit": "Unit", "volume": "Volume", "benchmark_price_avg": "Benchmark average",
    "realized_price": "Realized price", "company_units": "Volume, company unit",
    "share": "Share of production",
}
PERCENT = {"fcf_yield", "implied_vs_today", "realization", "production_tax_rate", "tax_rate",
           "minority_share", "sales_error", "ebitda_error", "naive_ebitda_error", "share"}
WHOLE = {"shares", "debt", "cash", "minority_interest", "market_cap", "ev", "ebitda",
         "interest", "capex", "dividends", "sales", "hedges_removed", "production_tax",
         "operating_income", "dda", "impairments", "pretax", "income_tax", "net_income",
         "profit_loss", "minority_income", "diluted_shares", "ebit", "fcf", "fcf_to_equity",
         "predicted_sales", "predicted_ebitda", "production", "beta_sessions",
         "secondary_ebitda_slope", "volume", "company_units", "naive_ebitda"}
TWO = {"share_price", "eps", "fcf_breakeven", "dividend_breakeven",
       "implied_benchmark", "unit_sales", "unit_cash_cost", "unit_dda", "price",
       "fcf_per_share", "beta", "beta_r2", "model_elasticity", "float_check",
       "sales_fixed", "sales_slope", "ebitda_fixed", "ebitda_slope", "fit_r2",
       "realized_price"}
ONE = {"pe", "ev_ebitda", "median_ev_ebitda", "multiple"}
# Benchmark prices: a gas price needs three decimals.
THREE = {"benchmark", "benchmark_price"}


def number_format(column: str) -> str | None:
    if column in PERCENT:
        return "0.0%"
    if column in WHOLE:
        return "#,##0"
    if column in TWO:
        return "#,##0.00"
    if column in ONE:
        return "0.0"
    if column in THREE:
        return "#,##0.000"
    if column == "year":
        return "0"
    return None


def _stack(valuations: list[model.Valuation], frame) -> pd.DataFrame:
    parts = [frame(v).assign(ticker=v.company.ticker) for v in valuations]
    parts = [p for p in parts if len(p)]          # an LNG exporter has no products
    if not parts:
        return pd.DataFrame(columns=["ticker"])
    out = pd.concat(parts, ignore_index=True)
    return out[["ticker", *[c for c in out.columns if c != "ticker"]]]


def tables(valuations: list[model.Valuation]) -> dict[str, pd.DataFrame]:
    return {
        "Summary": pd.DataFrame([v.row() for v in valuations]),
        "Drivers": _stack(valuations, model.drivers_frame),
        "Products": _stack(valuations, lambda v: v.products.reset_index().rename(
            columns={"benchmark_price": "benchmark_price_avg"}) if len(v.products)
            else pd.DataFrame()),
        "Sensitivity": _stack(valuations, lambda v: v.grid[[
            "multiple", "price", "sales", "ebitda", "net_income", "eps", "fcf_to_equity",
            "fcf_per_share"]]),
        "Backtest": _stack(valuations, lambda v: v.backtest),
        "Multiples": _stack(valuations, lambda v: v.multiples),
        "History": _stack(valuations, lambda v: v.history.reset_index()),
        "Data checks": pd.DataFrame(
            [f for v in valuations for f in v.findings],
            columns=["ticker", "year", "check", "detail"]),
    }


def notes(generated: datetime) -> pd.DataFrame:
    rows = [
        ("Data", "Financials from the companies' 10-K and 10-Q filings (SEC XBRL company "
         "facts). Share and benchmark prices: daily closes. Nothing is simulated."),
        ("Generated (UTC)", generated.isoformat(timespec="seconds")),
        ("Drivers", "Producers: from the latest full fiscal year. Realization: sales per "
         "unit of production over the benchmark's average front-month price that year. "
         "Where the 10-K splits sales and production by product, each product has its own "
         "realization: oil and NGL against WTI, gas against Henry Hub; products on the "
         "other benchmark are held at its price today. Cash cost per unit: everything "
         "between sales after production tax and EBITDA."),
        ("LNG exporter", "It does not tag the volumes it sells, so its sales and EBITDA are "
         "fitted as straight lines against Henry Hub's annual average over the years from "
         "fit_from. The fit's R² is reported; a high R² does not make Henry Hub the cause."),
        ("Forecast", "One year at today's front-month price with production held at the "
         "latest year. No futures curve is stored, so the front month stands in for it."),
        ("EBITDA", "Operating income plus DD&A and impairments, less hedging gains the "
         "company books inside revenue: EBITDA at market prices, unhedged."),
        ("Breakevens", "Benchmark price at which free cash flow to shareholders is zero, and "
         "at which it equals last year's dividends."),
        ("Implied benchmark", f"The price at which today's EV is the company's median "
         f"EV/EBITDA over its last {model.MULTIPLE_YEARS} year ends, times model EBITDA."),
        ("Elasticity", "Model: % change in the share price for a 1% move in the benchmark if "
         "the price moved permanently and EV/EBITDA held. Market: the slope of daily share "
         f"returns on benchmark returns over the last {model.BETA_SESSIONS} sessions."),
        ("Backtest", "Each year predicted from the years before, given that year's actual "
         "price (and production): producers from the previous year's drivers, the LNG "
         "exporter from lines fitted to the earlier years. Against repeating last year's "
         "EBITDA."),
        ("Data checks", "Production units are checked against sales and corrected only "
         "when one power of a thousand fits; share price history is checked against the "
         "public float each 10-K reports. Every correction or exclusion is listed."),
        ("Limits", "No consensus estimates: they are not freely available, so the output "
         "is compared with the share price instead. Hedges, production growth and the "
         "futures curve are left out."),
    ]
    return pd.DataFrame(rows, columns=["item", "detail"])


def to_excel(sheets: dict[str, pd.DataFrame], notes_frame: pd.DataFrame,
             path: Path | BinaryIO) -> Path | BinaryIO:
    """Write the workbook. Years left out of the median multiple are shaded."""
    def shade(frame: pd.DataFrame) -> np.ndarray | None:
        if "used" not in frame.columns:
            return None
        return (~frame.used.astype(bool)).to_numpy()

    return workbook.write(sheets, notes_frame, path, LABELS, number_format, shade=shade)


def for_terminal(frame: pd.DataFrame) -> str:
    out = frame.copy()
    for column in out.columns:
        fmt = number_format(str(column))
        if not pd.api.types.is_numeric_dtype(out[column]) or out[column].dtype == bool:
            out[column] = out[column].astype(object).where(out[column].notna(), "")
            continue
        spec = {"0.0%": ".1%", "#,##0": ",.0f", "#,##0.00": ",.2f", "0.0": ".1f",
                "#,##0.000": ",.3f", "0": ".0f"}.get(fmt, ",.2f")
        out[column] = out[column].map(lambda v, s=spec: "-" if pd.isna(v) else f"{v:{s}}")
    return out.rename(columns=lambda c: LABELS.get(c, c)).to_string(index=False)
