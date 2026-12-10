"""What the Research tab shows: the company models and the research note.

Plain DataFrames, no Streamlit, so it is testable. All of it is real data: SEC filings
and market prices.
"""

from __future__ import annotations

import io
import sqlite3
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

from ..config import ROOT, Catalog
from ..equity import model, report

NOTE = ROOT / "docs" / "research-note.md"
SUMMARY = ["ticker", "name", "benchmark", "benchmark_price", "share_price", "eps", "pe",
           "fcf_yield", "ev_ebitda", "fcf_breakeven", "implied_benchmark",
           "implied_vs_today", "model_elasticity", "beta"]
CURVE = np.round(np.linspace(0.4, 1.6, 25), 3)     # benchmark as a multiple of today's


@dataclass
class Research:
    valuations: list[model.Valuation]
    sheets: dict[str, pd.DataFrame]
    error: str | None = None

    def get(self, ticker: str) -> model.Valuation:
        return next(v for v in self.valuations if v.company.ticker == ticker)


def load(conn: sqlite3.Connection, catalog: Catalog) -> Research | None:
    """The models, or None when there are no companies; an error message when the data
    they need is not stored yet."""
    if not catalog.companies:
        return None
    try:
        valuations = model.run(conn, catalog)
    except (ValueError, sqlite3.OperationalError) as exc:
        return Research([], {}, str(exc))
    return Research(valuations, report.tables(valuations))


def note() -> str | None:
    return NOTE.read_text() if NOTE.exists() else None


def summary(r: Research) -> pd.DataFrame:
    return r.sheets["Summary"][SUMMARY]


def curve(v: model.Valuation) -> pd.DataFrame:
    """EPS and free cash flow per share across benchmark prices, wide by price."""
    today = v.market["benchmark_price"]
    rows = [model.forecast(v.drivers, today * m) for m in CURVE]
    return pd.DataFrame({"EPS": [r["eps"] for r in rows],
                         "FCF per share": [r["fcf_per_share"] for r in rows]},
                        index=pd.Index([r["price"] for r in rows], name="price"))


def markers(v: model.Valuation) -> pd.DataFrame:
    """Benchmark prices worth marking on the curve, where they fall inside it."""
    m = v.market
    today = m["benchmark_price"]
    points = [("Today", today), ("Implied by the share price", m["implied_benchmark"]),
              ("FCF breakeven", m["fcf_breakeven"])]
    low, high = today * CURVE[0], today * CURVE[-1]
    return pd.DataFrame([(n, p) for n, p in points if pd.notna(p) and low <= p <= high],
                        columns=["marker", "price"])


def backtest_lines(v: model.Valuation) -> pd.DataFrame:
    """Reported EBITDA against the model's prediction from the year before, by year end."""
    b = v.backtest
    if b.empty:
        return pd.DataFrame()
    index = pd.to_datetime([f"{y}-12-31" for y in b.year])
    # No apostrophes or dots in the names: they become chart field names.
    return pd.DataFrame({"Reported": b.ebitda.to_numpy() / 1e9,
                         "Model from the year before": b.predicted_ebitda.to_numpy() / 1e9,
                         "Last year repeated": b.naive_ebitda.to_numpy() / 1e9},
                        index=index)


FITTED_MONEY = ("sales_fixed", "sales_slope", "ebitda_fixed", "ebitda_slope", "unit_dda")
PER_UNIT_ONLY = ("production", "realization", "production_tax_rate", "unit_cash_cost",
                 "secondary_benchmark", "secondary_ebitda_slope")


def driver_card(v: model.Valuation) -> tuple[pd.Series, dict[str, str]]:
    """The drivers as one record, with labels that say what each number is per."""
    row = model.drivers_frame(v).drop(columns="ticker").iloc[0]
    if v.drivers.method == "fitted":
        # Totals, not amounts per unit: shown in billions.
        row = row.drop(list(PER_UNIT_ONLY), errors="ignore").astype(object)
        for field in FITTED_MONEY:
            row[field] = f"${row[field] / 1e9:,.2f}bn"
        return row, {"sales_fixed": "Sales, fixed part", "sales_slope":
                     "Sales per $1 of benchmark", "ebitda_fixed": "EBITDA, fixed part",
                     "ebitda_slope": "EBITDA per $1 of benchmark", "unit_dda": "DD&A",
                     "fit_r2": "Fit R²"}
    unit = v.company.unit
    if not v.drivers.secondary_benchmark:
        row = row.drop(["secondary_benchmark", "secondary_ebitda_slope"])
    row = row.drop("fit_r2")
    return row, {"production": f"Production ({unit})",
                 "sales_fixed": f"Sales, fixed part (USD per {unit})",
                 "sales_slope": f"Sales per $1 of benchmark (USD per {unit})",
                 "ebitda_fixed": f"EBITDA, fixed part (USD per {unit})",
                 "ebitda_slope": f"EBITDA per $1 of benchmark (USD per {unit})",
                 "unit_dda": f"Depletion (USD per {unit})",
                 "unit_cash_cost": f"Cash cost (USD per {unit})"}


def checks(r: Research, ticker: str) -> pd.DataFrame:
    c = r.sheets["Data checks"]
    return c[c.ticker == ticker].drop(columns="ticker").reset_index(drop=True)


def workbook(r: Research, generated: datetime) -> bytes:
    """The same workbook `cplat model` writes, as bytes for a download."""
    buffer = io.BytesIO()
    report.to_excel(r.sheets, report.notes(generated), buffer)
    return buffer.getvalue()
