"""A driver-based model of a listed energy company: the commodity price flows to sales,
EBITDA, earnings and free cash flow, and the result is set against the share price.

Every company is reduced to the same form: for a benchmark price P, per unit of
production V (held at the latest year),

    sales   = V x (sales_fixed + sales_slope x P)
    EBITDA  = V x (ebitda_fixed + ebitda_slope x P)
    net     = (EBITDA - V x depletion per unit - interest) x (1 - tax rate) x (1 - minority)
    FCF     = EBITDA - interest - tax - capex

Producers take their terms from the latest full year in the 10-K:

- realization: sales per unit over the benchmark's average price that year. Where the
  10-K splits sales and production by product, each product has its own realization
  against its own benchmark: oil and NGL against WTI, gas against Henry Hub. Products
  priced off the other benchmark are held at its price today, so they are part of the
  fixed term; their own sensitivity is reported separately;
- production tax as a share of sales, and cash cost per unit (everything between sales
  after production tax and EBITDA), so ebitda_fixed = sales_fixed x (1 - tax) - cost and
  ebitda_slope = sales_slope x (1 - tax);
- depletion per unit, interest paid, the effective tax rate, capex, and the minority
  share of profit.

An LNG exporter does not tag its volumes, so V is 1 and its sales and EBITDA are fitted
as straight lines against the benchmark's annual average over the years from fit_from.

Against the market: P/E, FCF yield and EV/EBITDA at today's share price; the benchmark
prices at which FCF covers nothing (breakeven) and the dividend; and the benchmark price
the share price implies if the company traded at its own median EV/EBITDA over the last
five year ends. The stock's measured sensitivity to the benchmark is compared with the
model's.
"""

from __future__ import annotations

import sqlite3
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .. import prices, queries
from ..config import Catalog, Company
from . import facts as fx

STATUTORY_TAX = 0.23          # federal plus a typical state rate, when the year had a loss
MAX_TAX = 0.35
MAX_MINORITY = 0.5
BETA_SESSIONS = 252
GRID = np.round(np.arange(0.6, 1.41, 0.1), 2)       # benchmark as a multiple of today's
MULTIPLE_YEARS = 5
MIN_FIT_YEARS = 3
# Price x shares over the reported public float. Above 1 is normal (affiliates' shares
# are not in the float); a split or spin-off adjustment shows as about 0.5 or 2.
FLOAT_BAND = (0.85, 1.8)


@dataclass(frozen=True)
class Drivers:
    year: int
    method: str                    # "one realization", "by product" or "fitted"
    production: float
    sales_fixed: float
    sales_slope: float
    ebitda_fixed: float
    ebitda_slope: float
    unit_dda: float
    interest: float
    tax_rate: float
    minority_share: float
    capex: float
    dividends: float
    shares: float
    realization: float = np.nan    # sales per unit over the benchmark, that year
    production_tax_rate: float = np.nan
    unit_cash_cost: float = np.nan
    secondary_benchmark: str | None = None
    secondary_ebitda_slope: float = 0.0   # EBITDA per unit move in the other benchmark
    fit_r2: float = np.nan


def _common(history: pd.DataFrame, y: int, shares: float) -> dict:
    row = history.loc[y]
    tax = (row.income_tax / row.pretax if row.pretax and row.pretax > 0
           else STATUTORY_TAX)
    recent = history.loc[:y].tail(3)
    profit = recent.profit_loss.sum()
    minority = recent.minority_income.sum() / profit if profit > 0 else 0.0
    return {"year": y, "interest": 0.0 if np.isnan(row.interest) else row.interest,
            "tax_rate": float(np.clip(tax, 0.0, MAX_TAX)),
            "minority_share": float(np.clip(0.0 if np.isnan(minority) else minority, 0.0,
                                            MAX_MINORITY)),
            "capex": row.capex, "dividends": 0.0 if np.isnan(row.dividends)
            else row.dividends, "shares": shares}


def drivers(history: pd.DataFrame, shares: float, year: int | None = None,
            split: pd.DataFrame | None = None, benchmark: str | None = None,
            today: dict[str, float] | None = None) -> Drivers:
    """A producer's drivers from its latest complete year (or `year`'s).

    split: the year's products (facts.products). Used when it has sales for every
    product; products priced off a benchmark other than `benchmark` are held at their
    benchmark's price in `today`.
    """
    usable = history.dropna(subset=["production", "ebitda", "benchmark"])
    if usable.empty:
        raise ValueError("no year with sales, production and EBITDA")
    y = int(usable.index.max() if year is None else year)
    row = usable.loc[y]
    tax = 0.0 if np.isnan(row.production_tax_rate) else row.production_tax_rate
    cost = row.unit_cash_cost
    fixed, slope, method, other, other_slope = 0.0, row.realization, "one realization", None, 0.0
    if split is not None and len(split) and split.sales.notna().all():
        per_unit = split.volume / row.production * split.realization
        primary = split.benchmark == benchmark
        slope = float(per_unit[primary].sum())
        others = split[~primary]
        if len(others):
            other = others.benchmark.iloc[0]
            fixed = float((per_unit[~primary] * (today or {}).get(other, np.nan)).sum())
            other_slope = float((others.volume * others.realization).sum() * (1 - tax))
        method = "by product"
    return Drivers(
        method=method, production=row.production, sales_fixed=fixed, sales_slope=slope,
        ebitda_fixed=fixed * (1 - tax) - cost, ebitda_slope=slope * (1 - tax),
        unit_dda=row.unit_dda, realization=row.realization, production_tax_rate=tax,
        unit_cash_cost=cost, secondary_benchmark=other, secondary_ebitda_slope=other_slope,
        **_common(history, y, shares))


def fit(x: pd.Series, y: pd.Series) -> tuple[float, float, float]:
    """Intercept, slope and R² of a least-squares line."""
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (intercept + slope * x)
    r2 = 1 - (resid ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return float(intercept), float(slope), float(r2)


def fitted(history: pd.DataFrame, shares: float, since: int,
           year: int | None = None) -> Drivers:
    """An LNG exporter's drivers: sales and EBITDA fitted against the benchmark."""
    h = history.dropna(subset=["sales", "ebitda", "benchmark"]).loc[since:year]
    if len(h) < MIN_FIT_YEARS:
        raise ValueError(f"need {MIN_FIT_YEARS} years from {since} to fit, have {len(h)}")
    s0, s1, _ = fit(h.benchmark, h.sales)
    e0, e1, r2 = fit(h.benchmark, h.ebitda)
    y = int(h.index.max())
    return Drivers(method="fitted", production=1.0, sales_fixed=s0, sales_slope=s1,
                   ebitda_fixed=e0, ebitda_slope=e1, unit_dda=history.loc[y, "dda"],
                   fit_r2=r2, **_common(history, y, shares))


def forecast(d: Drivers, price: float) -> dict[str, float]:
    """One year at benchmark `price`."""
    sales = d.production * (d.sales_fixed + d.sales_slope * price)
    ebitda = d.production * (d.ebitda_fixed + d.ebitda_slope * price)
    ebit = ebitda - d.production * d.unit_dda
    pretax = ebit - d.interest
    tax = d.tax_rate * pretax           # a loss earns a credit at the same rate
    net = (pretax - tax) * (1 - d.minority_share)
    fcf = ebitda - d.interest - max(tax, 0.0) - d.capex
    return {"price": price, "sales": sales, "ebitda": ebitda, "ebit": ebit,
            "net_income": net, "eps": net / d.shares, "fcf": fcf,
            "fcf_to_equity": fcf * (1 - d.minority_share),
            "fcf_per_share": fcf * (1 - d.minority_share) / d.shares}


def solve(d: Drivers, target: float, field: str = "fcf_to_equity",
          high: float = 1000.0) -> float:
    """The benchmark price at which `field` equals `target` (it rises with price)."""
    low = 0.0
    if forecast(d, low)[field] >= target:
        return 0.0
    if forecast(d, high)[field] < target:
        return np.nan
    for _ in range(100):
        mid = (low + high) / 2
        if forecast(d, mid)[field] < target:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def ebitda_slope(d: Drivers) -> float:
    """Change in EBITDA per unit of benchmark price."""
    return d.production * d.ebitda_slope


def sensitivity(d: Drivers, price: float) -> pd.DataFrame:
    return pd.DataFrame([forecast(d, price * m) | {"multiple": m} for m in GRID])


def backtest(history: pd.DataFrame, since: int | None = None) -> pd.DataFrame:
    """Each year's sales and EBITDA predicted from the years before, given that year's
    actual price (and production); against simply repeating last year's EBITDA.

    Producers use the previous year's drivers. With `since` (an LNG exporter), each year
    uses lines fitted to the years from `since` up to the year before, once there are
    enough of them.
    """
    if since is not None:
        h = history.dropna(subset=["sales", "ebitda", "benchmark"]).loc[since:]
        rows = []
        for i in range(MIN_FIT_YEARS, len(h)):
            before, a = h.iloc[:i], h.iloc[i]
            s0, s1, _ = fit(before.benchmark, before.sales)
            e0, e1, _ = fit(before.benchmark, before.ebitda)
            sales, ebitda = s0 + s1 * a.benchmark, e0 + e1 * a.benchmark
            rows.append({"year": int(h.index[i]), "benchmark": a.benchmark,
                         "sales": a.sales, "predicted_sales": sales,
                         "sales_error": sales / a.sales - 1, "ebitda": a.ebitda,
                         "predicted_ebitda": ebitda, "ebitda_error": ebitda / a.ebitda - 1,
                         "naive_ebitda": before.ebitda.iloc[-1],
                         "naive_ebitda_error": before.ebitda.iloc[-1] / a.ebitda - 1})
        return pd.DataFrame(rows)
    h = history.dropna(subset=["production", "ebitda", "benchmark"])
    rows = []
    for prev, year in zip(h.index[:-1], h.index[1:], strict=True):
        p, a = h.loc[prev], h.loc[year]
        sales = a.production * p.realization * a.benchmark
        tax = 0.0 if np.isnan(p.production_tax_rate) else p.production_tax_rate
        ebitda = sales * (1 - tax) - a.production * p.unit_cash_cost
        rows.append({"year": int(year), "benchmark": a.benchmark,
                     "sales": a.sales, "predicted_sales": sales,
                     "sales_error": sales / a.sales - 1, "ebitda": a.ebitda,
                     "predicted_ebitda": ebitda, "ebitda_error": ebitda / a.ebitda - 1,
                     "naive_ebitda": p.ebitda, "naive_ebitda_error": p.ebitda / a.ebitda - 1})
    return pd.DataFrame(rows)


def share_prices(conn: sqlite3.Connection, ticker: str) -> pd.DataFrame:
    return pd.read_sql(
        "SELECT trade_date, close, adj_close FROM equity_bars WHERE ticker = ? "
        "ORDER BY trade_date", conn, params=(ticker,), index_col="trade_date",
        parse_dates=["trade_date"])


def multiples(history: pd.DataFrame, facts: fx.Facts, shares_px: pd.DataFrame,
              years: int = MULTIPLE_YEARS) -> pd.DataFrame:
    """EV/EBITDA at each of the last `years` fiscal year ends: closing price x diluted
    shares, plus debt and minority interest, less cash, over the year's EBITDA.

    The price source adjusts old closes for splits and spin-offs, so a close times the
    share count reported then can be wrong. Each year is checked against the public float
    the company itself reported in that year's 10-K (the market value of shares not held
    by affiliates): the price-based value must be within FLOAT_BAND of it, or the year is
    left out and reported.
    """
    floats = fx.instant(facts, "EntityPublicFloat")
    rows = []
    for year, r in history.dropna(subset=["ebitda", "diluted_shares"]).iterrows():
        close = shares_px.close[shares_px.index.year == year]
        if close.empty or close.index[-1].month != 12 or r.ebitda <= 0:
            continue
        debt = fx.year_end(facts, "LongTermDebtNoncurrent", year)
        if np.isnan(debt):
            debt = fx.year_end(facts, "LongTermDebt", year)
        else:
            current = fx.year_end(facts, "LongTermDebtCurrent", year)
            debt += 0.0 if np.isnan(current) else current
        cash = fx.year_end(facts, "CashAndCashEquivalentsAtCarryingValue", year)
        minority = fx.year_end(facts, "MinorityInterest", year)
        if np.isnan(debt) or np.isnan(cash):
            continue
        check = np.nan
        mid = floats[floats.index.year == year]
        if len(mid):
            on = mid.index[-1]
            before = shares_px.close[shares_px.index <= on]
            if len(before):
                check = before.iloc[-1] * r.diluted_shares / mid.iloc[-1]
        cap = close.iloc[-1] * r.diluted_shares
        ev = cap + debt + (0.0 if np.isnan(minority) else minority) - cash
        rows.append({"year": int(year), "price": close.iloc[-1], "market_cap": cap,
                     "ev": ev, "ebitda": r.ebitda, "ev_ebitda": ev / r.ebitda,
                     "float_check": check})
    out = pd.DataFrame(rows, columns=["year", "price", "market_cap", "ev", "ebitda",
                                      "ev_ebitda", "float_check"]).tail(years)
    bad = out.float_check.notna() & ~out.float_check.between(*FLOAT_BAND)
    for r in out[bad].itertuples():
        facts.note(r.year, "share price history",
                   f"price x shares is {r.float_check:.2f} times the public float the "
                   "company reported; the price source has likely adjusted old closes for "
                   "a split or spin-off. Year left out of the median multiple")
    return out.assign(used=~bad).reset_index(drop=True)


def beta(conn: sqlite3.Connection, catalog: Catalog, company: Company,
         sessions: int = BETA_SESSIONS) -> dict[str, float]:
    """Daily log returns of the shares regressed on the benchmark's, last `sessions` days
    both traded. Benchmark returns across a futures roll are left out."""
    inst = next(i for i in catalog.instruments if i.symbol == company.benchmark)
    bench = prices.daily_returns(queries.daily_bars(conn, inst.symbol), inst)
    px = share_prices(conn, company.ticker)
    level = px.adj_close.fillna(px.close)
    stock = np.log(level).diff()
    both = pd.concat([stock.rename("stock"), bench.rename("bench")], axis=1).dropna()
    both = both.tail(sessions)
    if len(both) < 60:
        return {"beta": np.nan, "r2": np.nan, "sessions": len(both)}
    cov = np.cov(both.stock, both.bench)
    b = cov[0, 1] / cov[1, 1]
    r2 = cov[0, 1] ** 2 / (cov[0, 0] * cov[1, 1])
    return {"beta": b, "r2": r2, "sessions": len(both)}


@dataclass
class Valuation:
    company: Company
    history: pd.DataFrame
    products: pd.DataFrame
    drivers: Drivers
    market: dict[str, float | str]
    base: dict[str, float]
    grid: pd.DataFrame
    backtest: pd.DataFrame
    multiples: pd.DataFrame
    findings: list[dict]

    def row(self) -> dict:
        return {"ticker": self.company.ticker, "name": self.company.name,
                "benchmark": self.company.benchmark, **self.market}


def value(conn: sqlite3.Connection, catalog: Catalog, company: Company) -> Valuation:
    f = fx.load(conn, company)
    if f.raw.empty:
        raise ValueError(f"{company.ticker}: no SEC facts stored; run `cplat refresh`")
    history = fx.history(conn, f)
    bal = fx.balance(f)
    shares, shares_on = bal["shares"]
    today = {i.symbol: float(queries.daily_bars(conn, i.symbol).close.iloc[-1])
             for i in catalog.instruments if i.symbol in set(fx.PRODUCT_BENCHMARK.values())
             | {company.benchmark}}
    split = pd.DataFrame()
    if company.kind == "lng":
        d = fitted(history, shares, company.fit_from)
    else:
        latest = history.dropna(subset=["production", "ebitda", "benchmark"])
        if latest.empty:
            raise ValueError(f"{company.ticker}: no year with sales, production and EBITDA")
        y = int(latest.index.max())
        split = fx.products(conn, f, y, latest.loc[y, "production"])
        if f.filing.empty:
            f.note(None, "product split", "no 10-K file stored (it needs SEC_CONTACT): one "
                   "realization for all products")
        d = drivers(history, shares, split=split, benchmark=company.benchmark, today=today)
    px = share_prices(conn, company.ticker)
    if px.empty:
        raise ValueError(f"{company.ticker}: no share prices stored; run `cplat refresh`")
    bench = queries.daily_bars(conn, company.benchmark).close
    price, bench_price = float(px.close.iloc[-1]), float(bench.iloc[-1])
    base = forecast(d, bench_price)
    debt, debt_on = bal["debt"]
    cash, _ = bal["cash"]
    minority, _ = bal["minority_interest"]
    minority = 0.0 if np.isnan(minority) else minority
    cap = price * shares
    ev = cap + debt + minority - cash
    hist = multiples(history, f, px)
    used = hist[hist.used]
    median = float(used.ev_ebitda.median()) if len(used) >= 3 else np.nan
    slope = ebitda_slope(d)
    implied = solve(d, ev / median, "ebitda") if median > 0 else np.nan
    b = beta(conn, catalog, company)
    market = {
        "share_date": px.index[-1].date().isoformat(), "share_price": price,
        "benchmark_date": bench.index[-1].date().isoformat(), "benchmark_price": bench_price,
        "shares": shares, "shares_on": None if shares_on is None
        else shares_on.date().isoformat(),
        "debt": debt, "cash": cash, "minority_interest": minority,
        "balance_on": None if debt_on is None else debt_on.date().isoformat(),
        "market_cap": cap, "ev": ev,
        "ebitda": base["ebitda"], "eps": base["eps"], "pe": price / base["eps"]
        if base["eps"] > 0 else np.nan,
        "fcf_yield": base["fcf_to_equity"] / cap, "ev_ebitda": ev / base["ebitda"]
        if base["ebitda"] > 0 else np.nan,
        "fcf_breakeven": solve(d, 0.0), "dividend_breakeven": solve(d, d.dividends),
        "median_ev_ebitda": median, "implied_benchmark": implied,
        "implied_vs_today": implied / bench_price - 1,
        # Equity move for a 1% benchmark move if EV/EBITDA held: the model's elasticity.
        "model_elasticity": ev / base["ebitda"] * slope * bench_price / cap
        if base["ebitda"] > 0 else np.nan,
        "beta": b["beta"], "beta_r2": b["r2"], "beta_sessions": b["sessions"],
    }
    return Valuation(company, history, split, d, market, base,
                     sensitivity(d, bench_price),
                     backtest(history, company.fit_from if company.kind == "lng" else None),
                     hist, f.findings)


def run(conn: sqlite3.Connection, catalog: Catalog) -> list[Valuation]:
    return [value(conn, catalog, c) for c in catalog.companies]


def drivers_frame(v: Valuation) -> pd.DataFrame:
    return pd.DataFrame([{"ticker": v.company.ticker, **asdict(v.drivers)}])
