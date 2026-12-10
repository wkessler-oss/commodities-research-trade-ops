"""Annual financials of a producer from its stored SEC facts, with data checks.

Each fiscal year takes the value from the latest 10-K that reports it, so a restated
year uses the restatement. Production is tagged inconsistently across filings: the same
company may label barrels as thousands of barrels, or tag one figure in two units that
disagree by a thousand. Every production figure is therefore checked against the
company's own sales: sales per unit must be a plausible share of the benchmark price.
A figure that fails is rescaled only if exactly one power of a thousand makes it pass,
and every correction is reported.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import queries
from ..config import Company

ANNUAL_FORMS = ("10-K", "10-K/A")
# Production units as tagged, in the company's base unit (boe or mcfe).
SCALE = {
    "boe": {"Boe": 1.0, "boe": 1.0, "MBoe": 1e3, "MMBoe": 1e6},
    "mcfe": {"Mcfe": 1.0, "MMcfe": 1e3, "Bcfe": 1e6, "Tcfe": 1e9},
}
# Sales per unit as a share of the benchmark: per boe against WTI, per mcfe against Henry
# Hub. Outside this band a production figure is taken to be in the wrong unit.
PLAUSIBLE = (0.15, 2.0)
PRODUCTION_TAG = "ProvedDevelopedAndUndevelopedReserveProductionEnergy"


@dataclass
class Facts:
    company: Company
    raw: pd.DataFrame
    findings: list[dict] = field(default_factory=list)
    # Facts by one dimension from the latest 10-K's own file (empty without SEC_CONTACT).
    filing: pd.DataFrame = field(default_factory=pd.DataFrame)

    def note(self, year: int | None, check: str, detail: str) -> None:
        self.findings.append({"ticker": self.company.ticker, "year": year, "check": check,
                              "detail": detail})


def load(conn: sqlite3.Connection, company: Company) -> Facts:
    raw = pd.read_sql("SELECT * FROM sec_facts WHERE ticker = ?", conn,
                      params=(company.ticker,))
    filing = pd.read_sql("SELECT * FROM sec_filing_facts WHERE ticker = ?", conn,
                         params=(company.ticker,))
    return Facts(company, raw, filing=filing)


def _days(frame: pd.DataFrame) -> pd.Series:
    return (pd.to_datetime(frame.period_end) - pd.to_datetime(frame.period_start)).dt.days


def annual(facts: Facts, tag: str, unit: str = "USD") -> pd.Series:
    """Full-year values by fiscal year (the year the period ends), latest 10-K first."""
    f = facts.raw
    f = f[(f.tag == tag) & (f.unit == unit) & f.form.isin(ANNUAL_FORMS)
          & f.period_start.notna()]
    f = f[_days(f).between(350, 380)]
    if f.empty:
        return pd.Series(dtype=float)
    f = f.sort_values("filed").drop_duplicates("period_end", keep="last")
    out = f.set_index(pd.to_datetime(f.period_end).dt.year).val.sort_index()
    return out[~out.index.duplicated(keep="last")].rename(tag)


def instant(facts: Facts, tag: str, unit: str = "USD") -> pd.Series:
    """Point-in-time values by date, from any filing, latest filing first."""
    f = facts.raw
    f = f[(f.tag == tag) & (f.unit == unit) & f.period_start.isna()]
    if f.empty:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    f = f.sort_values("filed").drop_duplicates("period_end", keep="last")
    return f.set_index(pd.to_datetime(f.period_end)).val.sort_index().rename(tag)


def benchmark_by_year(conn: sqlite3.Connection, symbol: str) -> pd.Series:
    """Average daily close of the benchmark's front month in each calendar year."""
    close = queries.daily_bars(conn, symbol).close
    return close.groupby(close.index.year).mean()


def production(facts: Facts, sales: pd.Series, benchmark: pd.Series) -> pd.Series:
    """Annual production in the company's base unit, each figure checked against sales."""
    c = facts.company
    scales = SCALE[c.unit]
    f = facts.raw
    f = f[(f.tag == PRODUCTION_TAG) & f.form.isin(ANNUAL_FORMS) & f.period_start.notna()]
    f = f[_days(f).between(350, 380)]
    out = {}
    for year, group in f.groupby(pd.to_datetime(f.period_end).dt.year):
        if year not in sales.index or year not in benchmark.index:
            continue
        latest = group.sort_values("filed").drop_duplicates("unit", keep="last")
        price = benchmark[year]

        def share(volume: float, sales_value: float = sales[year],
                  price: float = price) -> float:
            return sales_value / volume / price

        candidates = []
        for row in latest.itertuples():
            if row.unit not in scales:
                facts.note(year, "production unit", f"unknown unit {row.unit}, ignored")
                continue
            volume = row.val * scales[row.unit]
            ok = PLAUSIBLE[0] <= share(volume) <= PLAUSIBLE[1]
            candidates.append((row.unit, volume, ok))
        good = [(u, v) for u, v, ok in candidates if ok]
        if good:
            unit, volume = min(good, key=lambda g: scales[g[0]])   # the most granular unit
            for u, v, ok in candidates:
                if not ok:
                    facts.note(year, "production unit",
                               f"the {u} figure is {v / volume:,.0f} times the {unit} figure "
                               f"in the same filing; used {unit}")
            out[year] = volume
            continue
        fixed = []
        for u, v, _ in candidates:
            for power in (-6, -3, 3, 6):
                if PLAUSIBLE[0] <= share(v * 10.0 ** power) <= PLAUSIBLE[1]:
                    fixed.append((u, v, v * 10.0 ** power, power))
        if len({round(x[2]) for x in fixed}) == 1:
            u, v, volume, power = fixed[0]
            facts.note(year, "production unit",
                       f"tagged in {u}, but sales per unit would be {share(v):.4g} times "
                       f"the benchmark; scaled by 1e{power:+d}, giving "
                       f"{share(volume):.0%} of the benchmark")
            out[year] = volume
        else:
            facts.note(year, "production", "no figure gives plausible sales per unit; "
                       "year left out")
    return pd.Series(out, dtype=float).sort_index()


# --- by product, from the 10-K's own file ---------------------------------------------

REVENUE_TAG = "RevenueFromContractWithCustomerExcludingAssessedTax"
VOLUME_TAG = "ProvedDevelopedAndUndevelopedReservesProduction"
# Members naming one product, as companies tag them. Anything else is ignored.
REVENUE_MEMBERS = {
    "OilExplorationandProductionMember": "oil", "CrudeOilMember": "oil", "OilMember": "oil",
    "OilAndCondensateMember": "oil", "NaturalGasLiquidsProductionMember": "ngl",
    "NaturalGasLiquidsMember": "ngl", "NaturalGasLiquidsReservesMember": "ngl",
    "NaturalGasProductionMember": "gas", "NaturalGasMember": "gas",
    "NaturalGasReservesMember": "gas",
}
# Members holding the sales of all the company's own production.
TOTAL_MEMBERS = {"OilNaturalGasAndNaturalGasLiquidMember", "OilAndGasMember",
                 "SalesOfNaturalGasNGLsAndOilAtProductionMember"}
VOLUME_MEMBERS = {"CrudeOilMember": "oil", "OilReservesMember": "oil",
                  "OilAndCondensateReservesMember": "oil",
                  "NaturalGasLiquidsReservesMember": "ngl", "NaturalGasReservesMember": "gas"}
PRODUCTS = ("oil", "ngl", "gas")
PRODUCT_BENCHMARK = {"oil": "CL", "ngl": "CL", "gas": "NG"}
PRODUCT_UNIT = {"oil": "bbl", "ngl": "bbl", "gas": "mcf"}
VOLUME_SCALE = {"bbl": {"bbl": 1.0, "bbls": 1.0, "mbbl": 1e3, "mbbls": 1e3, "mmbbl": 1e6,
                        "mmbbls": 1e6},
                "mcf": {"mcf": 1.0, "mmcf": 1e3, "bcf": 1e6, "tcf": 1e9}}
# Realized price over the benchmark, per product. Wide for gas: Permian gas has sold for
# a small fraction of Henry Hub.
PRODUCT_BAND = {"oil": (0.5, 1.5), "ngl": (0.05, 1.0), "gas": (0.02, 2.5)}
# A product's volume in the company's production unit.
TO_COMPANY_UNIT = {("bbl", "boe"): 1.0, ("mcf", "boe"): 1 / 6, ("bbl", "mcfe"): 6.0,
                   ("mcf", "mcfe"): 1.0}


def _filing(facts: Facts, tag: str, axis: str) -> pd.DataFrame:
    f = facts.filing
    if f.empty:
        return f
    f = f[(f.tag == tag) & (f.axis == axis)]
    return f.assign(year=pd.to_datetime(f.period_end).dt.year)


def product_total(facts: Facts) -> pd.Series:
    """Sales of the company's own production by year, where the 10-K reports them."""
    f = _filing(facts, REVENUE_TAG, "ProductOrServiceAxis")
    if f.empty:
        return pd.Series(dtype=float)
    f = f[f.member.isin(TOTAL_MEMBERS)]
    return f.sort_values("filed").groupby("year").val.last()


def products(conn: sqlite3.Connection, facts: Facts, year: int,
             production_total: float) -> pd.DataFrame:
    """Volume, sales and realization of each product in `year`, from the 10-K's own file.

    Volumes are checked like total production: each product's realized price must be a
    plausible share of its benchmark, or its figure is rescaled by the one power of a
    thousand that makes it so. Sales are left empty when the 10-K does not split them.
    """
    c = facts.company
    vol = _filing(facts, VOLUME_TAG, "ReserveQuantitiesByTypeOfReserveAxis")
    rev = _filing(facts, REVENUE_TAG, "ProductOrServiceAxis")
    if vol.empty or c.kind != "producer":
        return pd.DataFrame()
    vol = vol[(vol.year == year) & vol.member.isin(VOLUME_MEMBERS)]
    rev = rev[(rev.year == year) & rev.member.isin(REVENUE_MEMBERS)]
    revenue = rev.assign(product=rev.member.map(REVENUE_MEMBERS)).groupby("product").val.max()
    rows = []
    for r in vol.sort_values("filed").drop_duplicates("member", keep="last").itertuples():
        product = VOLUME_MEMBERS[r.member]
        unit = PRODUCT_UNIT[product]
        scale = VOLUME_SCALE[unit].get(r.unit.lower())
        if scale is None:
            facts.note(year, "product volume", f"{product}: unknown unit {r.unit}, ignored")
            continue
        volume = r.val * scale
        sales = revenue.get(product, np.nan)
        price = benchmark_by_year(conn, PRODUCT_BENCHMARK[product]).get(year, np.nan)
        if not np.isnan(sales):
            band = PRODUCT_BAND[product]

            def share(v: float, sales: float = sales, price: float = price) -> float:
                return sales / v / price
            if not band[0] <= share(volume) <= band[1]:
                fits = [p for p in (-6, -3, 3, 6)
                        if band[0] <= share(volume * 10.0 ** p) <= band[1]]
                if len(fits) != 1:
                    facts.note(year, "product volume", f"{product}: no plausible figure; "
                               "the split is not used")
                    return pd.DataFrame()
                facts.note(year, "product volume",
                           f"{product}: tagged in {r.unit}, but the realized price would "
                           f"be {share(volume):.4g} times the benchmark; scaled by "
                           f"1e{fits[0]:+d}, giving {share(volume * 10.0 ** fits[0]):.0%}")
                volume *= 10.0 ** fits[0]
        rows.append({"product": product, "unit": unit, "volume": volume, "sales": sales,
                     "benchmark": PRODUCT_BENCHMARK[product], "benchmark_price": price,
                     "realized_price": sales / volume,
                     "realization": sales / volume / price,
                     "company_units": volume * TO_COMPANY_UNIT[(unit, c.unit)]})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["share"] = out.company_units / out.company_units.sum()
    total = out.company_units.sum()
    if abs(total / production_total - 1) > 0.02:
        facts.note(year, "product volume", f"products add up to {total:,.0f} {c.unit}, "
                   f"against total production of {production_total:,.0f}")
    if out.sales.isna().any():
        facts.note(year, "product sales", "the 10-K does not split sales by product: one "
                   "realization for all products")
    return out.set_index("product").reindex([p for p in PRODUCTS if p in set(out["product"])])


def _sum(facts: Facts, tags: tuple[str, ...]) -> pd.Series:
    parts = [annual(facts, t) for t in tags]
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.Series(dtype=float)
    return pd.concat(parts, axis=1).sum(axis=1, min_count=1)


def history(conn: sqlite3.Connection, facts: Facts) -> pd.DataFrame:
    """One row per fiscal year with everything the model needs, as reported."""
    c = facts.company
    revenue = annual(facts, c.revenue)
    in_revenue = (annual(facts, c.hedges_in_revenue) if c.hedges_in_revenue
                  else pd.Series(dtype=float)).reindex(revenue.index)
    in_costs = (annual(facts, c.hedges_in_costs) if c.hedges_in_costs
                else pd.Series(dtype=float)).reindex(revenue.index)
    sales = revenue.sub(in_revenue.fillna(0.0))
    source = pd.Series("company facts", index=sales.index)
    if c.kind == "producer":
        # Sales of the company's own production, where the 10-K reports them: leaves out
        # other businesses (pipelines, purchased oil) that the price does not drive.
        own = product_total(facts).reindex(sales.index)
        sales = own.fillna(sales)
        source[own.notna()] = "10-K, own production"
    bench = benchmark_by_year(conn, c.benchmark)
    out = pd.DataFrame({"sales": sales, "sales_source": source,
                        "hedges_removed": in_revenue.fillna(0.0) + in_costs.fillna(0.0)})
    out.loc[in_revenue.isna() & in_costs.isna(), "hedges_removed"] = np.nan
    out["benchmark"] = bench.reindex(out.index)
    out["production"] = (production(facts, sales, bench).reindex(out.index)
                         if c.kind == "producer" else np.nan)
    out["unit_sales"] = out.sales / out.production
    out["realization"] = out.unit_sales / out.benchmark
    out["production_tax"] = annual(facts, "ProductionTaxExpense").reindex(out.index)
    out["operating_income"] = annual(facts, "OperatingIncomeLoss").reindex(out.index)
    out["dda"] = annual(facts, "DepreciationDepletionAndAmortization").reindex(out.index)
    out["impairments"] = _sum(facts, c.impairments).reindex(out.index)
    # EBITDA before impairments and before hedging gains, wherever they were booked.
    out["ebitda"] = (out.operating_income + out.dda + out.impairments.fillna(0.0)
                     - out.hedges_removed.fillna(0.0))
    tax = out.production_tax.fillna(0.0)
    out["production_tax_rate"] = tax / out.sales
    out["unit_cash_cost"] = (out.sales - tax - out.ebitda) / out.production
    out["unit_dda"] = out.dda / out.production
    out["interest"] = annual(facts, "InterestPaidNet").reindex(out.index)
    out["pretax"] = annual(
        facts, "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItems"
        "NoncontrollingInterest").reindex(out.index)
    out["income_tax"] = annual(facts, "IncomeTaxExpenseBenefit").reindex(out.index)
    out["net_income"] = annual(facts, "NetIncomeLoss").reindex(out.index)
    out["profit_loss"] = annual(facts, "ProfitLoss").reindex(out.index)
    out["minority_income"] = annual(
        facts, "NetIncomeLossAttributableToNoncontrollingInterest").reindex(out.index)
    out["capex"] = annual(facts, c.capex).reindex(out.index)
    dividends = annual(facts, "PaymentsOfDividendsCommonStock")
    if dividends.empty:
        dividends = annual(facts, "PaymentsOfDividends")
    out["dividends"] = dividends.reindex(out.index)
    out["diluted_shares"] = annual(facts, "WeightedAverageNumberOfDilutedSharesOutstanding",
                                   "shares").reindex(out.index)
    out["eps"] = annual(facts, "EarningsPerShareDiluted", "USD/shares").reindex(out.index)
    out = out[out.sales.notna()].rename_axis("year")
    noted = {f["year"] for f in facts.findings}
    untagged = [int(y) for y in out.index[out.production.isna()] if y not in noted
                and c.kind == "producer"]
    if untagged:
        span = (f"{untagged[0]}" if len(untagged) == 1
                else f"{untagged[0]}-{untagged[-1]}")
        facts.note(None, "production", f"not tagged for {span}: those years have sales "
                   "but cannot be modeled, and are left out")
    return out


def balance(facts: Facts) -> dict[str, tuple[float, pd.Timestamp | None]]:
    """The latest debt, cash, minority interest and share count, with their dates."""
    def last(tag: str, unit: str = "USD") -> tuple[float, pd.Timestamp | None]:
        s = instant(facts, tag, unit)
        return (float(s.iloc[-1]), s.index[-1]) if len(s) else (np.nan, None)

    noncurrent, when = last("LongTermDebtNoncurrent")
    current = instant(facts, "LongTermDebtCurrent")
    if current.empty:
        current = instant(facts, "DebtCurrent")
    if when is not None:
        debt = noncurrent + float(current.get(when, 0.0))
    else:
        debt, when = last("LongTermDebt")
    if when is None:
        facts.note(None, "debt", "no debt figure tagged")
    return {"debt": (debt, when), "cash": last("CashAndCashEquivalentsAtCarryingValue"),
            "minority_interest": last("MinorityInterest"),
            "shares": last("EntityCommonStockSharesOutstanding", "shares")}


def year_end(facts: Facts, tag: str, year: int) -> float:
    s = instant(facts, tag)
    hit = s[s.index.year == year]
    hit = hit[(hit.index.month == 12)]
    return float(hit.iloc[-1]) if len(hit) else np.nan
