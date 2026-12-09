"""The company model: SEC facts in, drivers, forecasts and market comparisons out.

The facts are a synthetic company-facts payload built from known drivers, so every
output can be checked exactly against the numbers that made it.
"""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from conftest import NOW, seed
from openpyxl import load_workbook

from commodity_platform import cli, db
from commodity_platform.config import CATALOG_PATH, Company, load_catalog
from commodity_platform.equity import facts as fx
from commodity_platform.equity import model, report
from commodity_platform.ingestion import sec

YEARS = range(2019, 2026)
VOLUME, REALIZATION, COST, DDA, PROD_TAX = 1e8, 0.6, 8.0, 12.0, 0.06
INTEREST, TAX, MINORITY, SHARES = 1e8, 0.2, 0.05, 1e8
OIL = Company(ticker="XOIL", cik=1, name="Test Oil", benchmark="CL", unit="boe",
              revenue="ResultsOfOperationsRevenueFromOilAndGasProducingActivities",
              capex="PaymentsToExploreAndDevelopOilAndGasProperties",
              impairments=("ImpairmentOfOilAndGasProperties",))
GAS = Company(ticker="XGAS", cik=2, name="Test Gas", benchmark="NG", unit="mcfe",
              revenue="Revenues", capex="PaymentsToAcquirePropertyPlantAndEquipment",
              impairments=("AssetImpairmentCharges",),
              hedges_in_revenue="DerivativeInstrumentsNotDesignatedAsHedgingInstruments"
              "GainLossNet")


def fact(val, end, start=None, form="10-K", filed=None, accn=None):
    year = int(end[:4])
    out = {"end": end, "val": val, "form": form, "fy": year, "fp": "FY",
           "filed": filed or f"{year + 1}-02-20", "accn": accn or f"0000000000-{year + 1}-1"}
    if start:
        out["start"] = start
    return out


def payload(company, bench: pd.Series, *, production_unit=None, production_scale=1.0,
            hedges=0.0, impairment=0.0, float_ratio=1.0, share_px=None, extra=None,
            realization=lambda year: REALIZATION):
    """Company facts for YEARS built from fixed drivers and the stored benchmark prices."""
    unit = production_unit or ("Boe" if company.unit == "boe" else "Mcfe")
    tags: dict[str, dict] = {}

    def put(tag, val, end, start=None, unit_name="USD", taxonomy="us-gaap", **kw):
        tags.setdefault((taxonomy, tag), {}).setdefault(unit_name, []).append(
            fact(val, end, start, **kw))

    for y in YEARS:
        start, end = f"{y}-01-01", f"{y}-12-31"
        sales = VOLUME * realization(y) * bench[y]
        ebitda = sales * (1 - PROD_TAX) - VOLUME * COST
        dda = VOLUME * DDA
        pretax = ebitda - dda - impairment - INTEREST
        put(company.revenue, sales + hedges, end, start)
        if company.hedges_in_revenue:
            put(company.hedges_in_revenue, hedges, end, start)
        put("ProvedDevelopedAndUndevelopedReserveProductionEnergy",
            VOLUME / production_scale, end, start, unit, "srt")
        put("OperatingIncomeLoss", ebitda - dda - impairment + hedges, end, start)
        put("DepreciationDepletionAndAmortization", dda, end, start)
        put("ProductionTaxExpense", sales * PROD_TAX, end, start)
        for tag in company.impairments:
            put(tag, impairment, end, start)
        put("InterestPaidNet", INTEREST, end, start)
        put("IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItems"
            "NoncontrollingInterest", pretax, end, start)
        put("IncomeTaxExpenseBenefit", TAX * pretax, end, start)
        profit = pretax * (1 - TAX)
        put("ProfitLoss", profit, end, start)
        put("NetIncomeLossAttributableToNoncontrollingInterest", MINORITY * profit, end, start)
        put("NetIncomeLoss", (1 - MINORITY) * profit, end, start)
        put(company.capex, 5e8, end, start)
        put("PaymentsOfDividendsCommonStock", 2e8, end, start)
        put("WeightedAverageNumberOfDilutedSharesOutstanding", SHARES, end, start, "shares")
        put("LongTermDebtNoncurrent", 2e9, end)
        put("LongTermDebtCurrent", 1e8, end)
        put("CashAndCashEquivalentsAtCarryingValue", 3e8, end)
        put("MinorityInterest", 5e8, end)
        put("EntityCommonStockSharesOutstanding", SHARES, f"{y + 1}-02-10", None, "shares",
            "dei")
        if share_px is not None:
            june = share_px[share_px.index <= f"{y}-06-30"].iloc[-1]
            ratio = float_ratio(y) if callable(float_ratio) else float_ratio
            put("EntityPublicFloat", june * SHARES / ratio, f"{y}-06-30", None, "USD",
                "dei")
    for args in extra or []:
        put(*args)
    facts: dict[str, dict] = {}
    for (taxonomy, tag), units in tags.items():
        facts.setdefault(taxonomy, {})[tag] = {"units": units}
    facts["us-gaap"]["SomethingElse"] = {"units": {"USD": [fact(1.0, "2025-12-31",
                                                                "2025-01-01")]}}
    return {"cik": company.cik, "entityName": company.name, "facts": facts}


def share_prices(level=40.0, seed_value=1):
    days = pd.bdate_range("2018-01-02", "2026-11-30")
    rng = np.random.default_rng(seed_value)
    return pd.Series(level * np.exp(rng.normal(0, 0.01, len(days)).cumsum()), days)


def put_shares(conn, ticker, close: pd.Series):
    rows = [{"trade_date": d.date().isoformat(), "open": c, "high": c, "low": c,
             "close": c, "adj_close": c, "volume": 1e6} for d, c in close.items()]
    db.upsert(conn, db.EQUITY_DAILY, ticker, rows, NOW)


@pytest.fixture
def store(conn, catalog):
    seed(conn, catalog)
    return conn


def load(conn, company, **kw):
    bench = fx.benchmark_by_year(conn, company.benchmark)
    px = share_prices()
    put_shares(conn, company.ticker, px)
    rows = sec.parse(payload(company, bench, share_px=px, **kw), company)
    db.upsert(conn, db.SEC_FACTS, company.ticker, rows, NOW)
    return fx.load(conn, company), bench, px


# --- ingestion ------------------------------------------------------------------------


def test_parse_keeps_the_model_tags_and_every_filing(store):
    bench = fx.benchmark_by_year(store, "CL")
    data = payload(OIL, bench)
    data["facts"]["us-gaap"]["NetIncomeLoss"]["units"]["USD"].append(
        fact(123.0, "2025-12-31", "2025-01-01", form="8-K"))
    # The next year's 10-K repeats 2024 as a comparative: a second row, not a replacement.
    data["facts"]["us-gaap"]["NetIncomeLoss"]["units"]["USD"].append(
        fact(7.0, "2024-12-31", "2024-01-01", filed="2026-02-20", accn="0000000000-2026-1"))
    rows = sec.parse(data, OIL)
    assert sum(r["tag"] == "NetIncomeLoss" and r["period_end"] == "2024-12-31"
               for r in rows) == 2
    assert {r["tag"] for r in rows} <= sec.tags(OIL)
    assert "SomethingElse" not in {r["tag"] for r in rows}
    assert all(r["form"] in sec.FORMS for r in rows)
    with pytest.raises(ValueError, match="expected CIK 1"):
        sec.parse({**data, "cik": 99}, OIL)
    with pytest.raises(ValueError, match="no facts"):
        sec.parse({"cik": 1, "facts": {}}, OIL)


def test_storing_facts_twice_changes_nothing_and_a_restatement_wins(store):
    f, bench, _ = load(store, OIL)
    rows = sec.parse(payload(OIL, bench), OIL)
    assert db.upsert(store, db.SEC_FACTS, OIL.ticker, rows, NOW) == (0, 0)
    # A later 10-K restates 2024's net income; the original row stays beside it.
    restated = rows + [dict(next(r for r in rows if r["tag"] == "NetIncomeLoss"
                                 and r["period_end"] == "2024-12-31"),
                            val=1.0, accn="0000000000-2026-9", filed="2026-03-01",
                            fact_key="restated")]
    db.upsert(store, db.SEC_FACTS, OIL.ticker, restated, NOW)
    # A 10-K also reports the fourth quarter alone: never taken for the year.
    quarter = dict(restated[-1], val=-5.0, period_start="2024-10-01", fact_key="q4",
                   filed="2026-04-01")
    db.upsert(store, db.SEC_FACTS, OIL.ticker, [*restated, quarter], NOW)
    f = fx.load(store, OIL)
    assert (f.raw.tag == "NetIncomeLoss").sum() == len(YEARS) + 2
    assert fx.annual(f, "NetIncomeLoss")[2024] == 1.0


# --- facts and checks -----------------------------------------------------------------


def test_production_in_the_wrong_unit_is_rescaled_and_reported(store):
    # Tagged as thousands of barrels, but the values are barrels: a real filing's error.
    f, bench, _ = load(store, OIL, production_unit="MBoe")
    h = fx.history(store, f)
    assert h.production.tolist() == pytest.approx([VOLUME] * len(YEARS))
    assert h.realization.tolist() == pytest.approx([REALIZATION] * len(YEARS))
    scaled = [x for x in f.findings if x["check"] == "production unit"]
    assert [x["year"] for x in scaled] == list(YEARS)
    assert all("scaled by 1e-3" in x["detail"] for x in scaled)


def test_production_off_by_a_million_is_rescaled(store):
    f, _, _ = load(store, OIL, production_unit="MMBoe")
    h = fx.history(store, f)
    assert h.production.tolist() == pytest.approx([VOLUME] * len(YEARS))
    assert all("scaled by 1e-6" in x["detail"] for x in f.findings)


def test_a_figure_in_the_right_unit_needs_no_correction(store):
    f, _, _ = load(store, OIL, production_unit="MBoe", production_scale=1e3)
    h = fx.history(store, f)
    assert h.production.tolist() == pytest.approx([VOLUME] * len(YEARS))
    assert not f.findings


def test_two_units_that_disagree_use_the_plausible_one(store):
    bench = fx.benchmark_by_year(store, "NG")
    end, start = "2025-12-31", "2025-01-01"
    # Also tagged in Bcfe with the mcfe value in it: a thousand times too big.
    bad = ("ProvedDevelopedAndUndevelopedReserveProductionEnergy", VOLUME / 1e3, end, start,
           "Bcfe", "srt")
    f, _, _ = load(store, GAS, production_unit="MMcfe", production_scale=1e3, extra=[bad])
    h = fx.history(store, f)
    assert h.production[2025] == pytest.approx(VOLUME)
    (note,) = f.findings
    assert note["year"] == 2025 and "used MMcfe" in note["detail"]
    assert bench.index.min() <= 2019


def test_two_plausible_units_use_the_more_precise(store):
    end, start = "2025-12-31", "2025-01-01"
    # The same production also tagged in Bcfe, rounded: 100 Bcfe against 100,123 MMcfe.
    exact = 100_123e3
    rounded = ("ProvedDevelopedAndUndevelopedReserveProductionEnergy", 100.0, end, start,
               "Bcfe", "srt")
    f, _, _ = load(store, GAS, production_unit="MMcfe", production_scale=VOLUME / 100_123,
                   extra=[rounded])
    assert fx.history(store, f).production[2025] == pytest.approx(exact)
    assert not f.findings


def test_mislabeled_figures_that_disagree_leave_the_year_out(store):
    end, start = "2025-12-31", "2025-01-01"
    # Two wrong units whose corrections disagree by half: no way to tell which is right.
    other = ("ProvedDevelopedAndUndevelopedReserveProductionEnergy", VOLUME * 1.5 / 1e6, end,
             start, "MMcfe", "srt")
    f, _, _ = load(store, GAS, production_unit="Bcfe", production_scale=1.0, extra=[other])
    h = fx.history(store, f)
    assert np.isnan(h.production[2025])
    assert any(x["year"] == 2025 and "left out" in x["detail"] for x in f.findings)


def test_implausible_production_leaves_the_year_out(store):
    end, start = "2022-12-31", "2022-01-01"
    f, _, _ = load(store, OIL)
    rows = f.raw[~((f.raw.tag == "ProvedDevelopedAndUndevelopedReserveProductionEnergy")
                   & (f.raw.period_end == end))]
    f = fx.Facts(OIL, pd.concat([rows, pd.DataFrame([{
        "tag": "ProvedDevelopedAndUndevelopedReserveProductionEnergy", "unit": "Boe",
        "val": VOLUME * 30, "form": "10-K", "period_start": start, "period_end": end,
        "filed": "2023-02-01", "taxonomy": "srt"}])], ignore_index=True))
    h = fx.history(store, f)
    # 30 times the barrels: no single power of a thousand fixes it.
    assert np.isnan(h.production[2022]) and h.production.notna().sum() == len(YEARS) - 1
    assert any(x["year"] == 2022 and "left out" in x["detail"] for x in f.findings)


def test_hedging_gains_come_out_of_sales_and_ebitda(store):
    f, bench, _ = load(store, GAS, hedges=3e8, impairment=1e8)
    h = fx.history(store, f)
    sales = VOLUME * REALIZATION * bench.reindex(h.index)
    assert h.sales.tolist() == pytest.approx(sales.tolist())
    assert h.ebitda.tolist() == pytest.approx((sales * (1 - PROD_TAX) - VOLUME * COST).tolist())
    assert h.hedges_removed.tolist() == pytest.approx([3e8] * len(YEARS))


# --- the model ------------------------------------------------------------------------


def test_drivers_reproduce_the_year_they_came_from(store):
    f, bench, _ = load(store, OIL, impairment=2e8)
    h = fx.history(store, f)
    d = model.drivers(h, SHARES)
    assert d.year == 2025 and d.realization == pytest.approx(REALIZATION)
    assert d.unit_cash_cost == pytest.approx(COST) and d.unit_dda == pytest.approx(DDA)
    assert d.tax_rate == pytest.approx(TAX) and d.minority_share == pytest.approx(MINORITY)
    out = model.forecast(d, bench[2025])
    assert out["sales"] == pytest.approx(h.sales[2025])
    assert out["ebitda"] == pytest.approx(h.ebitda[2025])
    # Impairments are one-off: the forecast leaves them out of earnings.
    assert out["net_income"] == pytest.approx(h.net_income[2025] + 2e8 * (1 - TAX)
                                              * (1 - MINORITY))


def test_forecast_by_hand():
    d = model.Drivers(year=2025, production=100.0, realization=0.5, production_tax_rate=0.1,
                      unit_cash_cost=5.0, unit_dda=10.0, interest=50.0, tax_rate=0.25,
                      minority_share=0.2, capex=300.0, dividends=40.0, shares=10.0)
    out = model.forecast(d, 80.0)
    # sales 4000; EBITDA 3600 - 500; EBIT 3100 - 1000; pretax 2050; net 1537.5 x 0.8.
    assert out["sales"] == 4000 and out["ebitda"] == 3100
    assert out["net_income"] == pytest.approx(1230) and out["eps"] == pytest.approx(123)
    assert out["fcf"] == pytest.approx(3100 - 50 - 512.5 - 300)
    for target, field in ((0.0, "fcf_to_equity"), (40.0, "fcf_to_equity"), (0.0, "ebitda")):
        price = model.solve(d, target, field)
        assert model.forecast(d, price)[field] == pytest.approx(target, abs=1e-6)
    assert model.solve(d, 1e12) != model.solve(d, 1e12)            # out of reach: NaN
    grid = model.sensitivity(d, 80.0)
    assert grid.eps.is_monotonic_increasing and grid.multiple.iloc[0] == 0.6
    assert model.ebitda_slope(d) == pytest.approx(
        model.forecast(d, 81.0)["ebitda"] - out["ebitda"])


def test_a_loss_year_uses_the_statutory_tax_rate():
    h = pd.DataFrame({"production": [1.0], "ebitda": [1.0], "benchmark": [1.0],
                      "realization": [1.0], "production_tax_rate": [0.0],
                      "unit_cash_cost": [0.0], "unit_dda": [0.0], "interest": [0.0],
                      "income_tax": [-5.0], "pretax": [-20.0], "profit_loss": [-15.0],
                      "minority_income": [1.0], "capex": [0.0], "dividends": [np.nan]},
                     index=pd.Index([2025], name="year"))
    d = model.drivers(h, 1.0)
    assert d.tax_rate == model.STATUTORY_TAX and d.minority_share == 0 and d.dividends == 0


def test_backtest_uses_only_the_year_before(store):
    f, bench, _ = load(store, OIL)
    test = model.backtest(fx.history(store, f))
    assert test.year.tolist() == list(YEARS)[1:]
    # Constant drivers: the model predicts every year exactly; repeating EBITDA does not.
    assert test.ebitda_error.abs().max() < 1e-9 and test.sales_error.abs().max() < 1e-9
    assert test.naive_ebitda_error.abs().max() > 0.01


def test_backtest_carries_last_years_realization(store):
    f, _, _ = load(store, OIL, realization=lambda y: 0.5 + 0.02 * (y - 2019))
    test = model.backtest(fx.history(store, f)).set_index("year")
    for y in list(YEARS)[1:]:
        r_before, r_now = 0.5 + 0.02 * (y - 1 - 2019), 0.5 + 0.02 * (y - 2019)
        assert test.sales_error[y] == pytest.approx(r_before / r_now - 1)


def test_a_split_adjusted_year_is_left_out_of_the_multiple(store):
    # In 2022 the price source's close is half the true price: price x shares is half the
    # public float the 10-K reported.
    f, _, px = load(store, OIL, float_ratio=lambda y: 0.5 if y == 2022 else 1.0)
    h = fx.history(store, f)
    m = model.multiples(h, f, model.share_prices(store, OIL.ticker), years=99)
    assert m.set_index("year").used.to_dict() == {y: y != 2022 for y in YEARS}
    assert m.float_check.drop(m.index[m.year == 2022]).tolist() == pytest.approx(
        [1.0] * (len(YEARS) - 1))
    assert any(x["year"] == 2022 and x["check"] == "share price history" for x in f.findings)
    row = m.set_index("year").loc[2025]
    assert row.ev == pytest.approx(px[px.index.year == 2025].iloc[-1] * SHARES
                                   + 2e9 + 1e8 + 5e8 - 3e8)
    assert len(model.multiples(h, f, model.share_prices(store, OIL.ticker))) == 5


def test_the_median_multiple_uses_only_checked_years(store, catalog):
    load(store, OIL, float_ratio=lambda y: 0.5 if y in (2023, 2024) else 1.0)
    v = model.value(store, replace(catalog, companies=(OIL,)), OIL)
    used = v.multiples[v.multiples.used]
    assert len(v.multiples) == 5 and len(used) == 3
    assert v.market["median_ev_ebitda"] == pytest.approx(used.ev_ebitda.median())
    assert v.market["median_ev_ebitda"] != pytest.approx(v.multiples.ev_ebitda.median())


def test_beta_recovers_a_known_sensitivity(store, catalog):
    bench = store.execute("SELECT trade_date, close FROM daily_bars WHERE symbol = 'NG' "
                          "ORDER BY trade_date").fetchall()
    days = pd.to_datetime([r[0] for r in bench])
    returns = np.log(pd.Series([r[1] for r in bench], days)).diff().fillna(0.0)
    noise = np.random.default_rng(5).normal(0, 0.0005, len(days))
    # The sensitivity was 0.1 until the last year, then 0.4: only the last year counts.
    weight = np.where(np.arange(len(days)) < len(days) - 300, 0.1, 0.4)
    put_shares(store, GAS.ticker, 30 * np.exp((weight * returns + noise).cumsum()))
    b = model.beta(store, catalog, GAS)
    assert b["beta"] == pytest.approx(0.4, abs=0.02) and b["r2"] > 0.8
    assert b["sessions"] == model.BETA_SESSIONS


def test_value_against_the_market(store, catalog):
    f, bench, px = load(store, OIL)
    v = model.value(store, replace(catalog, companies=(OIL,)), OIL)
    m = v.market
    today = store.execute("SELECT close FROM daily_bars WHERE symbol = 'CL' "
                          "ORDER BY trade_date DESC LIMIT 1").fetchone()[0]
    assert m["benchmark_price"] == today and m["share_price"] == pytest.approx(px.iloc[-1])
    assert m["market_cap"] == pytest.approx(px.iloc[-1] * SHARES)
    assert m["ev"] == pytest.approx(m["market_cap"] + 2.1e9 + 5e8 - 3e8)
    assert m["pe"] == pytest.approx(m["share_price"] / m["eps"])
    # At the implied price, the median multiple times model EBITDA is today's EV.
    implied = model.forecast(v.drivers, m["implied_benchmark"])["ebitda"]
    assert implied * m["median_ev_ebitda"] == pytest.approx(m["ev"])
    assert model.forecast(v.drivers, m["fcf_breakeven"])["fcf_to_equity"] == pytest.approx(
        0, abs=1e-3)
    assert m["model_elasticity"] == pytest.approx(
        m["ev"] / m["ebitda"] * model.ebitda_slope(v.drivers) * today / m["market_cap"])


def test_model_command_writes_the_workbook(store, catalog, tmp_path):
    load(store, OIL)
    load(store, GAS, hedges=1e8)
    both = replace(catalog, companies=(OIL, GAS))
    out = tmp_path / "model.xlsx"
    assert cli.cmd_model(store, both, type("A", (), {"out": out})()) == 0
    book = load_workbook(out)
    assert book.sheetnames == ["Notes", "Summary", "Drivers", "Sensitivity", "Backtest",
                               "Multiples", "History", "Data checks"]
    assert book["Summary"].max_row == 3
    sheets = report.tables(model.run(store, both))
    assert sheets["Summary"].ticker.tolist() == ["XOIL", "XGAS"]
    assert report.number_format("fcf_yield") == "0.0%"


def test_model_command_without_facts(store, catalog, capsys):
    empty = replace(catalog, companies=(OIL,))
    assert cli.cmd_model(store, empty, type("A", (), {"out": None})()) == 1
    assert "run `cplat refresh`" in capsys.readouterr().out


def test_catalog_companies(tmp_path):
    catalog = load_catalog()
    assert {c.ticker for c in catalog.companies} == {"FANG", "EQT"}
    text = (tmp_path / "c.toml")
    base = CATALOG_PATH.read_text()
    text.write_text(base.replace('benchmark = "NG"             # Appalachian',
                                 'benchmark = "XX"             # Appalachian'))
    with pytest.raises(ValueError, match="unknown benchmark XX"):
        load_catalog(text)
    text.write_text(base.replace('unit = "mcfe"', 'unit = "tonnes"'))
    with pytest.raises(ValueError, match="production unit"):
        load_catalog(text)


def test_the_sec_contact_comes_from_the_environment(monkeypatch):
    monkeypatch.delenv(sec.CONTACT_ENV, raising=False)
    assert sec.user_agent() == sec.USER_AGENT and not sec.has_contact()
    monkeypatch.setenv(sec.CONTACT_ENV, "  someone@example.com ")
    assert sec.user_agent() == f"{sec.USER_AGENT} someone@example.com"
    assert sec.has_contact()
