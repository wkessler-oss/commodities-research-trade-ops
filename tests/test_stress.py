from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest
from conftest import put_bars

from commodity_platform.config import load_catalog
from commodity_platform.curves import curve as cv
from commodity_platform.risk import limits as lim
from commodity_platform.risk import report, stress
from commodity_platform.risk import run as risk_run
from commodity_platform.trading import simulate

DESK_LIMITS = replace(lim.load(), max_order_notional=1e9)
UP = stress.CurveShock("Up", "parallel", size=0.2)
TILT = stress.CurveShock("Tilt", "tilt", near=-0.12, far=0.12)
WINTER = stress.CurveShock("Winter", "months", months={1: 0.3, 4: -0.1}, futures=("NG",))


# --- scenarios ------------------------------------------------------------------------


def test_the_scenario_file_loads(catalog):
    s = stress.load(catalog=catalog)
    assert [h.name for h in s.historical] == ["WTI below zero, April 2020",
                                              "Texas freeze, February 2021",
                                              "Russia invades Ukraine, March 2022"]
    assert s.historical[0].moves == "price" and s.historical[1].moves == "return"
    assert {c.kind for c in s.curve} == {"parallel", "tilt", "months"}
    assert s.etf_follows == {"USO": "CL", "UNG": "NG"}
    again = stress.from_json(stress.to_json(s))
    assert again == s


@pytest.mark.parametrize("old, new", [
    ('moves = "price"', 'moves = "percent"'),
    ("start = 2020-04-17", "start = 2020-04-30"),
    ('kind = "tilt"', 'kind = "twist"'),
    ('futures = ["NG"]', 'futures = ["XX"]'),
    ('USO = "CL"', 'USO = "UNG"'),
    ('name = "Every curve down 20%"', 'name = "Every curve up 20%"'),
])
def test_bad_scenario_files(tmp_path, catalog, old, new):
    text = stress.STRESS_PATH.read_text()
    # The settings, not the comments that explain them.
    lines = [line.replace(old, new) if not line.startswith("#") else line
             for line in text.splitlines()]
    assert lines != text.splitlines()
    bad = tmp_path / "stress.toml"
    bad.write_text("\n".join(lines))
    with pytest.raises(ValueError):
        stress.load(bad, catalog)


def test_curve_shock_moves():
    jan, apr = pd.Timestamp("2027-01-01"), pd.Timestamp("2027-04-01")
    assert UP.move("CL", 5, jan) == 0.2
    assert TILT.move("CL", 1, jan) == pytest.approx(-0.12)
    assert TILT.move("CL", 7, jan) == pytest.approx(0.0)          # halfway to the 13th
    assert TILT.move("CL", 13, jan) == TILT.move("CL", 30, jan) == pytest.approx(0.12)
    assert WINTER.move("NG", 1, jan) == 0.3 and WINTER.move("NG", 4, apr) == -0.1
    assert WINTER.move("NG", 2, pd.Timestamp("2027-02-01")) == 0.0
    assert WINTER.move("CL", 1, jan) == 0.0                          # gas only
    assert stress.describe(TILT) == "every future: front month -12%, 13th month +12%"


# --- historical moves -----------------------------------------------------------------


def test_daily_moves_follow_the_contract_across_a_roll():
    days = pd.bdate_range("2026-03-16", periods=4)
    levels = {1: pd.Series([10.0, 11.0, 20.0, 22.0], days),     # rolls on the third day
              2: pd.Series([19.0, 19.5, 25.0, 26.0], days)}
    roll = days[[2]]
    price = stress.daily_moves(levels, 1, roll, "price")
    assert np.isnan(price.iloc[0]) and price.iloc[1] == 1.0
    assert price.iloc[2] == pytest.approx(0.5)                  # 20 against 19.5, not 11
    returns = stress.daily_moves(levels, 1, roll, "return")
    assert returns.iloc[2] == pytest.approx(20 / 19.5 - 1)
    # Position 2 has no third month to come from: its roll move is unknown.
    assert np.isnan(stress.daily_moves(levels, 2, roll, "price").iloc[2])
    # A percentage move from a price at or below zero has no meaning.
    neg = {1: pd.Series([5.0, -5.0, 3.0, 4.0], days)}
    through = stress.daily_moves(neg, 1, days[:0], "return")
    assert through.iloc[1:3].isna().all() and through.iloc[3] == pytest.approx(1 / 3)
    assert stress.daily_moves(neg, 1, days[:0], "price").iloc[2] == 8.0


@pytest.fixture
def markets(seeded, catalog):
    return cv.load_all(seeded, catalog)


def etf_returns(conn, catalog):
    from commodity_platform import prices, queries
    return {i.symbol: prices.daily_returns(queries.daily_bars(conn, i.symbol), i)
            for i in catalog.instruments if i.asset_class == "etf"}


def test_a_replay_compounds_returns_and_adds_price_changes(seeded, catalog, markets):
    window = stress.Historical("W", date(2022, 3, 1), date(2022, 3, 10), "return")
    path = stress.historical_path(markets, etf_returns(seeded, catalog), window)
    close = markets["CL"].front
    sessions = close[(close.index > "2022-03-01") & (close.index <= "2022-03-10")].index
    assert list(path.cumulative.index) == list(sessions)
    expected = close.loc["2022-03-10"] / close.loc["2022-03-01"] - 1
    assert path.cumulative.CL1.iloc[-1] == pytest.approx(expected)
    priced = stress.historical_path(markets, etf_returns(seeded, catalog),
                                    replace(window, moves="price"))
    assert priced.cumulative.CL1.iloc[-1] == pytest.approx(
        close.loc["2022-03-10"] - close.loc["2022-03-01"])
    # ETFs move in percent either way.
    assert priced.cumulative.USO.equals(path.cumulative.USO)
    # Brent has no second or third month stored then: they move like its front month.
    assert path.fallback == {"BZ2": 1, "BZ3": 1}
    assert path.cumulative.BZ2.equals(path.cumulative.BZ1)
    with pytest.raises(ValueError, match="no stored prices"):
        stress.historical_path(markets, {}, stress.Historical("X", date(2000, 1, 3),
                                                              date(2000, 1, 7), "price"))


def test_a_price_through_zero_is_replayed_in_dollars(seeded, catalog):
    from commodity_platform import queries
    bars = queries.daily_bars(seeded, "CL").close
    crash = bars.copy()
    crash.loc["2020-04-20"] = -37.63
    put_bars(seeded, "CL", crash)
    markets = cv.load_all(seeded, catalog)
    window = stress.Historical("Zero", date(2020, 4, 17), date(2020, 4, 22), "price")
    path = stress.historical_path(markets, etf_returns(seeded, catalog), window)
    assert path.cumulative.CL1.loc["2020-04-20"] == pytest.approx(
        -37.63 - bars.loc["2020-04-17"])
    as_returns = stress.historical_path(markets, etf_returns(seeded, catalog),
                                        replace(window, moves="return"))
    assert as_returns.gaps.CL1 == 2          # to and from a negative price: no return


# --- revaluation ----------------------------------------------------------------------


def positions(day="2026-11-16"):
    """Long 10 CL front month, short 5 of the month after, short 1,000 USO, long XLE."""
    d = pd.Timestamp(day)
    return pd.DataFrame({
        "date": d, "account_id": "A",
        "key": ["CLZ26", "CLF27", "USO", "XLE"], "symbol": ["CL", "CL", "USO", "XLE"],
        "quantity": [10.0, -5.0, -1000.0, 200.0], "mark": [80.0, 81.0, 70.0, 90.0],
        "market_value": [800_000.0, -405_000.0, -70_000.0, 18_000.0]})


def test_positions_find_their_place_on_the_curve(markets):
    pos = stress.curve_positions(positions(), markets)
    front = markets["CL"].fronts.loc["2026-11-16"]
    assert front == pd.Timestamp("2026-12-01")
    assert pos.position.tolist() == [1, 2, 0, 0]
    assert pos.delivery.iloc[1] == pd.Timestamp("2027-01-01")


def test_a_replay_revalues_each_position_by_its_own_month(seeded, catalog, markets):
    x = stress.inputs(seeded, catalog, stress.Scenarios(
        (stress.Historical("P", date(2022, 3, 1), date(2022, 3, 10), "price"),
         stress.Historical("R", date(2022, 3, 1), date(2022, 3, 10), "return")), (), {}))
    result = stress.run(positions(), x)
    cum_p, cum_r = x.paths["P"].cumulative, x.paths["R"].cumulative
    pnl_p = 10 * 1000 * cum_p.CL1 - 5 * 1000 * cum_p.CL2 - 70_000 * cum_p.USO \
        + 18_000 * cum_p.XLE
    pnl_r = 800_000 * cum_r.CL1 - 405_000 * cum_r.CL2 - 70_000 * cum_r.USO \
        + 18_000 * cum_r.XLE
    for name, pnl in (("P", pnl_p), ("R", pnl_r)):
        row = result.summary.set_index("scenario").loc[name]
        assert row.pnl_worst == pytest.approx(pnl.min())
        assert row.worst_on == pnl.idxmin() and row.pnl_end == pytest.approx(pnl.iloc[-1])
        by = result.by_symbol[result.by_symbol.scenario == name].set_index("symbol").pnl
        assert by.sum() == pytest.approx(row.pnl_worst)
        assert row.futures_worst == pytest.approx(by.CL)
    path = result.path[result.path.scenario == "R"]
    assert np.allclose(path.pnl, pnl_r)


def test_curve_shocks_and_etfs_that_follow_a_future(seeded, catalog, markets):
    x = stress.inputs(seeded, catalog, stress.Scenarios((), (UP, TILT), {"USO": "CL"}))
    s = stress.run(positions(), x).summary.set_index("scenario")
    # USO moves like the CL front month; XLE does not move.
    assert s.loc["Up"].pnl_worst == pytest.approx(0.2 * (800_000 - 405_000 - 70_000))
    tilt_2nd = -0.12 + 0.24 / 12
    assert s.loc["Tilt"].pnl_worst == pytest.approx(
        -0.12 * 800_000 - 405_000 * tilt_2nd + 0.12 * 70_000)
    assert s.loc["Up"].futures_worst == pytest.approx(0.2 * 395_000)
    assert s.loc["Up"].gross_after == pytest.approx(
        800_000 * 1.2 + 405_000 * 1.2 + 70_000 * 1.2 + 18_000)
    assert pd.isna(s.loc["Up"].worst_on)


def test_results_scale_with_the_positions(seeded, catalog):
    x = stress.inputs(seeded, catalog)
    one = stress.run(positions(), x).summary.set_index("scenario")
    doubled = positions().assign(quantity=lambda f: 2 * f.quantity,
                                 market_value=lambda f: 2 * f.market_value)
    two = stress.run(doubled, x).summary.set_index("scenario")
    assert np.allclose(two.pnl_worst, 2 * one.pnl_worst)
    assert np.allclose(two.pnl_end, 2 * one.pnl_end)


def test_shocked_curve(markets):
    m = markets["NG"]
    out = stress.shocked_curve(m, WINTER)
    assert (out.index >= m.fronts[m.last]).all()
    moves = out.shocked / out.now - 1
    assert moves[out.index.month == 1].round(10).eq(0.3).all()
    assert moves[out.index.month == 4].round(10).eq(-0.1).all()
    assert moves[~out.index.month.isin([1, 4])].abs().max() < 1e-12


# --- the risk run, workbook and command line ------------------------------------------


@pytest.fixture
def risk_desk(desk_db, catalog):
    simulate.simulate(desk_db, catalog, simulate.Params(sessions=40), limits=DESK_LIMITS)
    result = risk_run.run(desk_db, catalog, DESK_LIMITS)
    return desk_db, result


def test_the_risk_run_stores_every_scenario_every_day(risk_desk):
    conn, result = risk_desk
    s = risk_run.stored(conn)
    names = [x.name for x in stress.load().all]
    days = s["positions"].date.unique()
    assert len(s["stress"]) == len(days) * len(names)
    assert set(s["stress"].scenario) == set(names)
    last = s["stress"][s["stress"].date == s["stress"].date.max()].set_index("scenario")
    path = s["stress_path"].groupby("scenario").pnl
    assert np.allclose(path.last().reindex(last[last.kind == "historical"].index),
                       last[last.kind == "historical"].pnl_end)
    assert np.allclose(path.min().reindex(last[last.kind == "historical"].index),
                       last[last.kind == "historical"].pnl_worst)
    assert set(s["stress_moves"].scenario) == set(names)
    assert stress.from_json(s["run"].iloc[0].stress) == stress.load()


def test_the_stress_sheets_check_the_limits(risk_desk):
    conn, _ = risk_desk
    s = risk_run.stored(conn)
    tight = replace(DESK_LIMITS, daily_loss=1.0, gross=1e12)
    table = report.stress_table(s, tight)
    lossy = table.loss > 1
    assert (table[lossy].action == "BREACH").all() and (table[~lossy].action == "").all()
    loose = report.stress_table(s, replace(DESK_LIMITS, daily_loss=1e12, gross=1e12))
    assert (loose.action == "").all()
    day = table.date.iloc[0]
    var_99 = s["daily"].set_index("date").var_99[day]
    assert np.allclose(table.var_multiple, table.loss / var_99)
    assert table.pnl_worst.is_monotonic_increasing
    history = report.stress_history(s)
    st = s["stress"].assign(loss=lambda f: (-f.pnl_worst).clip(lower=0))
    hist = st[st.kind == "historical"].groupby("date").loss.max()
    assert np.allclose(history.set_index("date").worst_historical.reindex(hist.index), hist)
    wide = report.stress_by_symbol(s).set_index("scenario")
    assert np.allclose(wide.pnl, table.set_index("scenario").pnl_worst.reindex(wide.index))
    sheets = report.tables(s, DESK_LIMITS)
    assert {"Stress tests", "Stress by instrument", "Stress history",
            "Stress moves"} <= set(sheets)


def test_cli_risk_prints_the_stress_tests(desk_db, monkeypatch, tmp_path, capsys):
    import sqlite3

    from commodity_platform import cli
    path = tmp_path / "platform.db"
    disk = sqlite3.connect(path)
    desk_db.backup(disk)
    disk.close()
    monkeypatch.setenv("COMMODITY_DB", str(path))
    assert cli.main(["simulate"]) == 0
    assert cli.main(["risk", "--out", str(tmp_path / "risk.xlsx")]) == 0
    out = capsys.readouterr().out
    assert "Stress tests on the positions at that close" in out
    assert "Russia invades Ukraine, March 2022" in out


def test_breach_and_warning_levels(risk_desk):
    conn, result = risk_desk
    s = risk_run.stored(conn)
    table = report.stress_table(s, DESK_LIMITS)
    assert np.allclose(table.loss, (-table.pnl_worst).clip(lower=0))
    loss = table.loss.max()
    assert loss > 0
    for share, action in ((1.5, "BREACH"), (0.9, "WARN"), (0.5, "")):
        limits = replace(DESK_LIMITS, daily_loss=loss / share, gross=1e12)
        worst = report.stress_table(s, limits).set_index("scenario").loc[table.scenario[0]]
        assert worst.action == action
    # Run again: the scenario moves are replaced, not added to.
    risk_run.run(conn, load_catalog(), DESK_LIMITS)
    moves = risk_run.stored(conn)["stress_moves"]
    assert not moves.duplicated(["scenario", "symbol"]).any()
