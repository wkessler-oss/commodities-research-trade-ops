import sqlite3
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from conftest import put_bars
from openpyxl import load_workbook

from commodity_platform import cli, db
from commodity_platform.config import load_catalog
from commodity_platform.risk import book as bk
from commodity_platform.risk import limits as lim
from commodity_platform.risk import pretrade, report, run, var
from commodity_platform.trading import blotter, simulate

LIMITS = lim.load()
# The test history prices natural gas and diesel near $50, over ten times their real
# levels, which puts some ordinary NG and HO orders over the order value limit. The desk
# fixture lifts that limit so only the deliberately bad orders are rejected; a test below
# keeps it.
DESK_LIMITS = replace(LIMITS, max_order_notional=1e9)


# --- limits and pre-trade checks ------------------------------------------------------


def test_limits_file(tmp_path):
    assert LIMITS.max_order["CL"] == 100 and LIMITS.net_position["USO"] == 300_000
    assert LIMITS.price_collar == 0.05 and LIMITS.warn_at == 0.8
    bad = tmp_path / "limits.toml"
    bad.write_text(lim.LIMITS_PATH.read_text().replace("warn_at = 0.8", "warn_at = 1.5"))
    with pytest.raises(ValueError, match="warn_at"):
        lim.load(bad)


def checks(found):
    return sorted(f["check"] for f in found)


def test_hard_checks():
    ok = pretrade.hard_checks("CL", 100, None, 80.0, 1000, LIMITS)
    assert ok == []                                              # at the limit is allowed
    assert checks(pretrade.hard_checks("CL", 101, None, 80.0, 1000, LIMITS)) == ["ORDER_SIZE"]
    # 130 contracts of 1,000 barrels at $80: over both size and value.
    assert checks(pretrade.hard_checks("CL", 130, None, 80.0, 1000, LIMITS)) == [
        "ORDER_NOTIONAL", "ORDER_SIZE"]
    assert checks(pretrade.hard_checks("USO", 70_000, None, 150.0, 1, LIMITS)) == [
        "ORDER_NOTIONAL"]
    # A limit price 5% away passes; further fails. Market orders have no collar.
    assert pretrade.hard_checks("CL", 1, 84.0, 80.0, 1000, LIMITS) == []
    collar = pretrade.hard_checks("CL", 1, 84.1, 80.0, 1000, LIMITS)
    assert checks(collar) == ["PRICE_COLLAR"] and collar[0]["action"] == "REJECT"
    assert collar[0]["value"] == pytest.approx(0.05125)


def test_soft_checks_warn_only_when_the_order_adds_risk():
    adv = 1_000_000.0
    assert checks(pretrade.soft_checks("USO", 6_000, 0, adv, LIMITS)) == ["ADV_SHARE"]
    assert pretrade.soft_checks("USO", 5_000, 0, adv, LIMITS) == []
    assert pretrade.soft_checks("USO", 5_000, 0, 0.0, LIMITS) == []    # no volume history
    # Net position limit 300,000: warn from 240,000, breach beyond 300,000.
    warn = pretrade.soft_checks("USO", 1_000, 239_500, 1e9, LIMITS)
    assert [(f["check"], f["action"]) for f in warn] == [("NET_POSITION", "WARN")]
    assert warn[0]["value"] == 240_500
    breach = pretrade.soft_checks("USO", -2_000, -299_000, 1e9, LIMITS)
    assert [(f["check"], f["action"]) for f in breach] == [("NET_POSITION", "BREACH")]
    # An order that reduces a large position raises nothing.
    assert pretrade.soft_checks("USO", -1_000, 299_000, 1e9, LIMITS) == []


# --- VaR ------------------------------------------------------------------------------


def test_var_and_es_on_a_known_distribution():
    pnl = pd.Series(np.arange(-50.0, 50.0))
    v, es = var.var_es(pnl)
    assert v == pytest.approx(-np.quantile(pnl, 0.01)) == pytest.approx(49.01)
    assert es == pytest.approx(49.0)          # mean of -50, -49, -48
    assert var.var_es(pd.Series(dtype=float)) == (0.0, 0.0)
    # 41 values put the 2.5% cut exactly on -39: the tail includes it.
    _, es = var.var_es(pd.Series(np.arange(-40.0, 1.0)))
    assert es == pytest.approx(39.5)


def test_scenarios_revalue_todays_exposure():
    days = pd.bdate_range("2026-01-01", periods=300)
    returns = pd.DataFrame({"A": 0.01, "B": np.nan}, index=days)
    returns.loc[days[-1], "A"] = -0.05
    exposure = pd.Series({"A": 1_000_000.0, "B": 500_000.0})
    pnl = var.scenarios(exposure, returns, days[-1])
    assert len(pnl) == var.WINDOW
    assert pnl.iloc[-1] == pytest.approx(-50_000)      # a missing return counts as no move
    assert pnl.iloc[0] == pytest.approx(10_000)
    assert len(var.scenarios(exposure, returns, days[10])) == 11   # only history so far


def test_kupiec():
    assert var.kupiec(1, 100) == pytest.approx(1.0)          # exactly as expected
    assert var.kupiec(0, 125) == pytest.approx(0.113, abs=1e-3)
    assert var.kupiec(10, 250) < 0.001                         # far too many
    assert var.kupiec(3, 250) > 0.5


# --- positions and P&L ----------------------------------------------------------------


def small_book(pnl: list[float], quantity: list[float] | None = None) -> bk.Book:
    """A one-instrument book with the given daily P&L and USO position."""
    days = pd.bdate_range("2026-11-02", periods=len(pnl))
    quantity = quantity or [0.0] * len(pnl)
    positions = pd.DataFrame({"date": days, "account_id": "ACC-ELS", "key": "USO",
                              "symbol": "USO", "quantity": quantity, "mark": 100.0,
                              "market_value": [q * 100.0 for q in quantity]})
    frame = pd.DataFrame({"date": days, "account_id": "ACC-ELS", "key": "USO",
                          "symbol": "USO", "pnl": pnl, "held_pnl": pnl})
    return bk.Book(days, pd.DataFrame(), pd.DataFrame(), positions[positions.quantity != 0],
                   frame)


def test_drawdown_counts_from_zero_until_the_first_gain():
    daily = bk.desk_daily(small_book([-5.0, -3.0, 10.0, -20.0]))
    assert daily.cum_pnl.tolist() == [-5, -8, 2, -18]
    assert daily.drawdown.tolist() == [-5, -8, 0, -20]


def test_held_pnl_leaves_out_the_days_trades(book, catalog):
    daily = bk.desk_daily(book)
    trades = book.trades
    close = np.array([book.marks.at[d, s] for d, s in zip(trades.trade_date, trades.symbol,
                                                           strict=True)])
    trading = (trades.signed_quantity * (close - trades.price) * trades.multiplier
               ).groupby(trades.trade_date).sum().reindex(book.days, fill_value=0.0)
    assert np.allclose(daily.held_pnl, daily.pnl - trading)
    assert (daily.held_pnl != daily.pnl).any()


@pytest.fixture
def desk(desk_db, catalog):
    simulate.simulate(desk_db, catalog, simulate.Params(sessions=40, bad_order_rate=0.4),
                      limits=DESK_LIMITS)
    return desk_db


@pytest.fixture
def book(desk, catalog):
    return bk.build(desk, catalog)


def test_daily_pnl_adds_up_to_the_trade_by_trade_total(book):
    daily = bk.desk_daily(book)
    assert daily.pnl.sum() == pytest.approx(bk.realized_check(book))
    assert np.allclose(daily.cum_pnl, daily.pnl.cumsum())
    assert (daily.drawdown <= 1e-9).all()


def test_positions_follow_the_allocations(book):
    pos, trades = book.positions, book.trades
    last = pos[pos.date == book.days[-1]]
    etf = trades[trades.contract.isna()].groupby(["account_id", "key"]).signed_quantity.sum()
    held = last[last.symbol.isin(["USO", "UNG", "XLE"])].set_index(["account_id", "key"])
    assert held.quantity.to_dict() == {k: v for k, v in etf.items() if v != 0}
    multiplier = {i.symbol: i.multiplier for i in load_catalog().instruments}
    assert np.allclose(pos.market_value, pos.quantity * pos.mark * pos.symbol.map(multiplier))


def test_futures_are_closed_at_their_last_trading_day(book):
    futures = book.positions.dropna(subset=["key"])
    expiry = book.trades.drop_duplicates("key").set_index("key").expiry.dropna()
    assert len(expiry) >= 2
    for key, last_day in expiry.items():
        held = futures[futures.key == key]
        assert (held.date <= last_day).all()
        if last_day < book.days[-1]:
            assert held.date.max() <= last_day


# --- the risk run ---------------------------------------------------------------------


@pytest.fixture
def result(desk, catalog):
    return run.run(desk, catalog, DESK_LIMITS)


def test_bad_orders_are_rejected_and_nothing_else(desk, result):
    assert result.replay_mismatches == []
    orders = blotter.orders(desk)
    injected = pd.read_sql("SELECT * FROM order_injections", desk)
    assert set(injected.error) == {"SIZE", "PRICE"}
    rejected = orders[orders.status == "REJECTED"]
    assert sorted(rejected.order_id) == sorted(injected.order_id)
    alerts = result.alerts[result.alerts.action == "REJECT"]
    expected = {"SIZE": "ORDER_SIZE", "PRICE": "PRICE_COLLAR"}
    for i in injected.itertuples():
        assert expected[i.error] in set(alerts[alerts.entity == i.order_id].check_name)
    # Rejected orders were never sent: no fills, and one REJECTED event each.
    assert not blotter.executions(desk).order_id.isin(rejected.order_id).any()
    events = blotter.events(desk)
    assert (events[events.entity_id.isin(rejected.order_id)].state == "REJECTED").all()


def test_an_ordinary_order_over_a_hard_limit_is_rejected(desk_db, catalog):
    simulate.simulate(desk_db, catalog, simulate.Params(sessions=40, bad_order_rate=0.0))
    orders = blotter.orders(desk_db)
    rejected = orders[orders.status == "REJECTED"]
    # $50 gas and $50 diesel (per gallon): see DESK_LIMITS
    assert len(rejected) and set(rejected.symbol) <= {"NG", "HO"}
    assert pd.read_sql("SELECT * FROM order_injections", desk_db).empty
    assert not blotter.executions(desk_db).order_id.isin(rejected.order_id).any()
    assert run.run(desk_db, catalog, LIMITS).replay_mismatches == []


def test_bad_orders_do_not_change_the_rest_of_the_desk(desk_db, catalog):
    simulate.simulate(desk_db, catalog, simulate.Params(sessions=40, bad_order_rate=0.0),
                      limits=DESK_LIMITS)
    clean = blotter.trades(desk_db)
    simulate.simulate(desk_db, catalog, simulate.Params(sessions=40, bad_order_rate=0.5),
                      limits=DESK_LIMITS)
    assert blotter.trades(desk_db).equals(clean)
    assert (blotter.orders(desk_db).status == "REJECTED").sum() > 5


def test_pre_trade_position_uses_only_earlier_fills(desk, catalog):
    futures = {i.symbol for i in catalog.instruments if i.asset_class == "future"}
    tight = replace(LIMITS, net_position={s: 20.0 if s in futures else 20_000.0
                                          for s in LIMITS.net_position})
    alerts = run.run(desk, catalog, replace(tight, max_order_notional=1e9)).alerts
    positions = alerts[(alerts.stage == "PRE_TRADE") & (alerts.check_name == "NET_POSITION")]
    assert len(positions) > 10
    orders = blotter.orders(desk).set_index("order_id")
    fills = blotter.executions(desk)
    expiry = bk.build(desk, catalog).trades.drop_duplicates("key").set_index("key").expiry
    for a in positions.itertuples():
        o = orders.loc[a.entity]
        before = fills.merge(orders[["contract"]], left_on="order_id", right_index=True)
        before = before[(before.symbol == o.symbol) & (before.exec_utc < o.arrival_utc)]
        key = before.contract.fillna(before.symbol)
        live = key.map(expiry).isna() | (key.map(expiry) >= pd.Timestamp(o.trade_date))
        sign = np.where(before.side == "BUY", 1, -1)
        position = float((sign * before.quantity)[live].sum())
        after = position + (1 if o.side == "BUY" else -1) * o.quantity
        assert a.value == pytest.approx(abs(after))
        assert abs(after) > abs(position)


def test_end_of_day_alerts_match_the_daily_numbers(desk, catalog):
    daily = run.run(desk, catalog, DESK_LIMITS).daily
    limits = replace(DESK_LIMITS, var_99=float(daily.var_99.median()),
                     gross=float(daily.gross_value.quantile(0.7)))
    result = run.run(desk, catalog, limits)
    eod = result.alerts[result.alerts.stage == "END_OF_DAY"]
    for check, column, limit in (("VAR_99", "var_99", limits.var_99),
                                 ("GROSS_EXPOSURE", "gross_value", limits.gross)):
        got = eod[eod.check_name == check].set_index("date").action
        values = daily[column]
        breach = {d.date().isoformat() for d, v in values.items() if v > limit}
        warn = {d.date().isoformat() for d, v in values.items()
                if limits.warn_at * limit <= v <= limit}
        assert set(got[got == "BREACH"].index) == breach and breach
        assert set(got[got == "WARN"].index) == warn
    assert (result.alerts.utilization > 0).all()


def test_end_of_day_thresholds_and_loss_sign():
    limits = replace(LIMITS, var_99=100.0, gross=1e12, daily_loss=50.0,
                     concentration_min_gross=1e12,
                     net_position={s: 1e12 for s in LIMITS.net_position})
    book = small_book([0.0, -50.0, -50.01, 80.0, -40.0])
    daily = bk.desk_daily(book).assign(var_99=[79.9, 80.0, 100.0, 100.01, 0.0])
    alerts = pd.DataFrame(run.end_of_day(book, daily, limits))
    got = {(a.check_name, a.date): a.action for a in alerts.itertuples()}
    days = [d.date().isoformat() for d in book.days]
    assert got == {
        ("VAR_99", days[1]): "WARN",        # exactly 80% of the limit
        ("VAR_99", days[2]): "WARN",        # exactly at the limit
        ("VAR_99", days[3]): "BREACH",
        ("DAILY_LOSS", days[1]): "WARN",    # a loss of exactly the limit
        ("DAILY_LOSS", days[2]): "BREACH",
        ("DAILY_LOSS", days[4]): "WARN",    # 40 is 80% of 50; the gain of 80 is not a loss
    }


def test_the_replay_reports_a_rejection_it_disagrees_with(desk, catalog):
    order = blotter.orders(desk).query("status == 'FILLED'").order_id.iloc[0]
    desk.execute("UPDATE orders SET status = 'REJECTED' WHERE order_id = ?", (order,))
    assert run.run(desk, catalog, DESK_LIMITS).replay_mismatches == [order]


def test_var_backtest_uses_the_next_days_held_pnl():
    days = pd.bdate_range("2026-11-02", periods=4).date.astype(str)
    daily = pd.DataFrame({"date": days, "var_99": [10.0, 10.0, 10.0, 10.0],
                          "held_pnl": [-50.0, -11.0, -9.0, -30.0]})
    summary, hits = report.backtest({"daily": daily})
    # Day 1's VaR against day 2's -11 (exceeded), day 2's against -9, day 3's against -30.
    assert summary.iloc[0][["days", "exceptions"]].tolist() == [3, 2]
    assert hits.date.tolist() == [days[0], days[2]]


def test_results_are_stored_and_cleared_by_a_new_simulation(desk, catalog, result):
    s = run.stored(desk)
    assert len(s["alerts"]) == len(result.alerts) and len(s["daily"]) == len(result.daily)
    assert s["daily"].var_99.tolist() == pytest.approx(result.daily.var_99.tolist())
    simulate.simulate(desk, catalog, simulate.Params(sessions=5))
    assert run.stored(desk) is None


def test_a_changed_simulated_schema_is_rebuilt_and_real_data_kept(conn, catalog):
    put_bars(conn, "CL", pd.Series([80.0], pd.to_datetime(["2026-11-30"])))
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute("DROP TABLE orders")
    conn.execute("CREATE TABLE orders (order_id TEXT PRIMARY KEY, status TEXT NOT NULL "
                 "CHECK (status IN ('NEW')), simulated INTEGER NOT NULL DEFAULT 1 "
                 "CHECK (simulated = 1))")
    db.init(conn, catalog)
    sql = conn.execute("SELECT sql FROM sqlite_master WHERE name = 'orders'").fetchone()[0]
    assert "REJECTED" in sql
    assert conn.execute("SELECT count(*) FROM daily_bars").fetchone()[0] == 1
    assert not db.drop_stale_simulated(conn, db.SCHEMA.read_text())


# --- report ---------------------------------------------------------------------------


def test_workbook(desk, catalog, result, tmp_path):
    s = run.stored(desk)
    sheets = report.tables(s, DESK_LIMITS)
    summary = sheets["VaR backtest"].iloc[0]
    assert summary.days == len(s["daily"]) - 1
    assert summary.expected == pytest.approx(summary.days * 0.01)
    assert sheets["Alerts by check"].alerts.sum() == len(s["alerts"])
    exposure = sheets["Exposure"]
    assert exposure.share_of_gross.sum() == pytest.approx(1.0)
    info = blotter.run_info(desk)
    path = report.to_excel(sheets, report.notes(info, pd.Timestamp("2026-12-01")),
                           tmp_path / "risk.xlsx")
    book = load_workbook(path)
    assert book["Notes"]["A2"].value == "SIMULATED"
    alerts = book["Alerts"]
    headers = [c.value for c in alerts[1]]
    action = headers.index("Action")
    use = headers.index("Use of limit")
    for row in alerts.iter_rows(min_row=2):
        shaded = row[0].fill.fgColor.rgb == "00FDE2E1"
        assert shaded == (row[action].value in ("BREACH", "REJECT"))
        assert row[use].number_format == "0.0%"


def test_cli(desk_db, tmp_path, monkeypatch, capsys):
    path = tmp_path / "platform.db"
    disk = sqlite3.connect(path)
    desk_db.backup(disk)
    disk.close()
    monkeypatch.setenv("COMMODITY_DB", str(path))
    assert cli.main(["risk"]) == 1   # nothing simulated yet
    assert cli.main(["simulate"]) == 0
    out_file = tmp_path / "risk.xlsx"
    assert cli.main(["risk", "--out", str(out_file)]) == 0
    out = capsys.readouterr().out
    assert "SIMULATED TRADES" in out and "Alerts by check" in out and "VaR backtest" in out
    assert out_file.exists()
