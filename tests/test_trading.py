import sqlite3

import numpy as np
import pandas as pd
import pytest

from commodity_platform import cli, queries
from commodity_platform.trading import blotter, contracts, simulate
from commodity_platform.trading.lifecycle import Allocation, Ledger, LifecycleError, Order

HOLIDAYS = ["2026-11-26", "2026-12-25"]


def sessions(start, end):
    days = pd.bdate_range(start, end)
    return days[~days.isin(pd.to_datetime(HOLIDAYS))]


def ts(day):
    return pd.Timestamp(day)


# --- contracts and settlement ---------------------------------------------------------


@pytest.mark.parametrize("symbol, day, expected", [
    ("CL", "2026-12-04", "CLF27"),   # December expired on 20 Nov
    ("CL", "2026-11-19", "CLZ26"),   # the day before December's last trading day
    ("CL", "2026-11-20", "CLZ26"),   # its last trading day: still the front contract
    ("CL", "2026-11-23", "CLF27"),
    ("NG", "2026-12-04", "NGF27"),   # January expires 29 Dec
    ("BZ", "2026-12-04", "BZG27"),   # Brent's January expired 30 Nov: front is February
    ("BZ", "2026-11-27", "BZF27"),
])
def test_front_contract(instruments, symbol, day, expected):
    code, expiry = contracts.front_contract(instruments[symbol], ts(day),
                                            sessions("2026-09-01", "2026-12-31"))
    assert code == expected and expiry >= ts(day)


def test_no_trading_near_expiry(instruments):
    blocked = contracts.blocked_sessions(instruments["CL"], sessions("2026-11-02", "2026-11-30"))
    # Two sessions before the 20 Nov expiry, the expiry, and the session after it.
    assert list(blocked) == [ts("2026-11-18"), ts("2026-11-19"), ts("2026-11-20"),
                             ts("2026-11-23")]
    assert contracts.blocked_sessions(instruments["USO"], sessions("2026-11-02",
                                                                   "2026-11-30")).empty


@pytest.mark.parametrize("trade, settle", [
    ("2026-11-25", "2026-11-27"),   # Thanksgiving skipped
    ("2026-11-27", "2026-11-30"),   # weekend skipped
    ("2026-10-09", "2026-10-13"),   # Columbus Day: markets open, settlement closed
    ("2024-05-24", "2024-05-29"),   # T+2 before the switch; Memorial Day skipped
    ("2024-05-28", "2024-05-29"),   # first T+1 trade date
])
def test_securities_settle_date(trade, settle):
    assert contracts.securities_settle_date(ts(trade)) == ts(settle)


def test_tick_price_stays_on_the_grid_inside_the_bar():
    assert simulate.tick_price(82.7349, 82.70, 82.74, 0.01) == 82.73
    assert simulate.tick_price(82.749, 82.70, 82.74, 0.01) == 82.74   # rounding up exits
    assert simulate.tick_price(3.4851, 3.481, 3.49, 0.001) == 3.485


def test_bars_end_where_the_next_one_starts(instruments):
    # The day after Thanksgiving the source gave half-hour-offset bars and a 30-minute bar.
    starts = ["2026-11-27T16:30:00Z", "2026-11-27T17:30:00Z", "2026-11-27T18:00:00Z"]
    hourly = pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0},
                          index=pd.Index(starts, name="start_utc"))
    bars = simulate.session_bars(hourly, instruments["CL"])[ts("2026-11-27")]
    assert [b.end.strftime("%H:%M") for b in bars] == ["17:30", "18:00", "19:00"]
    # ETF bars stop at the 16:00 New York close.
    etf = pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0},
                       index=pd.Index(["2026-11-30T20:30:00Z"], name="start_utc"))
    assert simulate.session_bars(etf, instruments["USO"])[ts("2026-11-30")][0].end == \
        pd.Timestamp("2026-11-30T21:00:00Z")


def test_split_lots_adds_up():
    lots = simulate.split_lots(10, np.array([0.5, 0.3, 0.2]))
    assert lots == [5, 3, 2]
    assert sum(simulate.split_lots(7, np.array([1.0, 1.0, 1.0]))) == 7


# --- lifecycle ------------------------------------------------------------------------


@pytest.fixture
def ledger(conn):
    conn.execute("INSERT INTO sim_runs VALUES (1, 'now', 7, 'a', 'b', 'c', '{}')")
    conn.executemany("INSERT INTO accounts (account_id, name, strategy) VALUES (?,?,?)",
                     simulate.ACCOUNTS)
    return Ledger(conn)


def order(order_id="O1", symbol="USO", quantity=300.0, order_type="MARKET", limit=None):
    return Order(order_id, 1, symbol, None, "BUY", quantity, order_type, limit, "TRD-01",
                 "BRK-A", "2026-11-30", "2026-11-30T15:00:00Z", 100.0)


def alloc(alloc_id="O1-A1", quantity=300.0, method="DVP"):
    return Allocation(alloc_id, "O1", "ACC-ELS", quantity, 100.0, "2026-11-30", "2026-12-01",
                      method)


def test_happy_path_is_logged_in_order(ledger, conn):
    ledger.new_order(order())
    ledger.fill("O1", "O1-E1", "2026-11-30T15:01:00Z", 100, 100.0)
    ledger.fill("O1", "O1-E2", "2026-11-30T15:30:00Z", 200, 101.0)
    ledger.allocate(alloc(), "2026-11-30T15:40:00Z")
    ledger.check_fully_allocated("O1")
    ledger.confirm("O1-A1", "2026-11-30T16:00:00Z", "BRK-A-1")
    ledger.fail("O1-A1", "2026-12-01T15:00:00Z", "no delivery")
    ledger.settle("O1-A1", "2026-12-02T15:00:00Z")
    states = [r[0] for r in conn.execute("SELECT state FROM lifecycle_events ORDER BY event_id")]
    assert states == ["NEW", "PARTIALLY_FILLED", "FILLED", "ALLOCATED", "CONFIRMED", "FAILED",
                      "SETTLED"]
    assert ledger.average_price("O1") == pytest.approx((100 * 100 + 200 * 101) / 300)
    row = conn.execute("SELECT status, broker_ref, settled_utc FROM allocations").fetchone()
    assert tuple(row) == ("SETTLED", "BRK-A-1", "2026-12-02T15:00:00Z")


@pytest.mark.parametrize("step, message", [
    (lambda lg: lg.fill("O1", "E9", "2026-11-30T15:01:00Z", 301, 100.0), "exceeds the order"),
    (lambda lg: lg.allocate(alloc(), "2026-11-30T15:40:00Z"), "only once it is done"),
    (lambda lg: lg.cancel_rest("O1", "2026-11-30T14:00:00Z", "x"), "before"),
])
def test_order_rules(ledger, step, message):
    ledger.new_order(order())
    with pytest.raises(LifecycleError, match=message):
        step(ledger)


def test_allocation_rules(ledger):
    ledger.new_order(order())
    ledger.fill("O1", "O1-E1", "2026-11-30T15:01:00Z", 300, 100.0)
    ledger.allocate(alloc(quantity=200), "2026-11-30T15:40:00Z")
    with pytest.raises(LifecycleError, match="allocated 200 of 300"):
        ledger.check_fully_allocated("O1")
    with pytest.raises(LifecycleError, match="exceed the fills"):
        ledger.allocate(alloc("O1-A2", quantity=101), "2026-11-30T15:40:00Z")
    with pytest.raises(LifecycleError, match="ALLOCATED -> SETTLED not allowed"):
        ledger.settle("O1-A1", "2026-12-01T15:00:00Z")  # not confirmed
    with pytest.raises(LifecycleError, match="FILLED -> FILLED not allowed"):
        ledger.fill("O1", "O1-E2", "2026-11-30T15:02:00Z", 1e-12, 100.0)


def test_futures_clear_and_cannot_fail(ledger):
    ledger.new_order(order(symbol="CL", quantity=5))
    ledger.fill("O1", "O1-E1", "2026-11-30T15:01:00Z", 5, 80.0)
    ledger.allocate(alloc(quantity=5, method="CLEARED"), "2026-11-30T15:10:00Z")
    ledger.confirm("O1-A1", "2026-11-30T15:20:00Z", "ref")
    with pytest.raises(LifecycleError, match="only DVP settlement can fail"):
        ledger.fail("O1-A1", "2026-11-30T15:30:00Z", "x")
    ledger.settle("O1-A1", "2026-11-30T15:30:00Z")
    assert ledger.state[("allocation", "O1-A1")] == "CLEARED"


def test_limit_price_must_match_the_order_type(ledger):
    with pytest.raises(LifecycleError, match="limit price"):
        ledger.new_order(order(order_type="LIMIT"))


def test_only_simulated_rows_can_be_stored(ledger, conn):
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO accounts VALUES ('REAL', 'x', 'y', 0)")


# --- the simulated desk ---------------------------------------------------------------


@pytest.fixture
def desk(desk_db, catalog):
    simulate.simulate(desk_db, catalog, simulate.Params(sessions=40))
    return desk_db


def test_run_is_deterministic_and_replaces_the_last(desk_db, catalog):
    p = simulate.Params(sessions=20)
    simulate.simulate(desk_db, catalog, p)
    first = blotter.trades(desk_db)
    counts = simulate.simulate(desk_db, catalog, p)
    assert blotter.trades(desk_db).equals(first)
    assert counts["allocations"] == len(first)
    simulate.simulate(desk_db, catalog, simulate.Params(seed=8, sessions=20))
    assert not blotter.trades(desk_db).equals(first)


def test_fills_use_real_bars_and_respect_limits(desk, instruments):
    fills = blotter.executions(desk)
    orders = blotter.orders(desk).set_index("order_id")
    assert len(fills) > 100
    for symbol, group in fills.groupby("symbol"):
        bars = queries.hourly_bars(desk, symbol)
        bars.index = pd.to_datetime(bars.index, utc=True)
        at = pd.to_datetime(group.exec_utc, utc=True)
        bar = bars.reindex(bars.index[bars.index.searchsorted(at, side="right") - 1])
        assert (group.price.to_numpy() >= bar.low.to_numpy() - 1e-9).all()
        assert (group.price.to_numpy() <= bar.high.to_numpy() + 1e-9).all()
        tick = instruments[symbol].tick
        assert np.allclose(group.price / tick, np.round(group.price / tick))
    with_orders = fills.join(orders[["limit_price", "arrival_utc"]], on="order_id")
    limited = with_orders.dropna(subset=["limit_price"])
    assert len(limited)
    assert ((limited.side != "BUY") | (limited.price <= limited.limit_price + 1e-9)).all()
    assert ((limited.side != "SELL") | (limited.price >= limited.limit_price - 1e-9)).all()
    assert (with_orders.exec_utc >= with_orders.arrival_utc).all()


def test_orders_arrive_in_the_day_session(desk, instruments):
    orders = blotter.orders(desk)
    for symbol, group in orders.groupby("symbol"):
        tz, open_, close = simulate.SESSIONS[instruments[symbol].asset_class]
        local = pd.to_datetime(group.arrival_utc, utc=True).dt.tz_convert(tz)
        assert ((local.dt.time >= open_) & (local.dt.time < close)).all()
        assert (local.dt.date.astype(str) == group.trade_date).all()


def test_futures_trade_the_front_contract_away_from_expiry(desk, instruments):
    orders = blotter.orders(desk)
    futures = [s for s, i in instruments.items() if i.asset_class == "future"]
    assert "HO" in futures
    for symbol in futures:
        days = queries.daily_bars(desk, symbol).index
        group = orders[orders.symbol == symbol]
        assert len(group)
        blocked = contracts.blocked_sessions(instruments[symbol], days)
        assert not pd.to_datetime(group.trade_date).isin(blocked).any()
        for day, code in zip(group.trade_date, group.contract, strict=True):
            assert contracts.front_contract(instruments[symbol], ts(day), days)[0] == code
    assert orders[orders.symbol.isin(["USO", "UNG", "XLE"])].contract.isna().all()


def test_allocations_add_up_and_settle_by_method(desk):
    orders = blotter.orders(desk).set_index("order_id")
    trades = blotter.trades(desk)
    assert (trades.groupby("order_id").quantity.sum() == orders.filled[orders.filled > 0]).all()
    assert (trades.groupby("order_id").price.nunique() == 1).all()  # average pricing
    lots = np.where(trades.symbol.isin(["USO", "UNG", "XLE"]), 100, 1)
    assert (trades.quantity % lots == 0).all()
    etf = trades[trades.method == "DVP"]
    assert set(etf.status) <= {"ALLOCATED", "CONFIRMED", "FAILED", "SETTLED"}
    assert set(trades[trades.method == "CLEARED"].status) <= {"ALLOCATED", "CONFIRMED",
                                                              "CLEARED"}
    expected = etf.trade_date.map(lambda d: contracts.securities_settle_date(ts(d)))
    assert (pd.to_datetime(etf.settle_date) == expected).all()
    done = trades[trades.status.isin(["SETTLED", "CLEARED"])]
    assert (done.confirmed_utc <= done.settled_utc).all()
    assert (trades.notional == trades.quantity * trades.price * trades.multiplier).all()
    sign = np.where(trades.side == "BUY", 1, -1)
    assert (trades.signed_quantity == sign * trades.quantity).all()
    assert (trades.simulated == 1).all()


def test_events_never_run_backwards_or_past_the_clock(desk):
    clock = blotter.run_info(desk)["clock_utc"]
    events = blotter.events(desk)
    assert (events.at_utc <= clock).all()
    for _, group in events.groupby(["entity", "entity_id"]):
        assert group.at_utc.is_monotonic_increasing


def test_a_clock_leaves_recent_trades_open(desk_db, catalog):
    clock = pd.Timestamp("2026-11-20T16:00:00Z")
    simulate.simulate(desk_db, catalog, simulate.Params(sessions=30), clock=clock)
    assert blotter.run_info(desk_db)["last_date"] == "2026-11-20"
    trades = blotter.trades(desk_db)
    # ETF trades from the 19th settled at 15:00 on the 20th; the 20th's settle on the 23rd.
    etf = trades[trades.method == "DVP"]
    confirmed_19th = etf[(etf.trade_date == "2026-11-19") & etf.confirmed_utc.notna()]
    assert len(confirmed_19th) and confirmed_19th.status.isin(["SETTLED", "FAILED"]).all()
    assert not etf[etf.trade_date == "2026-11-20"].status.isin(["SETTLED", "FAILED"]).any()
    # The session is still open at the clock, so nothing from the 20th is cancelled yet.
    orders = blotter.orders(desk_db)
    assert not orders[orders.trade_date == "2026-11-20"].status.eq("CANCELLED").any()
    assert (blotter.events(desk_db).at_utc <= "2026-11-20T16:00:00Z").all()


def test_nothing_executes_after_a_mid_bar_clock(desk_db, catalog):
    clock = pd.Timestamp("2026-11-20T15:30:00Z")
    p = simulate.Params(sessions=5, orders_per_session=40)
    simulate.simulate(desk_db, catalog, p, clock=clock)
    fills = blotter.executions(desk_db)
    assert len(fills[fills.exec_utc.str.startswith("2026-11-20")])
    assert (fills.exec_utc <= "2026-11-20T15:30:00Z").all()
    working = blotter.orders(desk_db).query("trade_date == '2026-11-20'").status
    assert working.isin(["NEW", "PARTIALLY_FILLED"]).any()


def test_the_session_in_progress_is_not_traded(desk_db, catalog):
    # No daily bar yet for 30 Nov: that session has not completed.
    desk_db.execute("DELETE FROM daily_bars WHERE trade_date = '2026-11-30'")
    simulate.simulate(desk_db, catalog, simulate.Params(sessions=10))
    assert blotter.run_info(desk_db)["last_date"] == "2026-11-27"
    assert (blotter.orders(desk_db).trade_date < "2026-11-30").all()


def test_exceptions_occur_at_their_rates(desk_db, catalog):
    p = simulate.Params(sessions=40, missing_confirm_rate=0.2, settle_fail_rate=0.3)
    simulate.simulate(desk_db, catalog, p)
    trades = blotter.trades(desk_db)
    unconfirmed = trades.confirmed_utc.isna().mean()
    failed = blotter.events(desk_db).query("state == 'FAILED'").entity_id.nunique()
    assert 0.1 < unconfirmed < 0.3
    assert failed > 10


def test_cli(desk_db, tmp_path, monkeypatch, capsys, catalog):
    path = tmp_path / "platform.db"
    disk = sqlite3.connect(path)
    desk_db.backup(disk)
    disk.close()
    monkeypatch.setenv("COMMODITY_DB", str(path))
    assert cli.main(["blotter"]) == 1  # nothing simulated yet
    assert cli.main(["simulate", "--seed", "3"]) == 0
    assert cli.main(["blotter"]) == 0
    out = capsys.readouterr().out
    assert out.count("SIMULATED TRADES") == 2 and "Lifecycle status" in out
