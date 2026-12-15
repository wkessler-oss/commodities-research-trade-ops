import io
import re
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import NOW, _stream, put_hourly, seed
from openpyxl import load_workbook
from streamlit.testing.v1 import AppTest

from commodity_platform import db, prices, quality
from commodity_platform.backtest import run as backtest_run
from commodity_platform.config import load_catalog
from commodity_platform.dashboard import backtest_view as bv
from commodity_platform.dashboard import charts, tables
from commodity_platform.dashboard import curves_view as cvv
from commodity_platform.dashboard import data as dd
from commodity_platform.dashboard import desk as dk
from commodity_platform.dashboard import margin_view as mv
from commodity_platform.dashboard import research_view as rs
from commodity_platform.dashboard import risk_view as rv
from commodity_platform.dashboard import tca_view as tv
from commodity_platform.execution import report as exec_report
from commodity_platform.margin import run as margin_run
from commodity_platform.recon import run as recon_run
from commodity_platform.risk import limits as lim
from commodity_platform.risk import report as risk_report
from commodity_platform.risk import run as risk_run
from commodity_platform.trading import simulate

APP = str(Path(dd.__file__).with_name("app.py"))


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    """A seeded file database with one quality run, as the dashboard would find it."""
    path = tmp_path_factory.mktemp("store") / "platform.db"
    catalog = load_catalog()
    conn = db.connect(path)
    db.init(conn, catalog)
    seed(conn, catalog)
    quality.run(conn, catalog, NOW)
    conn.close()
    return path


# Error rates well above the defaults, so a short run has every kind of break.
NOISY = simulate.Params(sessions=30, missing_confirm_rate=0.05, settle_fail_rate=0.15,
                        broker_error_rate=0.15, no_reference_rate=0.06, duplicate_rate=0.04,
                        unknown_trade_rate=0.2, custodian_error_rate=0.3)


def build_desk(path, reconcile: bool, risk: bool | None = None):
    catalog = load_catalog()
    conn = db.connect(path)
    db.init(conn, catalog)
    seed(conn, catalog)
    quality.run(conn, catalog, NOW)
    for i in catalog.instruments:
        put_hourly(conn, i.symbol, "2026-10-01", "2026-11-30", i.asset_class == "etf",
                   _stream(3, i.symbol))
    simulate.simulate(conn, catalog, NOISY)
    if reconcile:
        recon_run.reconcile_all(conn)
    if reconcile if risk is None else risk:
        risk_run.run(conn, catalog)
        margin_run.run(conn, catalog)
    conn.close()
    return path


@pytest.fixture(scope="module")
def desk_store(tmp_path_factory):
    """A store with a simulated desk and its reconciliation."""
    return build_desk(tmp_path_factory.mktemp("desk") / "platform.db", reconcile=True)


@pytest.fixture(scope="module")
def desk(desk_store):
    conn = dd.connect_read_only(desk_store)
    yield dk.load(conn)
    conn.close()


@pytest.fixture(scope="module")
def tca(desk_store):
    conn = dd.connect_read_only(desk_store)
    yield tv.load(conn, load_catalog())
    conn.close()


@pytest.fixture(scope="module")
def risk(desk_store):
    conn = dd.connect_read_only(desk_store)
    yield rv.load(conn)
    conn.close()


@pytest.fixture
def ro(store):
    conn = dd.connect_read_only(store)
    yield conn
    conn.close()


# --- data -----------------------------------------------------------------------------


def test_return_index_starts_at_100_and_carries_dropped_sessions():
    days = pd.bdate_range("2026-11-02", periods=5)
    returns = {"A": pd.Series([np.nan, 0.1, np.nan, -0.5, 0.2], days),
               "B": pd.Series(np.nan, days)}
    index = dd.return_indices(returns, days[1])
    assert index.index[0] == days[1] and list(index.columns) == ["A"]  # B has no returns
    assert index.A.tolist() == pytest.approx([100, 100, 50, 60])


def test_return_index_aligns_instruments_with_different_holidays():
    a = pd.Series([0.0, 0.1, 0.1], pd.to_datetime(["2026-11-25", "2026-11-26", "2026-11-27"]))
    b = pd.Series([0.0, 0.2], pd.to_datetime(["2026-11-25", "2026-11-27"]))  # 26th closed
    index = dd.return_indices({"A": a, "B": b}, pd.Timestamp("2026-11-25"))
    assert index.loc["2026-11-26", "B"] == 100  # level carried over the holiday
    assert index.loc["2026-11-27"].tolist() == pytest.approx([121, 120])


def test_rolling_vol_matches_the_price_summary(ro):
    catalog = load_catalog()
    snap = dd.load(ro, catalog, None)
    vol = dd.rolling_vol(snap.returns, pd.Timestamp("2026-01-01"))
    summary = prices.summary(ro, catalog)
    assert vol.iloc[-1].to_dict() == pytest.approx(summary.vol_20d.to_dict())


def test_load_respects_as_of(ro):
    snap = dd.load(ro, load_catalog(), date(2024, 6, 30))
    assert max(r.index[-1] for r in snap.returns.values()) <= pd.Timestamp("2024-06-30")
    for frame, _ in snap.seasonal.values():
        assert frame.index[-1] <= pd.Timestamp("2024-06-30")


def test_has_data(tmp_path, store):
    assert not dd.has_data(tmp_path / "missing.db")
    empty = tmp_path / "empty.db"
    conn = db.connect(empty)
    db.init(conn, load_catalog())
    conn.close()
    assert not dd.has_data(empty)
    assert dd.has_data(store)


def test_store_is_opened_read_only(ro):
    with pytest.raises(Exception, match="readonly"):
        ro.execute("DELETE FROM daily_bars")


def test_latest_check_and_summary(ro):
    ran_at, findings = dd.latest_check(ro)
    assert ran_at == db.stamp(NOW)
    summary = dd.findings_summary(findings)
    assert summary["count"].sum() == len(findings)
    assert list(summary.index) == list(range(len(summary)))


def test_freshness_shows_a_failed_latest_attempt(conn, catalog):
    for status, at in [("ok", "2026-12-01T18:00:00Z"), ("failed", "2026-12-02T18:00:00Z")]:
        conn.execute(
            "INSERT INTO ingestion_runs (dataset, entity, started_at, finished_at, status, "
            "error) VALUES ('daily_bars', 'CL', ?, ?, ?, ?)",
            (at, at, status, "HTTPError: 429" if status == "failed" else None))
    row = dd.freshness(conn, catalog).set_index("entity").loc["CL"]
    assert row.last_attempt == "failed" and row.error == "HTTPError: 429"
    assert row.last_success == "2026-12-01T18:00:00Z"
    assert row["name"] == "WTI crude, front month"


def test_desk_is_none_until_simulated(ro):
    assert dk.load(ro) is None


def test_desk_headline_and_weekly_value(desk):
    h = dk.headline(desk)
    assert h["orders"] == len(desk.orders)
    # Fill rate by quantity, not by order, over orders sent: a rejected order never was.
    sent = desk.orders[desk.orders.status != "REJECTED"]
    assert h["rejected"] == len(desk.orders) - len(sent)
    assert h["fill_rate"] == pytest.approx(sent.filled.sum() / sent.quantity.sum())
    assert h["fill_rate"] < (sent.filled > 0).mean()
    assert h["notional"] == pytest.approx(desk.trades.notional.sum())
    assert h["awaiting_confirmation"] == (desk.trades.status == "ALLOCATED").sum() > 0
    order = [i.symbol for i in load_catalog().instruments]
    weekly = dk.weekly_notional(desk.trades, order)
    assert list(weekly.columns) == order  # catalog order
    assert weekly.to_numpy().sum() == pytest.approx(desk.trades.notional.sum())
    assert (weekly.index.day_of_week == 4).all()                              # week to Friday
    lifecycle = dk.lifecycle_table(desk.status)
    assert lifecycle.n.sum() == len(desk.orders) + len(desk.trades)
    assert lifecycle.entity.tolist()[0] == "order"


def test_blotter_filters_and_audit_trail(desk):
    shown = dk.filter_trades(desk.trades, ["USO"], ["SETTLED"], ["ACC-ELS", "ACC-MAC"])
    assert len(shown) and set(shown.symbol) == {"USO"} and set(shown.status) == {"SETTLED"}
    assert shown.trade_date.is_monotonic_decreasing
    alloc = shown.alloc_id.iloc[0]
    order_id = dk.order_of(alloc)
    trail = dk.trail(desk, order_id)
    # The ledger writes one allocation's events before the next's; the trail is by time.
    assert all(dk.trail(desk, o).at_utc.is_monotonic_increasing for o in desk.orders.order_id)
    assert set(trail.entity_id) >= {order_id, alloc}
    assert trail.entity_id.str.startswith(order_id).all()
    assert dk.order_of("ORD-20261127-012-A3") == "ORD-20261127-012"


def test_break_views_match_the_stored_results(desk):
    breaks, daily = desk.recon["breaks"], desk.recon["daily"]
    over_time = dk.open_over_time(daily)
    assert list(over_time.columns) == ["Broker breaks", "Custodian breaks", "Exceptions"]
    is_open = breaks.status == "OPEN"
    last = over_time.iloc[-1]
    assert last["Broker breaks"] == (is_open & (breaks.kind == "break")
                                     & (breaks.source == "BROKER")).sum()
    assert last["Exceptions"] == (is_open & (breaks.kind == "exception")).sum()
    counts = dk.category_counts(breaks)
    assert counts.raised.sum() == (breaks.kind == "break").sum()
    assert counts.total.is_monotonic_decreasing
    assert dk.label("MISSING_AT_BROKER") == "Missing at broker"
    h = dk.break_headline(desk)
    open_breaks = breaks[is_open & (breaks.kind == "break")]
    assert h["open_breaks"] == len(open_breaks)
    assert 0 < h["stale"] == (open_breaks.age_days > 5).sum() < len(open_breaks)
    trades = desk.recon["trades"]
    for source, key in (("BROKER", "clean_broker"), ("CUSTODIAN", "clean_custodian")):
        mine = trades[trades.source == source]
        assert h[key] == pytest.approx(mine.clean_first_time.mean())
    # Custodian breaks can come after the first recon (a late status), so the two differ.
    custodian = trades[trades.source == "CUSTODIAN"]
    assert h["clean_custodian"] != pytest.approx(1 - custodian.ever_broken.mean())
    assert desk.recon["score"].missed.sum() == desk.recon["score"].unexplained.sum() == 0


def test_records_behind_a_break(desk):
    breaks = desk.recon["breaks"]
    corrected = breaks[(breaks.category == "PRICE") & (breaks.status == "RESOLVED")].iloc[0]
    records = dk.records_for(desk, corrected)
    # The wrong price, then the correction that resolved the break.
    assert (records.ext_ref == corrected.ext_ref).all() and records.version.tolist()[:2] == [1, 2]
    assert str(records.price.iloc[0]) != str(records.price.iloc[1])
    assert records.received_utc.iloc[1][:10] < corrected.resolved_on + "T06:00"
    # For a record the broker sent late, the record quoting the trade is shown.
    late = breaks[(breaks.category == "MISSING_AT_BROKER") & (breaks.status == "RESOLVED")]
    found = dk.records_for(desk, late.iloc[0])
    assert (found.client_ref == late.iloc[0].alloc_id).all() and len(found)
    unknown = breaks[breaks.category == "NOT_ON_BLOTTER"].iloc[0]
    assert dk.records_for(desk, unknown).ext_ref.eq(unknown.ext_ref).all()


def test_workbook_download(desk):
    book = load_workbook(io.BytesIO(dk.workbook(desk, NOW)))
    assert book["Notes"]["A2"].value == "SIMULATED"
    assert {"Summary", "Open items", "Engine check"} <= set(book.sheetnames)


# --- execution ------------------------------------------------------------------------


def test_execution_is_none_until_simulated(ro):
    assert tv.load(ro, load_catalog()) is None


def test_execution_headline_and_groups(tca):
    h = tv.headline(tca)
    summary = tca.sheets["Summary"].iloc[0]
    assert h["orders"] == len(tca.sheets["Orders"]) and h["notional"] == summary.notional
    assert h["outliers"] == tca.sheets["Outliers"].order_id.nunique() > 0
    by_size, key = tv.grouped(tca, "Order size")
    assert key == "size"
    assert by_size["size"].tolist() == [s for s in tv.SIZE_ORDER if s in set(by_size["size"])]
    by_type, key = tv.grouped(tca, "Order type")
    long = tv.costs_long(by_type, key)
    assert set(long.benchmark) == set(tv.BENCHMARKS.values())
    assert len(long) == len(by_type) * len(tv.BENCHMARKS)
    limit = by_type.set_index("order_type").loc["LIMIT"]
    got = long[(long.group == "LIMIT") & (long.benchmark == "Shortfall")].bps.item()
    assert got == limit.shortfall_bps


def test_execution_scatter_and_outliers(tca):
    points = tv.scatter(tca)
    costs = tca.sheets["Orders"]
    assert len(points) == ((costs.filled > 0) & (costs.pct_adv > 0)).sum()
    assert set(points[points.outlier].order_id) == set(tca.sheets["Outliers"].order_id)
    shown = tv.outliers(tca)
    raw = tca.sheets["Outliers"]
    for got, r in zip(shown.itertuples(), raw.itertuples(), strict=True):
        unit = "%" if r.rule == "participation" else " bps"
        assert got.value.endswith(unit) and got.typical.endswith(unit)
    picked = tv.filter_orders(costs, ["NG"], ["LIMIT"])
    assert len(picked) and set(picked.symbol) == {"NG"} and set(picked.order_type) == {"LIMIT"}
    assert picked.trade_date.is_monotonic_decreasing


def test_order_day_in_exchange_local_time(desk_store, tca):
    conn = dd.connect_read_only(desk_store)
    try:
        catalog = load_catalog()
        filled = tca.orders[tca.orders.filled > 0]
        etf = filled[filled.symbol == "USO"].iloc[0]
        day = tv.order_day(conn, catalog, tca, etf.order_id)
        # NYSE hours as New York wall-clock time, with no zone attached.
        assert day.bars.start.dt.tz is None and day.tz == "America/New_York"
        assert day.bars.start.min().strftime("%H:%M") == "09:30"
        fills = tca.fills[tca.fills.order_id == etf.order_id]
        assert len(day.fills) == len(fills)
        assert day.start == pd.Timestamp(etf.arrival_utc).tz_convert(day.tz).tz_localize(None)
        assert day.start <= day.end == day.fills["at"].max()
        levels = day.levels.set_index("level").price
        assert levels["Arrival"] == etf.arrival_price
        assert levels["Average fill"] == pytest.approx(etf.avg_price)
        assert ("Limit" in levels) == (etf.order_type == "LIMIT")
        cost = tca.sheets["Orders"].set_index("order_id").loc[etf.order_id]
        assert levels["Interval VWAP"] == cost.interval_vwap
        # An order that never filled is drawn too, from arrival only.
        unfilled = tca.orders[(tca.orders.filled == 0) & (tca.orders.status != "REJECTED")]
        if len(unfilled):
            none = tv.order_day(conn, catalog, tca, unfilled.order_id.iloc[0])
            assert none.fills.empty and none.start == none.end
            assert "Interval VWAP" not in set(none.levels.level)
    finally:
        conn.close()


def test_execution_workbook_download(tca):
    book = load_workbook(io.BytesIO(tv.workbook(tca, NOW)))
    assert book["Notes"]["A2"].value == "SIMULATED"
    assert set(tca.sheets) <= set(book.sheetnames)


# --- risk -----------------------------------------------------------------------------


def test_risk_is_none_until_run(ro, tmp_path):
    assert rv.load(ro) is None
    path = build_desk(tmp_path / "platform.db", reconcile=False)
    conn = dd.connect_read_only(path)
    try:
        assert rv.load(conn) is None
    finally:
        conn.close()


def test_risk_headline_matches_the_stored_run(risk, desk):
    h = rv.headline(risk)
    last = risk.stored["daily"].iloc[-1]
    assert h["date"] == last.date and h["gross"] == last.gross_value
    assert h["var_use"] == pytest.approx(last.var_99 / risk.limits.var_99)
    alerts = risk.stored["alerts"]
    breach = alerts[(alerts.stage == "END_OF_DAY") & (alerts.action == "BREACH")]
    assert h["breaches"] == len(breach) and h["breach_days"] == breach.date.nunique()
    # Orders, not alerts: one order can fail two hard checks.
    assert h["rejected"] == (desk.orders.status == "REJECTED").sum() > 0


def test_risk_uses_the_limits_stored_with_the_run(tmp_path):
    path = build_desk(tmp_path / "platform.db", reconcile=False)
    tight = lim.load()
    tight = type(tight)(**{**tight.as_dict(), "var_99": 12345.0})
    conn = db.connect(path)
    risk_run.run(conn, load_catalog(), tight)
    conn.close()
    conn = dd.connect_read_only(path)
    try:
        stored = rv.load(conn)
    finally:
        conn.close()
    assert stored.limits == tight != lim.load()
    assert rv.headline(stored)["var_use"] == pytest.approx(
        stored.stored["daily"].var_99.iloc[-1] / 12345.0)


def test_headline_counts_orders_and_days():
    daily = pd.DataFrame({"date": ["2026-11-30", "2026-12-01"], "gross_value": 1.0,
                          "net_value": 1.0, "var_99": 1.0, "cum_pnl": 0.0, "drawdown": 0.0})
    alerts = pd.DataFrame({
        "stage": ["PRE_TRADE", "PRE_TRADE", "END_OF_DAY", "END_OF_DAY", "END_OF_DAY"],
        "entity": ["O1", "O1", "DESK", "CL", "DESK"],
        "action": ["REJECT", "REJECT", "BREACH", "BREACH", "BREACH"],
        "date": ["2026-11-30", "2026-11-30", "2026-11-30", "2026-11-30", "2026-12-01"]})
    h = rv.headline(rv.Risk(None, lim.load(), {"daily": daily, "alerts": alerts}, {}))
    assert h["rejected"] == 1                        # one order failing two checks
    assert h["breaches"] == 3 and h["breach_days"] == 2


def test_size_groups_read_small_to_large():
    by_size = pd.DataFrame({"size": sorted(tv.SIZE_ORDER), "orders": [1, 2, 3]})
    x = tv.Execution({}, {"By size": by_size}, pd.DataFrame(), pd.DataFrame())
    assert tv.grouped(x, "Order size")[0]["size"].tolist() == tv.SIZE_ORDER
    assert sorted(tv.SIZE_ORDER) != tv.SIZE_ORDER


def test_var_backtest_matches_the_workbook(risk):
    # Plant two losses past the previous close's VaR, so there are exceptions to line up
    # whatever the random test history gives.
    daily_stored = risk.stored["daily"].copy()
    for i in (5, 12):
        daily_stored.loc[daily_stored.index[i], "held_pnl"] = -2 * daily_stored.var_99.iloc[i - 1]
    stored = {**risk.stored, "daily": daily_stored}
    risk = rv.Risk(risk.run, risk.limits, stored, risk_report.tables(stored, risk.limits))
    test = rv.backtest(risk)
    summary = risk.sheets["VaR backtest"].iloc[0]
    assert len(test) == summary.days and test.exception.sum() == summary.exceptions
    daily = rv.daily(risk)
    # The same days as the workbook's exceptions, dated by the day of the loss.
    hits = pd.to_datetime(risk.sheets["VaR exceptions"].date)
    after = [daily.index[daily.index.get_loc(d) + 1] for d in hits]
    assert list(test.index[test.exception]) == after and len(after) >= 2
    # The P&L of day t against the VaR at t - 1.
    assert test["var"].iloc[0] == daily.var_99.iloc[0]
    assert test.pnl.iloc[0] == daily.held_pnl.iloc[1]
    lines = rv.var_lines(risk)
    assert list(lines.columns) == ["VaR 99%", "ES 97.5%"] and len(lines) == len(daily)
    assert rv.pnl_lines(risk)["Cumulative P&L"].iloc[-1] == daily.cum_pnl.iloc[-1]


def test_alert_log_filters_and_units(risk):
    alerts = risk.stored["alerts"]
    log = rv.alert_log(alerts, ["END_OF_DAY"], ["DAILY_LOSS"], ["WARN", "BREACH"])
    expected = (alerts.stage == "END_OF_DAY") & (alerts.check_name == "DAILY_LOSS")
    assert len(log) == expected.sum() > 0
    assert log.at_utc.is_monotonic_decreasing
    assert log.value.str.startswith("$").all() and log.limit_value.str.startswith("$").all()
    assert rv.show_value("CONCENTRATION", 0.6234) == "62.3%"
    assert rv.show_value("ADV_SHARE", 0.0055) == "0.55%"       # against a 0.5% limit
    assert rv.show_value("NET_POSITION", 360500.0) == "360,500"
    assert rv.show_value("ORDER_NOTIONAL", 1e7) == "$10,000,000"
    assert rv.show_value("VAR_99", np.nan) == ""
    limits = rv.limits_shown(risk).set_index("item").limit
    assert limits["Warn at"] == "80.0%" and limits["VaR 99% 1-day"].startswith("$")
    assert limits["CL order size"] == "100"


def test_positions_on_a_day_add_up(risk):
    daily = rv.daily(risk)
    day = risk.stored["positions"].date.iloc[len(risk.stored["positions"]) // 2]
    pos = rv.positions_on(risk, day)
    assert "date" not in pos.columns and len(pos)
    assert pos.market_value.sum() == pytest.approx(daily.net_value[day])
    exposure = rv.exposure(risk)
    assert exposure.net_value.sum() == pytest.approx(daily.net_value.iloc[-1])


def test_risk_workbook_download(risk, desk):
    book = load_workbook(io.BytesIO(rv.workbook(risk, desk.run, NOW)))
    assert book["Notes"]["A2"].value == "SIMULATED"
    assert {"Alerts", "VaR backtest", "Limits"} <= set(book.sheetnames)


# --- tables ---------------------------------------------------------------------------


def test_desk_formats():
    frame = pd.DataFrame({"quantity": [5.0, 24200.0], "price": [80.123456, 3.2],
                          "fill_rate": [0.879, 1.0], "difference": [-0.004971, 200.0],
                          "notional": [400617.3, 77440.0]})
    _, a, b = shown(tables.styled(frame))
    assert a[1:] == ["5", "80.1235", "87.9%", "-0.0050", "400,617"]
    assert b[1:] == ["24,200", "3.2000", "100.0%", "+200.0000", "77,440"]


def test_execution_and_risk_formats():
    frame = pd.DataFrame({"arrival_bps": [-58.74, 7.0], "hourly_range_bps": [98.1, 48.9],
                          "participation": [0.00213, 0.087], "beat_vwap": [0.856, 0.5],
                          "range_position": [0.513, 1.0], "utilization": [0.84, 1.139],
                          "mark": [86.41, 3.485]})
    header, a, b = shown(tables.styled(frame))
    assert a[1:] == ["-58.7", "98.1", "0.21%", "85.6%", "0.51", "84.0%", "86.4100"]
    assert b[1:] == ["+7.0", "48.9", "8.70%", "50.0%", "1.00", "113.9%", "3.4850"]
    # A workbook's own labels win for its tables; the shared ones elsewhere.
    labelled = shown(tables.styled(pd.DataFrame({"symbol": ["CL"], "value": [1.0]}),
                                   labels=exec_report.LABELS))[0]
    assert labelled[1:] == ["Instrument", "Value"]
    assert shown(tables.styled(pd.DataFrame({"symbol": ["CL"]})))[0][1:] == ["Symbol"]
    assert tables.card(pd.Series({"arrival_bps": 2.0}), exec_report.LABELS).values.tolist() \
        == [["vs arrival (bps)", "+2.0"]]


def test_card_leaves_out_empty_fields():
    row = pd.Series({"order_id": "O1", "limit_price": np.nan, "quantity": 300.0,
                     "avg_price": 90.0, "fills": 2, "arrival_utc": "2026-12-01T14:31:00Z",
                     "contract": None})
    out = tables.card(row)
    assert out.values.tolist() == [["Order", "O1"], ["Quantity", "300"],
                                   ["Average price", "90.0000"], ["Fills", "2"],
                                   ["Arrived (UTC)", "2026-12-01 14:31"]]


def test_stale_rows_are_shaded():
    frame = pd.DataFrame({"break_id": ["B1", "B2", "B3"], "age_days": [9, 1, 6]})
    html = tables.highlight(tables.styled(frame), frame.age_days > 5).to_html()
    # One CSS rule carries the shade; it names every cell of rows 0 and 2, and no others.
    rule = next(r for r in html.split("}") if tables.STALE in r)
    assert set(re.findall(r"_row(\d+)_col\d+", rule)) == {"0", "2"}
    assert len(re.findall(r"_row\d+_col\d+", rule)) == 4



def shown(styler) -> list[list[str]]:
    """The displayed cells, header row first."""
    return [line.split("|") for line in styler.to_string(delimiter="|").splitlines()]


def test_formats_follow_the_field_and_size():
    frame = pd.DataFrame({
        "close": [3.485, 86.41], "ret_1d": [0.0312, np.nan], "vs_avg": [12.5, -1234.5],
        "sessions_dropped_1y": [12, 25],
    }, index=pd.Index(["NG", "CL"], name="symbol"))
    header, ng, cl = shown(tables.styled(frame, scale_by_row=True))
    assert header[1:] == ["Symbol", "Close", "1d", "vs 5y avg", "Roll sessions dropped 1y"]
    assert ng[1:] == ["NG", "3.485", "+3.1%", "+12.50", "12"]
    assert cl[1:] == ["CL", "86.41", "–", "-1,234", "25"]


def test_balance_rows_are_labeled_and_signed():
    frame = pd.DataFrame({"2026-11-20": [14065.0, 346.2, -1.29]},
                         index=pd.Index(["production", "implied_stock_change",
                                         "difference_vs_eia"], name="Week ending"))
    header, *rows = shown(tables.styled(frame, rows_are_fields=True))
    assert header[1:] == ["Week ending", "2026-11-20"]
    assert [r[1:] for r in rows] == [["Production", "14,065"],
                                     ["Implied stock change", "+346.2"],
                                     ["Computed − published", "-1.29"]]
    # The distillate balance's own rows.
    frame = pd.DataFrame({"2026-12-04": [3152.0, -1474.0, 30.044]},
                         index=pd.Index(["product_supplied", "net_exports", "days_of_supply"],
                                        name="Week ending"))
    _, *rows = shown(tables.styled(frame, rows_are_fields=True))
    assert [r[1:] for r in rows] == [["Product supplied", "3,152"],
                                     ["Net exports", "-1,474"], ["Days of supply", "30.0"]]


def test_timestamps_and_missing_text_are_tidied():
    frame = pd.DataFrame({"finished_at": ["2026-12-02T18:24:35Z"], "error": [None]})
    out = tables.styled(frame).data
    assert out.iloc[0].tolist() == ["2026-12-02 18:24", ""]


# --- charts ---------------------------------------------------------------------------


def test_colour_follows_the_instrument_not_the_selection():
    everything = [i.symbol for i in load_catalog().instruments]
    assert len(charts.SERIES) >= len(everything)   # every instrument has its own colour
    scale = charts.symbol_scale(everything, ["NG", "XLE"]).to_dict()
    assert scale["domain"] == ["NG", "XLE"]
    assert scale["range"] == [charts.SERIES[everything.index("NG")],
                              charts.SERIES[everything.index("XLE")]]


def test_every_chart_compiles():
    days = pd.bdate_range("2026-01-01", periods=30)
    wide = pd.DataFrame({"CL": np.linspace(100, 110, 30), "BZ": 100.0}, days)
    seasonal = pd.DataFrame({"value": 1.0, "avg_5y": 1.0, "min_5y": 0.5, "max_5y": 1.5}, days)
    corr = pd.DataFrame([[1, -0.2], [-0.2, 1]], ["CL", "NG"], ["CL", "NG"])
    for chart in (
        charts.lines(wide, "Index", ",.1f", charts.symbol_scale(["CL", "BZ"], ["CL", "BZ"])),
        charts.seasonal(seasonal, "kbbl", "Crude stocks"),
        charts.correlation(corr),
        charts.bars_with_limits(wide.CL - 105, "Difference", 5.0),
        charts.stacked_bars(wide, "USD", ",.0f", charts.symbol_scale(["CL", "BZ"],
                                                                     ["CL", "BZ"])),
        charts.category_bars(pd.DataFrame({"label": ["Price", "Price"],
                                           "source": ["Broker", "Custodian"],
                                           "raised": [3, 1], "total": [4, 4]}),
                             charts.named_scale(["Broker", "Custodian"])),
        charts.grouped_bars(pd.DataFrame({"group": ["A", "A"], "benchmark": ["x", "y"],
                                          "bps": [1.0, -2.0]}), ["A"],
                            charts.named_scale(["x", "y"]), "bps"),
        charts.cost_scatter(pd.DataFrame({
            "order_id": ["O1", "O2"], "symbol": "CL", "side": "BUY", "order_type": "MARKET",
            "pct_adv": [0.001, 0.01], "participation": 0.01, "interval_vwap_bps": [1.0, 9.0],
            "notional": 1e6, "outlier": [False, True]}), charts.symbol_scale(["CL"], ["CL"])),
        charts.profile(pd.DataFrame({"CL": [0.4, 0.6]}, pd.Index(["09:00", "10:00"],
                                                                 name="hour")),
                       charts.symbol_scale(["CL"], ["CL"])),
        charts.lines_with_limit(wide, "USD", "$,.0f", charts.named_scale(["CL", "BZ"]),
                                120.0, 96.0),
        charts.backtest(pd.DataFrame({"pnl": [1.0, -5.0], "var": [2.0, 2.0],
                                      "exception": [False, True]}, days[:2])),
        charts.exposure_bars(pd.DataFrame({"symbol": ["CL"], "net_quantity": [-3.0],
                                           "net_value": [-1e5], "gross_value": [1e5],
                                           "net_use": [0.1]}),
                             charts.symbol_scale(["CL"], ["CL"])),
        charts.forward_curve(pd.DataFrame({"Latest": [3.9, 3.4], "A year ago": [4.8, np.nan]},
                                          pd.to_datetime(["2027-01-01", "2027-02-01"])),
                             "USD/MMBtu", ",.3f",
                             charts.with_benchmark(["Latest", "A year ago"], "A year ago")),
    ):
        spec = chart.to_dict()
        assert spec.get("layer") or spec.get("mark")


def test_lines_with_gaps_break_at_missing_stretches():
    days = pd.to_datetime(["2024-03-29", "2024-04-05", "2026-10-02", "2026-10-09"])
    # Each series' gaps are its own: one ending in 2024 and the next starting in 2026
    # are each one piece.
    wide = pd.DataFrame({"M13 vs front": [0.1, 0.12, np.nan, np.nan],
                         "M2 vs front": [np.nan, np.nan, -0.01, -0.02],
                         "M3 vs front": [0.1, np.nan, 0.2, 0.3]}, days)
    chart = charts.lines_with_gaps(wide, "Premium", "+.0%",
                                   charts.named_scale(list(wide.columns)))
    spec = chart.to_dict()
    line = next(layer for layer in spec["layer"] if layer.get("encoding", {}).get("detail"))
    rows = spec["datasets"][line["data"]["name"]]
    pieces = {(r["series"], r["piece"]) for r in rows}
    assert pieces == {("M13 vs front", 0), ("M2 vs front", 0), ("M3 vs front", 0),
                      ("M3 vs front", 1)}


# --- the page -------------------------------------------------------------------------


def run_app(monkeypatch, path) -> AppTest:
    monkeypatch.setenv("COMMODITY_DB", str(path))
    return AppTest.from_file(APP, default_timeout=60).run()


def test_page_renders_every_tab(monkeypatch, store):
    at = run_app(monkeypatch, store)
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Markets", "Fundamentals", "Research",
                                          "Backtests", "Trades", "Execution", "Risk",
                                          "Breaks", "Data quality"]
    # No SEC filings in this store: the Research tab says what to run.
    assert any("run `uv run cplat refresh`" in i.value for i in at.info)
    labels = [m.label for m in at.metric]
    assert {"WTI", "Brent", "Henry Hub gas", "NY Harbor diesel", "Errors",
            "Warnings"} <= set(labels)
    assert "US distillate stocks" in labels                  # a Fundamentals headline
    assert "Weekly distillate balance, kbbl/d" in [s.value for s in at.subheader]
    assert "Gas storage forecast" in [s.value for s in at.subheader]
    assert "Futures curves" in [s.value for s in at.subheader]
    assert {"WTI, a year out", "Henry Hub gas, a year out"} <= set(labels)
    assert "Contango" in [m.value for m in at.metric]           # seeded curves rise
    assert "Typical miss" in labels
    assert any(label.startswith("Next report, week to") for label in labels)
    assert any("ULSD − WTI" in m.value for m in at.markdown)
    assert len(at.dataframe) >= 8
    # Nothing simulated in this store: every desk tab says so, and says how.
    assert sum("Simulated" in w.value for w in at.warning) == 4
    assert any("Run `uv run cplat simulate`" in i.value for i in at.info)


def test_page_as_of_an_earlier_date(monkeypatch, store):
    at = run_app(monkeypatch, store)
    at.toggle(key="point_in_time").set_value(True).run()
    at.date_input(key="as_of").set_value(date(2024, 6, 28)).run()
    assert not at.exception
    assert "as of 2024-06-28" in at.caption[0].value
    assert at.metric[0].help.endswith(
        "blank on a roll session, where no like-for-like return exists.")
    assert "Close on 2024-06-28" in at.metric[0].help
    # No contract months were stored then: the curves section says what is missing.
    assert any("contract months" in i.value for i in at.info)


def test_page_before_any_data_offers_a_download(monkeypatch, tmp_path):
    at = run_app(monkeypatch, tmp_path / "none.db")
    assert not at.exception
    assert "No market data is stored yet" in at.info[0].value
    assert at.button[0].label == "Download data"
    assert not (tmp_path / "none.db").exists()  # nothing written until asked


def test_trades_and_breaks_tabs(monkeypatch, desk_store, desk):
    at = run_app(monkeypatch, desk_store)
    assert not at.exception
    labels = {m.label for m in at.metric}
    assert {"Orders", "Fill rate", "Awaiting confirmation", "Open breaks",
            "Clean first time, broker", "Open exceptions"} <= labels
    assert all(w.value.startswith("**Simulated.**") for w in at.warning)
    # The blotter follows its filters.
    at.multiselect(key="desk_symbols").set_value(["NG"]).run()
    assert not at.exception
    count = (desk.trades.symbol == "NG").sum()
    assert any(c.value.startswith(f"{count:,} of {len(desk.trades):,} allocations")
               for c in at.caption)
    # Drill into another order and another break.
    at.selectbox(key="desk_order").set_value(desk.orders.order_id.iloc[0]).run()
    breaks = desk.recon["breaks"]
    at.selectbox(key="break_id").set_value(
        breaks[breaks.category == "PRICE"].break_id.iloc[0]).run()
    assert not at.exception
    assert any("Of " in c.value and "missed 0" in c.value for c in at.caption)


def test_breaks_tab_before_reconciliation(monkeypatch, tmp_path):
    at = run_app(monkeypatch, build_desk(tmp_path / "platform.db", reconcile=False))
    assert not at.exception
    assert any("Not reconciled yet" in i.value for i in at.info)


def test_execution_and_risk_tabs(monkeypatch, desk_store, tca, risk):
    at = run_app(monkeypatch, desk_store)
    assert not at.exception
    metrics = {m.label: m for m in at.metric}
    h = tv.headline(tca)
    assert metrics["vs interval VWAP"].value == f"{h['interval_vwap_bps']:+.1f} bps"
    assert metrics["Outliers"].value == str(h["outliers"])
    assert metrics["Rejected orders"].value == str(rv.headline(risk)["rejected"])
    assert metrics["VaR 99%, 1 day"].delta.endswith("of limit")
    # Regroup the costs, open an order that never filled, filter the alert log, and look
    # at an earlier day's positions.
    at.segmented_control(key="tca_group").set_value("Order size").run()
    unfilled = tca.orders[(tca.orders.filled == 0) & (tca.orders.status != "REJECTED")]
    at.selectbox(key="tca_order").set_value(unfilled.order_id.iloc[0]).run()
    assert not at.exception
    at.multiselect(key="risk_actions").set_value(["BREACH"]).run()
    alerts = risk.stored["alerts"]
    count = (alerts.action == "BREACH").sum()
    assert any(c.value.startswith(f"{count:,} of {len(alerts):,} alerts") for c in at.caption)
    day = sorted(risk.stored["positions"].date.unique())[0]
    at.selectbox(key="risk_day").set_value(day).run()
    assert not at.exception
    test = risk.sheets["VaR backtest"].iloc[0]
    assert any(f"on {test.exceptions:.0f} of {test.days:.0f} days" in c.value
               for c in at.caption)


def test_stress_section(monkeypatch, desk_store, risk):
    table = risk.sheets["Stress tests"]
    names = [s.name for s in rv.scenarios(risk).all]
    assert set(table.scenario) == set(names)
    lines = rv.stress_lines(risk)
    assert list(lines.columns) == ["VaR 99%", "Worst historical replay", "Worst curve shock"]
    assert lines["VaR 99%"].iloc[-1] == risk.stored["daily"].var_99.iloc[-1]
    replay = rv.scenarios(risk).historical[0]
    path = rv.stress_path(risk, replay.name)
    assert path.iloc[0] == 0 and path.index[0] == pd.Timestamp(replay.start)
    row = table.set_index("scenario").loc[replay.name]
    assert path.iloc[-1] == pytest.approx(row.pnl_end)
    assert path.min() == pytest.approx(min(row.pnl_worst, 0))
    by = rv.stress_by_symbol(risk, replay.name)
    assert by.pnl.sum() == pytest.approx(row.pnl_worst)
    at = run_app(monkeypatch, desk_store)
    assert not at.exception
    assert "Stress tests" in [x.value for x in at.subheader]
    assert any(c.value.startswith("Today's positions under real past shocks")
               for c in at.caption)
    # A curve shock draws the shocked curve, for the futures it applies to.
    at.selectbox(key="stress_scenario").set_value("Winter gas spread blows out").run()
    assert not at.exception
    assert at.segmented_control(key="stress_future").options == ["NG"]
    assert any(c.value == "The latest stored curve before and after the shock."
               for c in at.caption)


def test_margin_section(monkeypatch, desk_store):
    conn = dd.connect_read_only(desk_store)
    try:
        m = mv.load(conn)
    finally:
        conn.close()
    h = mv.headline(m)
    calls = m.stored["calls"]
    last = calls[calls.date == calls.date.max()]
    assert h["initial_margin"] == pytest.approx(last.initial_margin.sum())
    assert h["call"] == pytest.approx(last.call.sum())
    assert h["found"] == h["expected"]
    assert h["open_breaks"] == (m.stored["breaks"].status == "OPEN").sum() < h["breaks"]
    wide = mv.initial_margin_lines(m)
    assert list(wide.columns) == mv.accounts(m)
    assert wide.iloc[-1].sum() == pytest.approx(h["initial_margin"])
    at = run_app(monkeypatch, desk_store)
    assert not at.exception
    metrics = {x.label: x for x in at.metric}
    assert metrics["Open margin breaks"].value == str(h["open_breaks"])
    assert metrics["Disputed calls"].value == str(h["disputed"])
    assert "Margin at the clearing broker" in [x.value for x in at.header]
    assert any("estimates, not the exchange's" in c.value for c in at.caption)


def test_risk_tab_before_a_risk_run(monkeypatch, tmp_path):
    at = run_app(monkeypatch, build_desk(tmp_path / "platform.db", reconcile=True,
                                         risk=False))
    assert not at.exception
    assert any("No risk run yet" in i.value for i in at.info)
    assert any("No margin run yet" in i.value for i in at.info)
    assert "Outliers" in {m.label for m in at.metric}      # execution needs no stored run



# --- research -------------------------------------------------------------------------


@pytest.fixture(scope="module")
def research_store(tmp_path_factory):
    """A store with synthetic SEC facts for every company in the catalog, and the oil
    producer's 10-K split by product."""
    import test_equity as te
    import test_options as to

    path = tmp_path_factory.mktemp("research") / "platform.db"
    catalog = load_catalog()
    conn = db.connect(path)
    db.init(conn, catalog)
    seed(conn, catalog)
    for company in catalog.companies:
        te.load(conn, company)
    te.filing(conn, next(c for c in catalog.companies if c.unit == "boe"))
    for company in catalog.companies[:-1]:      # the last has no option quotes
        to.put_market(conn, company.ticker, shares=False)
    conn.close()
    return path


@pytest.fixture(scope="module")
def research(research_store):
    conn = dd.connect_read_only(research_store)
    yield rs.load(conn, load_catalog())
    conn.close()


def test_research_views(research):
    from dataclasses import replace

    assert research.error is None
    assert set(rs.summary(research).ticker) == {c.ticker for c in load_catalog().companies}
    oil = next(v for v in research.valuations if v.drivers.method == "by product")
    curve = rs.curve(oil)
    assert list(curve.columns) == ["EPS", "FCF per share"]
    assert curve.index[0] == pytest.approx(0.4 * oil.market["benchmark_price"])
    # Straight lines: equal steps in price, equal steps in EPS.
    assert np.allclose(np.diff(curve.EPS, 2), 0, atol=1e-9)
    marks = rs.markers(oil)
    assert "Today" in set(marks.marker)
    assert marks.price.between(curve.index.min(), curve.index.max()).all()
    lines = rs.backtest_lines(oil)
    test = oil.backtest
    assert lines["Last year repeated"].iloc[1:].tolist() == pytest.approx(
        (test.ebitda.iloc[:-1] / 1e9).tolist())
    row, labels = rs.driver_card(oil)
    assert labels["unit_dda"] == "Depletion (USD per boe)" and "fit_r2" not in row
    lng = next(v for v in research.valuations if v.drivers.method == "fitted")
    row, labels = rs.driver_card(lng)
    assert "production" not in row and row["sales_slope"].endswith("bn")
    mine = rs.checks(research, oil.company.ticker)
    assert set(mine.columns) == {"year", "check", "detail"}
    every = research.sheets["Data checks"]
    assert len(mine) == (every.ticker == oil.company.ticker).sum() < len(every)
    book = load_workbook(io.BytesIO(rs.workbook(research, NOW)))
    assert "Products" in book.sheetnames
    assert rs.load(None, replace(load_catalog(), companies=())) is None
    # Options: every company with quotes, the expiries either side of earnings.
    companies = load_catalog().companies
    assert research.options_error is None
    assert set(research.options) == {c.ticker for c in companies[:-1]}
    o = research.options[companies[0].ticker]
    term = rs.term_points(o)
    assert term.spans.tolist() == ["Before next earnings"] * 2 + ["Includes next earnings"] * 2
    smile = rs.smile_points(o)
    assert smile.expiry.nunique() == 2 and smile.expiry.str.contains("before earnings").any()
    assert smile.moneyness.between(0.5, 1.5).all()
    moves = rs.past_moves(o)
    assert len(moves) == min(12, len(o.moves)) and set(moves.columns) == {
        "day", "move", "times_normal", "volume_ratio", "timing"}
    assert set(rs.option_checks(research, companies[0].ticker).columns) == {"check",
                                                                            "detail"}
    book = load_workbook(io.BytesIO(rs.options_workbook(research, NOW)))
    assert "Term structure" in book.sheetnames


def test_research_tab(monkeypatch, research_store, research):
    at = run_app(monkeypatch, research_store)
    assert not at.exception
    labels = {m.label for m in at.metric}
    assert {"Share price", "P/E", "FCF yield", "FCF breakeven"} <= labels
    for v in research.valuations:
        at.segmented_control(key="research_company").set_value(v.company.ticker).run()
        assert not at.exception
    fitted = next(v for v in research.valuations if v.drivers.method == "fitted")
    assert any(f"R² {fitted.drivers.fit_r2:.2f}" in c.value for c in at.caption)
    # The last company, selected last, has no option quotes: the section says so.
    assert any("No option quotes" in i.value for i in at.info)
    at.segmented_control(key="research_company").set_value(
        research.valuations[0].company.ticker).run()
    assert not at.exception
    labels = {m.label for m in at.metric}
    assert {"Next earnings (est.)", "Implied earnings move", "Average past move"} <= labels


# --- backtests ------------------------------------------------------------------------


@pytest.fixture(scope="module")
def backtests(store):
    conn = dd.connect_read_only(store)
    yield bv.load(conn, load_catalog(), None)
    conn.close()


def test_backtest_view_agrees_with_the_report(backtests):
    assert backtests.error is None
    h = bv.headline(backtests)
    summary = backtests.sheets["Summary"].set_index("strategy")
    single = summary[summary.market != "All"]
    assert h["strategies"] == 9 and h["best_sharpe"] == single.sharpe.max()
    assert h["evidence"] == (single.t_stat >= 2).sum()
    assert h["all_sharpe"] == summary.loc["All nine, equal weights", "sharpe"]
    assert h["evidence_sharpe"] == pytest.approx(2 / np.sqrt(h["years"]))
    bars = bv.sharpe_bars(backtests)
    assert bars.strategy.tolist() == single.index.tolist()
    # Growth of 1 ends where each strategy's net returns compound to.
    for s in backtests.bt.strategies:
        wide = bv.growth(backtests, s.market.symbol)
        net = backtest_run.window(s.daily.net, backtests.bt)
        assert wide[bv.SHORT[s.signal]].iloc[-1] == pytest.approx((1 + net).prod())
    assert list(wide.columns) == ["Stocks vs average", "Weekly change", "Trend", bv.LONG_ONLY]
    name = backtests.bt.strategies[0].name
    held = bv.position(backtests, name).Position
    assert held.index[0] == backtests.bt.start and (held.iloc[0] != 0)
    recent = bv.recent_decisions(backtests, name)
    assert recent.session.is_monotonic_decreasing and len(recent) == 12
    assert set(recent.reading) <= {"Long", "Short", "Flat"}
    card = bv.strategy_card(backtests, name)
    assert card["sharpe"] == summary.loc[name, "sharpe"] and "week_late" in card
    book = load_workbook(io.BytesIO(bv.workbook(backtests, NOW)))
    assert "Robustness" in book.sheetnames


def test_backtest_view_without_data(tmp_path):
    path = tmp_path / "empty.db"
    conn = db.connect(path)
    db.init(conn, load_catalog())
    out = bv.load(conn, load_catalog(), None)
    assert out.bt is None and "cplat refresh" in out.error


def test_backtest_formats():
    frame = pd.DataFrame({"sharpe": [0.284, -0.18], "ann_return": [0.027, -0.018],
                          "2021": [0.217, -0.079], "turnover": [2.571, 14.2]})
    header, *rows = shown(tables.styled(frame, labels=bv.report.LABELS))
    assert header[1:] == ["Sharpe ratio", "Return a year", "2021",
                          "Turnover a year (x capital)"]
    assert rows[0][1:] == ["+0.28", "2.7%", "+21.7%", "2.57"]
    assert rows[1][1:] == ["-0.18", "-1.8%", "-7.9%", "14.20"]


def test_backtests_tab(monkeypatch, store, backtests):
    at = run_app(monkeypatch, store)
    assert not at.exception
    labels = {m.label for m in at.metric}
    assert {"Window", "Strategies with evidence of an edge", "Best Sharpe ratio",
            "All nine together"} <= labels
    assert {"Sharpe ratio by strategy", "Growth of 1, net of costs", "One strategy",
            "Every strategy"} <= {s.value for s in at.subheader}
    for symbol in ["NG", "HO"]:
        at.segmented_control(key="backtest_market").set_value(symbol).run()
        assert not at.exception
    last = backtests.bt.strategies[-1].name
    at.selectbox(key="backtest_strategy").set_value(last).run()
    assert not at.exception
    # The cutoff in the sidebar applies: an earlier date gives a shorter window.
    full = next(m for m in at.metric if m.label == "Window").value
    at.toggle(key="point_in_time").set_value(True).run()
    at.date_input(key="as_of").set_value(date(2025, 6, 30)).run()
    assert not at.exception
    assert next(m for m in at.metric if m.label == "Window").value != full


def test_forecast_views(store):
    conn = dd.connect_read_only(store)
    try:
        snap = dd.load(conn, load_catalog(), None)
    finally:
        conn.close()
    fc = snap.forecast
    assert snap.forecast_error is None and len(fc.history)
    lines = dd.forecast_lines(fc)
    assert list(lines.columns) == ["Actual", "Forecast", "Five-year average"]
    assert len(lines) == min(len(fc.history), dd.FORECAST_WEEKS)
    acc = dd.forecast_accuracy(fc).set_index("method")
    assert acc.loc["Model", "all_weeks"] == pytest.approx(fc.history.error.abs().mean())
    recent = dd.forecast_recent(fc)
    assert recent.week.iloc[0] == fc.history.index[-1].date() and len(recent) == 8


def test_curves_views(store):
    conn = dd.connect_read_only(store)
    try:
        snap = dd.load(conn, load_catalog(), None)
    finally:
        conn.close()
    c = snap.curves
    assert snap.curves_error is None and list(c.markets) == ["CL", "BZ", "NG", "HO"]
    lines = cvv.curve_lines(c, "NG")
    assert list(lines.columns) == ["Latest", "A month ago", "A year ago"] and len(lines) == 13
    assert lines["A year ago"].isna().all()          # seeded contracts start in June 2026
    everything, last_year = cvv.front_end(c, "CL"), cvv.front_end(c, "CL", 1)
    assert list(everything.columns) == ["M2 vs front", "M13 vs front"]
    assert everything.index[0].year == 2018
    # The last year holds only the stored contracts: EIA's series end in 2024.
    assert last_year.index[0] >= pd.Timestamp("2026-06-01")
    three = cvv.front_end(c, "CL", 3)
    assert pd.Timestamp("2023-11-30") < three.index[0] < pd.Timestamp("2024-01-15")
    assert everything.notna().any(axis=1).all()      # empty weeks are left out
    spreads = cvv.spreads(c, "HO")
    assert list(spreads.spread) == ["M1-M2", "M1-M3", "M1-M7", "M1-M13"]
    assert all(re.fullmatch(r"-?\d\.\d{4}", v) for v in spreads.today)  # diesel: 4 places
    winter = cvv.spreads(c, "NG").spread.iloc[-1]
    assert re.fullmatch(r"H\d\d-J\d\d", winter)
    table = cvv.brent_wti(c)
    assert list(table["USD/bbl"]) == ["Brent", "WTI", "Brent − WTI"]
    assert table.shape[1] == 1 + cvv.BRENT_WTI_MONTHS + 1
    assert cvv.sources(c, "CL").startswith("EIA Jan 2018 to Apr 2024; stored contracts")
