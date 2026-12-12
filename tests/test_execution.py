import sqlite3

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook

from commodity_platform import cli, queries
from commodity_platform.config import load_catalog
from commodity_platform.execution import report, tca
from commodity_platform.trading import blotter, simulate
from commodity_platform.trading.simulate import Bar

FUTURES = {i.symbol for i in load_catalog().instruments if i.asset_class == "future"}

T = pd.Timestamp


def bar(start, high, low, close, volume, minutes=60):
    s = T(start, tz="UTC")
    return Bar(s, s + pd.Timedelta(minutes=minutes), (high + low) / 2, high, low, close,
               volume)


# --- benchmarks -----------------------------------------------------------------------


def test_vwap_weights_typical_prices_by_volume():
    bars = [bar("2026-11-30 15:00", 12, 9, 9, 100), bar("2026-11-30 16:00", 13, 10, 13, 300)]
    # Typical prices 10 and 12, weighted 1:3.
    assert tca.vwap(bars) == pytest.approx(11.5)
    assert np.isnan(tca.vwap([bar("2026-11-30 15:00", 12, 9, 9, 0)]))


def test_costs_are_positive_when_worse_for_the_side():
    assert tca.cost_bps(1, 101.0, 100.0) == pytest.approx(100)     # bought above
    assert tca.cost_bps(-1, 101.0, 100.0) == pytest.approx(-100)   # sold above: a gain
    assert tca.cost_bps(-1, 99.0, 100.0) == pytest.approx(100)


def test_interval_covers_the_bars_an_order_worked_in():
    bars = [bar(f"2026-11-30 {h}:00", 2, 1, 1.5, 10) for h in (14, 15, 16, 17)]
    worked = tca.interval(bars, T("2026-11-30 15:00:30", tz="UTC"),
                          T("2026-11-30 16:20", tz="UTC"))
    assert [b.start.hour for b in worked] == [15, 16]
    # Arriving exactly as a bar ends leaves that bar out.
    worked = tca.interval(bars, T("2026-11-30 15:00", tz="UTC"),
                          T("2026-11-30 15:00", tz="UTC"))
    assert [b.start.hour for b in worked] == [15]


def test_adv_uses_only_sessions_before_the_day():
    days = pd.bdate_range("2026-10-01", periods=30)
    daily = pd.DataFrame({"volume": np.arange(30, dtype=float)}, index=days)
    assert tca.adv(daily, days[25]) == pytest.approx(np.arange(5, 25).mean())
    assert np.isnan(tca.adv(daily, days[0]))


@pytest.mark.parametrize("pct, label", [(0.0, "under 0.1% of ADV"),
                                        (0.000999, "under 0.1% of ADV"),
                                        (0.001, "0.1-1% of ADV"), (0.01, "over 1% of ADV")])
def test_size_buckets(pct, label):
    assert tca.size_bucket(pd.Series([pct]))[0] == label


def test_summary_weights_by_notional():
    costs = pd.DataFrame({
        "symbol": "A", "quantity": [10.0, 30.0, 30.0, 10.0],
        "filled": [10.0, 30.0, 30.0, 0], "notional": [100.0, 300.0, 300.0, np.nan],
        "arrival_bps": [10.0, -2.0, 0.0, np.nan], "interval_vwap_bps": [5.0, -1.0, -2.0, np.nan],
        "day_vwap_bps": [0.0, 0.0, 0.0, np.nan], "close_bps": [0.0, 0.0, 0.0, np.nan],
        "shortfall_bps": [10.0, -2.0, 0.0, 40.0],
        "arrival_value": [100.0, 300.0, 300.0, 400.0],
        "range_position": [0.2, 0.6, 0.5, np.nan], "participation": [0.01, 0.03, 0.02, np.nan],
        "arrival_cost_usd": [0.1, -0.06, 0.0, np.nan], "shortfall_usd": [0.1, -0.06, 0.0, 1.6]})
    row = tca.summary(costs).iloc[0]
    assert (row.orders, row.filled_orders) == (4, 3)
    assert row.fill_rate == pytest.approx(70 / 80)       # by quantity, not per order
    assert row.arrival_bps == pytest.approx((10 * 100 - 2 * 300) / 700)
    assert row.shortfall_bps == pytest.approx((10 * 100 - 2 * 300 + 40 * 400) / 1100)
    assert row.beat_vwap == pytest.approx(2 / 3)          # strictly below VWAP
    assert row.range_position == pytest.approx(0.5)
    assert row.shortfall_usd == pytest.approx(1.64)


def test_outliers_use_a_robust_score():
    rng = np.random.default_rng(0)
    values = list(rng.normal(0, 1, 40)) + [25.0]
    costs = pd.DataFrame({"order_id": [f"O{i}" for i in range(41)], "symbol": "A",
                          "side": "BUY", "filled": 1.0, "notional": 1.0,
                          "interval_vwap_bps": values,
                          "participation": [0.01] * 40 + [0.5]})
    flagged = tca.outliers(costs)
    assert flagged[flagged.rule == "cost vs interval VWAP"].order_id.tolist() == ["O40"]
    median = np.median(values)
    mad = np.median(np.abs(np.array(values) - median))
    assert flagged.iloc[0].score == pytest.approx(0.6745 * (25 - median) / mad)
    # Either side of the threshold.
    for z, expected in ((3.4, []), (3.6, ["O40"])):
        edge = median + z * mad / 0.6745
        moved = costs.assign(interval_vwap_bps=values[:40] + [edge], participation=0.01)
        assert tca.outliers(moved).order_id.tolist() == expected
    assert flagged[flagged.rule == "participation"].order_id.tolist() == ["O40"]
    # The planted value does not drag the median it is judged against.
    assert abs(flagged.iloc[0].typical) < 0.5


# --- on a simulated desk --------------------------------------------------------------


@pytest.fixture
def desk(desk_db, catalog):
    simulate.simulate(desk_db, catalog, simulate.Params(sessions=30))
    return desk_db


@pytest.fixture
def costs(desk, catalog):
    return tca.order_costs(desk, catalog)


def test_every_finished_order_and_nothing_else(desk, costs):
    orders = blotter.orders(desk)
    done = orders[orders.status.isin(["FILLED", "CANCELLED"])]
    assert sorted(costs.order_id) == sorted(done.order_id)
    assert costs.order_id.is_unique and len(costs) > 50


def test_orders_still_working_are_left_out(desk_db, catalog):
    simulate.simulate(desk_db, catalog, simulate.Params(sessions=5, orders_per_session=40),
                      clock=pd.Timestamp("2026-11-30T16:30:00Z"))
    orders = blotter.orders(desk_db)
    working = orders[orders.status.isin(["NEW", "PARTIALLY_FILLED"])]
    assert len(working)
    rejected = orders[orders.status == "REJECTED"]
    costs = tca.order_costs(desk_db, catalog)
    assert not costs.order_id.isin(working.order_id).any()
    assert not costs.order_id.isin(rejected.order_id).any()   # never sent
    assert len(costs) == len(orders) - len(working) - len(rejected)


def test_fills_sit_inside_the_bars_they_are_judged_against(costs):
    filled = costs[costs.filled > 0]
    assert filled.range_position.between(0, 1).all()
    assert (filled.interval_low <= filled.avg_price + 1e-9).all()
    assert (filled.avg_price <= filled.interval_high + 1e-9).all()
    assert filled.bars.between(1, 4).all()


def test_range_position_and_participation(costs):
    filled = costs[costs.filled > 0]
    span = filled.interval_high - filled.interval_low
    expected = np.where(filled.side == "BUY", filled.avg_price - filled.interval_low,
                        filled.interval_high - filled.avg_price) / span
    assert np.allclose(filled.range_position, expected)
    assert set(filled.side) == {"BUY", "SELL"}
    assert np.allclose(filled.participation, filled.filled / filled.market_volume)
    partial = filled[filled.fill_rate < 1]
    assert len(partial)   # filled, not ordered, quantity counts


def test_limit_orders_never_cost_against_arrival(costs):
    # A buy limit sits at or below the arrival price and fills at or below the limit.
    limits = costs[(costs.order_type == "LIMIT") & (costs.filled > 0)]
    assert len(limits) and (limits.arrival_bps <= 1e-9).all()


def test_interval_vwap_recomputed_from_the_raw_bars(desk, costs, catalog):
    order = costs[(costs.filled > 0) & (costs.bars >= 2)].iloc[0]
    o = blotter.orders(desk).set_index("order_id").loc[order.order_id]
    raw = queries.hourly_bars(desk, order.symbol)
    raw.index = pd.to_datetime(raw.index, utc=True)
    start, end = T(o.arrival_utc), T(o.last_fill_utc)
    # Bars starting from the one containing arrival up to the one containing the last fill.
    first = raw.index[raw.index <= start].max()
    window = raw[(raw.index >= first) & (raw.index <= end)]
    typical = (window.high + window.low + window.close) / 3
    assert order.interval_vwap == pytest.approx((typical * window.volume).sum()
                                                / window.volume.sum())
    assert order.market_volume == window.volume.sum()
    # The day VWAP covers the whole US day session.
    future = order.symbol in FUTURES
    local = raw.index.tz_convert("America/Chicago" if future else "America/New_York")
    day = raw[(local.date == T(order.trade_date).date()) & (local.time >= (
        pd.Timestamp("08:00").time() if future else pd.Timestamp("09:30").time()))
        & (local.time < (pd.Timestamp("13:30").time() if future
                         else pd.Timestamp("16:00").time()))]
    typical = (day.high + day.low + day.close) / 3
    assert order.day_vwap == pytest.approx((typical * day.volume).sum() / day.volume.sum())


def test_dollar_costs_add_up_from_the_fills(desk, costs, catalog):
    mult = {i.symbol: i.multiplier for i in catalog.instruments}
    fills = blotter.executions(desk).merge(
        blotter.orders(desk)[["order_id", "arrival_price"]], on="order_id")
    fills = fills[fills.order_id.isin(costs.order_id)]
    side = np.where(fills.side == "BUY", 1, -1)
    by_fill = side * (fills.price - fills.arrival_price) * fills.quantity * \
        fills.symbol.map(mult)
    assert costs.arrival_cost_usd.sum() == pytest.approx(by_fill.sum())
    full = costs[costs.fill_rate == 1]
    assert np.allclose(full.shortfall_usd, full.arrival_cost_usd)
    # Filled in full, shortfall is the cost against arrival.
    assert np.allclose(full.shortfall_bps, full.arrival_bps)


def test_unfilled_orders_cost_the_move_to_the_close(costs, catalog):
    mult = {i.symbol: i.multiplier for i in catalog.instruments}
    missed = costs[costs.filled == 0]
    assert len(missed)
    side = np.where(missed.side == "BUY", 1, -1)
    expected = side * (missed.close - missed.arrival_price) * missed.quantity * \
        missed.symbol.map(mult)
    assert np.allclose(missed.shortfall_usd, expected)
    assert missed.arrival_bps.isna().all()


def test_liquidity_and_volume_profile(desk, costs, catalog):
    desk.execute("UPDATE daily_bars SET volume = 1000 + (rowid % 37) * 10")
    market = tca.load_market(desk, catalog)
    liq = tca.liquidity(costs, market, catalog).set_index("symbol")
    last = pd.Timestamp(costs.trade_date.max())
    daily = queries.daily_bars(desk, "CL")
    assert liq.loc["CL", "adv"] == pytest.approx(daily.volume[daily.index <= last]
                                                 .tail(20).mean())
    assert liq.loc["CL", "unit"] == "contracts" and liq.loc["USO", "unit"] == "shares"
    days = pd.to_datetime(costs.trade_date)
    profile = tca.volume_profile(market, catalog, days.min(), days.max())
    assert np.allclose(profile.sum(), 1.0)
    # US day sessions: futures from 08:00 Chicago, ETFs from 09:00 New York (09:30 bar).
    assert profile.CL.dropna().index.min() == "08:00"
    assert profile.USO.dropna().index.min() == "09:00"


# --- report ---------------------------------------------------------------------------


def test_workbook(desk, catalog, tmp_path):
    sheets = report.tables(desk, catalog)
    assert list(sheets)[:3] == ["Summary", "By order type", "By instrument"]
    info = blotter.run_info(desk)
    path = report.to_excel(sheets, report.notes(info, T("2026-12-01")), tmp_path / "x.xlsx")
    book = load_workbook(path)
    assert book["Notes"]["A2"].value == "SIMULATED"
    summary = book["Summary"]
    headers = [c.value for c in summary[1]]
    assert headers[:3] == ["Group", "Orders", "Filled orders"]
    assert summary.cell(2, headers.index("Fill rate") + 1).number_format == "0.0%"
    assert summary.cell(2, headers.index("vs arrival (bps)") + 1).number_format == "0.0"
    # Outlier orders are shaded on the Orders sheet, and only they are.
    orders = book["Orders"]
    flagged = set(sheets["Outliers"].order_id)
    assert flagged
    for row in orders.iter_rows(min_row=2):
        assert (row[0].fill.fgColor.rgb == "00FDE2E1") == (row[0].value in flagged)


def test_cli(desk_db, tmp_path, monkeypatch, capsys):
    path = tmp_path / "platform.db"
    disk = sqlite3.connect(path)
    desk_db.backup(disk)
    disk.close()
    monkeypatch.setenv("COMMODITY_DB", str(path))
    assert cli.main(["execution"]) == 1   # nothing simulated yet
    assert cli.main(["simulate"]) == 0
    out_file = tmp_path / "execution.xlsx"
    assert cli.main(["execution", "--out", str(out_file)]) == 0
    out = capsys.readouterr().out
    assert "SIMULATED TRADES" in out and "By order type" in out and "Liquidity" in out
    assert out_file.exists()
