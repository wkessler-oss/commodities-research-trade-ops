"""Signal backtests: signals dated by publication, the engine's timing, sizing and costs,
and the report. Data is synthetic, so each result can be checked by hand."""

import sqlite3
from datetime import date

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook

from commodity_platform import cli, prices, rolls
from commodity_platform.backtest import engine, report, signals
from commodity_platform.backtest import run as br
from commodity_platform.trading import contracts

# --- signals --------------------------------------------------------------------------


def seasonal_stocks(start="2010-01-01", end="2026-11-27", level=1000.0, swing=100.0):
    """Weekly stocks with the same seasonal shape every year."""
    idx = pd.date_range(start, end, freq="W-FRI")
    shape = np.sin(2 * np.pi * idx.day_of_year / 365.25)
    return pd.Series(level + swing * shape, idx)


def test_stocks_above_their_average_are_a_short():
    values = seasonal_stocks()
    values[values.index >= "2026-01-01"] += 50.0          # this year sits 50 above normal
    r = signals.stock_readings(values, lag_days=6)
    assert (r.loc["2026-03-01":, "stocks_vs_5y"] == -1).all()
    assert r.loc["2026-03-06", "vs_avg_pct"] == pytest.approx(
        50 / (values["2026-03-06"] - 50), rel=0.02)
    lower = values.copy()
    lower[lower.index >= "2026-01-01"] -= 100.0
    assert (signals.stock_readings(lower, 6).loc["2026-03-01":, "stocks_vs_5y"] == 1).all()
    assert r.loc[: "2014-12-31", "stocks_vs_5y"].isna().all()   # under five years of history


def test_a_bigger_draw_than_normal_is_a_long():
    values = seasonal_stocks()
    values += np.random.default_rng(0).normal(0, 0.5, len(values))  # some spread
    values[values.index >= "2026-06-05"] -= 30.0          # one week draws 30 more than normal
    r = signals.stock_readings(values, lag_days=6)
    assert r.loc["2026-06-05", "weekly_surprise"] == 1
    assert r.loc["2026-06-05", "surprise"] == pytest.approx(-30, abs=2)
    assert r.loc["2026-06-05", "surprise_z"] < -5         # the draw widens its own spread
    # Readings become public a lag after the week ends.
    assert r.loc["2026-06-05", "available_on"] == pd.Timestamp("2026-06-11")


def test_a_signal_is_acted_on_at_the_first_session_once_public():
    readings = pd.DataFrame(
        {"available_on": pd.to_datetime(["2026-11-25", "2026-11-26", "2026-11-27",
                                         "2026-12-03", "2026-12-10"]),
         "x": [1.0, -1.0, 1.0, np.nan, -1.0]},
        index=pd.to_datetime(["2026-11-19", "2026-11-20", "2026-11-21", "2026-11-27",
                              "2026-12-04"]))
    sessions = pd.DatetimeIndex(["2026-11-24", "2026-11-25", "2026-11-27", "2026-11-30",
                                 "2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"])
    out = signals.on_sessions(readings, "x", sessions)
    # 26 Nov is a holiday: that report and the next are first usable on 27 Nov, and the
    # later one wins. No reading for 27 Nov's week. 10 Dec is past the data.
    assert list(out.index) == list(pd.to_datetime(["2026-11-25", "2026-11-27"]))
    assert out.reading.tolist() == [1.0, 1.0]
    assert out.period.tolist() == list(pd.to_datetime(["2026-11-19", "2026-11-21"]))


def test_trend_is_decided_at_each_weeks_last_session_on_the_past_year():
    sessions = pd.bdate_range("2024-01-01", "2026-06-30")
    sessions = sessions.drop(pd.Timestamp("2026-04-03"))       # a Good Friday
    returns = pd.Series(0.001, sessions)
    returns[sessions >= "2026-01-01"] = -0.004                 # the year turns down
    t = signals.trend(returns)
    assert pd.Timestamp("2026-04-02") in t.index                # Thursday ends that week
    # Fridays, the Thursday before Good Friday, and the data's last session (a Tuesday).
    assert all(d.weekday() == 4 or d in (pd.Timestamp("2026-04-02"), sessions[-1])
               for d in t.index)
    first = t.index[0]
    assert returns.index.get_loc(first) >= signals.TREND_SESSIONS - 1
    assert t.loc["2025-06-27", "reading"] == 1
    assert t.loc["2026-06-26", "reading"] == -1
    window = returns.loc[:"2026-06-26"].iloc[-signals.TREND_SESSIONS:]
    assert t.loc["2026-06-26", "trailing_return"] == pytest.approx((1 + window).prod() - 1)


def test_trend_needs_enough_usable_returns():
    returns = pd.Series(0.001, pd.bdate_range("2024-01-01", "2025-06-30"))
    returns.iloc[100:160] = np.nan                    # 60 dropped: 192 of 252 left
    t = signals.trend(returns)
    # A full window holds all 60 gaps until it starts past the eighth: session 359.
    assert returns.index.get_loc(t.index[0]) == 108 + signals.TREND_SESSIONS - 1


# --- engine ---------------------------------------------------------------------------


@pytest.fixture
def cl(instruments):
    return instruments["CL"]


def flat_market(start="2025-01-01", end="2026-11-30", daily=0.01, price=80.0):
    """Alternating +/- moves, so volatility is constant, and a flat price."""
    sessions = pd.bdate_range(start, end)
    moves = np.where(np.arange(len(sessions)) % 2, daily, -daily)
    return pd.Series(moves, sessions), pd.Series(price, sessions)


def test_a_decision_earns_from_the_next_session(cl):
    returns, close = flat_market()
    d = returns.index[200]
    out = engine.simulate(pd.Series([1.0], [d]), returns, close, cl)
    assert (out.position.iloc[:200] == 0).all() and out.position.iloc[200] > 0
    assert out.gross.iloc[200] == 0                             # the decision day itself
    earned = engine.tradable(returns, cl)
    nxt = returns.index[201]
    expected = out.position.iloc[200] * (0 if np.isnan(earned[nxt]) else earned[nxt])
    assert out.gross[nxt] == pytest.approx(expected)
    # Held through expiries, it earns nothing in each contract's last sessions.
    blocked = contracts.blocked_sessions(cl, returns.index)
    later = blocked[blocked > nxt]
    assert len(later) > 10 and (out.gross[later] == 0).all()
    assert (out.gross[returns.index[202:]].drop(later) != 0).all()


def test_position_is_sized_to_the_volatility_target_and_capped(cl):
    returns, close = flat_market(daily=0.02)
    d = returns.index[200]
    out = engine.simulate(pd.Series([-1.0], [d]), returns, close, cl)
    vol = prices.realized_vol(returns, 63)[d]
    assert out.position[d] == pytest.approx(-0.10 / vol)
    quiet, _ = flat_market(daily=0.0005)
    capped = engine.simulate(pd.Series([1.0], [d]), quiet, close, cl)
    assert capped.position[d] == pytest.approx(3.0)            # 0.8% vol would need 12x
    # The size is set at the decision and held until the next one.
    held = out.position.loc[d:]
    assert (held == held.iloc[0]).all()


def test_last_sessions_of_each_contract_earn_nothing(cl):
    returns, close = flat_market()
    earned = engine.tradable(returns, cl)
    blocked = contracts.blocked_sessions(cl, returns.index)
    assert earned[blocked].isna().all() and earned.drop(blocked).notna().all()
    # Around the November 2026 expiry (20 Nov): 18-20 Nov and the roll session, 23 Nov.
    for day in ["2026-11-18", "2026-11-19", "2026-11-20", "2026-11-23"]:
        assert np.isnan(earned[day])
    assert not np.isnan(earned["2026-11-17"]) and not np.isnan(earned["2026-11-24"])
    assert pd.Timestamp("2026-11-17") in engine.roll_days(cl, returns.index)


def test_costs_for_trades_and_rolls(cl):
    returns, close = flat_market()
    d1, d2 = returns.index[200], returns.index[300]
    out = engine.simulate(pd.Series([1.0, -1.0], [d1, d2]), returns, close, cl)
    rate = cl.tick / 80.0 + 0.5e-4
    size = out.position[d1]
    assert out.cost[d1] == pytest.approx(size * rate)
    assert out.turnover[d2] == pytest.approx(size + abs(out.position[d2]))
    roll = engine.roll_days(cl, returns.index)
    day = roll[(roll > d1) & (roll < d2)][0]
    assert out.roll[day] == pytest.approx(2 * size)
    assert out.cost[day] == pytest.approx(2 * size * rate)
    assert out.net.sum() == pytest.approx(out.gross.sum() - out.cost.sum())
    free = engine.simulate(pd.Series([1.0, -1.0], [d1, d2]), returns, close, cl,
                           cost_scale=0.0)
    assert free.cost.sum() == 0 and free.net.equals(free.gross)


def test_cost_is_capped_when_the_price_is_near_zero(cl):
    rate = engine.cost_rate(pd.Series([80.0, 0.5, 0.0, -37.63]), cl)
    assert rate.tolist() == pytest.approx([0.01 / 80 + 0.5e-4, 10e-4, 10e-4,
                                           0.01 / 37.63 + 0.5e-4])


def test_acting_late_shifts_every_trade(cl):
    returns, close = flat_market()
    d = returns.index[200]
    late = engine.simulate(pd.Series([1.0], [d]), returns, close, cl, delay=5)
    assert late.position.iloc[204] == 0 and late.position.iloc[205] > 0


def test_decisions_must_be_sessions(cl):
    returns, close = flat_market()
    with pytest.raises(ValueError, match="sessions"):
        engine.simulate(pd.Series([1.0], [pd.Timestamp("2026-11-28")]), returns, close, cl)


def test_future_returns_cannot_change_past_positions(cl):
    returns, close = flat_market()
    decisions = pd.Series([1.0, -1.0, 1.0], returns.index[[150, 250, 350]])
    base = engine.simulate(decisions, returns, close, cl)
    shocked = returns.copy()
    shocked.iloc[300:] *= 5
    after = engine.simulate(decisions, shocked, close, cl)
    cut = returns.index[299]
    pd.testing.assert_frame_equal(base.loc[:cut], after.loc[:cut])
    # Not even the size: a shock from the session after a decision leaves it alone.
    shocked = returns.copy()
    shocked.iloc[251:] *= 5
    after = engine.simulate(decisions, shocked, close, cl)
    pd.testing.assert_frame_equal(base.iloc[:251], after.iloc[:251])


def test_stats_on_a_known_series():
    days = pd.bdate_range("2020-01-01", periods=504)
    net = pd.Series(np.where(np.arange(504) % 2, 0.012, -0.008), days)
    s = engine.stats(net)
    assert s["ann_return"] == pytest.approx(0.002 * 252)
    assert s["sharpe"] == pytest.approx(0.002 / net.std() * np.sqrt(252))
    assert s["t_stat"] == pytest.approx(s["sharpe"] * np.sqrt(2))
    assert s["max_drawdown"] == pytest.approx(-0.008)
    assert s["years"] == pytest.approx(2.0)
    crash = pd.Series([0.1, -0.5, 0.2], pd.bdate_range("2020-01-01", periods=3))
    assert engine.stats(crash)["max_drawdown"] == pytest.approx(-0.5)


# --- on a store -----------------------------------------------------------------------


def test_signals_from_the_store_use_only_published_data(seeded, catalog):
    market = signals.MARKETS[2]                       # distillate, HO
    full = signals.decisions(seeded, catalog, market)
    for cutoff in [date(2024, 3, 6), date(2025, 7, 17), date(2026, 2, 12)]:
        cut = signals.decisions(seeded, catalog, market, as_of=cutoff)
        for name in ("stocks_vs_5y", "weekly_surprise"):
            before = full[name][full[name].index <= pd.Timestamp(cutoff)]
            pd.testing.assert_frame_equal(cut[name], before)
    # Each decision is at or after its report's period end plus the six-day lag.
    for name in ("stocks_vs_5y", "weekly_surprise"):
        frame = full[name]
        assert ((frame.index - frame.period) >= pd.Timedelta(days=6)).all()


def test_a_later_report_cannot_change_an_earlier_decision(seeded, catalog):
    market = signals.MARKETS[0]                       # crude, CL
    before = signals.decisions(seeded, catalog, market)
    with seeded:
        seeded.execute("UPDATE observations SET value = 5000 WHERE series_id = 'WCESTUS1' "
                       "AND period_end = '2026-11-27'")
    after = signals.decisions(seeded, catalog, market)
    for name in ("stocks_vs_5y", "weekly_surprise"):
        cut = pd.Timestamp("2026-12-03")              # 27 Nov's week is public on 3 Dec
        pd.testing.assert_frame_equal(before[name][before[name].index < cut],
                                      after[name][after[name].index < cut])


@pytest.fixture
def backtest(seeded, catalog):
    return br.run(seeded, catalog)


def test_every_strategy_runs_over_one_window(backtest):
    assert len(backtest.strategies) == 9
    assert {(s.market.symbol, s.signal) for s in backtest.strategies} == {
        (m.symbol, k) for m in signals.MARKETS for k in signals.SIGNALS}
    # Every strategy holds a position by the start, and none earns before it.
    for s in backtest.strategies:
        assert s.daily.position[s.daily.index <= backtest.start].abs().iloc[-1] > 0
        assert br.window(s.daily.net, backtest).index[0] > backtest.start


def test_report_tables_agree(backtest):
    t = report.tables(backtest)
    assert set(t) == {"Summary", "Robustness", "Roll gap", "By year", "Latest signals",
                      "Decisions", "Growth of 1"}
    summary = t["Summary"].set_index("strategy")
    assert len(summary) == 9 + 3 + 1
    s = backtest.strategies[0]
    net = br.window(s.daily.net, backtest)
    assert summary.loc[s.name, "sharpe"] == pytest.approx(engine.stats(net)["sharpe"])
    # Calendar years compound to the whole.
    years = t["By year"].set_index("strategy").loc[s.name].dropna()
    assert (1 + years).prod() == pytest.approx((1 + net).prod())
    growth = t["Growth of 1"]
    last = growth[growth.strategy == s.name].equity.iloc[-1]
    assert last == pytest.approx((1 + net).prod())
    # The combination averages its members.
    members = [m for m in backtest.strategies if m.signal == s.signal]
    combo = br.combined(backtest, members)
    label = f"{signals.SIGNALS[s.signal]}, all three"
    assert summary.loc[label, "ann_return"] == pytest.approx(engine.stats(combo)["ann_return"])
    # Its costs and time long are its members' average; no blanks anywhere.
    assert summary.loc[label, "cost_drag"] == pytest.approx(
        summary.loc[[m.name for m in members], "cost_drag"].mean())
    assert summary.loc["All nine, equal weights", "time_long"] == pytest.approx(
        summary.iloc[:9].time_long.mean())
    assert not summary.drop(columns=["start", "end"]).isna().any().any()
    latest = t["Latest signals"].set_index("strategy")
    assert set(latest.reading) <= {"Long", "Short", "Flat"}
    for each in backtest.strategies:
        assert latest.loc[each.name, "position"] == each.daily.position.iloc[-1]
    # The trend is re-sized on the last session, so what is held now differs from before.
    trend = next(m for m in backtest.strategies if m.signal == "trend_12m")
    assert trend.daily.position.iloc[-1] != trend.daily.position.iloc[-2]
    robust = t["Robustness"].set_index("strategy")
    assert robust.loc[s.name, "sharpe"] == pytest.approx(summary.loc[s.name, "sharpe"])


def test_roll_days_fall_inside_the_data(cl):
    sessions = pd.bdate_range("2026-01-01", "2026-11-30")
    days = engine.roll_days(cl, sessions)
    expiries = rolls.expiries("wti", sessions)
    assert len(days) == len(expiries)
    assert all(sessions.get_loc(e) - sessions.get_loc(d) == 3
               for d, e in zip(days, expiries, strict=True))


def test_cli_writes_the_workbook(seeded, tmp_path, monkeypatch, capsys):
    path = tmp_path / "platform.db"
    disk = sqlite3.connect(path)
    seeded.backup(disk)
    disk.close()
    monkeypatch.setenv("COMMODITY_DB", str(path))
    out = tmp_path / "bt.xlsx"
    assert cli.main(["backtest", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "net of costs" in text and "Robustness" in text and "Latest signals" in text
    book = load_workbook(out)
    assert book.sheetnames == ["Notes", "Summary", "Robustness", "Roll gap", "By year",
                               "Latest signals", "Decisions", "Growth of 1"]
    assert book["Summary"]["A1"].value == "Strategy"


def test_cli_without_prices_says_what_to_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("COMMODITY_DB", str(tmp_path / "empty.db"))
    assert cli.main(["backtest"]) == 1
    assert "cplat refresh" in capsys.readouterr().out


def test_as_of_hides_later_data(seeded, catalog):
    bt = br.run(seeded, catalog, as_of=date(2025, 6, 30))
    assert bt.end <= pd.Timestamp("2025-06-30")
    assert all(s.decisions.index.max() <= pd.Timestamp("2025-06-30") for s in bt.strategies)
