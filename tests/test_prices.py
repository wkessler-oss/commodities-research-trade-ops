from datetime import date

import numpy as np
import pandas as pd
import pytest
from conftest import put_bars, put_series

from commodity_platform import prices


def bars(close, index=None, adj=None):
    index = index if index is not None else pd.bdate_range("2026-11-02", periods=len(close))
    close = pd.Series(close, index, dtype=float)
    return pd.DataFrame({"close": close, "adj_close": close if adj is None else adj})


def test_futures_return_across_a_roll_is_dropped(instruments):
    frame = bars([80.0, 81.0, 82.0, 75.0, 76.0],
                 pd.to_datetime(["2026-11-18", "2026-11-19", "2026-11-20", "2026-11-23",
                                 "2026-11-24"]))
    ret = prices.daily_returns(frame, instruments["CL"])
    # 23 Nov is the first session after the December contract's last day (20 Nov).
    assert np.isnan(ret["2026-11-23"])
    assert ret["2026-11-20"] == pytest.approx(82 / 81 - 1)
    assert ret["2026-11-24"] == pytest.approx(76 / 75 - 1)


def test_non_positive_futures_price_gives_no_return(instruments):
    frame = bars([18.27, -37.63, 10.01, 13.78],
                 pd.to_datetime(["2020-04-14", "2020-04-15", "2020-04-16", "2020-04-17"]))
    ret = prices.daily_returns(frame, instruments["CL"])
    assert ret.isna().tolist() == [True, True, True, False]


def test_etf_returns_use_the_adjusted_close(instruments):
    frame = bars([10.0, 10.0, 11.0], adj=pd.Series([9.0, 9.5, 10.45],
                                                   pd.bdate_range("2026-11-02", periods=3)))
    ret = prices.daily_returns(frame, instruments["USO"])
    assert ret.iloc[1:].tolist() == pytest.approx([9.5 / 9 - 1, 0.1])


def test_realized_vol_is_annualized_sample_std():
    returns = pd.Series([0.01, -0.01] * 10)
    expected = returns.std() * np.sqrt(252)
    assert prices.realized_vol(returns, 20).iloc[-1] == pytest.approx(expected)
    assert prices.realized_vol(returns.iloc[:14], 20).isna().all()  # under 3/4 of window


def test_drawdown_and_period_return():
    index = pd.Series([100, 120, 90, 130.0])
    assert prices.drawdown(index).tolist() == pytest.approx([0, 0, -0.25, 0])
    returns = pd.Series([0.1, np.nan, -0.5, 0.2])
    assert prices.period_return(returns, 3) == pytest.approx(0.5 * 1.2 - 1)
    assert np.isnan(prices.period_return(returns, 4))  # history too short
    assert np.isnan(prices.period_return(pd.Series([0.1, np.nan]), 1))  # dropped session


def test_summary_on_seeded_history(seeded, catalog):
    table = prices.summary(seeded, catalog)
    assert set(table.index) == {i.symbol for i in catalog.instruments}
    assert (table.date == date(2026, 11, 30)).all()
    assert (table.low_52w <= table.close).all() and (table.close <= table.high_52w).all()
    # About one roll per month in a year; Brent drops two sessions per roll.
    assert 10 <= table.loc["CL", "sessions_dropped_1y"] <= 13
    assert 20 <= table.loc["BZ", "sessions_dropped_1y"] <= 26
    assert table.loc["USO", "sessions_dropped_1y"] == 0
    assert table.vol_1y.between(0.1, 0.2).all()  # seeded at 1% a day


def test_ytd_starts_from_the_prior_year_end(conn, catalog):
    days = pd.bdate_range("2025-12-29", "2026-01-06")
    close = pd.Series([100, 101, 110, 99, 121, 50, 50.0], days)  # 31 Dec closes at 110
    put_bars(conn, "XLE", close)
    row = prices.summary(conn, catalog).loc["XLE"]
    assert row.ret_ytd == pytest.approx(50 / 110 - 1)


def test_summary_as_of_hides_later_bars(seeded, catalog):
    table = prices.summary(seeded, catalog, as_of=date(2025, 6, 30))
    assert (table.date == date(2025, 6, 30)).all()


def test_brent_wti_spread_respects_publication_lag(conn):
    days = pd.bdate_range("2026-11-02", "2026-11-27")
    put_series(conn, "RBRTE", pd.Series(90.0, days))
    put_series(conn, "RWTC", pd.Series(85.0, days))
    spread = prices.brent_wti_spread(conn, as_of=date(2026, 11, 20))
    assert (spread.spread == 5).all()
    assert spread.index[-1] == pd.Timestamp("2026-11-11")  # 9-day lag


def test_diesel_crack_is_per_barrel_on_shared_dates(conn):
    days = pd.bdate_range("2026-11-02", "2026-11-27")
    put_series(conn, "EER_EPD2DXL0_PF4_Y35NY_DPG", pd.Series(2.5, days))   # USD/gal
    put_series(conn, "RWTC", pd.Series(60.0, days.delete(3)))
    crack = prices.diesel_crack(conn)
    assert (crack.ulsd == 105).all() and (crack.spread == 45).all()   # 2.5 x 42 - 60
    assert days[3] not in crack.index                                  # no WTI that day


def test_ulsd_return_across_a_roll_is_dropped(instruments):
    # The December contract's last day is Monday 30 November 2026.
    frame = bars([2.40, 2.41, 2.30, 2.31],
                 pd.to_datetime(["2026-11-27", "2026-11-30", "2026-12-01", "2026-12-02"]))
    ret = prices.daily_returns(frame, instruments["HO"])
    assert np.isnan(ret["2026-12-01"])
    assert ret["2026-11-30"] == pytest.approx(2.41 / 2.40 - 1)
    assert ret["2026-12-02"] == pytest.approx(2.31 / 2.30 - 1)


def test_correlation_needs_enough_shared_history():
    a = pd.Series(np.random.default_rng(1).normal(size=300))
    frame = pd.DataFrame({"a": a, "b": a * 2, "c": a.where(a.index > 200)})
    corr = prices.correlation(frame)
    assert corr.loc["a", "b"] == pytest.approx(1)
    assert np.isnan(corr.loc["a", "c"])
