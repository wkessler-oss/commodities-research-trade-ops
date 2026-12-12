from datetime import date

import numpy as np
import pandas as pd
import pytest
from conftest import put_series

from commodity_platform import fundamentals as fu


def weekly(start="2015-01-02", end="2026-11-27"):
    return pd.date_range(start, end, freq="7D")


def test_monthly_compares_the_same_month():
    idx = pd.date_range("2020-01-31", "2026-09-30", freq="ME")
    values = pd.Series(idx.year * 100.0 + idx.month, idx)
    past = fu.same_date_in_past(values, 1, "monthly")
    assert past["2026-09-30"] == 2025 * 100 + 9
    assert past["2024-02-29"] == 2023 * 100 + 2  # leap-year February
    assert past[:"2020-12-31"].isna().all()


def test_weekly_interpolates_between_reports():
    idx = weekly()
    days = (idx - idx[0]).days.to_numpy()
    values = pd.Series(days * 2.0, idx)  # linear in time, so interpolation is exact
    past = fu.same_date_in_past(values, 3, "weekly")
    target = pd.Timestamp("2026-11-27") - pd.DateOffset(years=3)
    assert past.iloc[-1] == pytest.approx((target - idx[0]).days * 2.0)


def test_weekly_will_not_interpolate_across_a_gap():
    idx = weekly().delete(range(410, 413))  # three missing weeks in 2022
    values = pd.Series(1.0, idx)
    past = fu.same_date_in_past(values, 1, "weekly")
    gap_dates = past[past.isna() & (past.index > idx[60])]
    assert len(gap_dates) >= 3
    assert past.notna().sum() > len(idx) - 60


def test_seasonal_range_uses_prior_years_only():
    idx = pd.date_range("2018-01-31", "2026-09-30", freq="ME")
    values = pd.Series(idx.year.astype(float), idx)
    table = fu.seasonal(values, "monthly")
    last = table.iloc[-1]
    assert last.avg_5y == pytest.approx(np.mean([2021, 2022, 2023, 2024, 2025]))
    assert (last.min_5y, last.max_5y, last.year_ago) == (2021, 2025, 2025)
    assert last.vs_avg == pytest.approx(2026 - 2023)
    # Changing the current value does not move its own five-year average.
    bumped = values.copy()
    bumped.iloc[-1] = 1e6
    assert fu.seasonal(bumped, "monthly").iloc[-1].avg_5y == last.avg_5y


def test_seasonal_needs_all_five_years():
    idx = pd.date_range("2021-01-31", "2026-09-30", freq="ME")
    table = fu.seasonal(pd.Series(1.0, idx), "monthly")
    assert table[:"2025-12-31"].avg_5y.isna().all()   # under five prior years
    assert table["2026-01-31":].avg_5y.notna().all()  # includes Feb against leap Februaries


def test_display_units():
    assert fu.display_unit("mmcf", "stocks", "monthly") == (1000.0, "bcf", False)
    assert fu.display_unit("mmcf", "demand", "monthly") == (1000.0, "bcf/d", True)
    assert fu.display_unit("kbbl", "supply", "monthly") == (1.0, "kbbl/d", True)
    assert fu.display_unit("kbbl", "stocks", "weekly") == (1.0, "kbbl", False)


def put_crude(conn, idx, **overrides):
    base = {"WCRFPUS2": 13000, "W_EPC0_TVP_NUS_MBBLD": 600, "WCRIMUS2": 6000,
            "WCREXUS2": 4000, "WCRRIUS2": 16000, "WCSSTUS1": 400000, "WCRAUUS2": 0}
    for sid, value in {**base, **overrides}.items():
        values = value if isinstance(value, pd.Series) else pd.Series(float(value), idx)
        put_series(conn, sid, values)


def test_crude_balance_matches_eia_layout(conn):
    idx = weekly("2026-10-02", "2026-11-27")
    # Flows imply a 400 kbbl/d draw: 13000 + 600 + 6000 - 4000 - 16000.
    weeks = np.arange(len(idx))
    commercial = pd.Series(420000 + 7 * 150 * weeks, idx, dtype=float)  # +150 kbbl/d
    spr = pd.Series(400000 - 7 * 50 * weeks, idx, dtype=float)          # -50 kbbl/d
    put_crude(conn, idx, WCESTUS1=commercial, WCSSTUS1=spr,
              WCRAUUS2=pd.Series(100 - (-400.0), idx))
    balance = fu.crude_balance(conn)
    assert balance.implied_stock_change.eq(-400).all()
    assert balance.actual_stock_change.eq(100).all()          # commercial plus SPR
    assert balance.unaccounted.eq(500).all()
    assert balance.difference_vs_eia.eq(0).all()
    assert balance.index[0] == idx[1]  # the first week has no prior stock level


def test_transfers_count_as_zero_before_first_published(conn):
    idx = weekly("2023-09-01", "2023-12-29")
    transfers = pd.Series(500.0, idx[idx >= "2023-11-10"])
    put_crude(conn, idx, WCESTUS1=pd.Series(400000.0, idx), W_EPC0_TVP_NUS_MBBLD=transfers)
    balance = fu.crude_balance(conn)
    assert balance.index[0] == idx[1]  # earlier weeks are kept, not dropped
    assert balance[:"2023-11-03"].transfers.eq(0).all()
    assert balance["2023-11-10":].transfers.eq(500).all()


def test_missing_week_gives_no_stock_change(conn):
    idx = weekly("2026-09-04", "2026-11-27")
    gappy = idx.delete(5)
    put_crude(conn, idx, WCESTUS1=pd.Series(400000.0, gappy))
    balance = fu.crude_balance(conn)
    assert np.isnan(balance.loc[idx[6], "actual_stock_change"])
    assert balance.drop(idx[6]).actual_stock_change.notna().all()


def test_crude_balance_point_in_time(conn):
    idx = weekly("2026-10-02", "2026-11-27")
    put_crude(conn, idx, WCESTUS1=pd.Series(400000.0, idx))
    # Week ending 20 Nov publishes after a 6-day lag, on 26 Nov.
    assert fu.crude_balance(conn, as_of=date(2026, 11, 25)).index[-1] == pd.Timestamp("2026-11-13")
    assert fu.crude_balance(conn, as_of=date(2026, 11, 26)).index[-1] == pd.Timestamp("2026-11-20")


def test_gas_balance_in_bcf_per_day(conn):
    idx = pd.date_range("2026-05-31", "2026-09-30", freq="ME")
    days = idx.days_in_month.to_numpy()
    flows = {"N9070US2": 110, "N9100US2": 8, "N9130US2": 27, "N9140US2": 85}  # bcf/d
    for sid, bcfd in flows.items():
        put_series(conn, sid, pd.Series(bcfd * days * 1000.0, idx))
    storage = 3000_000 + np.cumsum(5 * days * 1000.0)  # builds 5 bcf/d
    put_series(conn, "N5020US2", pd.Series(storage, idx))
    gas = fu.gas_balance(conn)
    assert gas.implied_storage_change.to_numpy() == pytest.approx(6)
    assert gas.actual_storage_change.to_numpy() == pytest.approx(5)
    assert gas.residual.to_numpy() == pytest.approx(-1)
    assert gas.net_imports.to_numpy() == pytest.approx(-19)


def test_every_weekly_series_is_in_the_snapshot(catalog):
    weekly_ids = {s.series_id for s in catalog.series
                  if s.frequency == "weekly" and s.category != "balancing"}
    assert weekly_ids == set(fu.WEEKLY_SNAPSHOT)


def test_snapshot_on_seeded_history(seeded, catalog):
    weekly_table = fu.snapshot(seeded, catalog, fu.WEEKLY_SNAPSHOT)
    assert list(weekly_table.index) == fu.WEEKLY_SNAPSHOT
    assert weekly_table.avg_5y.notna().all()
    assert (weekly_table.min_5y <= weekly_table.avg_5y).all()
    monthly_table = fu.snapshot(seeded, catalog, fu.MONTHLY_SNAPSHOT)
    assert set(monthly_table.unit) == {"bcf/d", "bcf"}
    assert monthly_table.loc["N5020US2", "unit"] == "bcf"


def put_distillate(conn, idx, stocks, **overrides):
    base = {"WDIRPUS2": 5000, "WDIIMUS2": 100, "WDIEXUS2": 1300, "WDIUPUS2": 3900}
    for sid, value in {**base, **overrides}.items():
        values = value if isinstance(value, pd.Series) else pd.Series(float(value), idx)
        put_series(conn, sid, values)
    put_series(conn, "WDISTUS1", stocks)


def test_distillate_balance_closes_and_counts_days_of_supply(conn):
    idx = weekly("2026-09-04", "2026-11-27")
    # Flows imply a build of 5000 + 100 - 1300 - 3900 = -100 kbbl/d, i.e. a draw.
    weeks = np.arange(len(idx))
    stocks = pd.Series(117_000 - 7 * 100 * weeks, idx, dtype=float)
    demand = pd.Series(3900.0, idx)
    demand.iloc[-1] = 4300.0             # last week demand jumps; stocks follow
    stocks.iloc[-1] = stocks.iloc[-2] - 7 * 500
    put_distillate(conn, idx, stocks, WDIUPUS2=demand)
    b = fu.distillate_balance(conn)
    assert b.index[0] == idx[1]          # the first week has no prior stock level
    assert b.implied_stock_change.iloc[:-1].eq(-100).all()
    assert b.implied_stock_change.iloc[-1] == -500
    assert b.residual.abs().max() == pytest.approx(0)
    assert b.net_exports.eq(1200).all()
    # Days of supply: stocks over the four-week average of product supplied.
    last = stocks.iloc[-1] / np.mean([3900, 3900, 3900, 4300])
    assert b.days_of_supply.iloc[-1] == pytest.approx(last)
    assert b.days_of_supply.iloc[:2].isna().all()      # under four weeks of demand


def test_distillate_residual_shows_a_misaligned_series(conn):
    idx = weekly("2026-09-04", "2026-11-27")
    stocks = pd.Series(117_000.0, idx)
    shifted = pd.Series(3800.0, idx)
    shifted.iloc[6] = 4500.0             # one week of demand out of line with the stocks
    put_distillate(conn, idx, stocks, WDIUPUS2=shifted, WDIRPUS2=5000.0)
    b = fu.distillate_balance(conn)
    assert b.residual.loc[idx[6]] == pytest.approx(4500 - 3800)
    assert b.residual.drop(idx[6]).abs().max() == pytest.approx(0)


def test_distillate_missing_week_gives_no_stock_change_or_cover(conn):
    idx = weekly("2026-09-04", "2026-11-27")
    gappy = idx.delete(5)
    put_distillate(conn, idx, pd.Series(117_000.0, gappy))
    b = fu.distillate_balance(conn)
    assert np.isnan(b.loc[idx[6], "actual_stock_change"])
    # Four-week demand that spans the gap is not four weeks: no days of supply.
    assert b.loc[idx[6]:idx[8], "days_of_supply"].isna().all()
    assert b.loc[idx[9]:, "days_of_supply"].notna().all()


def test_distillate_balance_point_in_time(conn):
    idx = weekly("2026-10-02", "2026-11-27")
    put_distillate(conn, idx, pd.Series(117_000.0, idx))
    assert fu.distillate_balance(conn, as_of=date(2026, 11, 25)).index[-1] == pd.Timestamp(
        "2026-11-13")
