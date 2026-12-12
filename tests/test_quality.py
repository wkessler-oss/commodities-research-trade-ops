from datetime import UTC, date, datetime

import numpy as np
import pandas as pd
import pytest
from conftest import put_series

from commodity_platform import quality as q


def bars(n=100, end="2026-11-30"):
    idx = pd.bdate_range(end=end, periods=n)
    close = pd.Series(80 + np.where(np.arange(n) % 2, 0.5, -0.5) + np.arange(n) * 0.01, idx)
    return pd.DataFrame({"open": close, "high": close + 1, "low": close - 1, "close": close,
                         "adj_close": close, "volume": 1000.0})


def checks(findings):
    return {(f.check, f.severity) for f in findings}


TODAY = date(2026, 12, 1)


def test_clean_prices_raise_nothing(instruments):
    assert list(q.check_prices(bars(), instruments["CL"], TODAY)) == []


def test_empty_and_stale_prices_are_errors(instruments):
    assert checks(q.check_prices(bars().iloc[:0], instruments["CL"], TODAY)) == {
        ("no_data", "error")}
    assert checks(q.check_prices(bars(end="2026-11-20"), instruments["CL"], TODAY)) == {
        ("stale", "error")}


@pytest.mark.parametrize(
    "column, value, expected",
    [("high", 50.0, "ohlc"), ("low", 200.0, "ohlc"), ("volume", 0.0, "zero_volume"),
     ("volume", np.nan, "zero_volume")],
)
def test_injected_bar_error_is_flagged_on_its_date(instruments, column, value, expected):
    frame = bars()
    day = frame.index[-10]
    frame.loc[day, column] = value
    found = list(q.check_prices(frame, instruments["CL"], TODAY))
    assert [(f.check, f.period) for f in found] == [(expected, day.strftime("%Y-%m-%d"))]


def test_negative_price_is_an_error_only_where_impossible(instruments):
    frame = bars()
    frame.loc[frame.index[-10], ["open", "high", "low", "close"]] = [-1, 1, -40, -37.63]
    assert ("nonpositive", "error") in checks(q.check_prices(frame, instruments["USO"], TODAY))
    assert "nonpositive" not in {f.check for f in q.check_prices(frame, instruments["CL"], TODAY)}


def test_jump_flags_bad_print(instruments):
    frame = bars()
    day = frame.index[-10]
    frame.loc[day, ["open", "high", "low", "close"]] += 20
    found = [f for f in q.check_prices(frame, instruments["CL"], TODAY) if f.check == "jump"]
    assert found[0].period == day.strftime("%Y-%m-%d")


def test_jump_is_not_measured_against_itself(instruments):
    # Prior 60 moves: 30 of 0.1 then 30 of 1.0, median 0.55, so a move of 6 is 10.9x.
    # Letting the jump into its own window would lift the median to 1.0 and hide it (6x).
    size = [0.1] * 30 + [1.0] * 30 + [6.0]
    close = 80 + np.cumsum([0, *(m * (-1) ** i for i, m in enumerate(size))])
    frame = bars(len(close))
    for column, offset in (("open", 0), ("high", 1), ("low", -1), ("close", 0)):
        frame[column] = close + offset
    found = list(q.check_prices(frame, instruments["CL"], TODAY))
    assert [(f.check, f.period) for f in found] == [("jump", "2026-11-30")]


def test_flat_run_and_weekend(instruments):
    frame = bars()
    frame.loc[frame.index[-6:], "close"] = 80.5
    assert "flat" in {f.check for f in q.check_prices(frame, instruments["CL"], TODAY)}
    frame = bars()
    frame.index = [*frame.index[:-1], pd.Timestamp("2026-11-29")]  # a Sunday
    assert ("weekend", "warning") in checks(q.check_prices(frame, instruments["CL"], TODAY))


def test_missing_day_needs_all_peers_trading():
    a, b, c = bars(), bars(), bars()
    gone = a.index[-5]
    found = list(q.check_calendar({"A": a.drop(gone), "B": b, "C": c}))
    assert [(f.entity, f.period) for f in found] == [("A", gone.strftime("%Y-%m-%d"))]
    holiday = [f.drop(gone) for f in (a, b, c)]
    assert list(q.check_calendar(dict(zip("ABC", holiday, strict=True)))) == []


def test_spot_gap(instruments):
    frame = bars()
    spot = frame.close.copy()
    assert list(q.check_spot(frame, spot, instruments["CL"])) == []
    spot.iloc[-3] *= 1.5
    assert len(list(q.check_spot(frame, spot, instruments["CL"]))) == 1


def weekly(n=20, end="2026-11-20"):
    return pd.Series(100.0, pd.date_range(end=end, periods=n, freq="7D"), name="WCESTUS1")


def test_series_checks(all_series):
    s = all_series["WCESTUS1"]
    ok = weekly()
    assert list(q.check_series(ok, s, TODAY)) == []
    assert checks(q.check_series(ok.iloc[:0], s, TODAY)) == {("no_data", "error")}
    assert checks(q.check_series(ok.drop(ok.index[5]), s, TODAY)) == {("missing_period", "error")}
    assert checks(q.check_series(weekly(end="2026-10-30"), s, TODAY)) == {("stale", "error")}
    negative = ok.copy()
    negative.iloc[3] = -1
    assert checks(q.check_series(negative, s, TODAY)) == {("negative", "error")}


def test_month_gap_is_found(all_series):
    values = pd.Series(1.0, pd.date_range(end="2026-09-30", periods=24, freq="ME"))
    s = all_series["N9133US2"]
    assert list(q.check_series(values, s, TODAY)) == []
    found = list(q.check_series(values.drop(values.index[7]), s, TODAY))
    assert checks(found) == {("missing_period", "error")}


def test_component_cannot_exceed_total():
    small, large = weekly().rename("small"), (weekly() + 1).rename("large")
    assert list(q.check_never_exceeds(small, large)) == []
    assert checks(q.check_never_exceeds(large, small)) == {("component_exceeds_total", "error")}


def test_component_pairs_exist_and_share_units(all_series):
    for small, large in q.NEVER_EXCEEDS:
        assert all_series[small].unit == all_series[large].unit


def test_run_logs_findings_and_summary_counts(conn, catalog):
    findings = q.run(conn, catalog, datetime(2026, 12, 1, tzinfo=UTC))  # empty database
    expected = len(catalog.series) + len(catalog.instruments) + 2   # and two degree-day series
    assert len(findings) == expected
    assert conn.execute("SELECT count(*) FROM quality_findings").fetchone()[0] == expected
    assert q.summarize(findings)["count"].sum() == expected
    assert q.summarize([]).empty


def test_crude_balance_break_is_an_error_only_in_recent_weeks():
    idx = pd.date_range("2024-01-05", periods=120, freq="7D")
    diff = pd.Series(0.4, idx)
    diff.iloc[10] = 300.0    # old break, more than a year back: documented, not an error
    diff.iloc[-3] = -6.0     # recent break
    found = list(q.check_crude_balance(pd.DataFrame({"difference_vs_eia": diff})))
    assert [(f.check, f.severity, f.period) for f in found] == [
        ("balance_break", "error", idx[-3].strftime("%Y-%m-%d"))]


def test_distillate_balance_break_is_an_error_only_in_recent_weeks():
    idx = pd.date_range("2024-01-05", periods=120, freq="7D")
    residual = pd.Series(0.3, idx)
    residual.iloc[10] = -12.0    # old: a year and more back
    residual.iloc[-2] = 5.5      # recent, past the 5 kb/d limit
    residual.iloc[-5] = -4.9     # recent, inside it
    found = list(q.check_distillate_balance(pd.DataFrame({"residual": residual})))
    assert [(f.check, f.severity, f.entity, f.period) for f in found] == [
        ("balance_break", "error", "distillate_balance", idx[-2].strftime("%Y-%m-%d"))]


def test_check_covers_the_distillate_balance_and_east_coast_stocks(conn, catalog):
    idx = pd.date_range("2026-01-02", "2026-11-27", freq="7D")
    for sid, value in {"WDIRPUS2": 5000, "WDIIMUS2": 100, "WDIEXUS2": 1300,
                       "WDIUPUS2": 3800}.items():
        put_series(conn, sid, pd.Series(float(value), idx))
    stocks = pd.Series(117_000.0, idx)
    stocks.iloc[-2] += 7 * 20            # a 20 kb/d build the flows do not explain
    put_series(conn, "WDISTUS1", stocks)
    east = pd.Series(30_000.0, idx)
    east.iloc[-1] = 120_000.0            # more than the US total
    put_series(conn, "WDISTP11", east)
    found = q.collect(conn, catalog, TODAY)
    breaks = {(f.entity, f.period) for f in found if f.check == "balance_break"}
    week = idx[-2].strftime("%Y-%m-%d")
    assert ("distillate_balance", week) in breaks
    assert ("WDISTP11", idx[-1].strftime("%Y-%m-%d")) in {
        (f.entity, f.period) for f in found if f.check == "component_exceeds_total"}


def test_balancing_items_may_be_negative(all_series):
    values = pd.Series([-600.0, 749.0], pd.to_datetime(["2026-11-20", "2026-11-27"]))
    found = q.check_series(values, all_series["WCRAUUS2"], date(2026, 12, 1))
    assert "negative" not in {f.check for f in found}
