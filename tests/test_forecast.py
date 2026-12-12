"""The gas storage forecast: degree-day ingestion, weekly weather against normal, the
model's timing and fit, and the report. Weather and storage are synthetic here."""

import sqlite3
from datetime import date

import numpy as np
import pandas as pd
import pytest
from conftest import degree_days, put_degree_days, put_series
from openpyxl import load_workbook

from commodity_platform import cli, quality
from commodity_platform.forecast import report
from commodity_platform.forecast import storage as fs
from commodity_platform.ingestion import weather

# --- ingestion ------------------------------------------------------------------------


def cpc_file(kind="HDD", year=2026, days=3, values=None, product=None, weights="Population"):
    dates = pd.date_range(f"{year}-01-01", periods=days, freq="D").strftime("%Y%m%d")
    values = values or [str(10 + i) for i in range(days)]
    product = product or weather.FILES[kind][1]
    lines = [f"Product: {product}", "Regions: CPC::Regions::CensusDivisions",
             f"Weights: {weights}", "Region|" + "|".join(dates),
             "1|" + "|".join("1" for _ in dates), "CONUS|" + "|".join(values)]
    return "\n".join(lines) + "\n"


def test_parse_reads_the_conus_row():
    rows = weather.parse(cpc_file(), "HDD", 2026)
    assert rows == [{"day": "2026-01-01", "value": 10.0}, {"day": "2026-01-02", "value": 11.0},
                    {"day": "2026-01-03", "value": 12.0}]


@pytest.mark.parametrize("text, message", [
    (cpc_file(product="Daily Cooling Degree Days"), "unexpected product"),
    (cpc_file(weights="Area"), "not population-weighted"),
    (cpc_file(year=2025), "outside the year"),
    (cpc_file(values=["10", "-9999", "12"]), "implausible"),
    (cpc_file(values=["10", "11"]), "dates but"),
    (cpc_file().replace("CONUS|", "US|"), "no CONUS row"),
])
def test_parse_refuses_a_file_that_is_not_what_was_asked_for(text, message):
    with pytest.raises(ValueError, match=message):
        weather.parse(text, "HDD", 2026)


def test_load_covers_five_years_before_the_history_start(monkeypatch):
    asked = []

    def fake_fetch(session, kind, year):
        asked.append(year)
        return cpc_file(kind, year)

    monkeypatch.setattr(weather, "fetch", fake_fetch)
    rows = weather.load(None, "CDD", date(2010, 1, 1), date(2026, 12, 12))
    assert asked == list(range(2005, 2027)) and len(rows) == 3 * len(asked)


# --- weekly weather -------------------------------------------------------------------


def test_weeks_run_saturday_to_friday_and_respect_the_publication_lag(conn):
    days = pd.date_range("2026-11-01", "2026-11-30", freq="D")
    put_degree_days(conn, hdd=pd.Series(np.arange(len(days), dtype=float), days),
                    cdd=pd.Series(1.0, days))
    wx = fs.weekly_degree_days(conn, None)
    week = wx.loc["2026-11-27"]                         # Saturday 21 to Friday 27 November
    assert week.days == 7 and week.hdd == sum(range(20, 27)) and week.cdd == 7
    # On Saturday 28 November, degree days are published through Thursday 26th.
    early = fs.weekly_degree_days(conn, date(2026, 11, 28)).loc["2026-11-27"]
    assert early.days == 6 and early.hdd == sum(range(20, 26))


def test_a_partly_published_week_counts_missing_days_at_normal():
    idx = pd.date_range("2015-01-02", "2026-11-27", freq="7D")
    values = pd.Series(70.0, idx)
    days = pd.Series(7, idx)
    values.iloc[-1], days.iloc[-1] = 30.0, 3             # three days known, at 10 a day
    out = fs._with_normal(values, days)
    assert out.normal.iloc[-1] == pytest.approx(70.0)
    assert out.value.iloc[-1] == pytest.approx(30 + 4 / 7 * 70)
    assert out.value.iloc[:-1].eq(70).all()


# --- a synthetic world where weather drives storage -----------------------------------


@pytest.fixture
def world(conn):
    """Storage built from the weather: each heating degree day above normal draws 2 bcf,
    each cooling one 1.5 bcf, on top of a seasonal pattern, plus noise."""
    hdd, cdd = degree_days("2005-01-01", "2026-11-27", seed_value=4)
    put_degree_days(conn, hdd=hdd, cdd=cdd)
    weekly_h = hdd.resample("W-FRI").sum()
    weekly_c = cdd.resample("W-FRI").sum()
    weeks = pd.date_range("2010-01-01", "2026-11-27", freq="W-FRI")
    normal_h = weekly_h.groupby(weekly_h.index.isocalendar().week).transform("mean")
    normal_c = weekly_c.groupby(weekly_c.index.isocalendar().week).transform("mean")
    season = 60 * np.sin(2 * np.pi * (weeks.day_of_year - 100) / 365.25)
    noise = np.random.default_rng(9).normal(0, 3, len(weeks))
    change = (season - 2.0 * (weekly_h - normal_h).reindex(weeks).to_numpy()
              - 1.5 * (weekly_c - normal_c).reindex(weeks).to_numpy() + noise)
    put_series(conn, fs.STORAGE, pd.Series(3000 + np.cumsum(change), weeks))
    return conn


def test_the_model_finds_the_weather_and_beats_the_five_year_average(world, catalog):
    fc = fs.run(world, catalog)
    hdd_coef, cdd_coef = fc.model.coef[1], fc.model.coef[2]
    assert hdd_coef == pytest.approx(-2.0, abs=0.3)
    assert cdd_coef == pytest.approx(-1.5, abs=0.5)
    acc = fs.accuracy(fc.history).set_index(["method", "season"])
    assert acc.loc[("Model", "All weeks"), "mae"] < 0.5 * acc.loc[
        ("Five-year average", "All weeks"), "mae"]
    assert acc.loc[("Five-year average", "All weeks"), "vs_five_year"] == 0
    assert fs.direction(fc.history) > 0.7


def test_history_starts_after_two_years_of_fitting(world, catalog):
    fc = fs.run(world, catalog)
    first = fc.history.index[0]
    usable = fc.frame[fc.frame.published].dropna(subset=["miss", *fs.FEATURES])
    assert (usable.index < first).sum() == fs.MIN_WEEKS
    assert fc.history.error.equals(fc.history.actual - fc.history.forecast)


def test_each_forecast_could_have_been_made_the_wednesday_before(world, catalog):
    fc = fs.run(world, catalog)
    for week in fc.history.index[[0, 40, 200, -1]]:
        wednesday = (week + pd.Timedelta(days=5)).date()
        then = fs.run(world, catalog, as_of=wednesday)
        assert then.next_week["week"] == week.date()
        assert then.next_week["weather_days"] == 7
        assert then.next_week["forecast"] == pytest.approx(fc.history.loc[week, "forecast"])
        assert then.next_week["report_day"] == (week + pd.Timedelta(days=6)).date()


def test_a_later_report_cannot_change_earlier_forecasts(world, catalog):
    before = fs.run(world, catalog).history
    with world:
        world.execute("UPDATE observations SET value = value + 500 WHERE series_id = ? "
                      "AND period_end >= '2026-06-05'", (fs.STORAGE,))
    after = fs.run(world, catalog).history
    cut = pd.Timestamp("2026-06-05")
    pd.testing.assert_frame_equal(before[before.index < cut], after[after.index < cut])


def test_the_next_forecast_splits_into_weather_and_trend(world, catalog):
    fc = fs.run(world, catalog, as_of=date(2026, 11, 29))   # Sunday: 27th's week complete
    n = fc.next_week
    assert n["week"] == date(2026, 11, 27) and n["weather_days"] == 7
    assert n["forecast"] == pytest.approx(n["avg_5y_change"] + n["weather_effect"]
                                          + n["trend_effect"])
    # The Friday the week ends, the 20th's report is out and degree days run to the 25th:
    # five days known, the other two count at normal.
    early = fs.run(world, catalog, as_of=date(2026, 11, 27)).next_week
    assert early["week"] == date(2026, 11, 27) and early["weather_days"] == 5
    # On the Wednesday before, the next report is still the 20th's.
    assert fs.run(world, catalog, as_of=date(2026, 11, 25)).next_week["week"] == date(
        2026, 11, 20)


def test_no_next_forecast_without_its_weather(world, catalog):
    with world:
        world.execute("DELETE FROM degree_days WHERE day > '2026-11-20'")
    fc = fs.run(world, catalog, as_of=date(2026, 11, 30))
    assert fc.next_week is None
    assert report.next_report(fc).value.iloc[0] == "No weather for it yet"


# --- report and command line ----------------------------------------------------------


def test_report_tables(world, catalog):
    fc = fs.run(world, catalog)
    t = report.tables(fc)
    assert list(t) == ["Next report", "Accuracy", "By year", "Model", "Largest misses",
                       "Forecasts"]
    assert len(t["Accuracy"]) == 9
    by_year = t["By year"]
    assert by_year.weeks.sum() == len(fc.history)
    misses = t["Largest misses"]
    assert (misses.error.abs().diff().dropna() <= 0).all()
    assert misses.error.abs().iloc[0] == fc.history.error.abs().max()
    model = t["Model"]
    assert model.t_stat.tolist() == pytest.approx((model.coef / model.stderr).tolist())
    assert t["Forecasts"].week.iloc[0] == fc.history.index[-1].date()


def test_cli_writes_the_workbook(world, tmp_path, monkeypatch, capsys):
    path = tmp_path / "platform.db"
    disk = sqlite3.connect(path)
    world.backup(disk)
    disk.close()
    monkeypatch.setenv("COMMODITY_DB", str(path))
    out = tmp_path / "forecast.xlsx"
    assert cli.main(["forecast", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "Next report" in text and "Accuracy" in text and "Model, latest fit" in text
    book = load_workbook(out)
    assert book.sheetnames == ["Notes", "Next report", "Accuracy", "By year", "Model",
                               "Largest misses", "Forecasts"]


def test_cli_without_weather_says_what_to_run(conn, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("COMMODITY_DB", str(tmp_path / "empty.db"))
    assert cli.main(["forecast"]) == 1
    assert "cplat refresh" in capsys.readouterr().out


# --- data controls --------------------------------------------------------------------


def test_degree_day_checks():
    days = pd.date_range("2026-11-01", "2026-11-28", freq="D")
    values = pd.Series(10.0, days)
    assert list(quality.check_degree_days(values, "CONUS_HDD", date(2026, 11, 30))) == []
    gappy = values.drop(pd.Timestamp("2026-11-15"))
    found = list(quality.check_degree_days(gappy, "CONUS_HDD", date(2026, 11, 30)))
    assert [(f.check, f.period) for f in found] == [("missing_period", "2026-11-15")]
    stale = list(quality.check_degree_days(values, "CONUS_HDD", date(2026, 12, 6)))
    assert [(f.check, f.severity) for f in stale] == [("stale", "error")]
    empty = list(quality.check_degree_days(pd.Series(dtype=float), "CONUS_CDD", date.today()))
    assert [f.check for f in empty] == ["no_data"]


def test_fitting_uses_only_the_five_years_before(world, catalog):
    frame = fs.weeks(world)
    week = pd.Timestamp("2026-06-05")
    train = fs.training(frame, week)
    assert train.index[-1] < week and train.index[0] > week - pd.Timedelta(weeks=260)
    assert len(train) >= 250


def test_a_missing_storage_week_gives_no_change(world, catalog):
    with world:
        world.execute("DELETE FROM observations WHERE series_id = ? AND period_end = "
                      "'2025-03-07'", (fs.STORAGE,))
    frame = fs.weeks(world)
    assert np.isnan(frame.loc["2025-03-14", "change"])
    assert pd.Timestamp("2025-03-14") not in fs.run(world, catalog).history.index


def hand_history():
    week = pd.date_range("2025-01-03", periods=4, freq="W-FRI")
    return pd.DataFrame({
        "actual": [-100.0, -80.0, 50.0, 60.0], "avg_5y_change": [-90.0, -90.0, 40.0, 70.0],
        "forecast": [-95.0, -95.0, 45.0, 55.0]}, index=pd.Index(week, name="week")).assign(
        forecast_miss=lambda h: h.forecast - h.avg_5y_change,
        actual_miss=lambda h: h.actual - h.avg_5y_change,
        miss_lag=[0.0, -10.0, 10.0, 10.0],
        error=lambda h: h.actual - h.forecast,
        naive_error=lambda h: h.actual - h.avg_5y_change,
        persistence_error=lambda h: h.actual - (h.avg_5y_change + h.miss_lag))


def test_accuracy_and_direction_by_hand():
    h = hand_history()
    acc = fs.accuracy(h).set_index(["method", "season"])
    assert acc.loc[("Model", "All weeks"), "mae"] == pytest.approx((5 + 15 + 5 + 5) / 4)
    assert acc.loc[("Five-year average", "All weeks"), "mae"] == pytest.approx(
        (10 + 10 + 10 + 10) / 4)
    assert acc.loc[("Last week's miss again", "All weeks"), "mae"] == pytest.approx(
        (10 + 20 + 0 + 20) / 4)
    assert acc.loc[("Model", "All weeks"), "vs_five_year"] == pytest.approx(1 - 7.5 / 10)
    assert acc.loc[("Model", "Withdrawal (Nov-Mar)"), "weeks"] == 4
    # Misses: forecast -5, -5, +5, -15 against actual -10, +10, +10, -10.
    assert fs.direction(h) == pytest.approx(3 / 4)
