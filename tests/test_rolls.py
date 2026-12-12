import pandas as pd
import pytest

from commodity_platform import rolls

# US exchange holidays in the test windows.
HOLIDAYS = ["2016-01-01", "2016-01-18", "2020-04-10", "2026-11-26", "2026-12-25"]


def sessions(start, end):
    days = pd.bdate_range(start, end)
    return days[~days.isin(pd.to_datetime(HOLIDAYS))]


def ts(day):
    return pd.Timestamp(day)


# Expected dates are the exchanges' published last trading days.
@pytest.mark.parametrize(
    "rule, contract, expected",
    [
        ("wti", "2026-12-01", "2026-11-20"),      # 25th is a business day: 3 before
        ("wti", "2020-05-01", "2020-04-21"),      # 25th a Saturday: 4 before (the -$37 contract)
        ("wti", "2027-01-01", "2026-12-21"),      # 25th a holiday: 4 before
        ("henry_hub", "2026-12-01", "2026-11-25"),  # third-last session, Thanksgiving skipped
        ("henry_hub", "2026-11-01", "2026-10-28"),
        ("brent", "2027-01-01", "2026-11-30"),    # last session two months before
        ("brent", "2026-12-01", "2026-10-30"),
        ("brent", "2016-03-01", "2016-01-29"),    # first contract under the new rule
        ("brent", "2016-02-01", "2016-01-14"),    # old rule; 15 days before is a Sunday
        ("ulsd", "2027-01-01", "2026-12-31"),     # last session of the month before
        ("ulsd", "2026-12-01", "2026-11-30"),
        ("ulsd", "2016-02-01", "2016-01-29"),
    ],
)
def test_last_trading_day(rule, contract, expected):
    days = sessions("2015-11-01", "2027-01-31")
    assert rolls.RULES[rule](ts(contract), days) == ts(expected)


def test_old_brent_rule_on_a_business_day():
    # 15 days before 1 Dec 2015 is Mon 16 Nov, a business day: expiry is the day before.
    days = sessions("2015-10-01", "2015-12-31")
    assert rolls.brent(ts("2015-12-01"), days) == ts("2015-11-13")


def test_rules_need_the_calendar_to_cover_the_date():
    days = sessions("2026-10-01", "2026-11-24")
    assert rolls.wti(ts("2027-01-01"), days) is None       # 25 Dec not covered
    assert rolls.henry_hub(ts("2026-12-01"), days) is None  # November not complete
    assert rolls.brent(ts("2027-01-01"), days) is None
    assert rolls.ulsd(ts("2026-12-01"), days) is None       # November not complete


def test_a_roll_is_caught_before_the_date_its_rule_refers_to():
    # Data ends 24 Nov: WTI rolled on 23 Nov, before the 25th that the rule refers to.
    days = sessions("2026-11-02", "2026-11-24")
    assert ts("2026-11-23") in rolls.roll_sessions("wti", days)


def test_calendar_extension_skips_weekends_and_federal_holidays():
    future = rolls.calendar(sessions("2026-11-02", "2026-11-24"))
    added = future[future > ts("2026-11-24")]
    assert ts("2026-11-26") not in added and ts("2026-12-25") not in added
    assert ts("2026-11-25") in added and (added.day_of_week < 5).all()
    assert rolls.expiries("wti", sessions("2026-11-02", "2026-11-24"))[-1] == ts("2026-11-20")


def test_roll_sessions_are_the_first_after_each_expiry():
    days = sessions("2026-09-01", "2026-12-02")
    assert list(rolls.roll_sessions("wti", days)) == [
        ts("2026-09-23"), ts("2026-10-21"), ts("2026-11-23")]
    assert list(rolls.roll_sessions("henry_hub", days)) == [
        ts("2026-09-29"), ts("2026-10-29"), ts("2026-11-27")]


def test_brent_drops_two_sessions_per_roll():
    days = sessions("2026-09-15", "2026-12-02")
    assert list(rolls.roll_sessions("brent", days)) == [
        ts("2026-10-01"), ts("2026-10-02"), ts("2026-11-02"), ts("2026-11-03"),
        ts("2026-12-01"), ts("2026-12-02")]


def test_one_roll_per_month_over_long_history():
    days = sessions("2010-01-01", "2026-11-30")
    for rule in rolls.RULES:
        expiries = rolls.expiries(rule, days)
        assert expiries.is_unique and expiries.is_monotonic_increasing
        per_month = expiries.to_period("M").value_counts()
        # Brent has two expiries in January 2016, when the rule changed.
        assert per_month.max() <= 2 and (per_month == 2).sum() <= (rule == "brent")


def test_empty_sessions():
    assert rolls.roll_sessions("wti", pd.DatetimeIndex([])).empty
