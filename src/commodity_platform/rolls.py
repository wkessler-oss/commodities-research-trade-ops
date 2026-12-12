"""Last trading days of the futures behind each front-month continuous series.

The source's continuous series holds a contract through its last trading day and
switches to the next contract at the following session. The return into that session
compares two different contracts, so nobody could have earned it. Analytics drop it.

Business days are the instrument's own trading sessions, so exchange holidays need no
table. A session missing from the data shifts the result; the `missing_day` quality check
flags those. Past the last stored session, weekdays other than US federal holidays are
assumed to be sessions, because a contract can roll before the date its rule refers to.
"""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

Rule = Callable[[pd.Timestamp, pd.DatetimeIndex], pd.Timestamp | None]

# ICE moved Brent expiry earlier, starting with the March 2016 contract.
BRENT_NEW_RULE_FROM = pd.Timestamp("2016-03-01")


def calendar(sessions: pd.DatetimeIndex, days_ahead: int = 120) -> pd.DatetimeIndex:
    """Stored sessions, extended past the data with expected future sessions."""
    if sessions.empty:
        return sessions
    start, end = sessions[-1] + pd.Timedelta(days=1), sessions[-1] + pd.Timedelta(days=days_ahead)
    future = pd.bdate_range(start, end)
    future = future[~future.isin(USFederalHolidayCalendar().holidays(start, end))]
    return sessions.append(future)


def _before(sessions: pd.DatetimeIndex, day: pd.Timestamp, n: int) -> pd.Timestamp | None:
    """The nth session strictly before `day`, if the calendar covers `day`."""
    if sessions.empty or day > sessions[-1]:
        return None
    earlier = sessions[sessions < day]
    return earlier[-n] if len(earlier) >= n else None


def _month_sessions(sessions: pd.DatetimeIndex, month: pd.Timestamp) -> pd.DatetimeIndex | None:
    """Sessions in a calendar month, once a later session proves the month is complete."""
    end = month + pd.offsets.MonthEnd(0)
    if sessions.empty or sessions[-1] <= end:
        return None
    return sessions[(sessions >= month) & (sessions <= end)]


def wti(contract: pd.Timestamp, sessions: pd.DatetimeIndex) -> pd.Timestamp | None:
    """NYMEX WTI: 3 business days before the 25th of the prior month, or 4 if the
    25th is not a business day."""
    anchor = contract - pd.DateOffset(months=1) + pd.DateOffset(days=24)
    return _before(sessions, anchor, 3 if anchor in sessions else 4)


def henry_hub(contract: pd.Timestamp, sessions: pd.DatetimeIndex) -> pd.Timestamp | None:
    """NYMEX Henry Hub: the third-last business day of the prior month."""
    month = _month_sessions(sessions, contract - pd.DateOffset(months=1))
    return month[-3] if month is not None and len(month) >= 3 else None


def brent(contract: pd.Timestamp, sessions: pd.DatetimeIndex) -> pd.Timestamp | None:
    """ICE Brent. From the March 2016 contract: the last business day of the second
    month before delivery. Earlier: the business day before the 15th day before the
    delivery month, or two business days before it if that day is not a business day."""
    if contract >= BRENT_NEW_RULE_FROM:
        month = _month_sessions(sessions, contract - pd.DateOffset(months=2))
        return month[-1] if month is not None and len(month) else None
    anchor = contract - pd.DateOffset(days=15)
    return _before(sessions, anchor, 1 if anchor in sessions else 2)


def ulsd(contract: pd.Timestamp, sessions: pd.DatetimeIndex) -> pd.Timestamp | None:
    """NYMEX NY Harbor ULSD: the last business day of the month before delivery."""
    month = _month_sessions(sessions, contract - pd.DateOffset(months=1))
    return month[-1] if month is not None and len(month) else None


RULES: dict[str, Rule] = {"wti": wti, "henry_hub": henry_hub, "brent": brent, "ulsd": ulsd}

# Sessions after each expiry whose returns are unusable. Checked against the stored
# data: WTI and Henry Hub volume jumps on the first session after expiry in every year.
# The Brent series repeats the expired contract's price for one extra session in
# 2013-2018 (median move 0.03-0.15x normal) and switches the session after; from 2019
# it switches on the first session. Dropping two Brent sessions covers both. ULSD
# switches on the first session too: its median move there is 1.3x normal in 2010-2026,
# with no stale repeated prices around expiry.
UNUSABLE_SESSIONS = {"wti": 1, "henry_hub": 1, "brent": 2, "ulsd": 1}


def expiries(rule: str, sessions: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last trading day of every contract expiring within the stored sessions."""
    if sessions.empty:
        return pd.DatetimeIndex([])
    fn, days = RULES[rule], calendar(sessions)
    first = sessions[0].to_period("M").to_timestamp()
    months = pd.date_range(first, sessions[-1] + pd.DateOffset(months=3), freq="MS")
    found = {fn(m, days) for m in months}
    found.discard(None)
    return pd.DatetimeIndex(sorted(d for d in found if sessions[0] <= d <= sessions[-1]))


def roll_sessions(rule: str, sessions: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Sessions after each expiry whose return spans two contracts or a stale price."""
    sessions = pd.DatetimeIndex(sessions).sort_values()
    first = sessions.searchsorted(expiries(rule, sessions), side="right")
    positions = {p + k for p in first for k in range(UNUSABLE_SESSIONS[rule])}
    return sessions[sorted(p for p in positions if p < len(sessions))]
