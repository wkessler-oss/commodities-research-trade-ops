"""Which futures contract a trade is in, and when a trade settles.

The stored futures prices are front-month continuous series. A simulated trade on a date
is in the contract those prices referred to that day, so its contract and its price agree.
Around each expiry the continuous series switches contracts, so no trade is simulated
from shortly before the last trading day until the switch is complete.
"""

from __future__ import annotations

import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from .. import rolls
from ..config import Instrument

MONTH_CODES = "FGHJKMNQUVXZ"  # exchange month letters, January to December
# Sessions before a last trading day with no new trades: desks roll out before expiry.
NO_TRADE_BEFORE_EXPIRY = 2
T1_FROM = pd.Timestamp("2024-05-28")  # US securities moved from T+2 to T+1


def contract_code(symbol: str, month: pd.Timestamp) -> str:
    return f"{symbol}{MONTH_CODES[month.month - 1]}{month.year % 100:02d}"


def contract_month(code: str, symbol: str) -> pd.Timestamp:
    """The delivery month of a contract code: CLF27 is January 2027."""
    letters = code[len(symbol):]
    return pd.Timestamp(year=2000 + int(letters[1:]),
                        month=MONTH_CODES.index(letters[0]) + 1, day=1)


def front_contract(inst: Instrument, day: pd.Timestamp,
                   sessions: pd.DatetimeIndex) -> tuple[str, pd.Timestamp]:
    """(code, last trading day) of the front contract on `day`: the nearest one whose
    last trading day is `day` or later, which is what the continuous price refers to."""
    rule = rolls.RULES[inst.expiry_rule]
    calendar = rolls.calendar(sessions)
    month = day.to_period("M").to_timestamp()
    for ahead in range(4):  # Brent's front month is two months out
        contract = month + pd.DateOffset(months=ahead)
        expiry = rule(contract, calendar)
        if expiry is not None and expiry >= day:
            return contract_code(inst.symbol, contract), expiry
    raise ValueError(f"no {inst.symbol} contract found after {day.date()}")


def blocked_sessions(inst: Instrument, sessions: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Sessions with no simulated trades: the last days before each expiry, the expiry
    itself, and the sessions after it whose prices are unusable (see rolls.py)."""
    if inst.expiry_rule is None:
        return pd.DatetimeIndex([])
    blocked = set(rolls.roll_sessions(inst.expiry_rule, sessions))
    calendar = rolls.calendar(sessions)
    for expiry in rolls.expiries(inst.expiry_rule, sessions):
        i = calendar.get_loc(expiry)
        blocked |= set(calendar[max(0, i - NO_TRADE_BEFORE_EXPIRY): i + 1])
    return pd.DatetimeIndex(sorted(d for d in blocked if d in sessions))


def settlement_days(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    """US settlement business days: weekdays other than Federal Reserve holidays.

    Securities settle through the Fed and DTC, which close on Columbus Day and Veterans
    Day although the stock market opens. Good Friday is treated as a settlement day.
    """
    days = pd.bdate_range(start, end)
    return days[~days.isin(USFederalHolidayCalendar().holidays(start, end))]


def add_settlement_days(day: pd.Timestamp, n: int) -> pd.Timestamp:
    """The settlement day `n` settlement days after `day`."""
    days = settlement_days(day + pd.Timedelta(days=1), day + pd.Timedelta(days=10 + 2 * n))
    return days[n - 1]


def securities_settle_date(trade_date: pd.Timestamp) -> pd.Timestamp:
    """US equities and ETFs settle T+1 from 28 May 2024, T+2 before."""
    return add_settlement_days(trade_date, 1 if trade_date >= T1_FROM else 2)
