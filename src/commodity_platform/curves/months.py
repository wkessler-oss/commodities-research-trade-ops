"""Which contract months make up a futures curve, and when each stops trading.

A contract is named by its delivery month: CLF27 is WTI for delivery in January 2027.
Its last trading day comes from the exchange's rule in rolls.py. On any session the front
contract is the nearest one whose last trading day is that session or later, which is
the contract the stored continuous price refers to (trading/contracts.py).
"""

from __future__ import annotations

from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from .. import rolls
from ..config import Instrument
from ..trading.contracts import MONTH_CODES, contract_code

# The source drops a contract once it expires. The last trading day is computed on a
# calendar of weekdays less US federal holidays, which can put it a session late around
# an exchange-only holiday such as Good Friday. So a contract is not requested on the
# session its computed last day falls on; its settlement that day is the front month's.
SKIP_SESSIONS = 1
LOOKAHEAD = 4           # Brent's front contract is two months out


def code(month: pd.Timestamp) -> str:
    """The month letter and two-digit year, e.g. F27."""
    return f"{MONTH_CODES[month.month - 1]}{month.year % 100:02d}"


def contract_instrument(inst: Instrument, month: pd.Timestamp) -> Instrument:
    """One contract month of a future, described as the price source expects."""
    return replace(inst, symbol=contract_code(inst.symbol, month),
                   source_symbol=inst.contract_symbol.format(code=code(month)),
                   name=f"{inst.name.split(',')[0]}, {month:%b %Y}")


def approximate_sessions(today: date, days: int = 200) -> pd.DatetimeIndex:
    """Weekdays other than US federal holidays, up to `today`."""
    end = pd.Timestamp(today)
    start = end - pd.Timedelta(days=days)
    days_ = pd.bdate_range(start, end)
    return days_[~days_.isin(USFederalHolidayCalendar().holidays(start, end))]


def expiries(inst: Instrument, sessions: pd.DatetimeIndex) -> pd.Series:
    """Last trading day of every contract month from the first session's month to a few
    months past the last, where the calendar covers it."""
    calendar = rolls.calendar(sessions)
    rule = rolls.RULES[inst.expiry_rule]
    first = sessions[0].to_period("M").to_timestamp()
    months = pd.date_range(first, sessions[-1] + pd.DateOffset(months=LOOKAHEAD), freq="MS")
    found = {m: rule(m, calendar) for m in months}
    return pd.Series({m: d for m, d in found.items() if d is not None}, dtype="datetime64[ns]")


def fronts(inst: Instrument, sessions: pd.DatetimeIndex) -> pd.Series:
    """The front contract month on each session."""
    if sessions.empty:
        return pd.Series(index=sessions, dtype="datetime64[ns]")
    table = expiries(inst, sessions)
    if not table.is_monotonic_increasing:
        raise ValueError(f"{inst.symbol}: last trading days out of order")
    at = np.searchsorted(table.to_numpy(), sessions.to_numpy(), side="left")
    if (at >= len(table)).any():
        raise ValueError(f"{inst.symbol}: no contract found after {sessions[-1].date()}")
    return pd.Series(table.index[at], index=sessions, name="front")


def listed(inst: Instrument, today: date, n: int) -> list[pd.Timestamp]:
    """The `n` contract months to request on `today`, nearest first: the first whose
    last trading day is more than `SKIP_SESSIONS` sessions away, and those after it."""
    sessions = approximate_sessions(today)
    calendar = rolls.calendar(sessions)
    position = calendar.searchsorted(pd.Timestamp(today))
    cutoff = calendar[position + SKIP_SESSIONS]
    table = expiries(inst, sessions)
    first = table.index[table.to_numpy() >= cutoff.to_datetime64()][0]
    return list(pd.date_range(first, periods=n, freq="MS"))
