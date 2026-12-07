"""Historical-simulation value at risk, and a backtest of it.

Each day the desk's market value per instrument is revalued under each of the last 250
daily returns of real prices. VaR is the loss exceeded on 1% of those days; expected
shortfall is the average loss beyond the worst 2.5%. Futures returns that span a contract
roll are left out (see prices.py), so they count as no move.

The backtest compares each day's VaR with the next day's P&L on the positions held
overnight. At 99%, about one day in a hundred should lose more. The Kupiec test asks
whether the number of such days is consistent with that.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

WINDOW = 250
VAR_LEVEL = 0.99
ES_LEVEL = 0.975


def scenarios(exposure: pd.Series, returns: pd.DataFrame, day: pd.Timestamp,
              window: int = WINDOW) -> pd.Series:
    """P&L of today's exposures under each of the last `window` days' returns."""
    history = returns.loc[:day].tail(window).reindex(columns=exposure.index).fillna(0.0)
    return history @ exposure


def var_es(pnl: pd.Series, var_level: float = VAR_LEVEL,
           es_level: float = ES_LEVEL) -> tuple[float, float]:
    """(VaR, ES) as positive losses."""
    if pnl.empty:
        return 0.0, 0.0
    var = -float(np.quantile(pnl, 1 - var_level))
    cut = np.quantile(pnl, 1 - es_level)
    return var, -float(pnl[pnl <= cut].mean())


def kupiec(exceptions: int, days: int, p: float = 1 - VAR_LEVEL) -> float:
    """p-value of Kupiec's proportion-of-failures test: low means the VaR model's
    exception count is unlikely at its stated level."""
    if days == 0:
        return np.nan
    x, n = exceptions, days
    observed = x / n
    log_null = (n - x) * math.log(1 - p) + x * math.log(p)
    log_alt = ((n - x) * math.log(1 - observed) if x < n else 0.0) + \
        (x * math.log(observed) if x > 0 else 0.0)
    stat = max(0.0, -2 * (log_null - log_alt))
    return math.erfc(math.sqrt(stat / 2))   # chi-square, one degree of freedom
