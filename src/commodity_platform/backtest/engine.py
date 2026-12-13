"""Daily returns of a strategy that trades one future on weekly decisions.

Timing: a decision made at the close of session d sets the position held from that
close, so it earns session d+1's return onward. Nothing decided at d uses data from
after d (see signals.py).

Sizing: the signal (+1, 0 or -1) is scaled to a 10% annual volatility target with the
future's realized volatility over the 63 sessions to d, at most 3 times capital. Sizes
change only at decisions.

Returns: the front-month return excluding roll sessions (prices.daily_returns). Like
the simulated desk (trading/contracts.py), a position leaves each contract at the close
three sessions before its last trading day: expiring contracts can squeeze (the February
2022 gas contract rose 46% on its last day), and nobody holding a futures position for
its price exposure keeps it into delivery. A position earns nothing on those last
sessions and on the roll session after them, as if the next contract had not moved:
contract 2's prices are stored for only part of the history (curves/curve.py). The
report's Roll gap table measures what holding contract 2 there would have added, on
the sessions where its price is known.

Costs: each unit of turnover pays one tick of slippage on that day's price plus a fee of
0.5 bp, at most 10 bp (one tick is a large share of the price only when crude traded
near zero in 2020). The roll, at the close three sessions before expiry, pays for
selling one contract and buying the next.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import prices, rolls
from ..config import Instrument
from ..trading import contracts


@dataclass(frozen=True)
class Rules:
    vol_target: float = 0.10
    vol_window: int = 63
    max_leverage: float = 3.0
    fee: float = 0.5e-4
    max_cost: float = 10e-4


RULES = Rules()


def cost_rate(close: pd.Series, inst: Instrument, rules: Rules = RULES) -> pd.Series:
    """Cost of trading one unit of notional: a tick of slippage plus the fee."""
    slip = inst.tick / close.abs().where(close.abs() > 0)
    return (slip + rules.fee).clip(upper=rules.max_cost).fillna(rules.max_cost)


def tradable(returns: pd.Series, inst: Instrument) -> pd.Series:
    """Returns a held position earns: none in each contract's last sessions or across the
    switch to the next (the simulated desk's blocked sessions)."""
    blocked = contracts.blocked_sessions(inst, returns.index)
    return returns.mask(returns.index.isin(blocked))


def roll_days(inst: Instrument, sessions: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The close at which a position moves to the next contract: the session before the
    blocked window of each expiry."""
    at = sessions.get_indexer(rolls.expiries(inst.expiry_rule, sessions))
    at = at - contracts.NO_TRADE_BEFORE_EXPIRY - 1
    return sessions[at[at >= 0]]


def simulate(decisions: pd.Series, returns: pd.Series, close: pd.Series, inst: Instrument,
             rules: Rules = RULES, delay: int = 0, cost_scale: float = 1.0) -> pd.DataFrame:
    """Daily positions, returns and costs.

    decisions: the signal (+1, 0, -1) at the sessions it was decided, all of which are in
    `returns`' index. delay: act that many sessions later than decided, to test how much
    the result depends on timing. cost_scale: multiply every cost, to test sensitivity.
    """
    sessions = returns.index
    at = sessions.get_indexer(decisions.index)
    if (at < 0).any():
        raise ValueError("decisions must fall on the future's sessions")
    at = at + delay
    keep = at < len(sessions)
    acted = pd.Series(decisions.to_numpy()[keep], index=sessions[at[keep]])
    acted = acted[~acted.index.duplicated(keep="last")]

    # Size on the whole return history, expiry days included: the more cautious size.
    vol = prices.realized_vol(returns, rules.vol_window)
    scale = (rules.vol_target / vol).clip(upper=rules.max_leverage)
    target = (acted * scale.reindex(acted.index)).fillna(0.0)
    position = target.reindex(sessions).ffill().fillna(0.0)

    earned = tradable(returns, inst)
    held = position.shift(1).fillna(0.0)
    gross = held * earned.fillna(0.0)
    turnover = (position - held).abs()
    roll = (2 * position.abs()).where(sessions.isin(roll_days(inst, sessions)), 0.0)
    cost = (turnover + roll) * cost_rate(close.reindex(sessions), inst, rules) * cost_scale
    out = pd.DataFrame({"signal": acted.reindex(sessions).ffill().fillna(0.0),
                        "position": position, "return": earned, "gross": gross,
                        "turnover": turnover, "roll": roll, "cost": cost})
    out["net"] = out.gross - out.cost
    return out


def long_only(returns: pd.Series, close: pd.Series, inst: Instrument, start: pd.Timestamp,
              rules: Rules = RULES) -> pd.DataFrame:
    """The benchmark: always long, sized and costed the same way, re-sized weekly."""
    sessions = returns.index[returns.index >= start]
    weekly = sessions.to_series().groupby(sessions.to_period("W-FRI")).max()
    return simulate(pd.Series(1.0, index=pd.DatetimeIndex(weekly.to_numpy())), returns,
                    close, inst, rules)


TRADING_DAYS = prices.TRADING_DAYS


def stats(net: pd.Series, position: pd.Series | None = None,
          turnover: pd.Series | None = None, cost: pd.Series | None = None) -> dict:
    """Performance of a daily net-return series."""
    net = net.dropna()
    if len(net) < 2:
        return {}
    years = len(net) / TRADING_DAYS
    mean, sd = net.mean() * TRADING_DAYS, net.std() * np.sqrt(TRADING_DAYS)
    equity = (1 + net).cumprod()
    weekly = (1 + net).groupby(net.index.to_period("W-FRI")).prod() - 1
    out = {
        "start": net.index[0].date(), "end": net.index[-1].date(), "years": years,
        "ann_return": mean, "ann_vol": sd, "sharpe": mean / sd if sd > 0 else np.nan,
        "max_drawdown": float((equity / equity.cummax() - 1).min()),
        "hit_rate": float((weekly[weekly != 0] > 0).mean()),
    }
    out["t_stat"] = out["sharpe"] * np.sqrt(years)
    if position is not None:
        pos = position.reindex(net.index)
        out["time_long"] = float((pos > 0).mean())
        out["time_short"] = float((pos < 0).mean())
    if turnover is not None:
        out["turnover"] = float(turnover.reindex(net.index).sum() / years)
    if cost is not None:
        out["cost_drag"] = float(cost.reindex(net.index).sum() / years)
    return out
