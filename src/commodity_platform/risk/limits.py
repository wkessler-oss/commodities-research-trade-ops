"""Risk limits, read from config/limits.toml."""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

from ..config import ROOT

LIMITS_PATH = ROOT / "config" / "limits.toml"


@dataclass(frozen=True)
class Limits:
    warn_at: float
    max_order_notional: float
    price_collar: float
    adv_warn: float
    var_99: float
    gross: float
    daily_loss: float
    concentration: float
    concentration_min_gross: float
    max_order: dict[str, float]
    net_position: dict[str, float]

    def as_dict(self) -> dict:
        return asdict(self)


def load(path: Path = LIMITS_PATH) -> Limits:
    raw = tomllib.loads(path.read_text())
    order, desk, inst = raw["order"], raw["desk"], raw["instrument"]
    limits = Limits(
        warn_at=float(raw["warn_at"]),
        max_order_notional=float(order["max_notional_usd"]),
        price_collar=float(order["price_collar"]),
        adv_warn=float(order["adv_warn"]),
        var_99=float(desk["var_99_usd"]),
        gross=float(desk["gross_usd"]),
        daily_loss=float(desk["daily_loss_usd"]),
        concentration=float(desk["concentration"]),
        concentration_min_gross=float(desk["concentration_min_gross_usd"]),
        max_order={s: float(v["max_order"]) for s, v in inst.items()},
        net_position={s: float(v["net_position"]) for s, v in inst.items()},
    )
    if not 0 < limits.warn_at < 1:
        raise ValueError("warn_at must be between 0 and 1")
    return limits
