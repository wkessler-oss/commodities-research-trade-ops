"""Pre-trade checks on one order, before it is sent.

Hard checks need only the order and its reference price (the last price when it
arrived), so the simulator runs them at order entry and rejects an order that fails.
Soft checks also need the desk's position and the instrument's average daily volume;
they warn and never block.

Each failed check is returned as a dict: check, value, limit, action, detail.
"""

from __future__ import annotations

from .limits import Limits

SLACK = 1e-9      # so a price exactly at the collar is not rejected by rounding


def hard_checks(symbol: str, quantity: float, limit_price: float | None, reference: float,
                multiplier: float, limits: Limits) -> list[dict]:
    """Checks that reject the order: size, value, and a limit price far from the market."""
    out = []
    max_qty = limits.max_order.get(symbol)
    if max_qty is not None and quantity > max_qty:
        out.append({"check": "ORDER_SIZE", "value": quantity, "limit": max_qty,
                    "action": "REJECT",
                    "detail": f"{quantity:,.0f} over the {max_qty:,.0f} order limit"})
    notional = quantity * reference * multiplier
    if notional > limits.max_order_notional:
        out.append({"check": "ORDER_NOTIONAL", "value": notional,
                    "limit": limits.max_order_notional, "action": "REJECT",
                    "detail": f"${notional:,.0f} over the ${limits.max_order_notional:,.0f} "
                              "order limit"})
    if limit_price is not None:
        away = abs(limit_price / reference - 1)
        if away > limits.price_collar + SLACK:
            out.append({"check": "PRICE_COLLAR", "value": away, "limit": limits.price_collar,
                        "action": "REJECT",
                        "detail": f"limit {limit_price:g} is {away:.1%} from the last "
                                  f"price {reference:g}"})
    return out


def soft_checks(symbol: str, signed_quantity: float, desk_position: float, adv: float,
                limits: Limits) -> list[dict]:
    """Checks that warn: order size against volume, and the desk's position after it."""
    out = []
    quantity = abs(signed_quantity)
    if adv and adv > 0 and quantity / adv > limits.adv_warn:
        share = quantity / adv
        out.append({"check": "ADV_SHARE", "value": share, "limit": limits.adv_warn,
                    "action": "WARN",
                    "detail": f"order is {share:.2%} of 20-day average daily volume"})
    limit = limits.net_position.get(symbol)
    after = desk_position + signed_quantity
    if limit and abs(after) > abs(desk_position) and abs(after) >= limits.warn_at * limit:
        out.append({"check": "NET_POSITION", "value": abs(after), "limit": limit,
                    "action": "BREACH" if abs(after) > limit else "WARN",
                    "detail": f"desk net {after:+,.0f} after the order, against "
                              f"{limit:,.0f}"})
    return out
