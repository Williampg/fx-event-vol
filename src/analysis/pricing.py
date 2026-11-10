"""Garman-Kohlhagen pricing and implied volatility for FX options."""
from __future__ import annotations

import math

from scipy.optimize import brentq
from scipy.stats import norm


def gk_price(spot: float, strike: float, t: float, r_quote: float, r_base: float,
             vol: float, is_call: bool) -> float:
    """Value in quote currency per 1 unit of base notional. t is in years."""
    sd = vol * math.sqrt(t)
    d1 = (math.log(spot / strike) + (r_quote - r_base) * t) / sd + 0.5 * sd
    d2 = d1 - sd
    if is_call:
        return spot * math.exp(-r_base * t) * norm.cdf(d1) - strike * math.exp(-r_quote * t) * norm.cdf(d2)
    return strike * math.exp(-r_quote * t) * norm.cdf(-d2) - spot * math.exp(-r_base * t) * norm.cdf(-d1)


def implied_vol(price: float, spot: float, strike: float, t: float, r_quote: float,
                r_base: float, is_call: bool) -> float:
    """Returns NaN when no volatility between 0.1% and 200% matches the price."""
    def gap(vol: float) -> float:
        """Difference between the model price at this vol and the traded price. The solver drives it to zero."""
        return gk_price(spot, strike, t, r_quote, r_base, vol, is_call) - price
    try:
        return brentq(gap, 0.001, 2.0, xtol=1e-6)
    except ValueError:
        return float("nan")
