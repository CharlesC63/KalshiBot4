"""P&L simulation using calibrated forecasts and Kalshi orderbook snapshots.

Takes a calibrated Gaussian distribution (μ, σ) + an orderbook snapshot for
a temperature strike and computes:
1. Model's P(T > strike) using the Gaussian CDF.
2. Kelly fraction (fractional Kelly for risk management).
3. Synthesised fill at mid ± slippage haircut.
4. Realised P&L when the outcome is known.

``prob_above`` semantics follow Agent 2 (KB4 v1) conventions:
    P_above = 1 - Φ((strike - μ) / σ)

Isolation note: ``prob_above`` is **re-implemented locally** (one line
using scipy.stats.norm.cdf) to avoid importing production Agent 2 code.

References
----------
Kelly (1956) "A New Interpretation of Information Rate." Bell System
    Technical Journal 35, 917–926.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from loguru import logger
from scipy.stats import norm

from scripts.backtest.data_model import OrderbookSnapshot

EPSILON = 0.01
DEFAULT_SLIPPAGE_HAIRCUT = 0.20  # 20% of half-spread


@dataclass
class FillRecord:
    """One synthesised fill in the P&L simulation.

    Attributes:
        ticker: Kalshi market ticker.
        date: ISO date string.
        side: "yes" or "no".
        fill_price_cents: Synthesised fill price in cents.
        contracts: Number of contracts.
        edge_pct: Model edge = |P_model - P_market|.
        kelly_fraction: Raw Kelly fraction before fractional scaling.
        pnl_cents: Realised P&L at settlement (None if not yet settled).
    """

    ticker: str
    date: str
    side: str
    fill_price_cents: float
    contracts: float
    edge_pct: float
    kelly_fraction: float
    pnl_cents: float | None = None


@dataclass
class SimPnLResult:
    """Aggregate P&L simulation result for a single backtest row.

    Attributes:
        fills: List of synthesised fills.
        total_pnl_cents: Net P&L across all fills.
        win: Whether the outcome matched the traded direction.
    """

    fills: list[FillRecord] = field(default_factory=list)
    total_pnl_cents: float = 0.0
    win: bool = False


def _prob_above(mu: float, sigma: float, threshold: float) -> float:
    """P(T > threshold) for a Gaussian forecast.  Local re-implementation."""
    sigma = max(sigma, float(np.sqrt(EPSILON)))
    return float(1.0 - norm.cdf(threshold, loc=mu, scale=sigma))


def kelly_fraction(
    prob_model: float,
    prob_market: float,
    payout_ratio: float = 1.0,
) -> float:
    """Compute the full Kelly fraction for a binary bet.

    For a Kalshi YES contract at price p_market (in [0,1]):
    - If we trade YES: edge = p_model - p_market; payout = (1 - p_market) / p_market
    - Kelly f = edge / payout_ratio  (simplified symmetric case)

    Args:
        prob_model: Our probability estimate.
        prob_market: Implied probability from market mid-price.
        payout_ratio: (1 - p_market) / p_market (net odds).

    Returns:
        Kelly fraction in [-1, 1] (negative = trade NO).
    """
    edge = prob_model - prob_market
    if payout_ratio <= 0:
        return 0.0
    return float(np.clip(edge / payout_ratio, -1.0, 1.0))


def synthesise_fill(
    snapshot: OrderbookSnapshot,
    side: str,
    slippage_haircut: float = DEFAULT_SLIPPAGE_HAIRCUT,
) -> float:
    """Compute a synthesised fill price with slippage haircut.

    Args:
        snapshot: Orderbook snapshot.
        side: "yes" or "no".
        slippage_haircut: Fraction of half-spread to add as market impact.

    Returns:
        Fill price in cents.
    """
    if side == "yes":
        bid = float(snapshot.yes_bid)
        ask = float(snapshot.yes_ask)
    else:
        bid = float(snapshot.no_bid)
        ask = float(snapshot.no_ask)

    mid = 0.5 * (bid + ask)
    half_spread = 0.5 * max(0.0, ask - bid)
    # We cross the spread to fill; slippage is an additional haircut.
    return mid + half_spread * (1.0 + slippage_haircut)


def simulate_pnl(
    mu_cal: float,
    sigma_cal: float,
    observation: float,
    snapshots: list[OrderbookSnapshot],
    strike: float,
    bankroll_cents: float = 10_000_00,  # $10 000 in cents
    kelly_scale: float = 0.25,          # fractional Kelly (quarter-Kelly)
    slippage_haircut: float = DEFAULT_SLIPPAGE_HAIRCUT,
    min_edge_pct: float = 0.03,        # minimum 3% edge to trade
    max_contracts: int = 100,
) -> SimPnLResult:
    """Simulate one trading decision on a single forecast / orderbook pair.

    Args:
        mu_cal: Calibrated mean in °F.
        sigma_cal: Calibrated std in °F.
        observation: Realised temperature in °F.
        snapshots: Kalshi orderbook snapshots for this (station, date, strike).
        strike: Temperature strike in °F.
        bankroll_cents: Total bankroll in cents (for Kelly sizing).
        kelly_scale: Fractional Kelly multiplier (0.25 = quarter-Kelly).
        slippage_haircut: Fraction of half-spread added as market impact.
        min_edge_pct: Minimum absolute edge to place a trade.
        max_contracts: Maximum contracts per trade.

    Returns:
        :class:`SimPnLResult`.
    """
    result = SimPnLResult()

    if not snapshots:
        logger.debug("simulate_pnl: no orderbook snapshots; skipping.")
        return result

    p_model = _prob_above(mu_cal, sigma_cal, strike)
    outcome_yes = float(observation) >= strike  # YES settles at 100 if true

    for snap in snapshots:
        mid_cents = float(snap.mid)
        p_market = mid_cents / 100.0  # convert cents to probability

        # Determine payout ratio for YES trade.
        payout_yes = (100.0 - mid_cents) / mid_cents if mid_cents > 0 else 0.0
        kf = kelly_fraction(p_model, p_market, max(payout_yes, 1e-6))

        edge_pct = abs(p_model - p_market)
        if edge_pct < min_edge_pct:
            logger.debug(
                "simulate_pnl: edge {:.2%} < min {:.2%}; skip.", edge_pct, min_edge_pct
            )
            continue

        # Determine side and contracts.
        if kf > 0:
            side = "yes"
        else:
            side = "no"
            kf = -kf  # use magnitude

        kf_scaled = kf * kelly_scale
        # Size = bankroll × fractional Kelly / (fill_price / 100)
        fill_price = synthesise_fill(snap, side, slippage_haircut)
        if fill_price <= 0:
            continue

        risk_per_contract = fill_price  # cents at risk per contract
        n_contracts = int(
            min(max_contracts, bankroll_cents * kf_scaled / max(risk_per_contract, 1.0))
        )
        if n_contracts < 1:
            continue

        # Compute realised P&L.
        if side == "yes":
            pnl = n_contracts * (100.0 - fill_price) if outcome_yes else -n_contracts * fill_price
        else:
            pnl = n_contracts * (100.0 - fill_price) if not outcome_yes else -n_contracts * fill_price

        fill = FillRecord(
            ticker=snap.ticker,
            date="",
            side=side,
            fill_price_cents=fill_price,
            contracts=n_contracts,
            edge_pct=edge_pct,
            kelly_fraction=kf_scaled,
            pnl_cents=pnl,
        )
        result.fills.append(fill)
        result.total_pnl_cents += pnl

    result.win = result.total_pnl_cents > 0
    return result
