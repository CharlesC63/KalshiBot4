"""Fractional Kelly sizing for Kalshi binary markets (fee-aware).

Ported from KB3 `src/sizing/kelly.py`. KB3's `KellySizer` class had no
instance state; KB4 exposes the sizing logic as module-level pure
functions and keeps the dataclasses (`KellyResult`, `BetOpportunity`,
`SizedOrder`).

Kelly formula with fees (YES side, cost c):
    net_win = (1 - c) * (1 - fee_rate)
    f* = (p * net_win - (1 - p) * c) / net_win
    f  = f* * KELLY_FRACTION   (30% fractional Kelly)

Portfolio adjustment (Thorp): each bet scaled by 1/sqrt(N_correlated)
where correlation is 0.6 for same station, 0.3 for same region, 0 else.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

KALSHI_TAKER_FEE = 0.07
KALSHI_MAKER_FEE = 0.0175
KELLY_FRACTION = 0.30

MAX_SINGLE_BET_PCT = 0.03
MAX_PORTFOLIO_EXPOSURE_PCT = 0.70
MIN_EDGE_CENTS = 3.0
MAX_SPREAD_CENTS = 8.0
MIN_CONTRACTS = 1
MAX_CONTRACTS = 15
MAX_KELLY_CAP = 0.20


def _resolved_max_risk_per_trade_dollars() -> float:
    """Read `Settings.MAX_RISK_PER_TRADE` (dollars).

    `0` (default) disables the env override — only the 3%-of-bankroll
    Kelly cap applies. Non-zero values TIGHTEN the cap via `min(env, 3%)`.
    Never loosens. See Finding C in the 2026-04-21 audit.
    """
    try:
        from kalshibot4.shared.config.settings import settings as _s

        val = float(_s.MAX_RISK_PER_TRADE or 0.0)
    except Exception:  # noqa: BLE001
        val = 0.0
    return max(0.0, val)


def _resolved_kelly_scale_max() -> float:
    """Read `Settings.KELLY_SCALE_MAX` — hard ceiling on the fractional Kelly.

    Defensive: on any failure, return `MAX_KELLY_CAP` (0.20 — the pre-existing
    code-level ceiling) so we never accidentally LOOSEN sizing via a
    misconfigured env read. See the shadow-mode risk tightening
    (2026-04-25).
    """
    try:
        from kalshibot4.shared.config.settings import settings as _s

        val = float(_s.KELLY_SCALE_MAX)
    except Exception:  # noqa: BLE001
        return MAX_KELLY_CAP
    if val <= 0:
        return MAX_KELLY_CAP
    return val

STATION_REGIONS: dict[str, str] = {
    "KNYC": "northeast", "KBOS": "northeast", "KDCA": "northeast",
    "KMDW": "midwest", "KMSP": "midwest",
    "KHOU": "south", "KDFW": "south", "KATL": "south", "KMIA": "south",
    "KPHX": "west", "KDEN": "west", "KLAX": "west",
    "KSFO": "west", "KSEA": "west", "KLAS": "west",
}  # fmt: skip


@dataclass
class KellyResult:
    f_yes: float = 0.0
    f_no: float = 0.0
    best_side: str = "PASS"
    best_f: float = 0.0
    edge_cents: float = 0.0
    breakeven_price: float = 0.0


@dataclass
class BetOpportunity:
    ticker: str
    station: str
    target_date: str = ""
    side: str = "YES"
    settlement_probability: float = 0.5
    market_price: float = 0.5
    edge_cents: float = 0.0
    signal_breakdown: dict[str, float] = field(default_factory=dict)
    region: str = ""
    spread_cents: float = 0.0


@dataclass
class SizedOrder:
    ticker: str
    side: str = "YES"
    price_cents: int = 0
    contracts: int = 0
    expected_edge_cents: float = 0.0
    kelly_fraction: float = 0.0
    risk_controls_applied: list[str] = field(default_factory=list)


def compute_single_bet_kelly(
    p_yes: float,
    market_price_yes: float,
    kelly_fraction: float = KELLY_FRACTION,
    fee_rate: float = KALSHI_TAKER_FEE,
) -> KellyResult:
    """Fee-aware Kelly fraction for one binary contract, both sides."""
    p_yes = max(0.0, min(1.0, p_yes))
    c = market_price_yes

    if c <= 0.0 or c >= 1.0:
        return KellyResult(breakeven_price=p_yes)

    net_win_yes = (1.0 - c) * (1.0 - fee_rate)
    f_yes_full = (
        (p_yes * net_win_yes - (1.0 - p_yes) * c) / net_win_yes if net_win_yes > 0 else -1.0
    )

    p_no = 1.0 - p_yes
    net_win_no = c * (1.0 - fee_rate)
    f_no_full = (
        (p_no * net_win_no - (1.0 - p_no) * (1.0 - c)) / net_win_no if net_win_no > 0 else -1.0
    )

    f_yes = max(0.0, f_yes_full) * kelly_fraction
    f_no = max(0.0, f_no_full) * kelly_fraction

    if f_yes_full > 0 and f_yes_full >= f_no_full:
        return KellyResult(
            f_yes=f_yes,
            f_no=f_no,
            best_side="YES",
            best_f=f_yes,
            edge_cents=(p_yes * net_win_yes - (1.0 - p_yes) * c) * 100.0,
            breakeven_price=p_yes,
        )
    if f_no_full > 0 and f_no_full > f_yes_full:
        return KellyResult(
            f_yes=f_yes,
            f_no=f_no,
            best_side="NO",
            best_f=f_no,
            edge_cents=(p_no * net_win_no - p_yes * (1.0 - c)) * 100.0,
            breakeven_price=p_yes,
        )
    return KellyResult(f_yes=f_yes, f_no=f_no, breakeven_price=p_yes)


def compute_fee_aware_kelly(
    p_yes: float,
    market_price_cents: int,
    is_buy_yes: bool,
    kelly_multiplier: float = KELLY_FRACTION,
    is_maker: bool = False,
) -> float:
    """Single-directional fee-aware Kelly fraction (used by the order sizer)."""
    fee_rate = KALSHI_MAKER_FEE if is_maker else KALSHI_TAKER_FEE

    if is_buy_yes:
        cost = market_price_cents / 100.0
        gross_win = (100 - market_price_cents) / 100.0
    else:
        cost = (100 - market_price_cents) / 100.0
        gross_win = market_price_cents / 100.0

    net_win = gross_win * (1.0 - fee_rate)
    if net_win <= 0:
        return 0.0

    p = p_yes if is_buy_yes else (1.0 - p_yes)
    kelly = (p * net_win - (1.0 - p) * cost) / net_win
    if kelly <= 0:
        return 0.0
    # Hard ceiling = min(code-level MAX_KELLY_CAP, env KELLY_SCALE_MAX).
    # The env cap TIGHTENS — never loosens — the code ceiling.
    env_cap = _resolved_kelly_scale_max()
    hard_cap = min(MAX_KELLY_CAP, env_cap)
    return min(kelly * kelly_multiplier, hard_cap)


def _estimate_correlation(opp1: BetOpportunity, opp2: BetOpportunity) -> float:
    if opp1.station == opp2.station:
        return 0.6
    region1 = opp1.region or STATION_REGIONS.get(opp1.station, "")
    region2 = opp2.region or STATION_REGIONS.get(opp2.station, "")
    if region1 and region1 == region2:
        return 0.3
    return 0.0


def apply_risk_controls(
    raw_order: SizedOrder,
    bankroll: float,
    current_exposure: float,
    spread_cents: float = 0.0,
) -> SizedOrder:
    """Hard risk limits that never get violated — applied last."""
    order = SizedOrder(
        ticker=raw_order.ticker,
        side=raw_order.side,
        price_cents=raw_order.price_cents,
        contracts=raw_order.contracts,
        expected_edge_cents=raw_order.expected_edge_cents,
        kelly_fraction=raw_order.kelly_fraction,
        risk_controls_applied=list(raw_order.risk_controls_applied),
    )

    if abs(order.expected_edge_cents) < MIN_EDGE_CENTS:
        order.contracts = 0
        order.risk_controls_applied.append(
            f"BLOCKED: edge {order.expected_edge_cents:.1f}c < min {MIN_EDGE_CENTS}c"
        )
        return order

    if spread_cents > MAX_SPREAD_CENTS:
        order.contracts = 0
        order.risk_controls_applied.append(
            f"BLOCKED: spread {spread_cents:.0f}c > max {MAX_SPREAD_CENTS}c"
        )
        return order

    if bankroll > 0:
        # Effective per-trade dollar ceiling = min(3%-of-bankroll, env override).
        # Env override of 0 (unset) means only the 3% cap applies — safe default.
        pct_cap = bankroll * MAX_SINGLE_BET_PCT
        env_cap = _resolved_max_risk_per_trade_dollars()
        max_dollar = min(pct_cap, env_cap) if env_cap > 0 else pct_cap
        order_dollar = order.contracts * order.price_cents / 100.0
        if order_dollar > max_dollar:
            old = order.contracts
            order.contracts = (
                max(1, int(max_dollar * 100 / order.price_cents)) if order.price_cents > 0 else 0
            )
            cap_source = (
                f"{MAX_SINGLE_BET_PCT:.0%} bankroll"
                if env_cap <= 0 or pct_cap <= env_cap
                else f"MAX_RISK_PER_TRADE=${env_cap:.2f}"
            )
            order.risk_controls_applied.append(
                f"CAPPED: {old} -> {order.contracts} contracts "
                f"(cap={cap_source}, max=${max_dollar:.2f})"
            )

    if bankroll > 0:
        max_total = bankroll * MAX_PORTFOLIO_EXPOSURE_PCT
        order_dollar = order.contracts * order.price_cents / 100.0
        if current_exposure + order_dollar > max_total:
            remaining = max(0.0, max_total - current_exposure)
            old = order.contracts
            order.contracts = (
                max(0, int(remaining * 100 / order.price_cents)) if order.price_cents > 0 else 0
            )
            order.risk_controls_applied.append(
                f"CAPPED: portfolio exposure limit ({old} -> "
                f"{order.contracts}, remaining=${remaining:.2f})"
            )

    if order.contracts > MAX_CONTRACTS:
        order.contracts = MAX_CONTRACTS
        order.risk_controls_applied.append(f"CAPPED: max {MAX_CONTRACTS} contracts per order")

    if order.contracts < MIN_CONTRACTS:
        order.contracts = 0
        order.risk_controls_applied.append(
            f"BLOCKED: order size below minimum {MIN_CONTRACTS} contract"
        )

    return order


def compute_portfolio_kelly(
    opportunities: list[BetOpportunity],
    current_positions: list[Any],
    bankroll: float,
) -> list[SizedOrder]:
    """Multi-asset Kelly with Thorp correlation adjustment."""
    if bankroll <= 0 or not opportunities:
        return []

    sized_orders: list[SizedOrder] = []

    for opp in opportunities:
        kelly_result = compute_single_bet_kelly(
            p_yes=opp.settlement_probability,
            market_price_yes=opp.market_price,
        )

        if kelly_result.best_side == "PASS":
            continue

        n_correlated = 1.0
        for other in opportunities:
            if other.ticker == opp.ticker:
                continue
            rho = _estimate_correlation(opp, other)
            if rho > 0:
                n_correlated += rho

        for pos in current_positions:
            pos_station = getattr(pos, "station", "")
            pos_region = STATION_REGIONS.get(pos_station, "")
            opp_region = opp.region or STATION_REGIONS.get(opp.station, "")
            if pos_station == opp.station:
                n_correlated += 0.6
            elif pos_region == opp_region and pos_region:
                n_correlated += 0.3

        correlation_scale = 1.0 / (n_correlated**0.5)
        adjusted_f = kelly_result.best_f * correlation_scale

        dollar_amount = adjusted_f * bankroll
        side = kelly_result.best_side
        if side == "YES":
            price_cents = int(opp.market_price * 100)
        else:
            price_cents = int((1.0 - opp.market_price) * 100)
        price_cents = max(1, min(99, price_cents))

        contracts = int(dollar_amount * 100 / price_cents) if price_cents > 0 else 0
        if contracts < MIN_CONTRACTS:
            continue

        order = SizedOrder(
            ticker=opp.ticker,
            side=side,
            price_cents=price_cents,
            contracts=contracts,
            expected_edge_cents=kelly_result.edge_cents,
            kelly_fraction=adjusted_f,
        )

        current_exposure = sum(
            getattr(p, "contracts", 0) * getattr(p, "avg_price_cents", 0) / 100.0
            for p in current_positions
        )
        order = apply_risk_controls(
            order,
            bankroll,
            current_exposure,
            spread_cents=opp.spread_cents,
        )

        if order.contracts >= MIN_CONTRACTS:
            sized_orders.append(order)

    return sized_orders
