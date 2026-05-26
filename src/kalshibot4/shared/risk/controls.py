"""Risk controls — daily/weekly loss caps, drawdown gates, deployment caps.

Ported from KB3 `src/risk/controls.py`. KB3 wrapped the checks in a class
bound to a file-persisted `RiskState` that mutated itself mid-check (auto-
pause, pause-expiry clearing, auto-save). KB4 splits that apart:

* State lives in Redis (Agent 2 writes, reads it back as a `LiveRiskState`).
* These functions are read-only — they return the decision; the agent
  applies any state transitions (setting `paused_until`, etc.) by writing
  to Redis directly.

Constants unchanged from KB3.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

DAILY_LOSS_LIMIT_PCT = 0.05
WEEKLY_LOSS_LIMIT_PCT = 0.12
CONSECUTIVE_LOSS_PAUSE = 3
CONSECUTIVE_LOSS_PAUSE_HOURS = 24
DRAWDOWN_CAUTION_PCT = 0.20
DRAWDOWN_REDUCE_PCT = 0.35
DRAWDOWN_HALT_PCT = 0.50
DAILY_DEPLOY_CAP_PCT = 0.70
MAX_PER_CITY_PCT = 0.35

HIGH_CONVICTION_THRESHOLD = 85.0


@dataclass
class LiveRiskState:
    """Snapshot of risk state hydrated from Redis for one decision pass.

    Mirrors the hot-path Redis keys (`bankroll_cents`, `daily_pnl_cents`,
    etc.) described in the plan's Redis schema. Not the same as
    `RiskStateSnapshot` in `shared.models` — that's the hourly S3 archive.
    """

    current_balance_cents: int = 0
    peak_balance_cents: int = 0
    daily_pnl_cents: int = 0
    weekly_pnl_cents: int = 0
    consecutive_losses: int = 0
    paused_until: str = ""
    daily_deployed_cents: int = 0
    city_deployed_cents: dict[str, int] = field(default_factory=dict)
    # Total equity (cash + mark-to-market of open positions) and its peak.
    # When both are populated (>0), drawdown is computed from equity — the
    # correct definition. When unset (0), we fall back to cash-balance
    # drawdown for backward compatibility (empty/legacy state snapshots).
    equity_cents: int = 0
    peak_equity_cents: int = 0

    @property
    def drawdown_pct(self) -> float:
        # Preferred path: drawdown measured on total equity.
        # Cash-only drawdown falsely halts after deploying capital into
        # positions even when we haven't lost money (cash dropped but
        # contract inventory is worth ~the same).
        if self.peak_equity_cents > 0:
            return max(
                0.0,
                1.0 - (self.equity_cents / self.peak_equity_cents),
            )
        if self.peak_balance_cents <= 0:
            return 0.0
        return max(
            0.0,
            1.0 - (self.current_balance_cents / self.peak_balance_cents),
        )


@dataclass
class CanTradeDecision:
    """Result of `can_trade`. `pause_now_until` is set when the agent
    should transition into a fresh consecutive-loss pause — the agent
    writes that value to Redis."""

    allowed: bool
    reason: str
    pause_now_until: str = ""


def can_trade(
    state: LiveRiskState,
    conviction_score: float = 0.0,
    now: datetime | None = None,
) -> CanTradeDecision:
    """Decide whether a trade is allowed given current risk state."""
    now = now or datetime.now(tz=UTC)

    if state.paused_until:
        try:
            pause_end = datetime.fromisoformat(state.paused_until)
            if now < pause_end:
                return CanTradeDecision(
                    allowed=False,
                    reason=(
                        f"Paused until {state.paused_until} "
                        f"({state.consecutive_losses} consecutive losses)"
                    ),
                )
        except (ValueError, TypeError):
            pass

    if state.consecutive_losses >= CONSECUTIVE_LOSS_PAUSE and not state.paused_until:
        pause_until = (now + timedelta(hours=CONSECUTIVE_LOSS_PAUSE_HOURS)).isoformat()
        return CanTradeDecision(
            allowed=False,
            reason=f"Paused: {state.consecutive_losses} consecutive losses",
            pause_now_until=pause_until,
        )

    balance = state.current_balance_cents
    if balance <= 0:
        return CanTradeDecision(allowed=False, reason="No balance")

    daily_limit = max(500, int(balance * DAILY_LOSS_LIMIT_PCT))
    if state.daily_pnl_cents <= -daily_limit:
        return CanTradeDecision(
            allowed=False,
            reason=(
                f"Daily loss limit reached: {state.daily_pnl_cents}c / -{daily_limit}c "
                f"({DAILY_LOSS_LIMIT_PCT:.0%} of ${balance / 100:.2f})"
            ),
        )

    weekly_limit = max(1000, int(balance * WEEKLY_LOSS_LIMIT_PCT))
    if state.weekly_pnl_cents <= -weekly_limit:
        return CanTradeDecision(
            allowed=False,
            reason=(
                f"Weekly loss limit reached: {state.weekly_pnl_cents}c / "
                f"-{weekly_limit}c ({WEEKLY_LOSS_LIMIT_PCT:.0%} of ${balance / 100:.2f})"
            ),
        )

    dd = state.drawdown_pct
    if dd >= DRAWDOWN_HALT_PCT:
        return CanTradeDecision(
            allowed=False,
            reason=(f"HALT: Drawdown {dd:.0%} >= {DRAWDOWN_HALT_PCT:.0%} — all trading stopped"),
        )
    if dd >= DRAWDOWN_CAUTION_PCT and conviction_score < HIGH_CONVICTION_THRESHOLD:
        return CanTradeDecision(
            allowed=False,
            reason=(
                f"Drawdown {dd:.0%} >= {DRAWDOWN_CAUTION_PCT:.0%} — "
                f"conviction {conviction_score:.0f} < {HIGH_CONVICTION_THRESHOLD:.0f} required"
            ),
        )

    return CanTradeDecision(allowed=True, reason="OK")


@dataclass
class DeploymentDecision:
    allowed: bool
    reason: str
    adjusted_position_cents: int = 0


def check_deployment_limits(
    state: LiveRiskState,
    position_cents: int,
    city: str,
) -> DeploymentDecision:
    """Check daily and per-city deployment caps; may shrink `position_cents`."""
    balance = state.current_balance_cents
    if balance <= 0:
        return DeploymentDecision(allowed=False, reason="No balance")

    adjusted = position_cents

    daily_cap = int(balance * DAILY_DEPLOY_CAP_PCT)
    daily_remaining = daily_cap - state.daily_deployed_cents
    if daily_remaining <= 0:
        return DeploymentDecision(
            allowed=False,
            reason=(
                f"Daily deployment cap exhausted: "
                f"${state.daily_deployed_cents / 100:.2f} / ${daily_cap / 100:.2f}"
            ),
        )
    if adjusted > daily_remaining:
        adjusted = daily_remaining

    city_cap = int(balance * MAX_PER_CITY_PCT)
    city_used = state.city_deployed_cents.get(city, 0)
    city_remaining = city_cap - city_used
    if city_remaining <= 0:
        return DeploymentDecision(
            allowed=False,
            reason=(
                f"City cap exhausted for {city}: ${city_used / 100:.2f} / ${city_cap / 100:.2f}"
            ),
        )
    if adjusted > city_remaining:
        adjusted = city_remaining

    return DeploymentDecision(allowed=True, reason="OK", adjusted_position_cents=adjusted)


def get_size_multiplier(state: LiveRiskState) -> float:
    """Return 1.0 (normal), 0.5 (reduce), or 0.0 (halt) based on drawdown."""
    dd = state.drawdown_pct
    if dd >= DRAWDOWN_HALT_PCT:
        return 0.0
    if dd >= DRAWDOWN_REDUCE_PCT:
        return 0.5
    return 1.0
