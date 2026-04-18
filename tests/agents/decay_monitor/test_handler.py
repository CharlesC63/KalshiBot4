"""End-to-end tests for `decay_monitor.main.handler`.

Uses fakeredis (seeded with trades + alpha weights) and patches Slack +
pushgateway so no external I/O occurs. Verifies that decay/critical/
healthy trades trigger the right Redis updates and that Slack is fired
only on critical signals.
"""

from __future__ import annotations

from unittest.mock import patch

import fakeredis
import pytest

from kalshibot4.agents.decay_monitor import main as handler_mod
from kalshibot4.shared.models import AlphaWeightRecord, TradeRecord
from kalshibot4.shared.redis.client import RedisClient


@pytest.fixture
def rc() -> RedisClient:
    return RedisClient(conn=fakeredis.FakeRedis(decode_responses=True))


def _make_trade(i: int, contrib: float, outcome: str, signal_id: str) -> TradeRecord:
    return TradeRecord(
        trade_id=f"t{i}",
        ticker="KXHIGHNY-25JAN01-T50",
        station="KNYC",
        side="buy_yes",
        action="close",
        price_cents=55,
        contracts=10,
        filled_at_utc=f"2026-04-18T{i % 24:02d}:00:00+00:00",
        conviction=75,
        edge_pct=0.05,
        signal_contributions={signal_id: contrib},
        settlement_outcome=outcome,  # type: ignore[arg-type]
    )


def _seed(
    rc: RedisClient,
    *,
    healthy_weight: float = 0.40,
    decayed_weight: float = 0.30,
    critical_weight: float = 0.25,
) -> None:
    """Seed three signals and ~30 trades each with different live behavior."""

    # --- Signal HEALTHY: positive contribution tracks win; live IC stays high ---
    rc.set_alpha_weight(
        AlphaWeightRecord(
            signal_id="healthy",
            weight=healthy_weight,
            is_active=True,
            ic=0.20,
            source="miner",
            last_updated_utc="2026-04-17T00:00:00+00:00",
        )
    )

    # --- Signal DECAYED: live IC is lightly positive, well below 0.5 * 0.20 ---
    rc.set_alpha_weight(
        AlphaWeightRecord(
            signal_id="decayed",
            weight=decayed_weight,
            is_active=True,
            ic=0.20,
            source="miner",
            last_updated_utc="2026-04-17T00:00:00+00:00",
        )
    )

    # --- Signal CRITICAL: baseline was positive; live signal is inverted ---
    rc.set_alpha_weight(
        AlphaWeightRecord(
            signal_id="critical",
            weight=critical_weight,
            is_active=True,
            ic=0.20,
            source="miner",
            last_updated_utc="2026-04-17T00:00:00+00:00",
        )
    )

    trades: list[TradeRecord] = []
    # 15 wins with high contributions + 15 losses with low contributions
    # for "healthy" (strong positive IC).
    for i in range(15):
        trades.append(_make_trade(i, contrib=1.0 + i * 0.1, outcome="win", signal_id="healthy"))
        trades.append(
            _make_trade(100 + i, contrib=-1.0 - i * 0.1, outcome="loss", signal_id="healthy")
        )
    # For "decayed": live IC is small and positive — above 0 but well
    # below the 0.5 * 0.20 = 0.10 decay threshold. 20 trades, 10 wins at
    # even contribs + 1, 10 losses at odd contribs from 3..19. Hand-
    # computed Spearman ≈ 0.07 (above noise, below 0.10 threshold).
    decayed_pattern: list[tuple[float, str]] = [
        (1.0, "win"),
        (2.0, "loss"),
        (3.0, "loss"),
        (4.0, "win"),
        (5.0, "loss"),
        (6.0, "win"),
        (7.0, "loss"),
        (8.0, "win"),
        (9.0, "loss"),
        (10.0, "win"),
        (11.0, "loss"),
        (12.0, "win"),
        (13.0, "loss"),
        (14.0, "win"),
        (15.0, "loss"),
        (16.0, "win"),
        (17.0, "loss"),
        (18.0, "win"),
        (19.0, "loss"),
        (20.0, "win"),
    ]
    for i, (contrib, outcome) in enumerate(decayed_pattern):
        trades.append(_make_trade(200 + i, contrib=contrib, outcome=outcome, signal_id="decayed"))
    # For "critical": strong negative correlation — high contributions =
    # losses, low = wins. Also large magnitude so it triggers critical.
    for i in range(15):
        trades.append(
            _make_trade(300 + i, contrib=1.0 + i * 0.1, outcome="loss", signal_id="critical")
        )
        trades.append(
            _make_trade(400 + i, contrib=-1.0 - i * 0.1, outcome="win", signal_id="critical")
        )

    for t in trades:
        rc.append_trade(t)


def test_handler_end_to_end(rc: RedisClient) -> None:
    _seed(rc)

    slack_calls: list[tuple[str, str, float, float | None]] = []

    def fake_slack(
        webhook_url: str, signal_id: str, live_ic: float, baseline_ic: float | None
    ) -> bool:
        slack_calls.append((webhook_url, signal_id, live_ic, baseline_ic))
        return True

    with (
        patch.object(handler_mod.RedisClient, "from_settings", return_value=rc),
        patch.object(handler_mod, "post_critical_decay_alert", side_effect=fake_slack),
        patch.object(handler_mod.metrics, "push_metrics") as mock_push,
    ):
        # Make sure SLACK_WEBHOOK is non-empty so we verify routing (fake_slack
        # is called regardless since we patched the function itself, but the
        # handler passes the URL through).
        with patch.object(handler_mod.settings, "SLACK_WEBHOOK", "https://hooks.example/xyz"):
            result = handler_mod.handler({}, None)

    # --- Return shape ---
    assert result["signals_checked"] == 3
    assert "critical" in result["critical"]
    assert len(result["critical"]) == 1
    # At least the decayed + critical signals got adjusted.
    assert result["adjustments"] >= 2

    # --- Redis state after adjustment ---
    post_healthy = rc.get_alpha_weight("healthy")
    post_decayed = rc.get_alpha_weight("decayed")
    post_critical = rc.get_alpha_weight("critical")
    assert post_healthy is not None
    assert post_decayed is not None
    assert post_critical is not None

    # Healthy signal is at baseline weight already; whether the record was
    # rewritten or not depends on whether the live IC matched stored IC
    # exactly. Either way, weight must still equal baseline and it must
    # still be active.
    assert post_healthy.weight == pytest.approx(0.40)
    assert post_healthy.is_active is True

    # Decayed signal should have been scaled by 0.5.
    assert post_decayed.weight == pytest.approx(0.30 * 0.5)
    assert post_decayed.is_active is True
    assert post_decayed.source == "decay_monitor"

    # Critical signal zeroed + deactivated.
    assert post_critical.weight == 0.0
    assert post_critical.is_active is False
    assert post_critical.source == "decay_monitor"

    # --- Slack fired only for critical ---
    assert len(slack_calls) == 1
    assert slack_calls[0][1] == "critical"
    assert slack_calls[0][0] == "https://hooks.example/xyz"

    # --- Pushgateway invoked once ---
    assert mock_push.call_count == 1


def test_handler_no_trades_returns_zero_adjustments(rc: RedisClient) -> None:
    # Seed one weight but no trades → below MIN_TRADES_FOR_IC → skip all.
    rc.set_alpha_weight(
        AlphaWeightRecord(
            signal_id="lonely",
            weight=0.2,
            ic=0.1,
            source="miner",
            last_updated_utc="2026-04-17T00:00:00+00:00",
        )
    )

    with (
        patch.object(handler_mod.RedisClient, "from_settings", return_value=rc),
        patch.object(handler_mod, "post_critical_decay_alert") as mock_slack,
        patch.object(handler_mod.metrics, "push_metrics"),
    ):
        result = handler_mod.handler({}, None)

    assert result == {"signals_checked": 1, "adjustments": 0, "critical": []}
    mock_slack.assert_not_called()


def test_handler_pushgateway_failure_does_not_crash(rc: RedisClient) -> None:
    rc.set_alpha_weight(
        AlphaWeightRecord(
            signal_id="lonely",
            weight=0.2,
            ic=0.1,
            source="miner",
            last_updated_utc="2026-04-17T00:00:00+00:00",
        )
    )

    with (
        patch.object(handler_mod.RedisClient, "from_settings", return_value=rc),
        patch.object(handler_mod, "post_critical_decay_alert"),
        patch.object(handler_mod.metrics, "push_metrics", side_effect=RuntimeError("gw down")),
    ):
        # Must not raise.
        result = handler_mod.handler({}, None)

    assert result["signals_checked"] == 1
