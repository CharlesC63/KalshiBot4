"""Tests for `shared.metrics.prometheus`.

Mostly smoke — every metric is registered with the right name + label
set, the helpers update the expected series, and `push_metrics` calls
the pushgateway client with the right args.
"""

from __future__ import annotations

from unittest.mock import patch

from prometheus_client import REGISTRY

from kalshibot4.shared.metrics import prometheus as M


def test_metric_names_are_prefixed() -> None:
    names = {
        "kb4_agent_heartbeat_timestamp_seconds",
        "kb4_agent_errors_total",
        "kb4_agent_task_duration_seconds",
        "kb4_ingestion_fetch_total",
        "kb4_ingestion_stale_seconds",
        "kb4_trading_orders_total",
        "kb4_trading_bankroll_cents",
        "kb4_trading_daily_pnl_cents",
        "kb4_trading_open_positions",
        "kb4_trading_ws_reconnects_total",
        "kb4_emos_fit_duration_seconds",
        "kb4_emos_fit_crps",
        "kb4_emos_fit_last_success_timestamp_seconds",
        "kb4_emos_stage_fallback_total",
        "kb4_emos_v1_fallback_total",
        "kb4_alpha_miner_last_run_timestamp_seconds",
        "kb4_alpha_signal_ic",
        "kb4_alpha_live_ic",
        "kb4_alpha_weight_adjustments_total",
    }
    registered = set()
    for collector in list(REGISTRY._collector_to_names.values()):
        registered.update(collector)
    for name in names:
        # Counters expose both `{name}_total` and `{name}_created` — the
        # registered base can be either `{name}` or `{name}_total`.
        assert any(n.startswith(name) for n in registered), f"missing metric {name}"


def test_heartbeat_updates_gauge() -> None:
    M.heartbeat("ingestion")
    # Most recent write shows up as a positive timestamp on the labeled series.
    value = REGISTRY.get_sample_value(
        "kb4_agent_heartbeat_timestamp_seconds", {"agent": "ingestion"}
    )
    assert value is not None and value > 0


def test_record_error_increments_counter() -> None:
    before = (
        REGISTRY.get_sample_value(
            "kb4_agent_errors_total",
            {"agent": "trading", "source": "kalshi_ws"},
        )
        or 0.0
    )
    M.record_error("trading", "kalshi_ws")
    M.record_error("trading", "kalshi_ws")
    after = REGISTRY.get_sample_value(
        "kb4_agent_errors_total",
        {"agent": "trading", "source": "kalshi_ws"},
    )
    assert after == before + 2.0


def test_trading_orders_labels() -> None:
    M.TRADING_ORDERS_TOTAL.labels(side="buy_yes", outcome="filled").inc(3)
    val = REGISTRY.get_sample_value(
        "kb4_trading_orders_total",
        {"side": "buy_yes", "outcome": "filled"},
    )
    assert val is not None and val >= 3.0


def test_emos_v1_fallback_counter_increments() -> None:
    before = (
        REGISTRY.get_sample_value(
            "kb4_emos_v1_fallback_total", {"station": "KDEN", "target": "max"}
        )
        or 0.0
    )
    M.EMOS_V1_FALLBACK_TOTAL.labels(station="KDEN", target="max").inc()
    after = REGISTRY.get_sample_value(
        "kb4_emos_v1_fallback_total", {"station": "KDEN", "target": "max"}
    )
    assert after == before + 1.0


def test_alpha_signal_ic_gauge() -> None:
    M.ALPHA_SIGNAL_IC.labels(signal_id="gumbel_tail_no").set(0.12)
    val = REGISTRY.get_sample_value("kb4_alpha_signal_ic", {"signal_id": "gumbel_tail_no"})
    assert val == 0.12


def test_push_metrics_calls_gateway() -> None:
    with patch("kalshibot4.shared.metrics.prometheus.push_to_gateway") as mock_push:
        M.push_metrics("decay_monitor", gateway="http://pg:9091")
        mock_push.assert_called_once()
        args, kwargs = mock_push.call_args
        assert args[0] == "http://pg:9091"
        assert kwargs["job"] == "decay_monitor"
        assert kwargs["registry"] is REGISTRY


def test_push_metrics_defaults_to_settings_gateway() -> None:
    with patch("kalshibot4.shared.metrics.prometheus.push_to_gateway") as mock_push:
        M.push_metrics("emos_refit")
        args, _ = mock_push.call_args
        # Default from settings — not localhost-specific, just non-empty.
        assert args[0]


def test_start_metrics_server_delegates() -> None:
    with patch("kalshibot4.shared.metrics.prometheus.start_http_server") as mock_start:
        M.start_metrics_server(9101)
        mock_start.assert_called_once_with(9101)
