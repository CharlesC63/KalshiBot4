"""Prometheus metrics for KB4 agents.

One module that enumerates every metric KB4 emits so producers and
consumers (Grafana dashboards, alert rules) share a single schema.
Prefix is always `kb4_`.

Two delivery modes:
* **HTTP `/metrics` endpoint** for long-running agents (Agent 1 on
  :9101, Agent 2 on :9102) — via `start_metrics_server(port)`.
* **Pushgateway** for short-lived Lambdas (Agent 3, 5) — via
  `push_metrics(job)` using `settings.PROMETHEUS_PUSHGATEWAY`.

Every metric is defined against the default `REGISTRY` so
`start_metrics_server` serves all of them. A Lambda that only wants to
push a subset can build its own `CollectorRegistry` and pass it.
"""

from __future__ import annotations

import time

from prometheus_client import (
    REGISTRY,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    push_to_gateway,
    start_http_server,
)

from kalshibot4.shared.config import settings

# ---- Common per-agent health ----

AGENT_HEARTBEAT = Gauge(
    "kb4_agent_heartbeat_timestamp_seconds",
    "Unix timestamp of the last successful agent iteration.",
    ["agent"],
)
AGENT_ERRORS_TOTAL = Counter(
    "kb4_agent_errors_total",
    "Errors raised inside an agent loop, labeled by source module.",
    ["agent", "source"],
)
AGENT_TASK_DURATION_SECONDS = Histogram(
    "kb4_agent_task_duration_seconds",
    "Duration of a named sub-task within an agent iteration.",
    ["agent", "task"],
)

# ---- Agent 1: Ingestion ----

INGESTION_FETCH_TOTAL = Counter(
    "kb4_ingestion_fetch_total",
    "External fetches by source and outcome.",
    ["source", "outcome"],  # source=open_meteo|nws; outcome=ok|error|empty
)
INGESTION_STALE_SECONDS = Gauge(
    "kb4_ingestion_stale_seconds",
    "Age of the freshest forecast written to Redis per station/target.",
    ["station", "target"],
)
# Observability-alarms (P0.7): EMOS v1 / identity-passthrough fallback in the
# ingestion predict step. Incremented whenever ``emos_predict`` cannot use v2
# params and drops to the legacy v1 path (which itself may be an identity
# a=0,b=1,c=1,d=1 passthrough). A rising rate means v2 calibration is missing
# or unreadable for live stations — the signal behind the ``kb4-v1-fallback-rate``
# CloudWatch alarm. Mirrors the ``EMOS_STAGE_FALLBACK_TOTAL`` pattern below.
EMOS_V1_FALLBACK_TOTAL = Counter(
    "kb4_emos_v1_fallback_total",
    "EMOS predict fell back to the v1 path (no usable v2 params) per station/target.",
    ["station", "target"],
)

# ---- Agent 2: Trading ----

TRADING_ORDERS_TOTAL = Counter(
    "kb4_trading_orders_total",
    "Order attempts by side and outcome.",
    ["side", "outcome"],  # side=buy_yes|buy_no|sell_yes|sell_no; outcome=filled|rejected|canceled
)
UNCALIBRATED_MARKET_REJECT_TOTAL = Counter(
    "kb4_uncalibrated_market_reject_total",
    "Decision-pipeline rejections of a (station, target) whose EMOS calibration "
    "is still identity passthrough (a=0, b=1, c=1, d=1) or whose training_n is "
    "below the readiness floor (Settings.READINESS_MIN_TRAINING_N).",
    ["station", "target"],
)
TRADING_BANKROLL_CENTS = Gauge(
    "kb4_trading_bankroll_cents",
    "Current bankroll in cents.",
)
TRADING_DAILY_PNL_CENTS = Gauge(
    "kb4_trading_daily_pnl_cents",
    "Running daily PnL in cents.",
)
TRADING_OPEN_POSITIONS = Gauge(
    "kb4_trading_open_positions",
    "Number of open positions.",
)
TRADING_WS_RECONNECTS_TOTAL = Counter(
    "kb4_trading_ws_reconnects_total",
    "Kalshi WS reconnect events.",
)
orderbook_snapshot_s3_errors = Counter(
    "kb4_orderbook_snapshot_s3_errors_total",
    "Orderbook snapshot S3 write failures.",
    ["reason"],  # reason=write|loop
)
# Subscription reconciler + in-process discovery loop (in-flight WS universe).
TRADING_SUBSCRIPTION_SUBS_TOTAL = Counter(
    "kb4_trading_subscription_subs_total",
    "WS subscribes issued by the subscription reconciler.",
)
TRADING_SUBSCRIPTION_UNSUBS_TOTAL = Counter(
    "kb4_trading_subscription_unsubs_total",
    "WS unsubscribes issued by the subscription reconciler.",
)
TRADING_DISCOVERY_ADDED_TOTAL = Counter(
    "kb4_trading_discovery_added_total",
    "Tickers added to active_tickers by the discovery loop.",
)
TRADING_DISCOVERY_UNIVERSE_SIZE = Gauge(
    "kb4_trading_discovery_universe_size",
    "Total markets discovered from Kalshi REST (open).",
)

# ---- Alpha portfolio self-heal (KB4 ops hardening, Apr 2026) ----
# Owned by the trading agent's startup sanity check + in-loop watchdog.
# `kb4_alpha_portfolio_healthy` is 1 when active_count >= 4 and
# sum_abs_weights >= 0.5; otherwise 0 (and the trading loop blocks).

ALPHA_PORTFOLIO_HEALTHY = Gauge(
    "kb4_alpha_portfolio_healthy",
    "1 if the live alpha_weights:* portfolio passes the self-heal gate, else 0.",
)
ALPHA_ACTIVE_COUNT = Gauge(
    "kb4_alpha_active_count",
    "Number of alpha signals with a non-zero live weight in Redis.",
)
ALPHA_SUM_ABS_WEIGHTS = Gauge(
    "kb4_alpha_sum_abs_weights",
    "Sum of |weight| across all alpha_weights:* records in Redis.",
)

# ---- Agent 3: EMOS Refitter ----

EMOS_FIT_DURATION_SECONDS = Histogram(
    "kb4_emos_fit_duration_seconds",
    "Time to fit EMOS params per (station, target).",
    ["station", "target"],
)
EMOS_FIT_CRPS = Gauge(
    "kb4_emos_fit_crps",
    "Post-fit CRPS on validation window per (station, target).",
    ["station", "target"],
)
EMOS_FIT_LAST_SUCCESS_TIMESTAMP = Gauge(
    "kb4_emos_fit_last_success_timestamp_seconds",
    "Unix timestamp of the last successful fit per (station, target).",
    ["station", "target"],
)
EMOS_STAGE_FALLBACK_TOTAL = Counter(
    "kb4_emos_stage_fallback_total",
    "EMOS calibration-stage fallback events (e.g. Stage 2 collapsing to "
    "Stage 1 when microclimate features are unavailable, or Stage 3 using "
    "the pooled estimator for an under-sampled regime).",
    ["station", "target", "from", "to"],
)

# ---- Agent 4: Alpha Miner ----

ALPHA_MINER_LAST_RUN_TIMESTAMP = Gauge(
    "kb4_alpha_miner_last_run_timestamp_seconds",
    "Unix timestamp of the last completed alpha miner run.",
)
ALPHA_APPLY_LAST_SUCCESS_TIMESTAMP = Gauge(
    "kb4_alpha_apply_last_success_timestamp_seconds",
    "Unix timestamp of the last successful apply_extended_alpha_weights run.",
)
ALPHA_SIGNAL_IC = Gauge(
    "kb4_alpha_signal_ic",
    "Walk-forward IC per signal from the last miner run.",
    ["signal_id"],
)
FACTORY_WEEKLY_REGEN_PROMOTED = Gauge(
    "kb4_factory_weekly_regen_promoted",
    "1 if the weekly factory regeneration promoted a new alpha set for the "
    "given week_id, else 0.",
    ["week_id"],
)

# ---- Agent 5: Decay Monitor ----

ALPHA_LIVE_IC = Gauge(
    "kb4_alpha_live_ic",
    "Rolling live IC per signal from the decay monitor.",
    ["signal_id"],
)
ALPHA_WEIGHT_ADJUSTMENTS_TOTAL = Counter(
    "kb4_alpha_weight_adjustments_total",
    "Alpha weight adjustments by signal and direction.",
    ["signal_id", "direction"],  # direction=scaled_down|reactivated|disabled
)


# ---- Helpers ----


def start_metrics_server(port: int) -> None:
    """Start the HTTP `/metrics` endpoint on `port` for long-running agents."""
    start_http_server(port)


def push_metrics(
    job: str,
    gateway: str | None = None,
    registry: CollectorRegistry | None = None,
) -> None:
    """Push the current metric snapshot to the Prometheus pushgateway.

    Used by Lambda agents (3, 5) that exit before a scrape could see them.
    `job` becomes the `job` label in the gateway (typically the agent name).
    """
    push_to_gateway(
        gateway or settings.PROMETHEUS_PUSHGATEWAY,
        job=job,
        registry=registry or REGISTRY,
    )


def heartbeat(agent: str) -> None:
    AGENT_HEARTBEAT.labels(agent=agent).set(time.time())


def record_error(agent: str, source: str) -> None:
    AGENT_ERRORS_TOTAL.labels(agent=agent, source=source).inc()
