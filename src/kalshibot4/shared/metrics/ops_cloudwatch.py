"""Bridge KB4 operational signals into CloudWatch so SNS-backed alarms fire.

KB4 agents emit Prometheus metrics to a Pushgateway/Grafana stack that runs on
the ingestion EC2 box and **pages nobody**. The paging channel is CloudWatch
alarms -> SNS ``kb4-alerts``. The P0.7 "silent failure that paged nobody"
incident (a stalled trader + a stranded calibration) happened precisely because
the liveness / risk signals never reached an alerting channel.

This module mirrors a small set of operational liveness / risk signals into
CloudWatch on a periodic cadence using the existing
:class:`kalshibot4.shared.aws.cloudwatch.CloudWatchClient`, so the P0.7 alarms
have real CloudWatch metrics to watch.

Design contract:

* The **hot paths stay Prometheus-only** (cheap, in-process). Decision-pipeline
  rejects and EMOS v1 fallbacks bump in-process counters; forecast writes stamp
  a timestamp. Nothing in the hot path calls boto3.
* A periodic **flush loop** (one per long-running agent, default 60s) reads the
  accumulated in-process state + Redis risk state and emits CloudWatch
  datapoints. If the agent process *or its flush loop* dies, the datapoints
  stop -> the alarms (``TreatMissingData=breaching``) page. That missing-data
  property is what fixes "the stalled trader paged nobody".
* Emission is **best-effort**: ``CloudWatchClient.put_metric`` swallows boto3
  errors, so a CloudWatch outage or a missing IAM permission degrades to "no
  datapoint" (alarm breaches) rather than crashing the trading loop.

Namespaces are per-domain so alarm wiring + IAM stay legible. Each long-running
agent emits to exactly one namespace, so a single namespaced ``CloudWatchClient``
suffices:

* ``KB4/Trading``   — heartbeat, daily PnL, equity drawdown, gating rejects.
* ``KB4/Ingestion`` — forecast freshness age, EMOS v1 fallback count.

The nightly calibration-audit Lambda emits its promotion-result metric to the
existing ``KB4/Calibration`` namespace directly (see
``scripts/lambda/calibration_audit/lambda_function.py``); it does not import
this module (it runs standalone, without the kalshibot4 package on its path).

The metric **names below are the single source of truth** — the Terraform
alarms in ``infra/modules/observability/alarms.tf`` reference these exact
``(namespace, metric_name)`` pairs.
"""

from __future__ import annotations

from datetime import UTC, datetime

from kalshibot4.shared.aws.cloudwatch import CloudWatchClient

# --- Namespaces (one per long-running agent) --------------------------------

NS_TRADING = "KB4/Trading"
NS_INGESTION = "KB4/Ingestion"

# --- Metric names — referenced verbatim by the Terraform alarm defs ---------

# KB4/Trading
M_TRADING_HEARTBEAT = "TradingHeartbeat"          # liveness pulse: 1 each flush
M_DAILY_PNL_CENTS = "DailyPnlCents"               # signed gauge
M_EQUITY_DRAWDOWN_PCT = "EquityDrawdownPct"       # 0..100 gauge
M_GATING_REJECT_COUNT = "GatingRejectCount"       # no_forecast + uncalibrated, per flush

# KB4/Ingestion
M_FORECAST_FRESHNESS_AGE = "ForecastFreshnessAgeSeconds"  # age of latest forecast write
M_EMOS_V1_FALLBACK_COUNT = "EmosV1FallbackCount"          # v1/passthrough fallbacks, per flush


def emit_trading_ops(
    cw: CloudWatchClient,
    *,
    daily_pnl_cents: float,
    equity_drawdown_pct: float,
    gating_reject_count: int,
    alive: bool = True,
    now: datetime | None = None,
) -> None:
    """Emit the ``KB4/Trading`` operational datapoints for one flush tick.

    ``cw`` must be a ``CloudWatchClient`` whose namespace is :data:`NS_TRADING`.
    Each ``put_metric`` is independently best-effort (boto3 errors are swallowed
    and logged inside the client), so a partial CloudWatch outage never strands
    the rest of the flush.

    ``alive`` is the heartbeat pulse — it is ``1`` whenever the flush loop runs.
    The ``kb4-trading-heartbeat`` alarm (``TreatMissingData=breaching``) fires
    when the pulse goes missing (loop/process dead) or drops below 1.
    """
    ts = now or datetime.now(UTC)
    cw.put_metric(M_TRADING_HEARTBEAT, 1.0 if alive else 0.0, unit="Count", timestamp=ts)
    cw.put_metric(M_DAILY_PNL_CENTS, float(daily_pnl_cents), unit="None", timestamp=ts)
    cw.put_metric(
        M_EQUITY_DRAWDOWN_PCT, float(equity_drawdown_pct), unit="Percent", timestamp=ts
    )
    cw.put_metric(
        M_GATING_REJECT_COUNT, float(gating_reject_count), unit="Count", timestamp=ts
    )


def emit_ingestion_ops(
    cw: CloudWatchClient,
    *,
    forecast_age_seconds: float,
    v1_fallback_count: int,
    now: datetime | None = None,
) -> None:
    """Emit the ``KB4/Ingestion`` operational datapoints for one flush tick.

    ``cw`` must be a ``CloudWatchClient`` whose namespace is
    :data:`NS_INGESTION`. ``forecast_age_seconds`` is the age of the freshest
    forecast write (so a forecast blackout grows it past the
    ``kb4-forecast-freshness`` threshold); ``v1_fallback_count`` is the number
    of EMOS v1/passthrough fallbacks accumulated since the previous flush.
    """
    ts = now or datetime.now(UTC)
    cw.put_metric(
        M_FORECAST_FRESHNESS_AGE, float(forecast_age_seconds), unit="Seconds", timestamp=ts
    )
    cw.put_metric(
        M_EMOS_V1_FALLBACK_COUNT, float(v1_fallback_count), unit="Count", timestamp=ts
    )


__all__ = [
    "M_DAILY_PNL_CENTS",
    "M_EMOS_V1_FALLBACK_COUNT",
    "M_EQUITY_DRAWDOWN_PCT",
    "M_FORECAST_FRESHNESS_AGE",
    "M_GATING_REJECT_COUNT",
    "M_TRADING_HEARTBEAT",
    "NS_INGESTION",
    "NS_TRADING",
    "emit_ingestion_ops",
    "emit_trading_ops",
]
