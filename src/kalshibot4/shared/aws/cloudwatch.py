"""Thin CloudWatch metric wrapper for KB4.

A focused boto3 wrapper for the two patterns Phase C needs:

1. ``put_metric``: emit a single datapoint (counter or gauge), with
   optional dimensions.
2. ``get_metric_average``: pull a rolling-window average for a single
   metric (used by aggregate rollback to compare 24h vs 7d baselines).

We intentionally don't try to be a full StatsD-style buffer — every Phase
C cron is hourly or slower, so the per-call overhead is negligible.

Construction: ``CloudWatchClient.from_settings()`` reads
``settings.AWS_REGION``. Tests can pass a boto3 client directly
(moto-mocked CloudWatch).

All operations are sync. Errors are logged at WARNING and swallowed for
metric *emission* (we never want telemetry to break a refit), but
*propagated* on read paths (callers need to know the baseline is
unavailable).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import boto3
from botocore.exceptions import BotoCoreError, ClientError
from loguru import logger

from kalshibot4.shared.config import settings

KB4_METRIC_NAMESPACE = "KB4/Emos"


@dataclass
class CloudWatchClient:
    """Typed KB4 wrapper around a boto3 CloudWatch client."""

    conn: Any  # boto3 CloudWatch client
    namespace: str = KB4_METRIC_NAMESPACE

    @classmethod
    def from_settings(cls, namespace: str = KB4_METRIC_NAMESPACE) -> CloudWatchClient:
        handle = boto3.client("cloudwatch", region_name=settings.AWS_REGION)
        return cls(conn=handle, namespace=namespace)

    def put_metric(
        self,
        metric_name: str,
        value: float,
        dimensions: dict[str, str] | None = None,
        unit: str = "None",
        timestamp: datetime | None = None,
    ) -> bool:
        """Emit a single CloudWatch datapoint.

        Returns True on success, False on any boto3 error (logged but not
        raised — telemetry must never crash the caller).
        """
        ts = timestamp or datetime.now(UTC)
        dims = [{"Name": k, "Value": v} for k, v in (dimensions or {}).items()]
        try:
            self.conn.put_metric_data(
                Namespace=self.namespace,
                MetricData=[
                    {
                        "MetricName": metric_name,
                        "Dimensions": dims,
                        "Value": float(value),
                        "Unit": unit,
                        "Timestamp": ts,
                    }
                ],
            )
            return True
        except (ClientError, BotoCoreError) as exc:
            # Swallow the full boto error family (incl. NoCredentialsError /
            # EndpointConnectionError) — telemetry must never crash the caller,
            # and these are exactly the dead-CloudWatch / missing-IAM failures
            # the ops-metrics flush is designed to degrade through (a missing
            # datapoint then trips the breaching alarm instead).
            logger.warning(
                "cloudwatch put_metric failed namespace={} name={} err={}",
                self.namespace,
                metric_name,
                exc,
            )
            return False

    def get_metric_average(
        self,
        metric_name: str,
        dimensions: dict[str, str] | None,
        window_hours: int,
        period_seconds: int = 3600,
        end_time: datetime | None = None,
    ) -> float | None:
        """Return the simple average of ``metric_name`` over the last
        ``window_hours`` hours, or ``None`` if no datapoints exist.

        ``period_seconds`` is the CloudWatch aggregation period; default
        1h matches the cadence Phase C reads at.
        """
        end = end_time or datetime.now(UTC)
        start = end - timedelta(hours=window_hours)
        dims = [{"Name": k, "Value": v} for k, v in (dimensions or {}).items()]
        resp = self.conn.get_metric_statistics(
            Namespace=self.namespace,
            MetricName=metric_name,
            Dimensions=dims,
            StartTime=start,
            EndTime=end,
            Period=period_seconds,
            Statistics=["Average"],
        )
        datapoints = resp.get("Datapoints") or []
        if not datapoints:
            return None
        # CloudWatch returns datapoints unordered; for a simple "window
        # average" we take the mean of the per-period averages, which is
        # what callers expect when comparing 24h vs 7d baselines.
        values = [float(dp["Average"]) for dp in datapoints]
        return sum(values) / len(values)
