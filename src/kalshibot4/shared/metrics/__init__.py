"""Prometheus metric definitions shared across KB4 agents.

Import the specific metric you need (e.g. `TRADING_ORDERS_TOTAL`) — every
KB4 metric is prefixed `kb4_` and defined against the default
prometheus_client registry.
"""

from __future__ import annotations

from . import prometheus

__all__ = ["prometheus"]
