"""Kalshi REST + WebSocket client.

Re-exports the public surface so callers can write:
    from kalshibot4.shared.kalshi import KalshiMarket, place_order, KalshiWSClient
"""

from kalshibot4.shared.kalshi.client import (
    KalshiMarket,
    KalshiOrderbookStream,
    Orderbook,
    OrderResponse,
    Position,
    TokenBucketRateLimiter,
    Trade,
    cancel_order,
    discover_active_markets,
    discover_markets_for_stations,
    get_balance,
    get_market,
    get_market_history,
    get_orderbook,
    get_positions,
    get_trades,
    place_order,
)
from kalshibot4.shared.kalshi.ws import KalshiWSClient

__all__ = [
    # REST data types
    "KalshiMarket",
    "KalshiOrderbookStream",
    # WebSocket clients
    "KalshiWSClient",
    "OrderResponse",
    "Orderbook",
    "Position",
    "TokenBucketRateLimiter",
    "Trade",
    "cancel_order",
    "discover_active_markets",
    "discover_markets_for_stations",
    "get_balance",
    # REST functions
    "get_market",
    "get_market_history",
    "get_orderbook",
    "get_positions",
    "get_trades",
    "place_order",
]
