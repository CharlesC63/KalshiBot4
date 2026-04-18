"""Typed Redis wrapper for cross-agent state.

`keys` holds the key-building pure functions (no Redis connection needed).
`client` holds `RedisClient`, the typed wrapper every agent uses.
"""

from __future__ import annotations

from . import keys
from .client import RedisClient

__all__ = ["RedisClient", "keys"]
