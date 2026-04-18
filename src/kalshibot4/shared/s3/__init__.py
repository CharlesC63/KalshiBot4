"""Typed S3 wrapper for durable cross-agent state.

`paths` holds pure key-building functions (no boto3 connection needed).
`client` holds `S3Client`, the typed wrapper every agent uses.
"""

from __future__ import annotations

from . import paths
from .client import S3Client

__all__ = ["S3Client", "paths"]
