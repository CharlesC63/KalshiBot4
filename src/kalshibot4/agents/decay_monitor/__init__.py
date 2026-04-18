"""Agent 5 — Decay Monitor. Hourly Lambda that rolls live IC and decays
alpha weights in Redis."""

from __future__ import annotations

from .main import handler

__all__ = ["handler"]
