"""Agent 1 — Ingestion package."""

from __future__ import annotations

from kalshibot4.agents.ingestion.main import main_loop, post_close_loop, run
from kalshibot4.agents.ingestion.post_close import run_post_close

__all__ = ["main_loop", "post_close_loop", "run", "run_post_close"]
