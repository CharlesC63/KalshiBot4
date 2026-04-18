"""Agent 3 — EMOS Refitter package.

Exposes the Lambda `handler` at the package root so deployment can point
at `kalshibot4.agents.emos_refit.handler`.
"""

from __future__ import annotations

from kalshibot4.agents.emos_refit.main import handler, run

__all__ = ["handler", "run"]
