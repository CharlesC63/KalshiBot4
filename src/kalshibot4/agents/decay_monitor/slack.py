"""Slack webhook poster for critical alpha-decay alerts.

Single `httpx.post` — no retry, no backoff. We run hourly in a Lambda; if
a webhook misfires, the next cycle will re-send for any signal still in
the critical state.
"""

from __future__ import annotations

import httpx
from loguru import logger

from kalshibot4.shared.secrets import resolve_secret_value


def post_critical_decay_alert(
    webhook_url: str,
    signal_id: str,
    live_ic: float,
    baseline_ic: float | None,
) -> bool:
    """Fire a Slack alert for a signal that hit critical decay.

    `webhook_url` may be either a literal Slack URL or a Secrets Manager
    ARN (Terraform injects the ARN in prod).

    Returns True on HTTP 2xx, False otherwise (or when `webhook_url` is
    empty). Never raises.
    """
    webhook_url = resolve_secret_value(webhook_url)
    if not webhook_url:
        logger.warning("Slack webhook unset; skipping critical alert for {}", signal_id)
        return False

    baseline_str = "n/a" if baseline_ic is None else f"{baseline_ic:+.3f}"
    text = (
        f":rotating_light: *Alpha signal critical decay*\n"
        f"• signal: `{signal_id}`\n"
        f"• live IC: `{live_ic:+.3f}`\n"
        f"• baseline IC: `{baseline_str}`\n"
        f"Weight has been zeroed and the signal deactivated."
    )
    payload = {"text": text}

    try:
        response = httpx.post(webhook_url, json=payload, timeout=5.0)
    except httpx.HTTPError as exc:
        logger.warning("Slack post failed for {}: {}", signal_id, exc)
        return False

    if response.status_code >= 300:
        logger.warning(
            "Slack webhook returned {} for {}: {}",
            response.status_code,
            signal_id,
            response.text[:200],
        )
        return False

    return True
