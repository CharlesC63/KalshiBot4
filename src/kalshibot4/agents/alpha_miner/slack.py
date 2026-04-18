"""Slack webhook poster for the alpha miner nightly report.

No retries — the ECS task is retried externally by EventBridge if `run()`
exits non-zero, and Slack webhooks are forgiving of the occasional miss.
Keeping this stateless also keeps the Lambda/ECS cold-start small.
"""

from __future__ import annotations

import httpx
from loguru import logger

from kalshibot4.shared.secrets import resolve_secret_value

# Slack accepts up to 40,000 chars per text block. Miner reports are small
# but we cap to avoid payload-rejected responses on a runaway table.
SLACK_TEXT_CAP = 35_000


def post_to_slack(webhook_url: str, markdown_body: str) -> None:
    """POST the report to a Slack incoming-webhook URL.

    `webhook_url` may be either a literal Slack URL or a Secrets Manager
    ARN (Terraform injects the ARN in prod).

    No-op (with a warning) if `webhook_url` is empty — the miner should
    still write to S3 and emit metrics even without Slack configured.
    Raises on non-2xx HTTP response so `main.run()` can exit non-zero.
    """
    webhook_url = resolve_secret_value(webhook_url)
    if not webhook_url:
        logger.warning("Slack webhook not configured; skipping Slack post")
        return

    text = markdown_body[:SLACK_TEXT_CAP]
    response = httpx.post(
        webhook_url,
        json={"text": text},
        timeout=10.0,
    )
    response.raise_for_status()
    logger.info(f"Posted alpha mining report to Slack ({len(text)} chars)")
