"""Boot-time resolver for values that can be either a literal string or a
Secrets Manager ARN.

Terraform injects some env vars (e.g. `SLACK_WEBHOOK`) as the ARN of a
Secrets Manager entry so the plaintext never sits in the Lambda config.
Code paths that just want the value — `slack.py`, Kalshi boot — call
`resolve_secret_value` and get the same plaintext string in dev (where
the env var is already the URL) and prod (where it's an ARN).

The cache is per-process: a warm Lambda will hit Secrets Manager once.
"""

from __future__ import annotations

from functools import lru_cache

import boto3

SECRETS_MANAGER_ARN_PREFIX = "arn:aws:secretsmanager:"


def is_secrets_manager_arn(value: str) -> bool:
    return value.startswith(SECRETS_MANAGER_ARN_PREFIX)


@lru_cache(maxsize=32)
def resolve_secret_value(value: str) -> str:
    """Return the literal string if `value` isn't an ARN, else fetch it.

    Empty inputs pass through unchanged so callers can keep their own
    "unset → skip" semantics (e.g. Slack posters log-and-noop when the
    webhook is empty).
    """
    if not value or not is_secrets_manager_arn(value):
        return value

    client = boto3.client("secretsmanager")
    response = client.get_secret_value(SecretId=value)
    return response["SecretString"]
