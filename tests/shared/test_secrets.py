"""Tests for the boot-time Secrets Manager resolver."""

from __future__ import annotations

from collections.abc import Iterator

import boto3
import pytest
from moto import mock_aws

from kalshibot4.shared import secrets as secrets_mod


@pytest.fixture(autouse=True)
def _clear_cache() -> Iterator[None]:
    # lru_cache survives between tests; clear it so inputs don't leak state.
    secrets_mod.resolve_secret_value.cache_clear()
    yield
    secrets_mod.resolve_secret_value.cache_clear()


def test_literal_url_passes_through_unchanged() -> None:
    url = "https://hooks.slack.com/services/AAA/BBB/CCC"
    assert secrets_mod.resolve_secret_value(url) == url


def test_empty_string_passes_through() -> None:
    assert secrets_mod.resolve_secret_value("") == ""


def test_arn_is_resolved_via_secrets_manager() -> None:
    with mock_aws():
        client = boto3.client("secretsmanager", region_name="us-east-1")
        created = client.create_secret(
            Name="kb4/slack-webhook",
            SecretString="https://hooks.slack.com/services/XXX/YYY/ZZZ",
        )
        arn = created["ARN"]

        assert secrets_mod.is_secrets_manager_arn(arn)
        assert secrets_mod.resolve_secret_value(arn) == (
            "https://hooks.slack.com/services/XXX/YYY/ZZZ"
        )


def test_arn_resolution_is_cached_per_process() -> None:
    with mock_aws():
        client = boto3.client("secretsmanager", region_name="us-east-1")
        created = client.create_secret(
            Name="kb4/slack-webhook",
            SecretString="original",
        )
        arn = created["ARN"]

        first = secrets_mod.resolve_secret_value(arn)
        assert first == "original"

        # Rotate the value in Secrets Manager; cached resolver still returns
        # the original until cache is cleared. (That's the point — cold-start
        # resolve once, reuse the URL for the lifetime of the handler.)
        client.put_secret_value(SecretId=arn, SecretString="rotated")

        assert secrets_mod.resolve_secret_value(arn) == "original"

        secrets_mod.resolve_secret_value.cache_clear()
        assert secrets_mod.resolve_secret_value(arn) == "rotated"
