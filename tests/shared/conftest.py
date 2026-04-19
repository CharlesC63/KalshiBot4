"""Shared pytest fixtures for `tests/shared/`.

Autouse fixtures here apply to every test collected under this
directory. CI runners occasionally boot without AWS_DEFAULT_REGION set,
which causes boto3/secrets-manager code paths to raise
`NoRegionError` — unrelated to whatever the test is actually asserting.
We default the region to us-east-1 so those tests exercise the real
logic instead of crashing on environment shape.
"""

from __future__ import annotations

import os

import pytest


@pytest.fixture(autouse=True)
def _set_aws_default_region(monkeypatch: pytest.MonkeyPatch) -> None:
    if "AWS_DEFAULT_REGION" not in os.environ:
        monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
