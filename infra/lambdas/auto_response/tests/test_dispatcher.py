"""Unit tests for the auto-response dispatcher.

These tests stub out boto3 entirely — no AWS calls are made. They verify:
  * routing (exact match, prefix match, fallback)
  * idempotency (cooldown + hourly cap)
  * OK-state messages are no-ops
  * exceptions in one handler don't fail the batch
"""
from __future__ import annotations

import json
import os
import sys
import types
from unittest.mock import MagicMock, patch

import pytest

# Stub boto3 BEFORE the dispatcher imports happen. We replace it with a
# simple module that returns a MagicMock for every client/resource call.
_boto3_stub = types.SimpleNamespace(
    client=MagicMock(return_value=MagicMock()),
    resource=MagicMock(return_value=MagicMock()),
)
sys.modules["boto3"] = _boto3_stub
sys.modules.setdefault("boto3.dynamodb", types.SimpleNamespace())
sys.modules.setdefault(
    "boto3.dynamodb.conditions",
    types.SimpleNamespace(Key=lambda *a, **k: MagicMock()),
)

os.environ.update({
    "AWS_REGION": "us-east-1",
    "TRADING_INSTANCE_ID": "i-0a1a161cc85220ef7",
    "INGESTION_INSTANCE_ID": "i-07d83e38740dcd7c0",
    "LAMBDA_DLQ_URL": "https://sqs.us-east-1.amazonaws.com/569016464204/kb4-lambda-dlq",
    "SLACK_WEBHOOK_SECRET_ID": "kalshibot4-staging/slack_webhook",
    "HISTORY_TABLE_NAME": "kb4-auto-response-history",
})

from infra.lambdas.auto_response import dispatcher, handlers, state  # noqa: E402


def _sns_event(alarm_name: str, new_state: str = "ALARM") -> dict:
    return {
        "Records": [
            {
                "Sns": {
                    "Message": json.dumps({
                        "AlarmName": alarm_name,
                        "NewStateValue": new_state,
                        "NewStateReason": "test fixture",
                        "Region": "us-east-1",
                    })
                }
            }
        ]
    }


def test_route_exact():
    assert dispatcher._route("kb4-trading-no-logs") is handlers.restart_trading_service
    assert dispatcher._route("kb4-ec2-status-instance") is handlers.restart_trading_instance


def test_route_prefix():
    assert dispatcher._route("kb4-lambda-errors-foo") is handlers.notify_only
    assert dispatcher._route("kb4-training-n-below-floor-KATL-min") is handlers.notify_only


def test_route_default_falls_back():
    assert dispatcher._route("totally-unknown-alarm") is handlers.notify_only


def test_ok_state_is_noop():
    """NewStateValue=OK should never trigger a handler."""
    with patch.object(state, "should_act") as mock_should:
        result = dispatcher.lambda_handler(_sns_event("kb4-trading-no-logs", new_state="OK"), None)
    mock_should.assert_not_called()
    assert result == {"results": []}


def test_handler_skipped_when_cooldown_active():
    handler_mock = MagicMock(__name__="restart_trading_service")
    notify_mock = MagicMock(__name__="notify_only")
    with patch.object(state, "should_act", return_value=False), \
         patch.dict(dispatcher.ROUTES, {"kb4-trading-no-logs": handler_mock}), \
         patch.object(handlers, "notify_only", notify_mock):
        result = dispatcher.lambda_handler(_sns_event("kb4-trading-no-logs"), None)
    handler_mock.assert_not_called()
    notify_mock.assert_called_once()
    assert result["results"][0]["action"] == "skipped_cooldown"


def test_handler_runs_and_records_when_clear():
    handler_mock = MagicMock(__name__="restart_trading_service", return_value={"action": "ssm_restart_service"})
    with patch.object(state, "should_act", return_value=True), \
         patch.object(state, "record_action") as mock_record, \
         patch.dict(dispatcher.ROUTES, {"kb4-trading-no-logs": handler_mock}):
        result = dispatcher.lambda_handler(_sns_event("kb4-trading-no-logs"), None)
    handler_mock.assert_called_once()
    mock_record.assert_called_once()
    assert result["results"][0]["outcome"] == {"action": "ssm_restart_service"}


def test_exception_in_handler_doesnt_fail_batch():
    handler_mock = MagicMock(__name__="restart_trading_service", side_effect=RuntimeError("boom"))
    notify_mock = MagicMock(__name__="notify_only")
    with patch.object(state, "should_act", return_value=True), \
         patch.object(state, "record_action"), \
         patch.dict(dispatcher.ROUTES, {"kb4-trading-no-logs": handler_mock}), \
         patch.object(handlers, "notify_only", notify_mock):
        result = dispatcher.lambda_handler(_sns_event("kb4-trading-no-logs"), None)
    notify_mock.assert_called_once()
    assert result["results"][0]["outcome"] == "exception"


def test_invalid_sns_message_is_skipped():
    bad_event = {"Records": [{"Sns": {"Message": "not-json"}}]}
    result = dispatcher.lambda_handler(bad_event, None)
    assert result == {"results": []}
