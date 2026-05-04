"""Per-alarm handlers for the KB4 auto-response dispatcher.

Each handler signature: `(alarm_payload: dict, ctx: Context) -> dict`.
The dict return is logged and stored in the action history table for
observability. Handlers MUST be safe to retry — Lambda may invoke us
twice for the same SNS message under failure.

Handlers post to Slack on every action. The dispatcher also Slack-notifies
when refusing to act due to cooldown/loop guard, so Slack is the
authoritative log of every auto-response decision.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any

import boto3
import urllib.request

LOG = logging.getLogger(__name__)

_ec2 = boto3.client("ec2")
_ssm = boto3.client("ssm")
_sqs = boto3.client("sqs")
_secrets = boto3.client("secretsmanager")


# ---------- Slack ------------------------------------------------------

_slack_webhook_cache: dict[str, str] = {}


def _slack_url(secret_id: str) -> str:
    if secret_id not in _slack_webhook_cache:
        resp = _secrets.get_secret_value(SecretId=secret_id)
        _slack_webhook_cache[secret_id] = resp["SecretString"]
    return _slack_webhook_cache[secret_id]


def _slack(ctx: "Context", text: str, level: str = "info") -> None:
    """Post a message. Best-effort — never raise."""
    icon = {"info": ":information_source:", "warn": ":warning:", "error": ":rotating_light:"}.get(level, ":information_source:")
    payload = {
        "text": f"{icon} *KB4 auto-response* — `{ctx.alarm_name}`\n{text}",
    }
    try:
        url = _slack_url(ctx.slack_webhook_secret_id)
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=4).read()
    except Exception as exc:  # noqa: BLE001
        LOG.warning("slack post failed: %s", exc)


# ---------- Helpers ----------------------------------------------------

def _ssm_run(instance_id: str, commands: list[str], timeout: int = 60) -> dict:
    resp = _ssm.send_command(
        InstanceIds=[instance_id],
        DocumentName="AWS-RunShellScript",
        Parameters={"commands": commands, "executionTimeout": [str(timeout)]},
        TimeoutSeconds=timeout,
    )
    return {"command_id": resp["Command"]["CommandId"]}


# ---------- Handlers ---------------------------------------------------

def notify_only(payload: dict, ctx: "Context") -> dict:
    """Default: post to Slack with a short summary, take no action."""
    summary = (
        f"*Reason:* {payload.get('NewStateReason', 'unknown')}\n"
        f"*Threshold:* {payload.get('Trigger', {}).get('Threshold')} "
        f"({payload.get('Trigger', {}).get('ComparisonOperator')})\n"
        f"*Region:* {payload.get('Region', ctx.region)}"
    )
    _slack(ctx, summary, level="warn")
    return {"action": "notify_only"}


def restart_trading_instance(payload: dict, ctx: "Context") -> dict:
    """Reboot the trading EC2 instance (StatusCheckFailed_Instance)."""
    _ec2.reboot_instances(InstanceIds=[ctx.trading_instance_id])
    _slack(
        ctx,
        f"Rebooted trading instance `{ctx.trading_instance_id}` (instance status check failure).",
        level="warn",
    )
    return {"action": "reboot_instance", "instance_id": ctx.trading_instance_id}


def stop_start_trading_instance(payload: dict, ctx: "Context") -> dict:
    """Stop+start the trading instance (StatusCheckFailed_System forces re-host)."""
    _ec2.stop_instances(InstanceIds=[ctx.trading_instance_id])
    waiter = _ec2.get_waiter("instance_stopped")
    waiter.wait(InstanceIds=[ctx.trading_instance_id], WaiterConfig={"Delay": 15, "MaxAttempts": 30})
    _ec2.start_instances(InstanceIds=[ctx.trading_instance_id])
    _slack(
        ctx,
        f"Stop+start on `{ctx.trading_instance_id}` (system status check failure — forces re-host).",
        level="error",
    )
    return {"action": "stop_start", "instance_id": ctx.trading_instance_id}


def restart_trading_service(payload: dict, ctx: "Context") -> dict:
    """SSM: systemctl restart kb4-trading.service."""
    cmd = _ssm_run(
        ctx.trading_instance_id,
        commands=[
            "systemctl restart kb4-trading.service",
            "sleep 3",
            "journalctl -u kb4-trading --no-pager -n 30 || true",
        ],
        timeout=30,
    )
    _slack(
        ctx,
        f"Restarted `kb4-trading.service` via SSM (no-logs alarm). Command: `{cmd['command_id']}`",
        level="warn",
    )
    return {"action": "ssm_restart_service", "service": "kb4-trading", **cmd}


def restart_ingestion_service(payload: dict, ctx: "Context") -> dict:
    cmd = _ssm_run(
        ctx.ingestion_instance_id,
        commands=[
            "systemctl restart kb4-ingestion.service",
            "sleep 3",
            "journalctl -u kb4-ingestion --no-pager -n 30 || true",
        ],
        timeout=30,
    )
    _slack(
        ctx,
        f"Restarted `kb4-ingestion.service` via SSM. Command: `{cmd['command_id']}`",
        level="warn",
    )
    return {"action": "ssm_restart_service", "service": "kb4-ingestion", **cmd}


def clean_trading_disk(payload: dict, ctx: "Context") -> dict:
    return _clean_disk(ctx.trading_instance_id, ctx)


def clean_ingestion_disk(payload: dict, ctx: "Context") -> dict:
    return _clean_disk(ctx.ingestion_instance_id, ctx)


def _clean_disk(instance_id: str, ctx: "Context") -> dict:
    cmd = _ssm_run(
        instance_id,
        commands=[
            # Vacuum journal to last 2 days.
            "journalctl --vacuum-time=2d || true",
            # Prune /tmp scratch files older than 1 day.
            "find /tmp -maxdepth 2 -name 'kb4_*' -mtime +1 -delete || true",
            # Prune apt caches.
            "apt-get clean || true",
            # Report disk after.
            "df -h /",
        ],
        timeout=60,
    )
    _slack(
        ctx,
        f"Disk cleanup on `{instance_id}` triggered (≥80% used). Command: `{cmd['command_id']}`. "
        "If alarm persists, escalate — the cleanup may not be enough.",
        level="warn",
    )
    return {"action": "ssm_disk_cleanup", "instance_id": instance_id, **cmd}


def redrive_lambda_dlq(payload: dict, ctx: "Context") -> dict:
    """Inspect the first DLQ message and post to Slack. Optional auto-redrive."""
    if not ctx.dlq_url:
        _slack(ctx, "DLQ alarm fired but LAMBDA_DLQ_URL env var is unset — no-op.", level="error")
        return {"action": "noop_no_dlq_url"}

    resp = _sqs.receive_message(QueueUrl=ctx.dlq_url, MaxNumberOfMessages=1, VisibilityTimeout=30, WaitTimeSeconds=1)
    msgs = resp.get("Messages") or []
    if not msgs:
        _slack(ctx, "DLQ alarm fired but receive_message returned empty — likely already drained.", level="info")
        return {"action": "noop_empty_dlq"}

    sample = msgs[0]
    snippet = (sample.get("Body") or "")[:1000]

    if ctx.allow_auto_redrive:
        # Re-publish to the upstream queue (assume same SQS, different queue
        # name without the `-dlq` suffix). This is opt-in via env var because
        # blind redrive can re-trigger a poison-pill loop.
        upstream_url = ctx.dlq_url.replace("-dlq", "")
        _sqs.send_message(QueueUrl=upstream_url, MessageBody=sample.get("Body", ""))
        _sqs.delete_message(QueueUrl=ctx.dlq_url, ReceiptHandle=sample["ReceiptHandle"])
        _slack(
            ctx,
            f"Auto-redrove first DLQ message to `{upstream_url}`. Body snippet:\n```{snippet}```",
            level="warn",
        )
        return {"action": "dlq_redrive", "queue_url": upstream_url}

    _slack(
        ctx,
        f"DLQ has messages — first body snippet (auto-redrive disabled):\n```{snippet}```",
        level="warn",
    )
    return {"action": "dlq_inspected", "snippet_len": len(snippet)}
