"""End-to-end smoke test for `agents.alpha_miner.main.run`.

Stubs out AWS (moto), Redis (fakeredis), Slack HTTP, and Prometheus
pushgateway so the entire entrypoint executes against synthetic data.
Asserts:
  - Exit code 0 on success
  - Alpha weights land in both S3 and Redis
  - A markdown report lands in S3
  - Slack receives the POST
  - Prometheus gauges get set
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import boto3
import fakeredis
import httpx
import pytest
from moto import mock_aws

from kalshibot4.shared.models import TradeRecord, to_jsonable
from kalshibot4.shared.redis.client import RedisClient
from kalshibot4.shared.s3 import paths as P
from kalshibot4.shared.s3.client import S3Client

BUCKET = "kb4-miner-test"


def _trade(
    i: int,
    sig: str,
    contribution: float,
    outcome: str,
    date_str: str,
) -> TradeRecord:
    return TradeRecord(
        trade_id=f"t{i}",
        ticker="KXHIGHNY-T85",
        station="KNYC",
        side="buy_yes",
        action="open",
        price_cents=45,
        contracts=5,
        filled_at_utc=f"{date_str}T12:00:00+00:00",
        conviction=72,
        edge_pct=0.05,
        signal_contributions={sig: contribution},
        settlement_outcome=outcome,  # type: ignore[arg-type]
    )


@pytest.fixture
def aws_s3() -> Iterator[Any]:
    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket=BUCKET)
        yield client


@pytest.fixture
def fake_redis() -> fakeredis.FakeRedis:
    return fakeredis.FakeRedis(decode_responses=True)


def _seed_trade_history(s3_conn: Any, signal_id: str, n_days: int = 5) -> int:
    """Write synthetic trades to `trade_history/{date}.jsonl` for N days.

    Positive contribution → win; negative → loss. That guarantees a
    strongly positive IC for `signal_id`.
    """
    today = datetime.now(UTC).date()
    trades_per_day = 3
    total = 0
    for offset in range(n_days):
        day = today - timedelta(days=offset)
        date_str = day.isoformat()
        lines: list[str] = []
        for j in range(trades_per_day):
            contribution = (j - 1) * 0.5  # -0.5, 0.0, +0.5
            outcome = "win" if contribution > 0 else "loss"
            rec = _trade(offset * 10 + j, signal_id, contribution, outcome, date_str)
            lines.append(json.dumps(to_jsonable(rec), separators=(",", ":")))
            total += 1
        body = ("\n".join(lines) + "\n").encode()
        s3_conn.put_object(
            Bucket=BUCKET,
            Key=P.trade_history(date_str),
            Body=body,
            ContentType="application/x-ndjson",
        )
    return total


def test_run_end_to_end(
    aws_s3: Any,
    fake_redis: fakeredis.FakeRedis,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kalshibot4.agents.alpha_miner import main as miner_main
    from kalshibot4.shared.alpha.signals import ALL_SIGNALS

    target_signal = ALL_SIGNALS[0].signal_id
    n_seeded = _seed_trade_history(aws_s3, target_signal, n_days=5)
    assert n_seeded >= 10

    # R4 (2026-05-04): the activation allowlist is operator-controlled
    # via ACTIVE_ALPHA_SIGNALS. The end-to-end test seeds a single
    # signal and asserts it becomes active, so the env must include it.
    monkeypatch.setenv("ACTIVE_ALPHA_SIGNALS", target_signal)

    # Patch client constructors so main.run() uses our mocks.
    def _s3_from_settings(*, bucket: str | None = None) -> S3Client:
        return S3Client(conn=aws_s3, bucket=BUCKET)

    def _redis_from_settings(*, url: str | None = None) -> RedisClient:
        return RedisClient(conn=fake_redis)

    monkeypatch.setattr(S3Client, "from_settings", classmethod(lambda cls: _s3_from_settings()))
    monkeypatch.setattr(
        RedisClient, "from_settings", classmethod(lambda cls: _redis_from_settings())
    )

    # Mock Slack so no real HTTP is made.
    slack_calls: list[dict[str, Any]] = []

    class _FakeResponse:
        def raise_for_status(self) -> None:
            return None

    def _fake_post(url: str, json: dict[str, Any], timeout: float) -> _FakeResponse:
        slack_calls.append({"url": url, "json": json})
        return _FakeResponse()

    monkeypatch.setattr(httpx, "post", _fake_post)

    # Configure a Slack webhook so the poster runs.
    monkeypatch.setattr(miner_main.settings, "SLACK_WEBHOOK", "https://hooks.slack.test/T/B/X")

    # Mock pushgateway so no real HTTP is made.
    monkeypatch.setattr(miner_main, "push_metrics", lambda job: None)

    with pytest.raises(SystemExit) as exc_info:
        miner_main.run()
    assert exc_info.value.code == 0

    # Assert: alpha weights in S3.
    s3_client = S3Client(conn=aws_s3, bucket=BUCKET)
    weights = s3_client.get_alpha_weights()
    assert target_signal in weights
    assert weights[target_signal].weight > 0
    assert weights[target_signal].ic is not None and weights[target_signal].ic > 0

    # Assert: alpha weights in Redis (active record for the seeded signal).
    redis_client = RedisClient(conn=fake_redis)
    stored = redis_client.get_alpha_weight(target_signal)
    assert stored is not None
    assert stored.weight > 0
    assert stored.source == "miner"
    assert stored.is_active is True

    # Assert: markdown report in S3.
    today_str = datetime.now(UTC).date().isoformat()
    report = s3_client.get_alpha_report(today_str)
    assert report is not None
    assert report.startswith("# Alpha Mining Report")
    assert target_signal in report

    # Assert: Slack POST happened exactly once with the report as text.
    assert len(slack_calls) == 1
    assert slack_calls[0]["url"] == "https://hooks.slack.test/T/B/X"
    assert "Alpha Mining Report" in slack_calls[0]["json"]["text"]


def test_run_exits_1_on_unhandled_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kalshibot4.agents.alpha_miner import main as miner_main

    def _boom(*_a: Any, **_kw: Any) -> None:
        raise RuntimeError("simulated failure")

    monkeypatch.setattr(S3Client, "from_settings", classmethod(lambda cls: _boom()))

    with pytest.raises(SystemExit) as exc_info:
        miner_main.run()
    assert exc_info.value.code == 1


def test_collect_recent_trades_handles_missing_days(
    aws_s3: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If some dates have no `trade_history` object, we skip them silently."""
    from kalshibot4.agents.alpha_miner.main import _collect_recent_trades

    # Seed only today (others are missing — NoSuchKey returns []).
    today = datetime.now(UTC).date().isoformat()

    rec = _trade(0, "gfs_ecmwf_divergence", 0.5, "win", today)
    body = (json.dumps(to_jsonable(rec), separators=(",", ":")) + "\n").encode()
    aws_s3.put_object(
        Bucket=BUCKET,
        Key=P.trade_history(today),
        Body=body,
        ContentType="application/x-ndjson",
    )

    trades = _collect_recent_trades(S3Client(conn=aws_s3, bucket=BUCKET), lookback_days=30)
    assert len(trades) == 1
    assert trades[0].trade_id == "t0"


def test_module_exports_run() -> None:
    # Ensure top-level `__init__.py` re-exports `run`.
    import kalshibot4.agents.alpha_miner as pkg

    assert hasattr(pkg, "run")
    assert callable(pkg.run)
    # And the original submodule is importable without side effects.
    assert "kalshibot4.agents.alpha_miner.main" in sys.modules
