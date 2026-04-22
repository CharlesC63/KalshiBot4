"""Integration test: seed Redis with Track I weights, run the miner
against synthetic trade history, verify NO regression.

This is the last-line-of-defence test. If it ever fails, the miner is
back to wiping live signals.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import boto3
import fakeredis
import httpx
import pytest
from moto import mock_aws

from kalshibot4.shared.models import AlphaWeightRecord, TradeRecord, to_jsonable
from kalshibot4.shared.redis.client import RedisClient
from kalshibot4.shared.s3 import paths as P
from kalshibot4.shared.s3.client import S3Client

BUCKET = "kb4-miner-it"

# The 4 Track I signals that got wiped by the bug; plus emos_edge which
# survived. Mirrors the live Redis state after this morning's band-aid.
TRACK_I_WEIGHTS = {
    "emos_edge": (0.17269, 0.17269, True),
    "opening_odds": (0.22030, 0.22030, True),
    "gfs_ecmwf_divergence": (0.10853, -0.10853, True),
    "nbm_bias": (0.07864, -0.07864, True),
    "metar_momentum": (0.10015, 0.10015, True),
    "asos_rounding": (0.0, 0.0, False),
    "settlement_hour": (0.0, -0.22484, False),
    "intraday_trend": (0.0, -0.19037, False),
    "stale_market_detector": (0.0, -0.41576, False),
}


def _make_trade(
    i: int, sig: str, contribution: float, outcome: str, date_str: str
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
def aws_s3():
    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket=BUCKET)
        yield client


@pytest.fixture
def fake_redis() -> fakeredis.FakeRedis:
    return fakeredis.FakeRedis(decode_responses=True)


def _seed_emos_trades(s3_conn: Any) -> int:
    """Seed 15 days of emos_edge trades with a positive IC signal.

    emos_edge has real history; the other 4 signals have no trades in
    the lookback window (simulating fresh activation).
    """
    from datetime import UTC, datetime, timedelta

    today = datetime.now(UTC).date()
    total = 0
    for offset in range(15):
        day = today - timedelta(days=offset)
        date_str = day.isoformat()
        lines: list[str] = []
        for j in range(3):
            contribution = (j - 1) * 0.5  # -0.5, 0, +0.5
            outcome = "win" if contribution > 0 else "loss"
            rec = _make_trade(
                offset * 10 + j, "emos_edge", contribution, outcome, date_str
            )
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


def _seed_alpha_weights(s3_conn: Any) -> None:
    """Seed S3 alpha_store/weights.json with the Track I band-aid state."""
    records = {}
    for sid, (w, ic, active) in TRACK_I_WEIGHTS.items():
        rec = AlphaWeightRecord(
            signal_id=sid,
            weight=w,
            is_active=active,
            ic=ic,
            last_updated_utc="2026-04-22T12:01:37+00:00",
            source="ic_backtest_20260421_extended_walk_forward_30d",  # type: ignore[arg-type]
        )
        records[sid] = to_jsonable(rec)
    body = json.dumps(records, separators=(",", ":")).encode()
    s3_conn.put_object(
        Bucket=BUCKET,
        Key=P.ALPHA_WEIGHTS_KEY,
        Body=body,
        ContentType="application/json",
    )


def _write_plan(tmp_path: Path) -> Path:
    """Write a minimal plan file matching the live Redis state."""
    records = []
    for sid, (w, ic, active) in TRACK_I_WEIGHTS.items():
        records.append(
            {
                "signal_id": sid,
                "weight": w,
                "is_active": active,
                "ic": ic,
                "source": "ic_backtest_20260421_extended_walk_forward_30d",
            }
        )
    plan = {"generated_utc": "2026-04-22T12:01:37+00:00", "records": records}
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan))
    return plan_path


def test_miner_preserves_track_i_signals(
    aws_s3: Any,
    fake_redis: fakeredis.FakeRedis,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """THE REGRESSION TEST. Seed prod-like state, run the miner, assert
    the 4 Track I signals are still intact."""
    from kalshibot4.agents.alpha_miner import main as miner_main

    _seed_alpha_weights(aws_s3)
    n_trades = _seed_emos_trades(aws_s3)
    assert n_trades >= 30
    plan_path = _write_plan(tmp_path)

    # Seed Redis too (the miner reads S3 old_weights, but the "regression"
    # manifests in Redis so we assert on Redis state post-run).
    rc_seed = RedisClient(conn=fake_redis)
    for sid, (w, ic, active) in TRACK_I_WEIGHTS.items():
        rc_seed.set_alpha_weight(
            AlphaWeightRecord(
                signal_id=sid,
                weight=w,
                is_active=active,
                ic=ic,
                last_updated_utc="2026-04-22T12:01:37+00:00",
                source="ic_backtest_20260421_extended_walk_forward_30d",  # type: ignore[arg-type]
            )
        )

    def _s3(*a, **kw) -> S3Client:
        return S3Client(conn=aws_s3, bucket=BUCKET)

    def _redis(*a, **kw) -> RedisClient:
        return RedisClient(conn=fake_redis)

    monkeypatch.setattr(S3Client, "from_settings", classmethod(lambda cls: _s3()))
    monkeypatch.setattr(
        RedisClient, "from_settings", classmethod(lambda cls: _redis())
    )

    # Stub Slack + pushgateway.
    class _Resp:
        def raise_for_status(self) -> None:
            return None

    monkeypatch.setattr(httpx, "post", lambda *a, **kw: _Resp())
    monkeypatch.setattr(miner_main.settings, "SLACK_WEBHOOK", "https://x/y/z")
    monkeypatch.setattr(miner_main, "push_metrics", lambda job: None)

    with pytest.raises(SystemExit) as exc_info:
        miner_main.run(["--plan", str(plan_path)])
    assert exc_info.value.code == 0

    rc = RedisClient(conn=fake_redis)
    # emos_edge: should be updated (has trades).
    e = rc.get_alpha_weight("emos_edge")
    assert e is not None
    assert e.is_active is True
    assert e.weight > 0
    assert e.source == "miner"

    # The 4 Track I signals MUST NOT have been wiped.
    for sid in (
        "opening_odds",
        "gfs_ecmwf_divergence",
        "nbm_bias",
        "metar_momentum",
    ):
        r = rc.get_alpha_weight(sid)
        assert r is not None, f"{sid} was wiped!"
        expected_w, expected_ic, expected_active = TRACK_I_WEIGHTS[sid]
        assert r.weight == pytest.approx(expected_w, abs=1e-5), (
            f"{sid} weight changed from {expected_w} to {r.weight}"
        )
        assert r.ic == pytest.approx(expected_ic, abs=1e-5), (
            f"{sid} ic changed from {expected_ic} to {r.ic}"
        )
        assert r.is_active is expected_active, (
            f"{sid} is_active flipped from {expected_active} to {r.is_active}"
        )


def test_dry_run_does_not_touch_redis(
    aws_s3: Any,
    fake_redis: fakeredis.FakeRedis,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--dry-run must NOT write to Redis, S3, Slack, or Prometheus."""
    from kalshibot4.agents.alpha_miner import main as miner_main

    _seed_alpha_weights(aws_s3)
    _seed_emos_trades(aws_s3)
    plan_path = _write_plan(tmp_path)

    # Redis is empty. After --dry-run, it must STILL be empty.
    def _s3(*a, **kw) -> S3Client:
        return S3Client(conn=aws_s3, bucket=BUCKET)

    def _redis(*a, **kw) -> RedisClient:
        return RedisClient(conn=fake_redis)

    monkeypatch.setattr(S3Client, "from_settings", classmethod(lambda cls: _s3()))
    monkeypatch.setattr(
        RedisClient, "from_settings", classmethod(lambda cls: _redis())
    )

    slack_calls: list[Any] = []
    monkeypatch.setattr(
        httpx, "post", lambda *a, **kw: slack_calls.append((a, kw)) or None
    )

    pg_calls: list[str] = []
    monkeypatch.setattr(
        miner_main, "push_metrics", lambda job: pg_calls.append(job)
    )

    with pytest.raises(SystemExit) as exc_info:
        miner_main.run(["--dry-run", "--plan", str(plan_path)])
    assert exc_info.value.code == 0

    # Redis has no alpha_weights:* keys post-dry-run.
    assert list(fake_redis.scan_iter(match="alpha_weights:*")) == []

    # No S3 report was written for today.
    from datetime import UTC, datetime

    today = datetime.now(UTC).date().isoformat()
    s3c = S3Client(conn=aws_s3, bucket=BUCKET)
    assert s3c.get_alpha_report(today) is None

    # No Slack call, no pushgateway call.
    assert slack_calls == []
    assert pg_calls == []

    # Stdout had the dry-run summary.
    out = capsys.readouterr().out
    assert "DRY RUN" in out
