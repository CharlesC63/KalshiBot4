"""Tests for alpha_weights:* hash read/write + legacy string fallback."""

from __future__ import annotations

import json

import fakeredis
import pytest

from kalshibot4.shared.models import SCHEMA_VERSION, AlphaWeightRecord
from kalshibot4.shared.redis import keys as K
from kalshibot4.shared.redis.alpha_weights_hash import (
    hash_to_record_and_extras,
    json_payload_to_hash,
    record_to_hash,
)
from kalshibot4.shared.redis.client import RedisClient


@pytest.fixture
def client() -> RedisClient:
    return RedisClient(conn=fakeredis.FakeRedis(decode_responses=True))


def _record(**overrides) -> AlphaWeightRecord:
    base = dict(
        signal_id="emos_edge",
        weight=0.42,
        is_active=True,
        ic=0.18,
        last_updated_utc="2026-05-03T12:00:00Z",
        source="miner",
        schema_version=SCHEMA_VERSION,
    )
    base.update(overrides)
    return AlphaWeightRecord(**base)


def test_record_to_hash_roundtrip_typical() -> None:
    rec = _record()
    hmap = record_to_hash(rec)
    assert hmap["signal_id"] == "emos_edge"
    assert hmap["is_active"] == "true"
    assert hmap["ic"] == repr(0.18)
    back, extras = hash_to_record_and_extras(hmap)
    assert back == rec
    assert extras == {}


def test_record_to_hash_none_ic_becomes_empty_string() -> None:
    rec = _record(ic=None)
    hmap = record_to_hash(rec)
    assert hmap["ic"] == ""
    back, _ = hash_to_record_and_extras(hmap)
    assert back is not None
    assert back.ic is None


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("true", True), ("True", True), ("1", True), ("yes", True), ("t", True),
        ("false", False), ("False", False), ("0", False), ("no", False), ("", False),
    ],
)
def test_decode_handles_weird_booleans(raw: str, expected: bool) -> None:
    hmap = {
        "signal_id": "x",
        "weight": "0.1",
        "is_active": raw,
        "ic": "0.0",
        "last_updated_utc": "",
        "source": "miner",
        "schema_version": SCHEMA_VERSION,
    }
    rec, _ = hash_to_record_and_extras(hmap)
    assert rec is not None
    assert rec.is_active is expected


def test_decode_handles_unparseable_floats() -> None:
    hmap = {
        "signal_id": "x",
        "weight": "not-a-number",
        "is_active": "true",
        "ic": "garbage",
        "last_updated_utc": "",
        "source": "miner",
        "schema_version": SCHEMA_VERSION,
    }
    rec, _ = hash_to_record_and_extras(hmap)
    assert rec is not None
    assert rec.weight == 0.0
    assert rec.ic is None


def test_decode_empty_hash_returns_none() -> None:
    rec, extras = hash_to_record_and_extras({})
    assert rec is None
    assert extras == {}


def test_decode_missing_signal_id_returns_none() -> None:
    rec, _ = hash_to_record_and_extras({"weight": "0.1", "signal_id": ""})
    assert rec is None


def test_decode_extras_partitioned_off() -> None:
    hmap = record_to_hash(_record(), extras={"probation": True, "intended_weight": 0.5})
    rec, extras = hash_to_record_and_extras(hmap)
    assert rec is not None
    assert extras == {"probation": True, "intended_weight": 0.5}


def test_decode_drops_non_allowlisted_extras() -> None:
    hmap = record_to_hash(_record(), extras={"probation": True, "rogue_field": "x"})
    assert "rogue_field" not in hmap
    assert "probation" in hmap


def test_decode_handles_bytes_keys_and_values() -> None:
    hmap = {
        b"signal_id": b"emos_edge",
        b"weight": b"0.42",
        b"is_active": b"true",
        b"ic": b"0.18",
        b"last_updated_utc": b"2026-05-03T12:00:00Z",
        b"source": b"miner",
        b"schema_version": SCHEMA_VERSION.encode(),
    }
    rec, _ = hash_to_record_and_extras(hmap)
    assert rec is not None
    assert rec.signal_id == "emos_edge"
    assert rec.weight == pytest.approx(0.42)


def test_set_alpha_weight_writes_hash(client: RedisClient) -> None:
    rec = _record()
    client.set_alpha_weight(rec)
    key = K.alpha_weights("emos_edge")
    assert client.conn.type(key) == "hash"
    raw = client.conn.hgetall(key)
    assert raw["signal_id"] == "emos_edge"
    assert raw["is_active"] == "true"


def test_get_alpha_weight_reads_hash_roundtrip(client: RedisClient) -> None:
    rec = _record()
    client.set_alpha_weight(rec)
    got = client.get_alpha_weight("emos_edge")
    assert got == rec


def test_get_alpha_weight_returns_none_for_missing_key(client: RedisClient) -> None:
    assert client.get_alpha_weight("never_existed") is None


def test_get_alpha_weight_returns_none_for_empty_hash(client: RedisClient) -> None:
    key = K.alpha_weights("ghost")
    client.conn.hset(key, mapping={"placeholder": "x"})
    client.conn.hdel(key, "placeholder")
    assert client.get_alpha_weight("ghost") is None


def test_legacy_string_fallback_still_reads(client: RedisClient) -> None:
    rec = _record(signal_id="legacy_signal")
    legacy_payload = {
        "signal_id": rec.signal_id,
        "weight": rec.weight,
        "is_active": rec.is_active,
        "ic": rec.ic,
        "last_updated_utc": rec.last_updated_utc,
        "source": rec.source,
        "schema_version": rec.schema_version,
    }
    client.conn.set(K.alpha_weights(rec.signal_id), json.dumps(legacy_payload))
    got = client.get_alpha_weight(rec.signal_id)
    assert got == rec


def test_set_overwrites_legacy_string_with_hash(client: RedisClient) -> None:
    """A legacy string at the same key must not cause WRONGTYPE on write."""
    rec = _record(signal_id="had_legacy")
    legacy_payload = {
        "signal_id": rec.signal_id,
        "weight": 0.0,
        "is_active": False,
        "ic": None,
        "last_updated_utc": "",
        "source": "miner",
        "schema_version": SCHEMA_VERSION,
    }
    client.conn.set(K.alpha_weights(rec.signal_id), json.dumps(legacy_payload))
    client.set_alpha_weight(rec)
    assert client.conn.type(K.alpha_weights(rec.signal_id)) == "hash"
    assert client.get_alpha_weight(rec.signal_id) == rec


def test_get_all_alpha_weights_mixes_hash_and_legacy(client: RedisClient) -> None:
    hash_rec = _record(signal_id="hash_rec")
    client.set_alpha_weight(hash_rec)

    legacy_rec = _record(signal_id="legacy_rec", weight=0.11)
    legacy_payload = {
        "signal_id": legacy_rec.signal_id,
        "weight": legacy_rec.weight,
        "is_active": legacy_rec.is_active,
        "ic": legacy_rec.ic,
        "last_updated_utc": legacy_rec.last_updated_utc,
        "source": legacy_rec.source,
        "schema_version": legacy_rec.schema_version,
    }
    client.conn.set(K.alpha_weights(legacy_rec.signal_id), json.dumps(legacy_payload))

    out = client.get_all_alpha_weights()
    assert out["hash_rec"] == hash_rec
    assert out["legacy_rec"] == legacy_rec


def test_set_returns_true_on_success(client: RedisClient) -> None:
    assert client.set_alpha_weight(_record()) is True


def test_set_with_extras_persists_status_and_probation(client: RedisClient) -> None:
    rec = _record(signal_id="probation_sig", source="factory")
    assert client.set_alpha_weight(
        rec,
        extras={"status": "probation", "probation": True, "intended_weight": 0.3},
        allow_overwrite_probation=True,
    ) is True
    rec2, extras = client.get_alpha_weight_with_extras("probation_sig")
    assert rec2 == rec
    assert extras["status"] == "probation"
    assert extras["probation"] is True
    assert extras["intended_weight"] == pytest.approx(0.3)


def test_probation_guard_refuses_unauthorised_overwrite(client: RedisClient) -> None:
    """A non-pipeline source must not silently zero a probation record."""
    rec = _record(signal_id="phase3_sig", source="factory")
    client.set_alpha_weight(
        rec,
        extras={"status": "probation"},
        allow_overwrite_probation=True,
    )
    overwrite = AlphaWeightRecord(
        signal_id="phase3_sig",
        weight=0.0,
        is_active=False,
        source="manual",  # whitelisted
    )
    # Even a whitelisted source should be allowed; verify the guard
    # allows whitelisted sources through.
    assert client.set_alpha_weight(overwrite) is True
    # But a non-whitelisted source is refused.
    client.set_alpha_weight(rec, extras={"status": "probation"}, allow_overwrite_probation=True)
    rogue = AlphaWeightRecord(
        signal_id="phase3_sig",
        weight=0.0,
        is_active=False,
        source="restart_rewrite",  # NOT whitelisted
    )
    assert client.set_alpha_weight(rogue) is False
    # Original probation record survives.
    survivor, extras = client.get_alpha_weight_with_extras("phase3_sig")
    assert survivor is not None
    assert survivor.weight == pytest.approx(rec.weight)
    assert extras["status"] == "probation"


def test_probation_guard_bypassed_with_explicit_flag(client: RedisClient) -> None:
    rec = _record(signal_id="manual_sig", source="manual")
    client.set_alpha_weight(rec, extras={"status": "probation"})
    overwrite = AlphaWeightRecord(
        signal_id="manual_sig",
        weight=0.99,
        is_active=False,
        source="restart_rewrite",
    )
    assert client.set_alpha_weight(overwrite, allow_overwrite_probation=True) is True
    assert client.get_alpha_weight("manual_sig").weight == pytest.approx(0.99)


def test_active_record_protected_from_unauthorised_overwrite(client: RedisClient) -> None:
    """An is_active=True record without probation status is still protected."""
    rec = _record(signal_id="live_sig", source="miner", is_active=True)
    client.set_alpha_weight(rec)  # source=miner is whitelisted
    rogue = AlphaWeightRecord(
        signal_id="live_sig",
        weight=0.0,
        is_active=False,
        source="restart_rewrite",
    )
    assert client.set_alpha_weight(rogue) is False
    assert client.get_alpha_weight("live_sig") == rec


def test_get_alpha_weight_with_extras_returns_legacy_extras(client: RedisClient) -> None:
    """Legacy JSON-string keys with extras should still surface them."""
    legacy_payload = {
        "signal_id": "legacy_with_extras",
        "weight": 0.5,
        "is_active": True,
        "ic": 0.1,
        "last_updated_utc": "2026-05-03T12:00:00Z",
        "source": "miner",
        "schema_version": SCHEMA_VERSION,
        "status": "probation",
    }
    client.conn.set(
        K.alpha_weights("legacy_with_extras"), json.dumps(legacy_payload)
    )
    rec, extras = client.get_alpha_weight_with_extras("legacy_with_extras")
    assert rec is not None
    assert extras.get("status") == "probation"


def test_json_payload_to_hash_preserves_extras() -> None:
    payload = {
        "signal_id": "x",
        "weight": 0.5,
        "is_active": True,
        "ic": 0.1,
        "source": "miner",
        "schema_version": SCHEMA_VERSION,
        "probation": True,
        "intended_weight": 0.3,
        "stray_field": "ignored",
    }
    hmap = json_payload_to_hash(payload)
    assert hmap["probation"] == "true"
    assert hmap["intended_weight"] == repr(0.3)
    assert "stray_field" not in hmap
