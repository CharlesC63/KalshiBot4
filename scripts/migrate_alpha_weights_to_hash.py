"""Migrate every ``alpha_weights:*`` Redis key to the hash schema.

Background
----------
The retrofit in ``shared/redis/client.py`` switched ``alpha_weights:*``
writes from JSON strings to Redis hashes. The reader is
backwards-compatible: if a key is still a ``string`` type it parses the
JSON and logs a warning. This script performs the one-time cleanup so
every key is a hash, removing the fallback path from ops scope.

Behaviour
---------
* ``--dry-run`` (default) — scan the cluster, print what would change,
  DO NOT mutate.
* ``--apply`` — actually rewrite each legacy key as a hash. Uses the
  pure serialisation helper :func:`json_payload_to_hash` so the new
  hash carries identical data (including extras like ``status`` and
  ``probation``).
* Idempotent — hashes already in the new schema are left alone.
* Audit — every run writes a JSON report to
  ``data/factory/alpha_weights_migration_<UTC timestamp>.json`` with the
  full before/after picture and the decision for each key.

Invocation (sandbox, dry-run only):
    cd /home/user/workspace/kb4 && set -a && . .env.local && set +a
    .venv/bin/python scripts/migrate_alpha_weights_to_hash.py --dry-run

Invocation (EC2, after deploy):
    cd /opt/kalshibot4 && source .venv/bin/activate
    python scripts/migrate_alpha_weights_to_hash.py --apply

This script never calls ``set_alpha_weight`` — it bypasses the
probation guard by design, because the whole point of the migration is
to preserve existing records (including active + probation ones).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from kalshibot4.shared.config import settings
from kalshibot4.shared.redis import keys as K
from kalshibot4.shared.redis.alpha_weights_hash import json_payload_to_hash
from kalshibot4.shared.redis.client import RedisClient

logger = logging.getLogger("migrate_alpha_weights_to_hash")

AUDIT_DIR = Path("data/factory")


def _ts_suffix() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def _scan(rc: RedisClient) -> list[str]:
    """Return every signal_id present under the alpha_weights prefix."""
    pattern = f"{K.ALPHA_WEIGHTS_PREFIX}*"
    out: list[str] = []
    for key in rc.conn.scan_iter(match=pattern):
        key_str = key.decode() if isinstance(key, bytes) else key
        out.append(key_str[len(K.ALPHA_WEIGHTS_PREFIX) :])
    return out


def _key_type(rc: RedisClient, key: str) -> str:
    raw = rc.conn.type(key)
    if isinstance(raw, bytes):
        raw = raw.decode()
    return raw or "none"


def _migrate_one(rc: RedisClient, signal_id: str, apply: bool) -> dict[str, Any]:
    """Inspect + optionally rewrite one key. Returns the audit entry."""
    key = K.alpha_weights(signal_id)
    ktype = _key_type(rc, key)
    entry: dict[str, Any] = {
        "signal_id": signal_id,
        "key": key,
        "before_type": ktype,
        "action": "noop",
        "ok": True,
    }
    if ktype == "hash":
        entry["action"] = "noop_already_hash"
        return entry
    if ktype == "none":
        entry["action"] = "noop_missing"
        return entry
    if ktype != "string":
        entry["ok"] = False
        entry["action"] = f"skip_unsupported_type_{ktype}"
        logger.warning("Unsupported type %s at %s — skipping", ktype, key)
        return entry

    raw_value = rc.conn.get(key)
    if isinstance(raw_value, bytes):
        raw_value = raw_value.decode()
    entry["legacy_payload_str"] = raw_value
    try:
        payload = json.loads(raw_value) if raw_value else None
    except Exception as exc:
        entry["ok"] = False
        entry["action"] = "skip_json_decode_error"
        entry["error"] = str(exc)
        logger.error("JSON decode failed for %s: %s", key, exc)
        return entry
    if not isinstance(payload, dict):
        entry["ok"] = False
        entry["action"] = "skip_payload_not_object"
        logger.error("Payload at %s is not a dict — skipping", key)
        return entry
    entry["legacy_payload"] = payload
    try:
        hmap = json_payload_to_hash(payload)
    except Exception as exc:
        entry["ok"] = False
        entry["action"] = "skip_hash_serialise_error"
        entry["error"] = str(exc)
        logger.error("Hash serialise failed for %s: %s", key, exc)
        return entry
    entry["new_hash_map"] = hmap
    if not apply:
        entry["action"] = "would_rewrite"
        return entry

    existing_ttl = rc.conn.ttl(key)
    target_ttl = (
        existing_ttl
        if isinstance(existing_ttl, int) and existing_ttl > 0
        else settings.REDIS_TTL_ALPHA_WEIGHTS
    )
    try:
        pipe = rc.conn.pipeline()
        pipe.delete(key)
        pipe.hset(key, mapping=hmap)
        pipe.expire(key, target_ttl)
        pipe.execute()
    except Exception as exc:
        entry["ok"] = False
        entry["action"] = "apply_failed"
        entry["error"] = str(exc)
        logger.error("Apply failed for %s: %s", key, exc)
        return entry
    entry["action"] = "rewritten"
    entry["ttl_applied_seconds"] = target_ttl
    entry["after_type"] = _key_type(rc, key)
    return entry


def _write_audit(report: dict[str, Any]) -> Path:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    path = AUDIT_DIR / f"alpha_weights_migration_{_ts_suffix()}.json"
    path.write_text(json.dumps(report, indent=2, default=str))
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    grp = parser.add_mutually_exclusive_group()
    grp.add_argument(
        "--dry-run",
        action="store_true",
        help="Scan and report, but do NOT mutate Redis (default).",
    )
    grp.add_argument(
        "--apply",
        action="store_true",
        help="Rewrite every legacy JSON string key as a hash.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    apply = bool(args.apply)
    if not apply and not args.dry_run:
        logger.info("No mode flag given; defaulting to --dry-run.")

    rc = RedisClient.from_settings()
    signal_ids = _scan(rc)
    logger.info(
        "Found %d alpha_weights:* key(s) in %s",
        len(signal_ids),
        getattr(settings, "REDIS_URL", "<redis>"),
    )

    entries: list[dict[str, Any]] = []
    for sid in sorted(signal_ids):
        entries.append(_migrate_one(rc, sid, apply=apply))

    summary = {
        "mode": "apply" if apply else "dry_run",
        "total_keys": len(entries),
        "already_hash": sum(1 for e in entries if e["action"] == "noop_already_hash"),
        "legacy_string_total": sum(1 for e in entries if e.get("before_type") == "string"),
        "would_rewrite": sum(1 for e in entries if e["action"] == "would_rewrite"),
        "rewritten": sum(1 for e in entries if e["action"] == "rewritten"),
        "failed": sum(1 for e in entries if not e["ok"]),
    }
    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "summary": summary,
        "entries": entries,
    }
    audit_path = _write_audit(report)
    logger.info("Summary: %s", summary)
    logger.info("Audit written to %s", audit_path)

    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
