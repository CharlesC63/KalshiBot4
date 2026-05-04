"""Hash-schema (de)serialisation for ``alpha_weights:{signal_id}``.

Before this module the trading bot wrote `alpha_weights:*` as JSON strings
and a handful of ops scripts wrote them as Redis hashes — leading to
`WRONGTYPE` errors whenever a consumer used the wrong accessor. We
consolidate on **hashes** (Redis ``HASH`` type) because:

* Field-level updates are cheaper than a full JSON parse/serialize round
  trip, and the trading loop reads thousands of these per decision window.
* Hashes play nicely with ``HGETALL`` + ``HSET`` and make per-field
  observability (``HGET alpha_weights:foo weight``) trivial.
* They carry arbitrary extra fields (``status``, ``notes``,
  ``probation``, ``activated_at``, ``probation_ends_at``,
  ``intended_weight``) that Phase 3 introduced without requiring a
  dataclass change.

Functions here are pure — they never touch Redis — so both the
production writer and the migration script can use them.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from kalshibot4.shared.models import AlphaWeightRecord

logger = logging.getLogger(__name__)

# Fields we tolerate beyond ``AlphaWeightRecord.__dataclass_fields__``.
# Kept as a documented allowlist so a typo in an upstream writer doesn't
# silently land in a live Redis key.
EXTRA_ALLOWED_FIELDS = frozenset(
    {
        # Phase 3 factory / probation metadata.
        "status",
        "notes",
        "probation",
        "probation_ends_at",
        "activated_at",
        "intended_weight",
        # Deactivation audit trail (set by scripts/deactivate_phase3.py).
        "source_suffix",
    }
)


# Subset of fields stored as Python bools.
_BOOL_FIELDS = frozenset({"is_active", "probation"})
# Subset stored as floats.
_FLOAT_FIELDS = frozenset({"weight", "ic", "intended_weight"})


def _coerce_bool(raw: str | bytes | bool | int | None) -> bool:
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return False
    if isinstance(raw, bytes):
        raw = raw.decode()
    if isinstance(raw, str):
        return raw.lower() in {"1", "true", "yes", "t"}
    return bool(raw)


def _coerce_float(raw: str | bytes | float | int | None) -> float | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw)
    if isinstance(raw, bytes):
        raw = raw.decode()
    if isinstance(raw, str):
        if raw.lower() in {"none", "null", "nan"}:
            return None
        try:
            return float(raw)
        except ValueError:
            return None
    return None


def record_to_hash(record: AlphaWeightRecord, extras: dict[str, Any] | None = None) -> dict[str, str]:
    """Serialize an ``AlphaWeightRecord`` (+ optional extras) into a hash map.

    Every value is stringified so the result is a Redis-native
    ``Mapping[str, str]``; ``None`` ic values become the empty string
    (parsed back to ``None`` on read).
    """
    out: dict[str, str] = {
        "signal_id": record.signal_id,
        "weight": repr(float(record.weight)),
        "is_active": "true" if record.is_active else "false",
        "ic": "" if record.ic is None else repr(float(record.ic)),
        "last_updated_utc": record.last_updated_utc or "",
        "source": record.source,
        "schema_version": record.schema_version,
    }
    if extras:
        for k, v in extras.items():
            if k not in EXTRA_ALLOWED_FIELDS:
                logger.debug("Dropping non-allowlisted extra field %r on alpha_weights hash", k)
                continue
            if v is None:
                out[k] = ""
            elif isinstance(v, bool):
                out[k] = "true" if v else "false"
            elif isinstance(v, (int, float)):
                out[k] = repr(v)
            else:
                out[k] = str(v)
    return out


def hash_to_record_and_extras(
    hmap: dict[str, Any],
) -> tuple[AlphaWeightRecord | None, dict[str, Any]]:
    """Inverse of :func:`record_to_hash`.

    Returns ``(record, extras)``. Extras is ``{}`` if no non-dataclass
    fields are present. Returns ``(None, {})`` if the hash is empty or
    lacks ``signal_id`` (treated as a missing key).
    """
    if not hmap:
        return None, {}
    # Normalise bytes keys/values from non-decode_responses clients.
    norm: dict[str, Any] = {}
    for k, v in hmap.items():
        if isinstance(k, bytes):
            k = k.decode()
        if isinstance(v, bytes):
            v = v.decode()
        norm[k] = v

    if "signal_id" not in norm or not norm["signal_id"]:
        return None, {}

    fields = AlphaWeightRecord.__dataclass_fields__
    kwargs: dict[str, Any] = {}
    for name in fields:
        if name not in norm:
            continue
        raw = norm[name]
        if name in _FLOAT_FIELDS:
            kwargs[name] = _coerce_float(raw)
        elif name in _BOOL_FIELDS:
            kwargs[name] = _coerce_bool(raw)
        else:
            kwargs[name] = raw
    # `weight` is a non-optional float on the dataclass \u2014 coerce to 0.0 if missing.
    if "weight" not in kwargs or kwargs.get("weight") is None:
        kwargs["weight"] = 0.0
    # `ic` is optional; left as None if absent.
    try:
        record = AlphaWeightRecord(**kwargs)
    except TypeError as exc:
        logger.warning("Failed to build AlphaWeightRecord from hash %r: %s", norm, exc)
        return None, {}

    extras = {k: v for k, v in norm.items() if k not in fields}
    # Coerce known extras back to typed shapes.
    if "probation" in extras:
        extras["probation"] = _coerce_bool(extras["probation"])
    if "intended_weight" in extras:
        extras["intended_weight"] = _coerce_float(extras["intended_weight"])
    return record, extras


def json_payload_to_hash(payload: dict[str, Any]) -> dict[str, str]:
    """Translate a legacy JSON-string payload into the hash map shape.

    Used by the migration script; unknown extra fields are kept if
    allowlisted, otherwise dropped with a debug log so migrations are
    reproducible even when ops have sprinkled ad-hoc keys.
    """
    fields = AlphaWeightRecord.__dataclass_fields__
    rec_kwargs: dict[str, Any] = {}
    extras: dict[str, Any] = {}
    for k, v in payload.items():
        if k in fields:
            if k in _FLOAT_FIELDS:
                rec_kwargs[k] = _coerce_float(v)
            elif k in _BOOL_FIELDS:
                rec_kwargs[k] = _coerce_bool(v)
            else:
                rec_kwargs[k] = v
        else:
            extras[k] = v
    if "weight" not in rec_kwargs or rec_kwargs.get("weight") is None:
        rec_kwargs["weight"] = 0.0
    if "signal_id" not in rec_kwargs:
        raise ValueError(f"Legacy payload missing signal_id: {payload!r}")
    record = AlphaWeightRecord(**rec_kwargs)
    return record_to_hash(record, extras)


__all__ = [
    "EXTRA_ALLOWED_FIELDS",
    "hash_to_record_and_extras",
    "json_payload_to_hash",
    "record_to_hash",
]
