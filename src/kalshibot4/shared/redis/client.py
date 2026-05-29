"""Typed Redis wrapper for KB4.

One entry point (`RedisClient`) that encapsulates the typed get/set
methods each agent needs. JSON (de)serialization goes through
`shared.models.to_jsonable` so every payload carries `schema_version`.

Construction: `RedisClient.from_settings()` reads `settings.REDIS_URL`.
Tests can pass a `redis.Redis` instance directly (e.g. fakeredis or a
docker-compose Redis on localhost).

Not async yet — Agent 2's trading loop can wrap these calls in
`asyncio.to_thread`. If that becomes a bottleneck, we'll add an
`AsyncRedisClient` that delegates to `redis.asyncio.Redis` with the
same keys/serializers.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, cast

import redis

from kalshibot4.shared.config import settings
from kalshibot4.shared.models import (
    SCHEMA_VERSION,
    SCHEMA_VERSION_V2,
    AlphaWeightRecord,
    CalibratedForecast,
    EMOSParams,
    EMOSParamsV2,
    MetarObs,
    TradeRecord,
    to_jsonable,
)

from . import keys as K
from .alpha_weights_hash import (
    hash_to_record_and_extras,
    record_to_hash,
)

logger = logging.getLogger(__name__)

# Identifiers used by `set_alpha_weight` to decide whether a caller may
# overwrite a record that is currently on probation or active. The factory
# pipeline and the miner/decay-monitor set ``source`` to one of these when
# they write; startup-rewrite code paths (``apply_extended_alpha_weights``
# etc.) leave ``source`` as whatever is in the plan, which is typically
# the factory tag and is also whitelisted.
_PROTECTED_WRITE_SOURCES: frozenset[str] = frozenset(
    {
        "miner",
        "decay_monitor",
        "factory",
        "auto_activate",
        "promote_probation",
        "health_check",
        "holdout_validator",
        "manual",
    }
)


def _dumps(obj: Any) -> str:
    return json.dumps(to_jsonable(obj), separators=(",", ":"))


def _loads(raw: Any) -> Any:
    if raw is None:
        return None
    if isinstance(raw, bytes):
        raw = raw.decode()
    return json.loads(raw)


def _check_schema(payload: dict[str, Any], key: str) -> bool:
    version = payload.get("schema_version")
    if version is None:
        logger.warning("Redis payload %s has no schema_version; accepting", key)
        return True
    if version != SCHEMA_VERSION:
        logger.warning(
            "Redis payload %s schema_version=%s != expected %s; skipping",
            key,
            version,
            SCHEMA_VERSION,
        )
        return False
    return True


@dataclass
class RedisClient:
    """Typed KB4 wrapper around a `redis.Redis` handle."""

    conn: redis.Redis

    @classmethod
    def from_settings(cls, url: str | None = None) -> RedisClient:
        handle = redis.Redis.from_url(
            url or settings.REDIS_URL,
            decode_responses=True,
        )
        return cls(conn=handle)

    # ---- Calibrated forecast (Agent 1 → Agent 2, 4) ----

    def get_calibrated_forecast(
        self,
        station: str,
        target: str,
        valid_date: str,
    ) -> CalibratedForecast | None:
        """Read the per-day calibrated forecast for ``(station, target, valid_date)``.

        ``valid_date`` is a required ISO ``YYYY-MM-DD`` string. No fallback to
        the legacy date-less key is performed: a miss returns ``None``.
        """
        key = K.ensemble(station, target, valid_date)
        payload = _loads(self.conn.get(key))
        if not payload or not _check_schema(payload, key):
            return None
        params = payload.get("params_used") or {}
        return CalibratedForecast(
            mu_cal=payload["mu_cal"],
            sigma_cal=payload["sigma_cal"],
            params_used=EMOSParams(
                **{k: v for k, v in params.items() if k in EMOSParams.__dataclass_fields__}
            ),
            valid_date=payload.get("valid_date", ""),
            station=payload.get("station", station),
            grand_ensemble_mean=payload.get("grand_ensemble_mean", 0.0),
            grand_ensemble_std=payload.get("grand_ensemble_std", 0.0),
        )

    def set_calibrated_forecast(
        self,
        forecast: CalibratedForecast,
        target: str,
    ) -> None:
        """Write the per-day calibrated forecast.

        The Redis key is derived from ``forecast.valid_date`` to guarantee the
        writer and reader agree on which day the forecast belongs to. An empty
        ``valid_date`` is treated as a programmer error and raises
        ``ValueError`` — ingestion must populate it from ``EnsembleKey.valid_date``
        before publishing (see ``emos_predict._predict_one``).
        """
        if not forecast.valid_date:
            raise ValueError(
                "set_calibrated_forecast: CalibratedForecast.valid_date is empty - "
                "ingestion must set it from EnsembleKey.valid_date before publishing."
            )
        key = K.ensemble(forecast.station, target, forecast.valid_date)
        self.conn.set(key, _dumps(forecast), ex=settings.REDIS_TTL_ENSEMBLE)

    # ---- METAR history (Agent 1 → Agent 2, 4) ----

    def get_metar(self, station: str) -> list[MetarObs]:
        raw = self.conn.get(K.metar(station))
        payload = _loads(raw)
        if not payload:
            return []
        obs_list = payload if isinstance(payload, list) else []
        return [self._hydrate_metar(obs) for obs in obs_list if _check_schema(obs, "metar")]

    def set_metar_history(self, station: str, observations: list[MetarObs]) -> None:
        key = K.metar(station)
        serialized = [to_jsonable(o) for o in observations]
        self.conn.set(
            key, json.dumps(serialized, separators=(",", ":")), ex=settings.REDIS_TTL_METAR
        )

    @staticmethod
    def _hydrate_metar(obs: dict[str, Any]) -> MetarObs:
        from datetime import datetime

        obs_time = obs["obs_time_utc"]
        if isinstance(obs_time, str):
            obs_time = datetime.fromisoformat(obs_time)
        return MetarObs(
            station=obs["station"],
            obs_time_utc=obs_time,
            temp_f=obs["temp_f"],
            dewpoint_f=obs["dewpoint_f"],
            raw_metar=obs["raw_metar"],
            is_speci=obs.get("is_speci", False),
            wind_speed_kt=obs.get("wind_speed_kt"),
            wind_dir_deg=obs.get("wind_dir_deg"),
            visibility_sm=obs.get("visibility_sm"),
        )

    # ---- EMOS params (Agent 3 → Agent 1, 4) ----

    def get_emos_params(self, station: str, target: str) -> EMOSParams | None:
        key = K.emos_params(station, target)
        payload = _loads(self.conn.get(key))
        if not payload or not _check_schema(payload, key):
            return None
        return EMOSParams(
            **{k: v for k, v in payload.items() if k in EMOSParams.__dataclass_fields__}
        )

    def set_emos_params(self, params: EMOSParams) -> None:
        key = K.emos_params(params.station, params.target)
        self.conn.set(key, _dumps(params), ex=settings.REDIS_TTL_EMOS_PARAMS)

    # ---- EMOS candidate params (Agent 3 → calibration-audit promotion) ----
    # The latest candidate fit for a (station, target). Written by emos_refit
    # instead of the canonical key when the promotion gate is enabled; the
    # audit Lambda reads it, verifies it, and only then publishes canonical.

    def get_emos_params_candidate(self, station: str, target: str) -> EMOSParams | None:
        key = K.emos_params_candidate(station, target)
        payload = _loads(self.conn.get(key))
        if not payload or not _check_schema(payload, key):
            return None
        return EMOSParams(
            **{k: v for k, v in payload.items() if k in EMOSParams.__dataclass_fields__}
        )

    def set_emos_params_candidate(self, params: EMOSParams) -> None:
        key = K.emos_params_candidate(params.station, params.target)
        self.conn.set(key, _dumps(params), ex=settings.REDIS_TTL_EMOS_PARAMS)

    # ---- EMOS params v2 (Agent 3 → Agent 1, 4) ----
    # Separate key family (`emos_params_v2:`) so v1 consumers continue to
    # read 4-param payloads untouched while v2-aware consumers read the
    # 10-param seasonal / Stage-1+ coefficients.

    def get_emos_params_v2(self, station: str, target: str) -> EMOSParamsV2 | None:
        key = K.emos_params_v2(station, target)
        payload = _loads(self.conn.get(key))
        if not payload:
            return None
        version = payload.get("schema_version")
        if version is not None and version != SCHEMA_VERSION_V2:
            logger.warning(
                "Redis payload %s schema_version=%s != expected %s; skipping",
                key,
                version,
                SCHEMA_VERSION_V2,
            )
            return None
        return EMOSParamsV2(
            **{k: v for k, v in payload.items() if k in EMOSParamsV2.__dataclass_fields__}
        )

    def set_emos_params_v2(self, params: EMOSParamsV2) -> None:
        key = K.emos_params_v2(params.station, params.target)
        self.conn.set(key, _dumps(params), ex=settings.REDIS_TTL_EMOS_PARAMS)

    def set_emos_params_v2_with_provenance(
        self, params: EMOSParamsV2, provenance: dict[str, Any]
    ) -> None:
        """Write v2 params with a `_provenance` breadcrumb merged into the JSON.

        The `EMOSParamsV2` dataclass does not declare `_provenance` as a field
        (by design — it is a side-channel breadcrumb). `to_jsonable` strips
        non-dataclass fields, so we merge the dict here after serialising.
        """
        key = K.emos_params_v2(params.station, params.target)
        payload = to_jsonable(params)
        if not isinstance(payload, dict):  # pragma: no cover - defensive
            payload = {}
        payload["_provenance"] = provenance
        self.conn.set(
            key,
            json.dumps(payload, separators=(",", ":")),
            ex=settings.REDIS_TTL_EMOS_PARAMS,
        )

    def get_emos_params_v2_raw(self, station: str, target: str) -> dict[str, Any] | None:
        """Return the raw v2 JSON payload (including `_provenance`) or None.

        Typed `get_emos_params_v2` drops non-dataclass keys such as
        `_provenance`; callers that need to gate on provenance (e.g. the
        refit Lambda's overwrite-protection check) use this instead.
        """
        key = K.emos_params_v2(station, target)
        payload = _loads(self.conn.get(key))
        if not isinstance(payload, dict):
            return None
        return payload

    # ---- Alpha weights (Agent 4, 5 → Agent 2) ----
    #
    # Stored as Redis **hashes** (consolidated from an earlier JSON/hash
    # mix that caused WRONGTYPE errors). See `alpha_weights_hash.py` for
    # the (de)serialisation contract.

    def _read_alpha_hash(self, signal_id: str) -> tuple[AlphaWeightRecord | None, dict[str, Any]]:
        key = K.alpha_weights(signal_id)
        key_type = None
        try:
            raw_type = self.conn.type(key)
            if isinstance(raw_type, bytes):
                raw_type = raw_type.decode()
            key_type = raw_type
        except Exception as exc:
            logger.debug("TYPE %s failed: %s", key, exc)
        if key_type in ("none", None):
            return None, {}
        if key_type == "hash":
            hmap = cast("dict[Any, Any]", self.conn.hgetall(key))
            return hash_to_record_and_extras(hmap)
        if key_type == "string":
            # Legacy JSON string still present — parse it, but log so ops
            # can run the migration script.
            payload = _loads(self.conn.get(key))
            if not payload or not _check_schema(payload, key):
                return None, {}
            fields = AlphaWeightRecord.__dataclass_fields__
            rec = AlphaWeightRecord(
                **{k: v for k, v in payload.items() if k in fields}
            )
            extras = {k: v for k, v in payload.items() if k not in fields}
            logger.warning(
                "alpha_weights key %s still a legacy JSON string — run migrate_alpha_weights_to_hash.py",
                key,
            )
            return rec, extras
        logger.warning("Unexpected type %r at %s; skipping", key_type, key)
        return None, {}

    def get_alpha_weight(self, signal_id: str) -> AlphaWeightRecord | None:
        rec, _extras = self._read_alpha_hash(signal_id)
        return rec

    def get_alpha_weight_with_extras(
        self, signal_id: str
    ) -> tuple[AlphaWeightRecord | None, dict[str, Any]]:
        """Return the record plus any non-dataclass fields (status, notes, …).

        The trading loop uses :meth:`get_alpha_weight`; the factory /
        probation-protection path needs to inspect ``status`` too, so it
        uses this.
        """
        return self._read_alpha_hash(signal_id)

    def set_alpha_weight(
        self,
        record: AlphaWeightRecord,
        *,
        extras: dict[str, Any] | None = None,
        allow_overwrite_probation: bool = False,
    ) -> bool:
        """Write a hash-encoded record to ``alpha_weights:{signal_id}``.

        Returns ``True`` if the write landed; ``False`` if a probation-
        protection guard refused it. The guard fires when:

          * an existing record has ``status == "probation"`` *or*
            ``is_active == True``, **and**
          * the incoming write is NOT from a known pipeline source
            (miner / decay_monitor / factory / manual), **and**
          * ``allow_overwrite_probation`` is ``False`` (the default).

        This is what stops a bot-restart code path from silently zeroing
        Phase 3 probation weights. The miner, decay monitor, and factory
        scripts opt in by passing ``allow_overwrite_probation=True`` or
        by setting ``source`` to one of the known pipeline tags.
        """
        key = K.alpha_weights(record.signal_id)
        # Probation / active protection.
        if not allow_overwrite_probation:
            try:
                existing, existing_extras = self._read_alpha_hash(record.signal_id)
            except Exception:
                existing, existing_extras = None, {}
            if existing is not None:
                status = str(existing_extras.get("status", "") or "").lower()
                is_probation = (
                    status == "probation"
                    or bool(existing_extras.get("probation", False))
                )
                is_active_existing = bool(existing.is_active)
                new_source = (record.source or "").lower()
                source_whitelisted = any(
                    tag in new_source for tag in _PROTECTED_WRITE_SOURCES
                )
                if (is_probation or is_active_existing) and not source_whitelisted:
                    logger.warning(
                        "Refusing to overwrite alpha_weights:%s (status=%s, "
                        "is_active=%s) from source=%r — pass "
                        "allow_overwrite_probation=True or use a whitelisted source.",
                        record.signal_id,
                        status or "-",
                        is_active_existing,
                        record.source,
                    )
                    return False
        hmap = record_to_hash(record, extras)
        # Atomic replace: DEL then HSET so stale fields never linger.
        pipe = self.conn.pipeline()
        pipe.delete(key)
        pipe.hset(key, mapping=hmap)
        pipe.expire(key, settings.REDIS_TTL_ALPHA_WEIGHTS)
        pipe.execute()
        return True

    def get_all_alpha_weights(self) -> dict[str, AlphaWeightRecord]:
        pattern = f"{K.ALPHA_WEIGHTS_PREFIX}*"
        out: dict[str, AlphaWeightRecord] = {}
        iterator = cast("Iterable[str | bytes]", self.conn.scan_iter(match=pattern))
        for key in iterator:
            key_str = key.decode() if isinstance(key, bytes) else key
            signal_id = key_str[len(K.ALPHA_WEIGHTS_PREFIX) :]
            record = self.get_alpha_weight(signal_id)
            if record is not None:
                out[signal_id] = record
        return out

    # ---- Trades log (Agent 2 → Agent 5, 1) ----

    def append_trade(
        self,
        record: TradeRecord,
        ts: float | None = None,
        cap: int = K.TRADES_LOG_CAP,
    ) -> None:
        """Append a trade to the `trades_log` sorted set, trimming to `cap`."""
        score = ts if ts is not None else time.time()
        pipe = self.conn.pipeline()
        pipe.zadd(K.TRADES_LOG_KEY, {_dumps(record): score})
        pipe.zremrangebyrank(K.TRADES_LOG_KEY, 0, -cap - 1)
        pipe.execute()

    def read_trades_log(self, limit: int = K.TRADES_LOG_CAP) -> list[TradeRecord]:
        raw = cast("list[str | bytes]", self.conn.zrevrange(K.TRADES_LOG_KEY, 0, limit - 1))
        records: list[TradeRecord] = []
        for item in raw:
            payload = _loads(item)
            if not payload or not _check_schema(payload, K.TRADES_LOG_KEY):
                continue
            records.append(
                TradeRecord(
                    **{k: v for k, v in payload.items() if k in TradeRecord.__dataclass_fields__}
                )
            )
        return records

    # ---- Bankroll / PnL / pause (Agent 2 → Agent 2, 4, 5) ----

    def get_int(self, key: str, default: int = 0) -> int:
        raw = self.conn.get(key)
        if raw is None:
            return default
        try:
            return int(cast("str | bytes", raw))
        except (TypeError, ValueError):
            logger.warning("Non-integer value at %s: %r", key, raw)
            return default

    def set_int(self, key: str, value: int, ex: int | None = None) -> None:
        self.conn.set(key, value, ex=ex)

    def incr_int(self, key: str, delta: int = 1) -> int:
        return int(cast(int, self.conn.incrby(key, delta)))

    def get_str(self, key: str) -> str:
        raw = self.conn.get(key)
        if raw is None:
            return ""
        if isinstance(raw, str):
            return raw
        return cast(bytes, raw).decode()

    def set_str(self, key: str, value: str, ex: int | None = None) -> None:
        self.conn.set(key, value, ex=ex)

    # ---- City brackets / deploy caps (Agent 2) ----

    def incr_city_bracket(self, city: str, date: str) -> int:
        key = K.city_date_brackets(city, date)
        count = self.incr_int(key, 1)
        self.conn.expire(key, 86_400)
        return count

    def get_city_bracket(self, city: str, date: str) -> int:
        return self.get_int(K.city_date_brackets(city, date))

    def incr_city_deployed(self, city: str, cents: int) -> int:
        key = K.city_deployed_cents(city)
        total = self.incr_int(key, cents)
        self.conn.expire(key, 86_400)
        return total

    def incr_ticker_deployed(self, ticker: str, cents: int) -> int:
        """Add `cents` to the per-ticker daily counter (24h TTL).

        Used by the MAX_COST_PER_TICKER defense-in-depth check. Mirrors
        `incr_city_deployed` semantics so the SoD reconciler can wipe both
        counters together.
        """
        key = K.ticker_deployed_cents(ticker)
        total = self.incr_int(key, cents)
        self.conn.expire(key, 86_400)
        return total

    def get_ticker_deployed(self, ticker: str) -> int:
        """Return cents deployed against `ticker` since SoD (0 if unset)."""
        return self.get_int(K.ticker_deployed_cents(ticker))

    # ---- Cooldowns (Agent 2) ----

    def set_order_cooldown(self, ticker: str, seconds: int) -> None:
        self.conn.set(K.order_cooldown(ticker), "1", ex=seconds)

    def is_order_cooldown(self, ticker: str) -> bool:
        return cast(int, self.conn.exists(K.order_cooldown(ticker))) > 0

    def set_exit_cooldown(self, ticker: str, seconds: int) -> None:
        self.conn.set(K.exit_cooldown(ticker), "1", ex=seconds)

    def is_exit_cooldown(self, ticker: str) -> bool:
        return cast(int, self.conn.exists(K.exit_cooldown(ticker))) > 0

    # ---- Active tickers (Agent 1 → Agent 2) ----

    def get_active_tickers(self) -> set[str]:
        members = cast("set[str | bytes]", self.conn.smembers(K.ACTIVE_TICKERS_KEY))
        return {m if isinstance(m, str) else m.decode() for m in members}

    def add_active_tickers(self, tickers: list[str]) -> int:
        if not tickers:
            return 0
        return cast(int, self.conn.sadd(K.ACTIVE_TICKERS_KEY, *tickers))

    def remove_active_ticker(self, ticker: str) -> int:
        return cast(int, self.conn.srem(K.ACTIVE_TICKERS_KEY, ticker))

    def replace_active_tickers(self, tickers: list[str]) -> None:
        pipe = self.conn.pipeline()
        pipe.delete(K.ACTIVE_TICKERS_KEY)
        if tickers:
            pipe.sadd(K.ACTIVE_TICKERS_KEY, *tickers)
        pipe.execute()

    # ---- NBM / per-model forecasts (Agent 1 → Agent 2) ----
    #
    # These are schema-less JSON rows written by the NBM and per-model
    # fetchers (``agents.ingestion.nbm_fetcher`` /
    # ``agents.ingestion.per_model_fetcher``). We expose typed getters for
    # ``mean`` / ``std`` fields only — consumers never need the full dict.

    def _get_model_forecast_field(
        self, key: str, field: str
    ) -> float | None:
        raw = self.conn.get(key)
        if raw is None:
            return None
        try:
            payload = _loads(raw)
        except (ValueError, TypeError):
            logger.warning("Malformed per-model Redis payload for %s", key)
            return None
        if not isinstance(payload, dict):
            return None
        value = payload.get(field)
        if value is None:
            return None
        try:
            return float(value)
        except (ValueError, TypeError):
            return None

    def get_nbm_forecast_mean(
        self, station: str, valid_date: str, target: str
    ) -> float | None:
        return self._get_model_forecast_field(
            f"nbm:{station}:{valid_date}:{target}", "mean"
        )

    def get_nbm_forecast_std(
        self, station: str, valid_date: str, target: str
    ) -> float | None:
        return self._get_model_forecast_field(
            f"nbm:{station}:{valid_date}:{target}", "std"
        )

    def get_gfs_forecast_mean(
        self, station: str, valid_date: str, target: str
    ) -> float | None:
        return self._get_model_forecast_field(
            f"gfs:{station}:{valid_date}:{target}", "mean"
        )

    def get_ecmwf_forecast_mean(
        self, station: str, valid_date: str, target: str
    ) -> float | None:
        return self._get_model_forecast_field(
            f"ecmwf:{station}:{valid_date}:{target}", "mean"
        )
