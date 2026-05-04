"""Typed S3 wrapper for KB4.

One entry point (`S3Client`) with typed get/put methods for every durable
artifact. JSON payloads go through `shared.models.to_jsonable` so every
write carries `schema_version`. Reads call `_check_schema` and skip on
version mismatch.

Construction: `S3Client.from_settings()` reads `settings.S3_BUCKET` +
`settings.AWS_REGION`. Tests can pass a bucket name + boto3 client
directly (moto-mocked S3).

All operations are sync. Agents that need non-blocking calls should wrap
individual methods in `asyncio.to_thread`.
"""

from __future__ import annotations

import io
import json
import logging
from dataclasses import dataclass
from typing import Any

import boto3
import pyarrow as pa
import pyarrow.parquet as pq
from botocore.exceptions import ClientError

from kalshibot4.shared.config import settings
from kalshibot4.shared.models import (
    SCHEMA_VERSION,
    SCHEMA_VERSION_V2,
    AlphaWeightRecord,
    EMOSParams,
    EMOSParamsV2,
    RiskStateSnapshot,
    TradeRecord,
    TrainingSample,
    to_jsonable,
)

from . import paths as P

logger = logging.getLogger(__name__)


# Canonical schema for the 1Hz orderbook snapshot parquet files written by
# Agent 2. Every column is required; top-of-book ints use -1 as the
# "empty side" sentinel to avoid polluting the column with nulls.
_ORDERBOOK_SNAPSHOT_SCHEMA = pa.schema(
    [
        ("timestamp_utc", pa.timestamp("ns", tz="UTC")),
        ("ticker", pa.string()),
        ("yes_bids_prices", pa.list_(pa.int32())),
        ("yes_bids_sizes", pa.list_(pa.int32())),
        ("yes_asks_prices", pa.list_(pa.int32())),
        ("yes_asks_sizes", pa.list_(pa.int32())),
        ("no_bids_prices", pa.list_(pa.int32())),
        ("no_bids_sizes", pa.list_(pa.int32())),
        ("no_asks_prices", pa.list_(pa.int32())),
        ("no_asks_sizes", pa.list_(pa.int32())),
        ("best_yes_bid", pa.int32()),
        ("best_yes_ask", pa.int32()),
        ("best_no_bid", pa.int32()),
        ("best_no_ask", pa.int32()),
    ]
)


def _dumps(obj: Any) -> str:
    return json.dumps(to_jsonable(obj), separators=(",", ":"))


def _check_schema(payload: dict[str, Any], key: str) -> bool:
    version = payload.get("schema_version")
    if version is None:
        logger.warning("S3 payload %s has no schema_version; accepting", key)
        return True
    if version != SCHEMA_VERSION:
        logger.warning(
            "S3 payload %s schema_version=%s != expected %s; skipping",
            key,
            version,
            SCHEMA_VERSION,
        )
        return False
    return True


@dataclass
class S3Client:
    """Typed KB4 wrapper around a boto3 S3 client."""

    conn: Any  # boto3 S3 client (botocore stubs not exhaustive)
    bucket: str

    @classmethod
    def from_settings(cls, bucket: str | None = None) -> S3Client:
        kwargs: dict[str, Any] = {"region_name": settings.AWS_REGION}
        if settings.S3_ENDPOINT_URL:
            kwargs["endpoint_url"] = settings.S3_ENDPOINT_URL
        handle = boto3.client("s3", **kwargs)
        return cls(conn=handle, bucket=bucket or settings.S3_BUCKET)

    # ---- Low-level helpers ----

    def _get_bytes(self, key: str) -> bytes | None:
        try:
            resp = self.conn.get_object(Bucket=self.bucket, Key=key)
        except ClientError as e:
            code = e.response.get("Error", {}).get("Code")
            if code in {"NoSuchKey", "404"}:
                return None
            raise
        body = resp["Body"].read()
        return body if isinstance(body, bytes) else body.encode()

    def _put_bytes(self, key: str, body: bytes, content_type: str) -> None:
        self.conn.put_object(
            Bucket=self.bucket,
            Key=key,
            Body=body,
            ContentType=content_type,
        )

    def _get_json(self, key: str) -> dict[str, Any] | None:
        raw = self._get_bytes(key)
        if raw is None:
            return None
        payload = json.loads(raw.decode())
        if not isinstance(payload, dict):
            return None
        return payload if _check_schema(payload, key) else None

    def _put_json(self, key: str, obj: Any) -> None:
        self._put_bytes(key, _dumps(obj).encode(), "application/json")

    def put_object_json(self, key: str, obj: Any) -> None:
        """Public JSON write for ad-hoc audit blobs (Phase E.1 weekly regen archive).

        Bypasses the schema-tagged `_put_json` path because audit payloads
        may not match a registered schema. Use sparingly; prefer the typed
        getters/setters for canonical KB4 records.
        """
        self._put_bytes(key, json.dumps(obj, default=str, separators=(",", ":")).encode(), "application/json")

    # ---- EMOS params (Agent 3 → Agent 1, 4) ----

    def get_emos_params(self, station: str, target: str) -> EMOSParams | None:
        payload = self._get_json(P.emos_params(station, target))
        if payload is None:
            return None
        return EMOSParams(
            **{k: v for k, v in payload.items() if k in EMOSParams.__dataclass_fields__}
        )

    def set_emos_params(self, params: EMOSParams) -> None:
        self._put_json(P.emos_params(params.station, params.target), params)

    # ---- EMOS params v2 (Agent 3 → Agent 1, 4) ----
    # Lives under `emos_params_v2/` so v1 consumers still read the 4-param
    # JSON at `emos_params/` untouched. Schema check runs against
    # SCHEMA_VERSION_V2 instead of SCHEMA_VERSION.

    def get_emos_params_v2(self, station: str, target: str) -> EMOSParamsV2 | None:
        key = P.emos_params_v2(station, target)
        raw = self._get_bytes(key)
        if raw is None:
            return None
        payload = json.loads(raw.decode())
        if not isinstance(payload, dict):
            return None
        version = payload.get("schema_version")
        if version is not None and version != SCHEMA_VERSION_V2:
            logger.warning(
                "S3 payload %s schema_version=%s != expected %s; skipping",
                key,
                version,
                SCHEMA_VERSION_V2,
            )
            return None
        return EMOSParamsV2(
            **{k: v for k, v in payload.items() if k in EMOSParamsV2.__dataclass_fields__}
        )

    def set_emos_params_v2(self, params: EMOSParamsV2) -> None:
        self._put_json(P.emos_params_v2(params.station, params.target), params)

    def set_emos_params_v2_with_provenance(
        self,
        params: EMOSParamsV2,
        provenance: dict[str, Any],
        extra_fields: dict[str, Any] | None = None,
    ) -> None:
        """Write v2 params JSON with a `_provenance` breadcrumb merged in.

        `EMOSParamsV2` does not declare `_provenance` as a dataclass field
        (it's a side-channel breadcrumb carried only in the serialized JSON,
        mirroring the live-source refit outputs from
        ``scripts/backtest/package_emos_params_live.py``). `to_jsonable`
        drops non-dataclass fields, so we merge the dict in after
        serialising and write through `_put_bytes` to bypass `_put_json`'s
        strict schema path.

        FIX-EMOS-3: ``extra_fields`` carries top-level observability keys
        (``crps_train``, ``crps_holdout``, ``holdout_n``) emitted by the
        out-of-sample CRPS validation gate. Kept off the dataclass so the
        v2 schema doesn't churn for a Lambda-only side-channel.
        """
        payload = to_jsonable(params)
        if not isinstance(payload, dict):  # pragma: no cover - defensive
            payload = {}
        payload["_provenance"] = provenance
        if extra_fields:  # FIX-EMOS-3
            for key_, val_ in extra_fields.items():
                payload[key_] = val_
        key = P.emos_params_v2(params.station, params.target)
        body = json.dumps(payload, separators=(",", ":")).encode()
        self._put_bytes(key, body, "application/json")

    # ---- v2 history (Phase C aggregate rollback) ----
    # The lambda refit overwrites `emos_params_v2/{station}/{target}.json`
    # in place; aggregate rollback needs the *previous* blob so it can
    # revert. We snapshot every accepted refit into a sibling history
    # prefix keyed by fit timestamp. Listing the prefix in lexicographic
    # order yields chronological order, which `get_previous_v2_snapshot`
    # exploits to fetch the second-most-recent (the one right before the
    # currently-live blob).

    def put_weekly_60d_coefs(
        self,
        station: str,
        target: str,
        week_id: str,
        payload: dict[str, Any],
    ) -> None:
        key = P.coefs_v2_weekly_60d(station, target, week_id)
        body = json.dumps(payload, separators=(",", ":")).encode()
        self._put_bytes(key, body, "application/json")

    def get_weekly_60d_coefs(
        self,
        station: str,
        target: str,
        week_id: str,
    ) -> dict[str, Any] | None:
        key = P.coefs_v2_weekly_60d(station, target, week_id)
        raw = self._get_bytes(key)
        if raw is None:
            return None
        try:
            payload = json.loads(raw.decode())
        except (ValueError, UnicodeDecodeError):
            return None
        return payload if isinstance(payload, dict) else None

    def archive_v2_snapshot(
        self,
        station: str,
        target: str,
        payload: dict[str, Any],
        fitted_ts: str,
    ) -> None:
        """Write ``payload`` (the same JSON shape ``emos_params_v2`` holds)
        to the history prefix under ``fitted_ts``.

        ``fitted_ts`` should be a sortable ISO-like string; callers in
        Phase C orchestrator use ``YYYYMMDDTHHMMSSZ``.
        """
        key = P.emos_params_v2_history(station, target, fitted_ts)
        body = json.dumps(payload, separators=(",", ":")).encode()
        self._put_bytes(key, body, "application/json")

    def list_v2_snapshots(self, station: str, target: str) -> list[str]:
        """Return every history snapshot key for (station, target) in
        ascending lexicographic (== chronological) order."""
        prefix = P.emos_params_v2_history_prefix(station, target)
        paginator = self.conn.get_paginator("list_objects_v2")
        keys: list[str] = []
        for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
            for item in page.get("Contents", []) or []:
                key = item["Key"]
                if key.endswith(".json"):
                    keys.append(key)
        keys.sort()
        return keys

    def get_v2_snapshot_by_key(self, key: str) -> dict[str, Any] | None:
        """Return the raw JSON dict for a specific history key, or None.

        Bypasses ``_check_schema`` (history blobs ship ``schema_version=2``).
        """
        raw = self._get_bytes(key)
        if raw is None:
            return None
        try:
            payload = json.loads(raw.decode())
        except (ValueError, UnicodeDecodeError):
            return None
        return payload if isinstance(payload, dict) else None

    def get_emos_params_v2_raw(self, station: str, target: str) -> dict[str, Any] | None:
        """Return the raw v2 JSON payload (including `_provenance`), or None.

        The typed :meth:`get_emos_params_v2` filters out non-dataclass keys
        like `_provenance`; the refit Lambda's overwrite-protection gate
        needs the raw dict to inspect provenance.source / fitted_date.

        Bypasses `_check_schema` (which compares against the v1
        `SCHEMA_VERSION=1`) since every v2 blob ships `schema_version=2`.
        """
        key = P.emos_params_v2(station, target)
        raw = self._get_bytes(key)
        if raw is None:
            return None
        try:
            payload = json.loads(raw.decode())
        except (ValueError, UnicodeDecodeError):
            return None
        return payload if isinstance(payload, dict) else None

    # ---- EMOS coef history daily (drift detector) ----
    # Daily snapshots of the live v2 coef blob, used by the nightly coef
    # drift detector to assemble a 30-day rolling matrix per (station,
    # target). Stored as raw JSON (no schema check) so a future v2->v3
    # bump doesn't break the historical record.

    def archive_daily_coef_snapshot(
        self,
        station: str,
        target: str,
        date: str,
        payload: dict[str, Any],
    ) -> None:
        key = P.emos_coef_history_daily(station, target, date)
        body = json.dumps(payload, separators=(",", ":")).encode()
        self._put_bytes(key, body, "application/json")

    def list_daily_coef_snapshots(
        self,
        station: str,
        target: str,
        since_date: str,
        until_date: str,
    ) -> list[tuple[str, dict[str, Any]]]:
        """Return [(date, payload), ...] for snapshots in the inclusive range.

        Both bounds are inclusive. Dates parsed from the key. Output is
        sorted ascending by date.
        """
        prefix = P.emos_coef_history_daily_prefix(station, target)
        paginator = self.conn.get_paginator("list_objects_v2")
        out: list[tuple[str, dict[str, Any]]] = []
        for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
            for item in page.get("Contents", []) or []:
                key = item["Key"]
                tail = key[len(prefix) :]
                if not tail.endswith(".json"):
                    continue
                date_str = tail[: -len(".json")]
                if date_str < since_date or date_str > until_date:
                    continue
                raw = self._get_bytes(key)
                if raw is None:
                    continue
                try:
                    payload = json.loads(raw.decode())
                except (ValueError, UnicodeDecodeError):
                    continue
                if isinstance(payload, dict):
                    out.append((date_str, payload))
        out.sort(key=lambda r: r[0])
        return out

    # ---- Alpha weights (Agent 4 → Agent 2, 5 at boot) ----

    def get_alpha_weights(self) -> dict[str, AlphaWeightRecord]:
        raw = self._get_bytes(P.ALPHA_WEIGHTS_KEY)
        if raw is None:
            return {}
        payload = json.loads(raw.decode())
        if not isinstance(payload, dict):
            return {}
        out: dict[str, AlphaWeightRecord] = {}
        for signal_id, rec in payload.items():
            if not isinstance(rec, dict) or not _check_schema(rec, P.ALPHA_WEIGHTS_KEY):
                continue
            out[signal_id] = AlphaWeightRecord(
                **{k: v for k, v in rec.items() if k in AlphaWeightRecord.__dataclass_fields__}
            )
        return out

    def put_alpha_weights(self, weights: dict[str, AlphaWeightRecord]) -> None:
        body = {sig: to_jsonable(rec) for sig, rec in weights.items()}
        self._put_bytes(
            P.ALPHA_WEIGHTS_KEY,
            json.dumps(body, separators=(",", ":")).encode(),
            "application/json",
        )

    # ---- Alpha miner report (Agent 4 → Slack + humans) ----

    def put_alpha_report(self, date: str, markdown: str) -> None:
        self._put_bytes(P.alpha_report(date), markdown.encode(), "text/markdown")

    def get_alpha_report(self, date: str) -> str | None:
        raw = self._get_bytes(P.alpha_report(date))
        return raw.decode() if raw is not None else None

    # ---- Risk state snapshot (Agent 2 hourly → audit/restore) ----

    def put_risk_state(self, snapshot: RiskStateSnapshot, date: str) -> None:
        self._put_json(P.risk_state(date), snapshot)

    def get_risk_state(self, date: str) -> RiskStateSnapshot | None:
        payload = self._get_json(P.risk_state(date))
        if payload is None:
            return None
        return RiskStateSnapshot(
            **{k: v for k, v in payload.items() if k in RiskStateSnapshot.__dataclass_fields__}
        )

    # ---- Trade history (Agent 2 append-on-fill → Agent 4 walk-forward) ----

    def append_trade_record(self, record: TradeRecord, date: str) -> None:
        """Append a TradeRecord to `trade_history/{date}.jsonl`.

        S3 has no true append — we read-modify-write. Acceptable because
        Agent 2 is the only writer per date.
        """
        key = P.trade_history(date)
        existing = self._get_bytes(key) or b""
        line = _dumps(record).encode() + b"\n"
        self._put_bytes(key, existing + line, "application/x-ndjson")

    def read_trade_history(self, date: str) -> list[TradeRecord]:
        raw = self._get_bytes(P.trade_history(date))
        if raw is None:
            return []
        records: list[TradeRecord] = []
        for line in raw.decode().splitlines():
            if not line.strip():
                continue
            payload = json.loads(line)
            if not isinstance(payload, dict) or not _check_schema(payload, P.trade_history(date)):
                continue
            records.append(
                TradeRecord(
                    **{k: v for k, v in payload.items() if k in TradeRecord.__dataclass_fields__}
                )
            )
        return records

    # ---- Training samples (Agent 1 ingest + post-close → Agent 3 refit) ----

    def put_training_sample(self, sample: TrainingSample) -> None:
        """Write one (station, target, valid_date) training triplet to S3.

        Agent 1 writes at ingestion (observation=None), then rewrites after
        post-close with the observation filled in. Agent 3 reads the window
        via `list_training_samples`.
        """
        self._put_json(
            P.training_sample(sample.station, sample.target, sample.valid_date),
            sample,
        )

    def get_training_sample(
        self,
        station: str,
        target: str,
        date: str,
    ) -> TrainingSample | None:
        payload = self._get_json(P.training_sample(station, target, date))
        if payload is None:
            return None
        return TrainingSample(
            **{k: v for k, v in payload.items() if k in TrainingSample.__dataclass_fields__}
        )

    def list_training_samples(
        self,
        station: str,
        target: str,
        since_date: str,
        until_date: str,
    ) -> list[TrainingSample]:
        """Return every training sample with an observation in [since_date, until_date].

        Both bounds are inclusive. Dates are parsed from the key (not the
        payload) so a malformed body doesn't drop a whole listing. Samples
        whose `observation` is None are filtered out — Agent 3 can only
        fit on completed triplets.
        """
        prefix = P.training_sample_prefix(station, target)
        paginator = self.conn.get_paginator("list_objects_v2")
        out: list[TrainingSample] = []
        for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
            for item in page.get("Contents", []) or []:
                key = item["Key"]
                # Key shape: training_samples/{station}/{target}/{date}.json
                tail = key[len(prefix) :]
                if not tail.endswith(".json"):
                    continue
                date_str = tail[: -len(".json")]
                if date_str < since_date or date_str > until_date:
                    continue
                payload = self._get_json(key)
                if payload is None:
                    continue
                sample = TrainingSample(
                    **{k: v for k, v in payload.items() if k in TrainingSample.__dataclass_fields__}
                )
                if sample.observation is None:
                    continue
                out.append(sample)
        out.sort(key=lambda s: s.valid_date)
        return out

    # ---- Orderbook snapshots (Agent 2 1Hz → offline research) ----

    def append_orderbook_snapshot(
        self,
        day: str,
        ticker: str,
        row: dict[str, Any],
    ) -> None:
        """Append one snapshot row to the hourly rollup parquet for (day, ticker).

        Implementation is read-modify-write, but now bounded per-key: the
        key layout is ``orderbook_snapshots/{day}/{ticker}/{HH}.parquet``
        where ``HH`` is the UTC hour derived from ``row['timestamp_utc']``.
        At 1Hz each hourly parquet caps at ~3600 rows, keeping the append
        cost constant regardless of how long the tracker runs. See
        issue #26 for the latency analysis that motivated this split.

        The row's ``timestamp_utc`` must already be tz-aware UTC; callers
        in `snapshot_writer.orderbook_snapshot_loop` produce it via
        ``datetime.now(tz=UTC)``.
        """
        ts = row["timestamp_utc"]
        # `timestamp_utc` is produced by `datetime.now(tz=UTC)` in the
        # snapshot loop, so `ts.hour` already reads UTC hour-of-day.
        key = P.orderbook_snapshot(day, ticker, ts.hour)
        new_table = pa.Table.from_pylist([row], schema=_ORDERBOOK_SNAPSHOT_SCHEMA)

        existing = self._get_bytes(key)
        if existing:
            try:
                prior = pq.read_table(io.BytesIO(existing))
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning(
                    "append_orderbook_snapshot: failed to read prior %s (%s); "
                    "overwriting with the new row",
                    key,
                    exc,
                )
                prior = None
            if prior is not None:
                # Promote prior to our canonical schema in case a future
                # writer ever adds columns; pyarrow raises on mismatch.
                try:
                    prior = prior.cast(_ORDERBOOK_SNAPSHOT_SCHEMA)
                except Exception:
                    pass
                new_table = pa.concat_tables([prior, new_table], promote_options="default")

        buf = io.BytesIO()
        pq.write_table(new_table, buf, compression="snappy")
        self._put_bytes(key, buf.getvalue(), "application/vnd.apache.parquet")

    def read_orderbook_snapshots_for_day(
        self,
        day: str,
        ticker: str,
    ) -> pa.Table:
        """Read every hourly rollup for (day, ticker), concatenated in order.

        Returns an empty table conforming to the canonical schema if no
        hourly keys exist. Hours are enumerated in ascending order so the
        returned table preserves wall-clock order within a day (rows
        within each hour are already ordered by append time).
        """
        prefix = P.orderbook_snapshot_day_prefix(day, ticker)
        paginator = self.conn.get_paginator("list_objects_v2")
        keys: list[str] = []
        for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
            for item in page.get("Contents", []) or []:
                key = item["Key"]
                if key.endswith(".parquet"):
                    keys.append(key)
        # Keys sort lexicographically by {HH:02d}.parquet so string sort
        # == chronological sort within a day.
        keys.sort()
        tables: list[pa.Table] = []
        for key in keys:
            raw = self._get_bytes(key)
            if raw is None:
                continue
            tables.append(pq.read_table(io.BytesIO(raw)))
        if not tables:
            return _ORDERBOOK_SNAPSHOT_SCHEMA.empty_table()
        return pa.concat_tables(tables, promote_options="default")

    # ---- Weekly 60d deep-refit (Phase C) ----
    # Separate prefix from the live coefs so weekly research fits don't
    # perturb the hourly-cadence trading pipeline. Output of the Sunday
    # 03:00 UTC orchestrator Lambda; promotion to live coefs is manual.
