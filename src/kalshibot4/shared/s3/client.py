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

import json
import logging
from dataclasses import dataclass
from typing import Any

import boto3
from botocore.exceptions import ClientError

from kalshibot4.shared.config import settings
from kalshibot4.shared.models import (
    SCHEMA_VERSION,
    AlphaWeightRecord,
    EMOSParams,
    RiskStateSnapshot,
    TradeRecord,
    TrainingSample,
    to_jsonable,
)

from . import paths as P

logger = logging.getLogger(__name__)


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
                    **{
                        k: v
                        for k, v in payload.items()
                        if k in TrainingSample.__dataclass_fields__
                    }
                )
                if sample.observation is None:
                    continue
                out.append(sample)
        out.sort(key=lambda s: s.valid_date)
        return out
