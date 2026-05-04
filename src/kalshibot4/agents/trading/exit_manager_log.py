"""JSONL logger for Track L Exit Manager.

One append-only line per decision (dry-run or executed). The schema is
intentionally flat so it can be ingested straight into a P&L report:

    {
        "ts": "2026-04-22T14:03:01+00:00",
        "market_ticker": "KXHIGHNY-26APR22-T72",
        "entry_side": "yes",
        "entry_net_edge": 0.062,           # raw_edge when we opened (nullable)
        "new_net_edge": -0.118,            # raw_edge at reforecast
        "size": 18,                        # contracts held
        "best_bid_cents": 42,              # price we'd sell at
        "entry_price_cents": 34,           # avg entry cost
        "realized_pnl_cents": 144,         # (exit - entry) * size, sign-aware
        "action": "dry_run" | "executed" | "skipped",
        "reason": "edge_flipped_yes",
    }

Writes are best-effort to two sinks, in order:
  1. Local file `data/exit_manager_log/{YYYY-MM-DD}.jsonl` (always).
  2. S3 bucket under `exit_manager_log/{YYYY-MM-DD}.jsonl` (if an
     S3Client is passed in).

Both sinks are append-only. S3 uploads re-read + re-write the full day's
object (small cost — a handful of exits per day).
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from loguru import logger

LOCAL_LOG_DIR = Path(os.environ.get("EXIT_MANAGER_LOG_DIR", "data/exit_manager_log"))
S3_PREFIX = "exit_manager_log"


@dataclass
class ExitLogEntry:
    ts: str
    market_ticker: str
    entry_side: str
    entry_net_edge: float | None
    new_net_edge: float
    size: int
    best_bid_cents: int
    entry_price_cents: float
    realized_pnl_cents: float
    action: str
    reason: str
    extras: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        d = asdict(self)
        # Flatten extras so downstream analysis doesn't need a nested read.
        extras = d.pop("extras", {})
        d.update(extras)
        return json.dumps(d, separators=(",", ":"), sort_keys=True)


def compute_realized_pnl_cents(
    entry_side: str,
    entry_price_cents: float,
    exit_price_cents: int,
    size: int,
) -> float:
    """Sign-aware realized P&L for a close.

    * Long YES: entered paying `entry_price_cents`, sold at `exit_price_cents`.
      P&L = (exit - entry) * size.
    * Long NO: for NO contracts, entry_price_cents is what we paid for NO,
      and we sell NO at best NO bid. The caller passes `exit_price_cents`
      already expressed in the same denomination as `entry_price_cents`
      (both in "NO-cents" for a NO position). P&L = (exit - entry) * size.

    The caller (ExitManager) is responsible for passing prices in the
    same denomination as the entry side.
    """
    return (float(exit_price_cents) - float(entry_price_cents)) * int(size)


class ExitManagerLog:
    """Append-only JSONL sink. Safe to share across threads/tasks."""

    def __init__(
        self,
        *,
        local_dir: Path | str | None = None,
        s3_client: Any | None = None,
    ) -> None:
        self.local_dir = Path(local_dir) if local_dir else LOCAL_LOG_DIR
        self.s3_client = s3_client
        try:
            self.local_dir.mkdir(parents=True, exist_ok=True)
        except Exception as exc:  # noqa: BLE001
            logger.warning("ExitManagerLog: cannot create {}: {}", self.local_dir, exc)

    # ----- public API -----

    def append(self, entry: ExitLogEntry) -> None:
        line = entry.to_json()
        self._append_local(entry.ts, line)
        self._append_s3(entry.ts, line)

    def build_entry(
        self,
        *,
        market_ticker: str,
        entry_side: str,
        entry_net_edge: float | None,
        new_net_edge: float,
        size: int,
        best_bid_cents: int,
        entry_price_cents: float,
        action: str,
        reason: str,
        extras: dict[str, Any] | None = None,
    ) -> ExitLogEntry:
        realized = compute_realized_pnl_cents(
            entry_side=entry_side,
            entry_price_cents=entry_price_cents,
            exit_price_cents=best_bid_cents,
            size=size,
        )
        return ExitLogEntry(
            ts=datetime.now(tz=UTC).isoformat(),
            market_ticker=market_ticker,
            entry_side=entry_side,
            entry_net_edge=entry_net_edge,
            new_net_edge=float(new_net_edge),
            size=int(size),
            best_bid_cents=int(best_bid_cents),
            entry_price_cents=float(entry_price_cents),
            realized_pnl_cents=float(realized),
            action=action,
            reason=reason,
            extras=dict(extras or {}),
        )

    # ----- sinks -----

    def _day_key(self, ts_iso: str) -> str:
        try:
            d = datetime.fromisoformat(ts_iso).astimezone(UTC).date()
        except Exception:  # noqa: BLE001
            d = date.today()  # noqa: DTZ011
        return d.isoformat()

    def _append_local(self, ts_iso: str, line: str) -> None:
        try:
            path = self.local_dir / f"{self._day_key(ts_iso)}.jsonl"
            with path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception as exc:  # noqa: BLE001
            logger.warning("ExitManagerLog: local append failed: {}", exc)

    def _append_s3(self, ts_iso: str, line: str) -> None:
        if self.s3_client is None:
            return
        key = f"{S3_PREFIX}/{self._day_key(ts_iso)}.jsonl"
        try:
            existing = b""
            # Prefer a raw byte getter if available.
            getter = getattr(self.s3_client, "_get_bytes", None)
            if callable(getter):
                existing = getter(key) or b""
            payload = existing + (line + "\n").encode("utf-8")
            putter = getattr(self.s3_client, "_put_bytes", None)
            if callable(putter):
                putter(key, payload, "application/x-ndjson")
            else:
                # Fall back to `put_object` style client (boto3) if present.
                bucket = getattr(self.s3_client, "bucket", None)
                raw = getattr(self.s3_client, "client", None) or getattr(
                    self.s3_client, "_client", None
                )
                if bucket and raw is not None:
                    raw.put_object(Bucket=bucket, Key=key, Body=payload)
        except Exception as exc:  # noqa: BLE001
            logger.warning("ExitManagerLog: S3 append failed for {}: {}", key, exc)
