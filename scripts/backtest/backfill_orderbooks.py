"""Kalshi orderbook snapshot reader.

Reads orderbook snapshots from S3 prefix ``kalshi_orderbooks/`` and
serialises them to a local Parquet file for offline P&L simulation.

If S3 is unavailable (missing credentials, prefix not found, etc.), logs
a prerequisite warning and writes an **empty Parquet** so that downstream
P&L simulation can still run in degraded mode (no fills, zero P&L).

Usage
-----
::

    python scripts/backtest/backfill_orderbooks.py \\
        --bucket my-kb4-data-bucket \\
        --prefix kalshi_orderbooks/ \\
        --start 2022-01-01 --end 2022-12-31 \\
        --output data/backtest/orderbooks.parquet
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from loguru import logger

_S3_EMPTY_WARNING = (
    "Kalshi orderbook snapshots not available (S3 unavailable or prefix not found). "
    "Downstream P&L simulation will run in DEGRADED MODE with zero fills. "
    "To enable full P&L simulation, ensure AWS credentials are configured and "
    "the S3 prefix kalshi_orderbooks/ contains snapshot files."
)


def _try_import_boto3():
    try:
        import boto3
        return boto3
    except ImportError:
        return None


def _empty_orderbook_df() -> pd.DataFrame:
    return pd.DataFrame(columns=[
        "ticker", "date", "station", "strike", "timestamp_utc",
        "yes_ask", "yes_bid", "no_ask", "no_bid", "mid", "depth_yes",
    ])


def list_s3_keys(
    bucket: str,
    prefix: str,
    start: str,
    end: str,
    boto3_module,
) -> list[str]:
    """List S3 keys under prefix filtered by date range.

    Keys are expected to follow pattern: {prefix}{YYYY-MM-DD}/{ticker}.json

    Args:
        bucket: S3 bucket name.
        prefix: S3 prefix (e.g. "kalshi_orderbooks/").
        start: ISO date start.
        end: ISO date end.
        boto3_module: Imported boto3 module.

    Returns:
        List of S3 object keys.
    """
    s3 = boto3_module.client("s3")
    paginator = s3.get_paginator("list_objects_v2")
    keys = []
    try:
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                # Extract date from key path.
                parts = key.replace(prefix, "").split("/")
                if len(parts) >= 1:
                    date_part = parts[0]
                    if start <= date_part <= end:
                        keys.append(key)
    except Exception as exc:
        logger.warning("S3 listing failed: {}", exc)
    return keys


def parse_snapshot_json(data: dict) -> list[dict]:
    """Parse a single orderbook snapshot JSON into rows."""
    rows = []
    ticker = data.get("ticker", "")
    timestamp = data.get("timestamp_utc", "")
    date = timestamp[:10] if timestamp else ""
    station = data.get("station", "")
    strike = data.get("strike", 0)
    orderbook = data.get("orderbook", {})

    yes_bids = orderbook.get("yes_bids", [])
    yes_asks = orderbook.get("yes_asks", [])
    no_bids = orderbook.get("no_bids", [])
    no_asks = orderbook.get("no_asks", [])

    best_yes_bid = max((b[0] for b in yes_bids), default=0)
    best_yes_ask = min((a[0] for a in yes_asks), default=100)
    best_no_bid = max((b[0] for b in no_bids), default=0)
    best_no_ask = min((a[0] for a in no_asks), default=100)
    mid = 0.5 * (best_yes_bid + best_yes_ask)
    depth_yes = sum(b[1] for b in yes_bids[:1]) if yes_bids else 0

    rows.append({
        "ticker": ticker,
        "date": date,
        "station": station,
        "strike": strike,
        "timestamp_utc": timestamp,
        "yes_ask": best_yes_ask,
        "yes_bid": best_yes_bid,
        "no_ask": best_no_ask,
        "no_bid": best_no_bid,
        "mid": mid,
        "depth_yes": depth_yes,
    })
    return rows


def backfill_orderbooks(
    bucket: str,
    prefix: str,
    start: str,
    end: str,
    output: Path,
    offline: bool = False,
    fixture: Path | None = None,
) -> pd.DataFrame:
    """Fetch Kalshi orderbook snapshots from S3 and save to Parquet.

    On any S3 failure, writes an empty Parquet and logs a warning.

    Args:
        bucket: S3 bucket name.
        prefix: S3 prefix for orderbook snapshots.
        start: ISO date start.
        end: ISO date end.
        output: Output Parquet path.
        offline: If True, use fixture instead.
        fixture: Fixture path for offline mode.

    Returns:
        Orderbook DataFrame (may be empty if S3 unavailable).
    """
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    if offline:
        if fixture is not None and Path(fixture).exists():
            df = pd.read_parquet(fixture)
            df.to_parquet(output, index=False)
            return df
        empty = _empty_orderbook_df()
        empty.to_parquet(output, index=False)
        return empty

    boto3 = _try_import_boto3()
    if boto3 is None:
        logger.warning(_S3_EMPTY_WARNING + " (boto3 not installed)")
        empty = _empty_orderbook_df()
        empty.to_parquet(output, index=False)
        return empty

    try:
        keys = list_s3_keys(bucket, prefix, start, end, boto3)
    except Exception as exc:
        logger.warning("{} S3 error: {}", _S3_EMPTY_WARNING, exc)
        empty = _empty_orderbook_df()
        empty.to_parquet(output, index=False)
        return empty

    if not keys:
        logger.warning(_S3_EMPTY_WARNING + " (no keys found in prefix)")
        empty = _empty_orderbook_df()
        empty.to_parquet(output, index=False)
        return empty

    s3_client = boto3.client("s3")
    all_rows = []
    for key in keys:
        try:
            obj = s3_client.get_object(Bucket=bucket, Key=key)
            data = json.loads(obj["Body"].read())
            all_rows.extend(parse_snapshot_json(data))
        except Exception as exc:
            logger.warning("Failed to parse orderbook key {}: {}", key, exc)

    if not all_rows:
        empty = _empty_orderbook_df()
        empty.to_parquet(output, index=False)
        return empty

    result = pd.DataFrame(all_rows)
    result.to_parquet(output, index=False)
    logger.info("Saved {} orderbook rows to {}", len(result), output)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill Kalshi orderbook snapshots.")
    parser.add_argument("--bucket", default="kb4-data")
    parser.add_argument("--prefix", default="kalshi_orderbooks/")
    parser.add_argument("--start", default="2022-01-01")
    parser.add_argument("--end", default="2024-12-31")
    parser.add_argument("--output", default="data/backtest/orderbooks.parquet")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--fixture", default=None)
    args = parser.parse_args()

    fixture = Path(args.fixture) if args.fixture else None
    backfill_orderbooks(
        bucket=args.bucket,
        prefix=args.prefix,
        start=args.start,
        end=args.end,
        output=Path(args.output),
        offline=args.offline,
        fixture=fixture,
    )


if __name__ == "__main__":
    main()
