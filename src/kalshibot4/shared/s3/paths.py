"""S3 object-key builders for KB4.

Durable/versioned state lives in S3. Keys are built by pure functions here
so producers and consumers can import the same path without passing strings
around. The bucket itself comes from `settings.S3_BUCKET`.

Layout (from the 5-agent plan):

| Family             | Key template                          | Producer       | Consumer               |
|--------------------|---------------------------------------|----------------|------------------------|
| EMOS params        | emos_params/{station}/{target}.json   | Agent 3        | Agent 1 (fallback), 4  |
| Alpha weights      | alpha_store/weights.json              | Agent 4        | Agent 2, 5 (boot)      |
| Alpha report       | reports/alpha_mining_{date}.md        | Agent 4        | Slack, human review    |
| Risk snapshot      | risk_state/daily_{date}.json          | Agent 2        | audit, Agent 2 restore |
| Trade history      | trade_history/{date}.jsonl            | Agent 2        | audit, Agent 4         |
"""

from __future__ import annotations

EMOS_PARAMS_PREFIX = "emos_params/"
# Timestamped candidate params (pre-promotion). Each refit run writes under
# emos_params_candidate/<timestamp>/ so the history is retained for audit and
# operator force-recovery; the calibration-audit Lambda promotes a candidate to
# the canonical emos_params/ key only after it passes out-of-sample CRPS gates.
EMOS_PARAMS_CANDIDATE_PREFIX = "emos_params_candidate/"
EMOS_PARAMS_V2_PREFIX = "emos_params_v2/"
ALPHA_STORE_PREFIX = "alpha_store/"
REPORTS_PREFIX = "reports/"
RISK_STATE_PREFIX = "risk_state/"
TRADE_HISTORY_PREFIX = "trade_history/"
TRAINING_SAMPLES_PREFIX = "training_samples/"
ORDERBOOK_SNAPSHOTS_PREFIX = "orderbook_snapshots/"

ALPHA_WEIGHTS_KEY = f"{ALPHA_STORE_PREFIX}weights.json"


def emos_params(station: str, target: str) -> str:
    return f"{EMOS_PARAMS_PREFIX}{station}/{target}.json"


def emos_params_candidate(timestamp: str, station: str, target: str) -> str:
    """Timestamped candidate key, mirroring ``emos_params`` under a per-run prefix.

    Layout: ``emos_params_candidate/{timestamp}/{station}/{target}.json``.
    ``timestamp`` is a sortable, filename-safe UTC tag (e.g. ``20260529T120000Z``)
    so the audit Lambda can pick the latest run and operators can force-promote a
    specific historical run by its timestamp.
    """
    return f"{EMOS_PARAMS_CANDIDATE_PREFIX}{timestamp}/{station}/{target}.json"


def emos_params_candidate_prefix(timestamp: str) -> str:
    """Prefix enumerating every (station, target) candidate written in one run."""
    return f"{EMOS_PARAMS_CANDIDATE_PREFIX}{timestamp}/"


def emos_params_v2(station: str, target: str) -> str:
    return f"{EMOS_PARAMS_V2_PREFIX}{station}/{target}.json"


def alpha_report(date: str) -> str:
    return f"{REPORTS_PREFIX}alpha_mining_{date}.md"


def risk_state(date: str) -> str:
    return f"{RISK_STATE_PREFIX}daily_{date}.json"


def trade_history(date: str) -> str:
    return f"{TRADE_HISTORY_PREFIX}{date}.jsonl"


def training_sample(station: str, target: str, date: str) -> str:
    return f"{TRAINING_SAMPLES_PREFIX}{station}/{target}/{date}.json"


def training_sample_prefix(station: str, target: str) -> str:
    return f"{TRAINING_SAMPLES_PREFIX}{station}/{target}/"


def orderbook_snapshot(day: str, ticker: str, hour: int) -> str:
    """Return the S3 key for one hour of a per-market orderbook parquet.

    Layout: ``orderbook_snapshots/{YYYY-MM-DD}/{market_ticker}/{HH}.parquet``.
    One object per (day, ticker, hour). Splitting by UTC hour caps each
    parquet at ~3600 rows so the read-modify-write append cost in
    `S3Client.append_orderbook_snapshot` stays constant regardless of how
    long the tracker runs in a day. See issue #26.

    `hour` must be an int in ``range(0, 24)``.
    """
    if not 0 <= hour <= 23:
        raise ValueError(f"hour must be in 0..23, got {hour}")
    return f"{ORDERBOOK_SNAPSHOTS_PREFIX}{day}/{ticker}/{hour:02d}.parquet"


def orderbook_snapshot_day_prefix(day: str, ticker: str) -> str:
    """Return the S3 prefix enumerating every hourly key for (day, ticker).

    Used by readers that want to reconstruct a full day's log across all
    up-to-24 hourly rollups.
    """
    return f"{ORDERBOOK_SNAPSHOTS_PREFIX}{day}/{ticker}/"
