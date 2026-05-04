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
EMOS_PARAMS_V2_PREFIX = "emos_params_v2/"
EMOS_PARAMS_V2_HISTORY_PREFIX = "emos_params_v2_history/"
COEFS_V2_WEEKLY_60D_PREFIX = "coefs/v2/weekly_60d/"
EMOS_COEF_HISTORY_DAILY_PREFIX = "emos_coef_history_daily/"
ALPHA_STORE_PREFIX = "alpha_store/"
REPORTS_PREFIX = "reports/"
RISK_STATE_PREFIX = "risk_state/"
TRADE_HISTORY_PREFIX = "trade_history/"
TRAINING_SAMPLES_PREFIX = "training_samples/"
ORDERBOOK_SNAPSHOTS_PREFIX = "orderbook_snapshots/"

ALPHA_WEIGHTS_KEY = f"{ALPHA_STORE_PREFIX}weights.json"


def emos_params(station: str, target: str) -> str:
    return f"{EMOS_PARAMS_PREFIX}{station}/{target}.json"


def emos_params_v2(station: str, target: str) -> str:
    return f"{EMOS_PARAMS_V2_PREFIX}{station}/{target}.json"


def emos_params_v2_history(station: str, target: str, fitted_ts: str) -> str:
    """Return the S3 key for an archived v2 coef snapshot.

    ``fitted_ts`` is an ISO-ish timestamp string (any suffix the caller
    chooses, e.g. ``20260504T031500Z``) used as the suffix so listings
    sort lexicographically by fit time. Phase C's aggregate rollback
    archives the *prior* live blob to this prefix before overwriting,
    and reads back the most recent snapshot to revert.
    """
    return f"{EMOS_PARAMS_V2_HISTORY_PREFIX}{station}/{target}/{fitted_ts}.json"


def emos_params_v2_history_prefix(station: str, target: str) -> str:
    return f"{EMOS_PARAMS_V2_HISTORY_PREFIX}{station}/{target}/"
def coefs_v2_weekly_60d(station: str, target: str, week_id: str) -> str:
    """Return the S3 key for a Phase-C weekly 60-day deep-refit coef set.

    Layout: ``coefs/v2/weekly_60d/{station}/{target}/{week_id}.json``.
    ``week_id`` is an ISO week tag (e.g. ``2026-W18``) — one fit per
    (station, target, week). Lives on a separate prefix from the live
    ``emos_params_v2/`` so weekly research fits don't perturb the
    hourly-cadence trading pipeline. Promotion is manual.
    """
    return f"{COEFS_V2_WEEKLY_60D_PREFIX}{station}/{target}/{week_id}.json"


def emos_coef_history_daily(station: str, target: str, date: str) -> str:
    """Return the S3 key for one daily snapshot of EMOS v2 coefficients.

    Produced by the coef drift detector at the start of each nightly run
    so the next 30-day rolling window has data. Layout:
    ``emos_coef_history_daily/{station}/{target}/{YYYY-MM-DD}.json``.
    """
    return f"{EMOS_COEF_HISTORY_DAILY_PREFIX}{station}/{target}/{date}.json"


def emos_coef_history_daily_prefix(station: str, target: str) -> str:
    return f"{EMOS_COEF_HISTORY_DAILY_PREFIX}{station}/{target}/"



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
