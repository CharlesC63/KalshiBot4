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
ALPHA_STORE_PREFIX = "alpha_store/"
REPORTS_PREFIX = "reports/"
RISK_STATE_PREFIX = "risk_state/"
TRADE_HISTORY_PREFIX = "trade_history/"
TRAINING_SAMPLES_PREFIX = "training_samples/"
ORDERBOOK_SNAPSHOTS_PREFIX = "orderbook_snapshots/"

ALPHA_WEIGHTS_KEY = f"{ALPHA_STORE_PREFIX}weights.json"


def emos_params(station: str, target: str) -> str:
    return f"{EMOS_PARAMS_PREFIX}{station}/{target}.json"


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


def orderbook_snapshot(day: str, ticker: str) -> str:
    """Return the S3 key for a per-market daily orderbook parquet.

    Layout: ``orderbook_snapshots/{YYYY-MM-DD}/{market_ticker}.parquet``.
    One object per (day, ticker); 1Hz samples are appended via
    read-modify-write by `S3Client.append_orderbook_snapshot`.
    """
    return f"{ORDERBOOK_SNAPSHOTS_PREFIX}{day}/{ticker}.parquet"
