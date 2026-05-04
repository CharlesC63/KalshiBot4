"""
KalshiBot 4.0 — Centralized configuration via Pydantic BaseSettings.

Ported from KB3 `config/settings.py` with additions for the multi-agent
deployment (Redis, S3, Slack, Prometheus) and removal of anything
that only made sense in a single-process orchestrator.

Usage:
    from kalshibot4.shared.config.settings import settings
    print(settings.KALSHI_API_KEY)
"""

from __future__ import annotations

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    # --- Kalshi API ---
    KALSHI_API_KEY: str = ""
    KALSHI_API_SECRET: str = ""
    KALSHI_API_SECRET_RSA: str = ""
    KALSHI_PRIVATE_KEY_PATH: str = "keys/kalshi_private_key.pem"
    KALSHI_BASE_URL: str = "https://api.elections.kalshi.com/trade-api/v2"
    KALSHI_WS_URL: str = "wss://api.elections.kalshi.com/trade-api/ws/v2"

    # --- Weather data providers ---
    OPEN_METEO_API_KEY: str = ""
    NOAA_S3_BUCKET: str = "noaa-hgefs-pds"

    # --- AWS / storage (NEW in KB4) ---
    AWS_REGION: str = "us-east-1"
    REDIS_URL: str = "redis://localhost:6379/0"
    S3_BUCKET: str = "kalshibot4-dev"
    S3_ENDPOINT_URL: str = ""  # set to http://localhost:4566 for localstack dev-up
    # Separate bucket for the 1Hz orderbook snapshot logger (Agent 2). If
    # empty, the loop falls back to S3_BUCKET. Provisioned default mirrors
    # the .env.local value populated on the trading host.
    # Accept either ORDERBOOK_S3_BUCKET or the legacy KB4_ORDERBOOK_S3_BUCKET
    # name that already exists on the trading host.
    ORDERBOOK_S3_BUCKET: str = Field(
        default="kalshibot4-orderbooks-569016464204",
        validation_alias=AliasChoices("ORDERBOOK_S3_BUCKET", "KB4_ORDERBOOK_S3_BUCKET"),
    )

    # --- Observability (NEW in KB4) ---
    PROMETHEUS_PUSHGATEWAY: str = "http://localhost:9091"
    SLACK_WEBHOOK: str = ""
    LOG_LEVEL: str = "INFO"

    # --- Risk management (verified from KB3 code) ---
    MAX_PORTFOLIO_RISK_PCT: float = 0.07
    KELLY_FRACTION: float = 0.30
    KELLY_MULTIPLIER: float = 0.30
    MIN_EDGE_PCT: float = 0.03

    # --- Conviction & filtering ---
    MIN_CONVICTION: int = 70
    KALSHI_TAKER_FEE: float = 0.07
    KALSHI_MAKER_FEE: float = 0.0175
    MIN_NET_EDGE: float = 0.03

    # --- Loss limits ---
    DAILY_LOSS_LIMIT_PCT: float = 0.05
    WEEKLY_LOSS_LIMIT_PCT: float = 0.12
    CONSECUTIVE_LOSS_PAUSE: int = 3
    CONSECUTIVE_LOSS_PAUSE_HOURS: int = 24

    # --- Drawdown protection ---
    DRAWDOWN_CAUTION_PCT: float = 0.20
    DRAWDOWN_REDUCE_PCT: float = 0.35
    DRAWDOWN_HALT_PCT: float = 0.50

    # --- Position limits ---
    MAX_CONCURRENT_POSITIONS: int = 5
    MAX_BRACKETS_PER_CITY_DATE: int = 3
    MAX_COST_PER_CONTRACT: int = 85
    MIN_CONTRACTS: int = 5
    DAILY_DEPLOY_CAP_PCT: float = 0.70
    MAX_PER_CITY_PCT: float = 0.35

    # --- EMOS calibration ---
    EMOS_TRAINING_WINDOW_DAYS: int = 30

    # --- WebSocket ---
    LOOP_INTERVAL_MS: int = 200
    WS_RECONNECT_DELAY: float = 1.0
    WS_MAX_RECONNECT_DELAY: float = 60.0
    WS_ZOMBIE_TIMEOUT: float = 120.0

    # --- Cadences (NEW — used by per-agent loops) ---
    INGESTION_INTERVAL_SEC: int = 300  # Agent 1: every 5 min
    POSITION_SYNC_INTERVAL_SEC: int = 60  # Agent 2: every 60s
    EMOS_REFIT_INTERVAL_HOURS: int = 6  # Agent 3: every 6h
    DECAY_MONITOR_INTERVAL_SEC: int = 3600  # Agent 5: every 1h

    # --- Redis TTLs (seconds) ---
    REDIS_TTL_ENSEMBLE: int = 600  # 10 min
    REDIS_TTL_METAR: int = 600  # 10 min
    REDIS_TTL_EMOS_PARAMS: int = 23400  # 6.5 h (refit cycle + buffer)
    REDIS_TTL_ALPHA_WEIGHTS: int = 86400  # 1 day
    REDIS_TTL_TRADES_LOG_MAX: int = 100  # ring buffer cap (count, not seconds)

    # --- Safety ---
    DRY_RUN: bool = True

    # --- FIX-EMOS-7 tail calibration (post-hoc sigma-transform wrapper) ---
    # Wraps `compute_settlement_probability` with two evaluation-time only
    # transforms: per-(station,target) variance inflation (k_st clipped to
    # [1.0, TAIL_CAL_INFLATION_CAP]) and Student-t df=TAIL_CAL_DF for the
    # raw-CDF and bias-pdf surfaces. ASOS Monte-Carlo rounding stays
    # Gaussian (it models reporting rounding, not residual fat tails).
    TAIL_CAL_ENABLED: bool = True
    TAIL_CAL_DF: int = 5
    TAIL_CAL_INFLATION_CAP: float = 2.0
    # Shadow mode: log both wrapped + unwrapped probs, keep UNWRAPPED for
    # actual trading. Used for the 1-day live shadow run before flipping
    # production over to the wrapped path.
    TAIL_CAL_SHADOW: bool = False
    # Where the residual-stats cache lives. JSON file with structure
    # {"<STATION>/<target>": {"k_st": float, "n": int, "computed_utc": iso}}.
    TAIL_CAL_RESIDUAL_STATS_PATH: str = "/tmp/tail_cal_residual_stats.json"
    # Phase E.5: ML isotonic tail correction. When enabled, the wrapper
    # additionally loads a pickled `IsotonicTailModel` from S3 per
    # (station, target) and combines its prediction with the classical
    # scalar via `k_final = clip(max(k_classical, k_iso), 1, 3)`. Off by
    # default — flip on per agent after the 1-day shadow run finishes.
    TAIL_CAL_ISOTONIC: bool = False
    TAIL_CAL_ISOTONIC_CAP: float = 3.0


settings = Settings()
