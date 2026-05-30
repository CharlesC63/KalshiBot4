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
    # MIN_CONVICTION: operator-tunable floor for the generic city
    # conviction threshold. conviction.py takes `max(hardcode=60, this)`,
    # so env can only TIGHTEN the gate, never loosen it. `0` disables
    # the override (hardcode wins). NY/MIA city overrides (75) are
    # independent of this.
    MIN_CONVICTION: int = 70
    # MAX_RISK_PER_TRADE (dollars): ceiling on the per-trade dollar
    # amount. Kelly code takes MIN(this, 3%-of-bankroll), so it only
    # tightens — never loosens — the 3% cap. `0` disables the override.
    MAX_RISK_PER_TRADE: float = 0.0
    # HOURS_BEFORE_CLOSE: reject markets whose settlement is MORE than
    # this many hours out. `0` disables the filter entirely.
    HOURS_BEFORE_CLOSE: int = 0
    KALSHI_TAKER_FEE: float = 0.07
    KALSHI_MAKER_FEE: float = 0.0175
    MIN_NET_EDGE: float = 0.03
    # MAX_EDGE_ABS: hard UPPER bound on |edge|. Trades with |edge|>MAX_EDGE_ABS
    # are skipped as `edge_abs_tail` because the skeptical re-audit
    # (backtest_skeptical_reaudit.md) showed 80% of inflated returns came from
    # |edge|>0.20 trades that relied on forecast-skill artifacts unlikely to
    # reproduce live. Default 0.20.
    MAX_EDGE_ABS: float = 0.20
    # KELLY_SCALE_MAX: hard ceiling on the fractional Kelly multiplier used
    # by the fee-aware sizer. Effective Kelly = min(computed_kelly, this).
    # Default 0.10 (tighter than the code-level 0.30 hardcode).
    KELLY_SCALE_MAX: float = 0.10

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
    # MAX_COST_PER_TICKER (dollars): hard cap on total $ deployed against a
    # single ticker per UTC day (since SoD reset on `daily_deployed_cents`).
    # Defense-in-depth against the 2026-05-01 MIA over-deployment incident
    # where a duplicate-orders bug deployed $43.68 across 5 fills on
    # KXHIGHMIA-26MAY01-B86.5 in <90s. Configurable via env
    # `MAX_COST_PER_TICKER_DOLLARS`. Default $10.
    MAX_COST_PER_TICKER_DOLLARS: float = Field(
        default=10.0,
        validation_alias=AliasChoices(
            "MAX_COST_PER_TICKER_DOLLARS", "MAX_COST_PER_TICKER"
        ),
    )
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
    SUBSCRIPTION_SYNC_INTERVAL_SEC: int = 60  # Agent 2: WS<->Redis subs every 60s
    DISCOVERY_SYNC_INTERVAL_SEC: int = 300  # Agent 2: Kalshi REST discovery every 5m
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
    # SHADOW_MODE: when True AND DRY_RUN is also True, the bot emits a
    # structured SHADOW_DECISION JSON log line for every trade decision it
    # *would* have placed (prior to the DRY_RUN gate inside place_order).
    # Purely observational — no-op when DRY_RUN=False.
    SHADOW_MODE: bool = False

    # --- Forecast confidence floor ---
    # A tightly-calibrated EMOS sigma_cal can imply near-certainty even when the
    # underlying NWP models (NBM/GFS/ECMWF) disagree, so a forecast miss becomes
    # a large bet in the wrong direction. When enabled, the decision pipeline
    # floors sigma_cal at SIGMA_FLOOR_K * (inter-model std of the available model
    # means), requiring >=2 models. This only ever WIDENS sigma (lowers
    # confidence/edge), never narrows it, so it is risk-reducing and defaults ON.
    # K=1.0 means "never more confident than the models disagree." Set
    # SIGMA_FLOOR_ENABLED=false to restore the prior behaviour exactly.
    SIGMA_FLOOR_ENABLED: bool = True
    SIGMA_FLOOR_K: float = 1.0
    # --- Day boundary (settlement correctness) ---
    # Daily high/low is settled by Kalshi on the NWS CLI report, whose day
    # boundary is the station's Local Standard Time (DST-ignored), NOT UTC.
    # When True, ensemble daily-extremes and the post-close observation patch
    # group by station-local (LST) day via
    # ``kalshibot4.shared.util.dates.local_day``. Default OFF: the LST path
    # changes traded probabilities AND training truth, so it is opt-in per the
    # flag-gated / backward-compatible rule. Flip to True (ideally after a
    # backfill/shadow comparison) to activate the settlement-correct boundary.
    USE_STATION_LOCAL_DAY: bool = False
    # --- Tail calibration (FIX-EMOS-7) ---
    # Post-hoc transforms applied inside compute_settlement_probability to
    # counter EMOS over-confidence: (1) a per-(station,target) sigma-inflation
    # factor k_st in [1.0, TAIL_CAL_INFLATION_CAP] loaded from a JSON cache
    # refreshed by a daily offline job (missing entries -> k_st=1.0, a no-op),
    # and (2) a Student-t df=TAIL_CAL_DF tail replacing the Gaussian for the raw
    # probability and the NWS-bias pdf term. The t-scale is variance-matched to
    # sigma (rescaled by sqrt((df-2)/df)) so the ONLY widening is the explicit,
    # capped k_st -- the t adds fatter tails, not a hidden ~29% center inflation.
    # Defaults to DISABLED; when enabled it defaults to SHADOW (compute + log
    # both surfaces, return the unchanged Gaussian) for a safe 1-day comparison
    # before flipping TAIL_CAL_SHADOW=false to take production effect. All gates
    # honour env-var overrides (see tail_calibration.resolve_config).
    TAIL_CAL_ENABLED: bool = False
    TAIL_CAL_SHADOW: bool = True
    TAIL_CAL_DF: int = 5
    TAIL_CAL_INFLATION_CAP: float = 2.0
    TAIL_CAL_RESIDUAL_STATS_PATH: str = "data/tail_cal/residual_stats.json"
    TAIL_CAL_ISOTONIC: bool = False
    TAIL_CAL_ISOTONIC_CAP: float = 3.0

    # --- Readiness gate (refuse to trade uncalibrated markets) ---
    # A (station, target) whose EMOS calibration is still identity passthrough
    # (a==0, b==1, c==1, d==1) or whose fit used fewer than
    # READINESS_MIN_TRAINING_N samples has effectively NOT been calibrated: its
    # CalibratedForecast is the raw ensemble Gaussian wearing a "calibrated"
    # label. The 60-day OOS review showed trading those markets (e.g. Denver-max,
    # Philadelphia) loses money, so the decision pipeline refuses to open
    # positions on them (rejection reason "uncalibrated_market") BEFORE computing
    # settlement probability. Flag-gated and backward-compatible: set
    # READINESS_GATE_ENABLED=false to restore the prior behaviour exactly.
    # READINESS_MIN_TRAINING_N is the minimum EMOS training sample size a market
    # must have before it is considered calibrated (>= the floor passes).
    READINESS_GATE_ENABLED: bool = True
    READINESS_MIN_TRAINING_N: int = 120

    # --- EMOS promotion gate (candidate -> verify -> promote) ---
    # Agent 3 (emos_refit) previously wrote canonical EMOS params directly, so a
    # failed recalibration could silently replace a good fit (the loss-day
    # incident). When this gate is enabled, emos_refit instead writes a CANDIDATE
    # (Redis emos_params_candidate:{station}:{target} + a timestamped S3
    # emos_params_candidate/<ts>/ blob), and the calibration-audit Lambda promotes
    # a candidate to canonical ONLY when its out-of-sample CRPS beats BOTH the
    # current canonical params AND the naive climatology baseline. Canonical is
    # never overwritten without passing (except via the operator force-promote
    # override). Set PROMOTION_GATE_ENABLED=false to restore the prior behaviour
    # exactly: emos_refit writes canonical directly and the promotion step is a
    # no-op.
    PROMOTION_GATE_ENABLED: bool = True

    # --- Alpha edge blend: IC weighting semantics ---
    # `AlphaRegistry.compute_combined_edge` weights each active signal by
    # `signal.weight * IC_multiplier`. The pre-audit ("legacy") semantics treated
    # an UNMEASURED signal (no IC written to `alpha_weights:*`) as IC=0 -> weight 0,
    # applied a |ic|>=0.03 measurement floor, and SIGN-PRESERVED negative IC so an
    # inverse predictor faded the blend. The 2026 edge-blend audit found this made
    # the live blend effectively EMOS-only (every other signal sat unmeasured at
    # weight 0) while negative-IC signals actively pulled against it. The corrected
    # (V2) semantics treat IC as a NON-NEGATIVE confidence multiplier: unmeasured ->
    # 1.0 (contribute at registered weight), measured -> scale by IC, negative ->
    # CLAMPED to 0 (muted, not sign-flipped). Defaults to True (corrected). Set
    # ALPHA_IC_SEMANTICS_V2=false to restore the prior behaviour exactly, live and
    # without a redeploy.
    ALPHA_IC_SEMANTICS_V2: bool = True

    # --- Operational metrics -> CloudWatch (observability alarms, P0.7) ---
    # KB4 agents emit Prometheus metrics to a Grafana stack that pages nobody.
    # The paging channel is CloudWatch alarms -> SNS kb4-alerts. When enabled,
    # the trading + ingestion agents run a periodic flush loop that mirrors a
    # handful of liveness / risk signals (heartbeat, daily PnL, equity drawdown,
    # gating rejects, forecast freshness, EMOS v1 fallbacks) into CloudWatch via
    # the shared CloudWatchClient, so the P0.7 alarms have real metrics to watch
    # and TreatMissingData=breaching becomes meaningful (a dead loop -> missing
    # datapoints -> page). Emission is best-effort; a CloudWatch/IAM failure can
    # never crash the trading loop. Set CLOUDWATCH_OPS_METRICS_ENABLED=false to
    # restore the prior Prometheus-only behaviour exactly.
    CLOUDWATCH_OPS_METRICS_ENABLED: bool = True
    CLOUDWATCH_OPS_FLUSH_SEC: int = 60


settings = Settings()
