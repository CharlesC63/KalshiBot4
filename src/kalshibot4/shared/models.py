"""Cross-agent wire contracts — types serialized to Redis or S3.

Anything that crosses an agent boundary (via `kalshibot4.shared.redis` or
`kalshibot4.shared.s3`) lives here so the schema surface is in one place.
Every payload carries `schema_version` for forward compatibility.

Module-local dataclasses (e.g. `KalshiMarket`, `Orderbook`, `SignalInputs`)
stay with their parent modules — those don't cross agent boundaries.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Literal

from scipy.stats import norm  # type: ignore[import-not-found]

# Bump when any wire-contract dataclass below changes incompatibly.
SCHEMA_VERSION = "1"


# ---------- Ingestion outputs (Agent 1 → Redis → Agent 2 / Agent 4) ----------


@dataclass
class MetarObs:
    """A single METAR observation parsed into structured fields.

    Ported from KB3 `src/ingestion/metar.py`. In KB4, populated by the
    NWS aviationweather translation layer (`shared.ingestion.nws_metar`).
    """

    station: str
    obs_time_utc: datetime
    temp_f: float
    dewpoint_f: float
    raw_metar: str
    is_speci: bool = False
    wind_speed_kt: float | None = None
    wind_dir_deg: int | None = None
    visibility_sm: float | None = None
    schema_version: str = SCHEMA_VERSION


@dataclass
class EnsemblePercentiles:
    """Compressed representation of a grand-ensemble PDF for Redis transport.

    KB3 stored full `member_values: np.ndarray` in memory. For Redis, we
    serialize only percentiles — Agent 2's downstream math never needs the
    raw array.
    """

    station: str
    target: str  # "max" or "min"
    valid_date: str
    p10: float
    p25: float
    p50: float
    p75: float
    p90: float
    mean: float
    std: float
    n_members: int
    gfs_mean: float | None = None
    ecmwf_mean: float | None = None
    schema_version: str = SCHEMA_VERSION
    # v4.1: per-source spreads + NBM deterministic, additive only.
    gfs_std: float | None = None
    ecmwf_std: float | None = None
    nbm_mean: float | None = None


# ---------- Calibration (shared between Agent 1 predict / Agent 3 fit) ----------


@dataclass
class TrainingSample:
    """One (ensemble forecast, observation) triplet used to refit EMOS.

    Agent 1 writes the forecast fields at ingestion time; the observation
    field is filled in post-close once the NWS CLI report is available.
    Agent 3 reads the 30-day window from S3 to refit.

    v4.1: per-source archival
    -------------------------
    The optional ``gfs_*`` / ``ecmwf_*`` / ``nbm_mean`` fields exist so a
    future ensemble-blend solver can fit GFS+ECMWF+NBM weights per
    (station, target). They are populated by ``training_archive.archive_cycle``
    when the upstream :class:`EnsemblePercentiles` carries the per-source
    breakdowns; older samples written before this PR landed remain
    deserialisable because every new field defaults to ``None``.

    The global ``schema_version`` constant intentionally stays ``"1"``: the
    S3 client's ``_check_schema`` compares it against every dataclass on
    every read, so bumping it would force-reject every other type's payload
    until each writer was updated. Backwards compatibility for
    ``TrainingSample`` specifically is enforced by the
    ``__dataclass_fields__`` kwargs filter in the deserialiser.
    """

    station: str
    target: str  # "max" | "min"
    valid_date: str  # ISO date the obs was valid for
    ensemble_mean: float
    ensemble_std: float
    observation: float | None = None  # filled at post-close
    schema_version: str = SCHEMA_VERSION
    # v4.1: per-source archival for future ensemble blend solver.
    gfs_mean: float | None = None
    gfs_std: float | None = None
    ecmwf_mean: float | None = None
    ecmwf_std: float | None = None
    nbm_mean: float | None = None  # NBM is deterministic — no native std.


@dataclass
class EMOSParams:
    """Fitted EMOS parameters for a single (station, target).

    Agent 3 writes; Agent 1 reads (Redis cache, S3 fallback).
    Ported from KB3 `src/calibration/emos.py`.
    """

    a: float = 0.0
    b: float = 1.0
    c: float = 1.0
    d: float = 1.0
    fitted_date: str = ""
    station: str = ""
    target: str = ""
    training_n: int = 0
    crps_score: float = float("inf")
    schema_version: str = SCHEMA_VERSION


@dataclass
class CalibratedForecast:
    """EMOS-calibrated Gaussian distribution for a (station, target, valid_date).

    Written by Agent 1 to Redis `ensemble:{station}:{target}`, read by Agent 2
    on every orderbook tick. Methods (`prob_above`, etc.) are used by trade-
    filter and conviction scoring.
    """

    mu_cal: float
    sigma_cal: float
    params_used: EMOSParams
    valid_date: str = ""
    station: str = ""
    grand_ensemble_mean: float = 0.0
    grand_ensemble_std: float = 0.0
    schema_version: str = SCHEMA_VERSION

    @property
    def mean(self) -> float:
        return self.mu_cal

    @property
    def std(self) -> float:
        return self.sigma_cal

    def prob_above(self, threshold: float) -> float:
        """P(T > threshold)."""
        if self.sigma_cal <= 0:
            return 1.0 if self.mu_cal > threshold else 0.0
        return float(1.0 - norm.cdf(threshold, loc=self.mu_cal, scale=self.sigma_cal))

    def prob_below(self, threshold: float) -> float:
        """P(T < threshold)."""
        if self.sigma_cal <= 0:
            return 1.0 if self.mu_cal < threshold else 0.0
        return float(norm.cdf(threshold, loc=self.mu_cal, scale=self.sigma_cal))

    def prob_in_range(self, low: float, high: float) -> float:
        return self.prob_above(low) - self.prob_above(high)

    def quantile(self, p: float) -> float:
        return float(norm.ppf(p, loc=self.mu_cal, scale=self.sigma_cal))


# ---------- Alpha weights (Agent 4 writes / Agent 5 adjusts / Agent 2 reads) ----------


@dataclass
class AlphaWeightRecord:
    """A single signal's live weight + IC in Redis `alpha_weights:{signal_id}`.

    Agent 4 sets this nightly after walk-forward mining.
    Agent 5 adjusts `weight` hourly based on rolling IC decay.
    Agent 2 reads this every cycle when combining signals.
    """

    signal_id: str
    weight: float
    is_active: bool = True
    ic: float | None = None  # Spearman rank correlation with realized outcome
    last_updated_utc: str = ""  # ISO-8601
    source: Literal["miner", "decay_monitor", "manual"] = "miner"
    schema_version: str = SCHEMA_VERSION


# ---------- Trade records (Agent 2 writes / Agent 5 & Agent 4 consume) ----------


@dataclass
class TradeRecord:
    """A fill or close event Agent 2 appends to `trades_log` (Redis sorted set)
    and `trade_history/{date}.jsonl` (S3)."""

    trade_id: str
    ticker: str
    station: str
    side: Literal["buy_yes", "buy_no", "sell_yes", "sell_no"]
    action: Literal["open", "close", "partial"]
    price_cents: int
    contracts: int
    filled_at_utc: str  # ISO-8601
    conviction: int
    edge_pct: float
    signal_contributions: dict[str, float] = field(default_factory=dict)
    realized_pnl_cents: int | None = None  # populated on close / settle
    settlement_outcome: Literal["win", "loss", "push", "pending"] = "pending"
    dry_run: bool = True
    schema_version: str = SCHEMA_VERSION


# ---------- Risk state snapshot (Agent 2 writes hourly to S3) ----------


@dataclass
class RiskStateSnapshot:
    """Hourly snapshot of Agent 2's risk state to S3 `risk_state/daily_{date}.json`.

    Provides an audit trail and a restore point if Agent 2 restarts and Redis
    has been wiped.
    """

    snapshot_utc: str  # ISO-8601
    bankroll_cents: int
    daily_pnl_cents: int
    weekly_pnl_cents: int
    consecutive_losses: int
    paused_until: str = ""
    city_deployed_cents: dict[str, int] = field(default_factory=dict)
    city_date_brackets: dict[str, int] = field(default_factory=dict)
    open_positions: list[dict[str, Any]] = field(default_factory=list)
    schema_version: str = SCHEMA_VERSION


# ---------- V2 schema — append-only, do NOT edit existing classes above ----------

# Schema version constant for v2 (do NOT change SCHEMA_VERSION above).
SCHEMA_VERSION_V2: str = "2"


@dataclass
class EMOSParamsV2:
    """Extended EMOS parameters for v2 calibration (Stages 1-5).

    Carries named coefficients, feature spec, optional regime label,
    and distribution family.  A ``to_v1()`` method degrades to classical
    ``EMOSParams`` for backward compatibility when the model is Gaussian
    with only the four classical coefficients.

    V1 equivalence:
        a  ↔ coefficients["intercept"]
        b  ↔ coefficients["mu_slope"]
        c  ↔ coefficients["var_intercept"]
        d  ↔ coefficients["var_slope"]

    When constructed without the new fields the downstream predict() path
    through v2 behaves identically to v1 (Gaussian, no seasonal correction,
    no regime split).
    """

    schema_version: str = SCHEMA_VERSION_V2
    # Named coefficient dictionary; keys depend on feature_spec.
    coefficients: dict[str, float] = field(default_factory=lambda: {
        "intercept": 0.0,
        "mu_slope": 1.0,
        "sin_doy": 0.0,
        "cos_doy": 0.0,
        "sin_doy2": 0.0,
        "cos_doy2": 0.0,
        "var_intercept": 1.0,
        "var_slope": 1.0,
        "var_sin_doy": 0.0,
        "var_cos_doy": 0.0,
    })
    # Ordered list of feature names used to build the covariate matrix.
    feature_spec: list[str] = field(default_factory=lambda: ["mu_slope", "sigma_sq_ens"])
    # Optional regime label (e.g. "downslope", "marine_layer").
    regime: str | None = None
    # Distribution family: "gaussian" | "skewed_logistic" | "student_t"
    distribution_family: str = "gaussian"

    # V1-equivalent metadata fields.
    station: str = ""
    target: str = ""
    fitted_date: str = ""
    training_n: int = 0
    crps_score: float = float("inf")

    # Provenance breadcrumb: records when the fit collapsed to a lower-stage
    # fallback so downstream consumers can distinguish "Stage 2 ran with a
    # full feature spec" from "Stage 2 fell back to Stage 1" without having
    # to re-derive it from logs. See issue #5.
    #   None            — no fallback; the stage ran as intended.
    #   "stage2->stage1" — microclimate EMOS collapsed to seasonal-only
    #                      because feature_data was missing, the station has
    #                      no registered feature module, or covariate
    #                      construction raised.
    #   "stage3->pooled" — a per-regime fit used the pooled (all-data)
    #                      microclimate estimator because the regime had
    #                      too few samples or the per-regime fit raised.
    fallback_from: Literal["stage2->stage1", "stage3->pooled"] | None = None

    # ------------------------------------------------------------------ #
    # Convenience accessors for the classical four parameters              #
    # ------------------------------------------------------------------ #

    @property
    def a(self) -> float:
        """Bias intercept (v1 compat)."""
        return self.coefficients.get("intercept", 0.0)

    @property
    def b(self) -> float:
        """Mean slope (v1 compat)."""
        return self.coefficients.get("mu_slope", 1.0)

    @property
    def c(self) -> float:
        """Variance intercept (v1 compat)."""
        return self.coefficients.get("var_intercept", 1.0)

    @property
    def d(self) -> float:
        """Variance slope (v1 compat)."""
        return self.coefficients.get("var_slope", 1.0)

    # ------------------------------------------------------------------ #
    # Conversion helpers                                                   #
    # ------------------------------------------------------------------ #

    def to_v1(self) -> EMOSParams:
        """Degrade to classical EMOSParams (Gaussian, 4-param).

        Useful for backward-compat testing and for stages that only improve
        mean/variance without changing the distribution family.
        """
        return EMOSParams(
            a=self.a,
            b=self.b,
            c=self.c,
            d=self.d,
            fitted_date=self.fitted_date,
            station=self.station,
            target=self.target,
            training_n=self.training_n,
            crps_score=self.crps_score,
        )

    @classmethod
    def from_v1(cls, params: EMOSParams) -> EMOSParamsV2:
        """Upgrade a v1 EMOSParams to EMOSParamsV2 with zero seasonal corrections.

        The resulting v2 object predicts identically to v1 when fed through
        the v2 predict path (seasonal coefficients default to zero).
        """
        return cls(
            coefficients={
                "intercept": params.a,
                "mu_slope": params.b,
                "sin_doy": 0.0,
                "cos_doy": 0.0,
                "sin_doy2": 0.0,
                "cos_doy2": 0.0,
                "var_intercept": params.c,
                "var_slope": params.d,
                "var_sin_doy": 0.0,
                "var_cos_doy": 0.0,
            },
            feature_spec=["mu_slope", "sigma_sq_ens"],
            regime=None,
            distribution_family="gaussian",
            station=params.station,
            target=params.target,
            fitted_date=params.fitted_date,
            training_n=params.training_n,
            crps_score=params.crps_score,
        )


# ---------- Serialization helpers ----------


def to_jsonable(obj: Any) -> Any:
    """Recursively convert dataclasses + datetimes to JSON-safe primitives."""
    if hasattr(obj, "__dataclass_fields__"):
        return {k: to_jsonable(v) for k, v in asdict(obj).items()}
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [to_jsonable(v) for v in obj]
    return obj
