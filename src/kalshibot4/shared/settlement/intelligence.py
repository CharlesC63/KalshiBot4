"""Settlement probability engine — ASOS rounding, DST windows, NWS bias.

Ported from KB3 `src/settlement/intelligence.py`. KB3 wrapped the pipeline
in a `SettlementIntelligence` class whose only state was `(_mc_n, _rng)`.
KB4 lifts the pipeline into pure module-level functions that accept a
`rng_seed` per call so outputs are deterministic for identical inputs —
KB3's shared RNG caused results to drift with call order.

Pipeline (applied in order):
  1. Raw probability from calibrated Gaussian (`prob_above`/`_below`/`_in_range`)
  2. ASOS F->C->F rounding — Monte Carlo replacement of the raw probability
  3. DST observation window — small p-adjustment + fall-back uncertainty flag
  4. NWS bias — `-bias_correction * pdf(threshold)` (local-gradient approx)

The ASOS step REPLACES the raw probability (it's a better estimator),
whereas DST and bias are ADDITIVE adjustments on top of the ASOS estimate.
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

import numpy as np
from scipy.stats import norm

from kalshibot4.shared.models import CalibratedForecast

from .parsing import (
    STATION_TIMEZONE,
    ComparisonType,
    MarketStructure,
    parse_kalshi_market_structure,
)

if TYPE_CHECKING:
    from .tail_calibration import TailCalConfig

logger = logging.getLogger(__name__)

DEFAULT_MC_N = 10_000
DEFAULT_RNG_SEED = 42


@dataclass
class SettlementProbability:
    """Final P(YES) plus decomposition of the adjustments that produced it."""

    p_yes: float
    p_yes_raw: float
    rounding_adj: float = 0.0
    dst_adj: float = 0.0
    bias_adj: float = 0.0
    is_high_uncertainty: bool = False
    uncertainty_reasons: list[str] = field(default_factory=list)
    expected_settlement_f: float = 0.0


HARDCODED_BIAS_TABLE: dict[tuple[str, int], float] = {
    ("min", 12): -4.0, ("min", 1): -4.0, ("min", 2): -3.0,
    ("min", 3): -2.0, ("min", 4): -1.5, ("min", 5): -1.0,
    ("min", 6): -0.5, ("min", 7): -0.5, ("min", 8): -0.5,
    ("min", 9): -1.0, ("min", 10): -2.0, ("min", 11): -3.0,
    ("max", 6): 0.5, ("max", 7): 0.5, ("max", 8): 0.5,
    ("max", 12): 1.0, ("max", 1): 1.0, ("max", 2): 0.5,
    ("max", 3): 0.0, ("max", 4): 0.0, ("max", 5): 0.0,
    ("max", 9): 0.0, ("max", 10): 0.0, ("max", 11): 0.5,
}  # fmt: skip

STATION_BIAS_OVERRIDES: dict[tuple[str, str, int], float] = {
    ("KPHX", "max", 6): 1.0, ("KPHX", "max", 7): 1.5, ("KPHX", "max", 8): 1.0,
    ("KMIA", "min", 12): -1.5, ("KMIA", "min", 1): -1.5, ("KMIA", "min", 2): -1.0,
    ("KDEN", "min", 12): -5.0, ("KDEN", "min", 1): -6.0, ("KDEN", "min", 2): -4.0,
}  # fmt: skip


_TAIL_CAL_TRUTHY = {"1", "true", "yes", "on"}


def _tail_cal_enabled() -> bool:
    """Cheap enabled-check that avoids importing the tail-cal module (and its
    scikit-learn dependency) on the default, disabled path. Env var wins over
    the pydantic setting, matching ``tail_calibration.resolve_config``."""
    raw = os.environ.get("TAIL_CAL_ENABLED")
    if raw is not None:
        return raw.strip().lower() in _TAIL_CAL_TRUTHY
    try:
        from kalshibot4.shared.config.settings import settings

        return bool(settings.TAIL_CAL_ENABLED)
    except Exception:
        return False


def _resolve_tail_cal_config() -> TailCalConfig | None:
    """Full tail-cal config when enabled, else ``None``. Fails open to ``None``
    (Gaussian) on any error so a misconfigured wrapper never blocks trading."""
    if not _tail_cal_enabled():
        return None
    try:
        from .tail_calibration import resolve_config

        return resolve_config()
    except Exception:
        logger.exception("TAIL_CAL config resolution failed; using Gaussian")
        return None


def _t_scale(sigma: float, df: int) -> float:
    """Variance-matched Student-t scale for a target standard deviation ``sigma``.

    A Student-t with ``df`` d.o.f. has variance ``df/(df-2)``, so passing
    ``scale=sigma`` straight into the t-CDF would inflate the predictive
    standard deviation by ``sqrt(df/(df-2))`` (~29% at df=5) -- a hidden,
    uncapped widening stacked on top of the explicit ``inflate_sigma`` factor.
    Rescaling by ``sqrt((df-2)/df)`` gives the t the SAME std as ``sigma`` so it
    contributes ONLY fatter tails. The ``df<=2`` branch is a defensive numeric
    guard only: ``df<3`` is rejected upstream in ``resolve_config`` (clamped to
    3), and there the t variance is infinite/undefined so returning ``sigma``
    unchanged does NOT preserve the variance match -- it must never be reached
    on the live path."""
    if df > 2:
        return sigma * math.sqrt((df - 2) / df)
    return sigma


def compute_settlement_probability(
    calibrated_forecast: CalibratedForecast,
    ticker: str,
    title: str,
    station: str,
    target_date: date,
    mc_n: int = DEFAULT_MC_N,
    rng_seed: int = DEFAULT_RNG_SEED,
) -> SettlementProbability:
    """Main entry point: forecast + market → P(YES) with adjustment breakdown.

    Defaults to the calibrated-Gaussian pipeline. When tail calibration is
    enabled (``TAIL_CAL_ENABLED``; see
    :mod:`kalshibot4.shared.settlement.tail_calibration`) the forecast sigma is
    inflated per (station, target) and the raw probability + NWS-bias pdf term
    are evaluated under a variance-matched Student-t to counter EMOS over-
    confidence. In the default SHADOW sub-mode both surfaces are computed and
    logged side by side, but the unchanged Gaussian value is still returned.
    """
    structure = parse_kalshi_market_structure(ticker, title)
    if not structure.station_icao:
        structure.station_icao = station

    is_max = structure.market_type == "high_temp"
    target = "max" if is_max else "min"

    config = _resolve_tail_cal_config()
    if config is None:
        return _settlement_core(
            calibrated_forecast,
            structure,
            station,
            target_date,
            is_max,
            mc_n,
            rng_seed,
            tail_df=None,
        )

    try:
        from .tail_calibration import inflate_sigma

        tail_forecast, k_applied = inflate_sigma(
            calibrated_forecast,
            station,
            target,
            config,
        )
        tail_result = _settlement_core(
            tail_forecast,
            structure,
            station,
            target_date,
            is_max,
            mc_n,
            rng_seed,
            tail_df=config.df,
        )
    except Exception:
        logger.exception(
            "TAIL_CAL evaluation failed for %s; falling back to Gaussian",
            ticker,
        )
        return _settlement_core(
            calibrated_forecast,
            structure,
            station,
            target_date,
            is_max,
            mc_n,
            rng_seed,
            tail_df=None,
        )

    if config.shadow:
        gaussian_result = _settlement_core(
            calibrated_forecast,
            structure,
            station,
            target_date,
            is_max,
            mc_n,
            rng_seed,
            tail_df=None,
        )
        logger.info(
            "TAIL_CAL shadow %s/%s @%s: p_yes gaussian=%.4f tail=%.4f | "
            "p_yes_raw %.4f->%.4f sigma %.3f->%.3f k=%.3f df=%d",
            station,
            target,
            target_date.isoformat(),
            gaussian_result.p_yes,
            tail_result.p_yes,
            gaussian_result.p_yes_raw,
            tail_result.p_yes_raw,
            calibrated_forecast.sigma_cal,
            tail_forecast.sigma_cal,
            k_applied,
            config.df,
        )
        return gaussian_result

    logger.info(
        "TAIL_CAL applied %s/%s @%s: p_yes=%.4f p_yes_raw=%.4f sigma %.3f->%.3f k=%.3f df=%d",
        station,
        target,
        target_date.isoformat(),
        tail_result.p_yes,
        tail_result.p_yes_raw,
        calibrated_forecast.sigma_cal,
        tail_forecast.sigma_cal,
        k_applied,
        config.df,
    )
    return tail_result


def _settlement_core(
    forecast: CalibratedForecast,
    structure: MarketStructure,
    station: str,
    target_date: date,
    is_max: bool,
    mc_n: int,
    rng_seed: int,
    *,
    tail_df: int | None,
) -> SettlementProbability:
    """Assemble a :class:`SettlementProbability` from a single forecast.

    ``tail_df=None`` keeps the calibrated Gaussian for the raw probability and
    the NWS-bias pdf term (byte-for-byte the historical behaviour). An int
    routes both through a variance-matched Student-t with that many d.o.f. The
    ASOS Monte-Carlo step ALWAYS stays Gaussian -- it models integer-°F
    reporting rounding, not residual fat tails -- but reads ``forecast`` as
    given, so any sigma-inflation already applied still widens it.
    """
    threshold_f = structure.threshold_f
    target = "max" if is_max else "min"

    p_raw = _raw_probability(forecast, structure, tail_df=tail_df)

    if structure.comparison == ComparisonType.RANGE and structure.threshold_upper_f is not None:
        p_rounded = apply_asos_range_correction(
            threshold_f,
            structure.threshold_upper_f,
            forecast,
            mc_n,
            rng_seed,
        )
    elif structure.comparison == ComparisonType.BELOW:
        p_rounded = 1.0 - apply_asos_rounding_correction(
            threshold_f,
            forecast,
            mc_n,
            rng_seed,
            strict_inequality=True,
        )
    else:
        p_rounded = apply_asos_rounding_correction(
            threshold_f,
            forecast,
            mc_n,
            rng_seed,
        )
    rounding_adj = p_rounded - p_raw

    dst_adj, is_high_uncertainty, uncertainty_reasons = _dst_adjustment(
        station,
        target_date,
        is_max,
    )

    bias_correction = get_nws_bias_correction(station, target, target_date.month)
    sigma = forecast.sigma_cal
    if sigma > 0:
        if tail_df is None:
            pdf_at_threshold = float(
                norm.pdf(threshold_f, loc=forecast.mu_cal, scale=sigma),
            )
        else:
            from .tail_calibration import t_pdf

            pdf_at_threshold = t_pdf(
                threshold_f,
                forecast.mu_cal,
                _t_scale(sigma, tail_df),
                tail_df,
            )
        bias_adj = -bias_correction * pdf_at_threshold
    else:
        bias_adj = 0.0

    p_yes = max(0.001, min(0.999, p_rounded + dst_adj + bias_adj))
    expected_settlement = forecast.mu_cal + bias_correction

    return SettlementProbability(
        p_yes=p_yes,
        p_yes_raw=p_raw,
        rounding_adj=rounding_adj,
        dst_adj=dst_adj,
        bias_adj=bias_adj,
        is_high_uncertainty=is_high_uncertainty,
        uncertainty_reasons=uncertainty_reasons,
        expected_settlement_f=expected_settlement,
    )


def _raw_probability(
    forecast: CalibratedForecast,
    structure: MarketStructure,
    tail_df: int | None = None,
) -> float:
    if tail_df is None:
        if structure.comparison == ComparisonType.ABOVE:
            return forecast.prob_above(structure.threshold_f)
        if structure.comparison == ComparisonType.BELOW:
            return forecast.prob_below(structure.threshold_f)
        upper = structure.threshold_upper_f or structure.threshold_f + 10
        return forecast.prob_in_range(structure.threshold_f, upper)

    from .tail_calibration import t_prob_above, t_prob_below, t_prob_in_range

    mu = forecast.mu_cal
    sigma_t = _t_scale(forecast.sigma_cal, tail_df)
    if structure.comparison == ComparisonType.ABOVE:
        return t_prob_above(structure.threshold_f, mu, sigma_t, tail_df)
    if structure.comparison == ComparisonType.BELOW:
        return t_prob_below(structure.threshold_f, mu, sigma_t, tail_df)
    upper = structure.threshold_upper_f or structure.threshold_f + 10
    return t_prob_in_range(structure.threshold_f, upper, mu, sigma_t, tail_df)


def apply_asos_rounding_correction(
    threshold_f: float,
    calibrated_forecast: CalibratedForecast,
    mc_n: int = DEFAULT_MC_N,
    rng_seed: int = DEFAULT_RNG_SEED,
    *,
    strict_inequality: bool = False,
) -> float:
    """Monte Carlo estimate of P(ASOS_reported >= threshold_f).

    Applies the ASOS F->C->F rounding pipeline to samples drawn from the
    calibrated Gaussian. Pass `strict_inequality=True` to get P(>threshold)
    (used for BELOW markets where P(YES) = 1 - P(ASOS > threshold)).
    """
    mu = calibrated_forecast.mu_cal
    sigma = calibrated_forecast.sigma_cal

    if sigma <= 0:
        reported = _asos_round(mu)
        if strict_inequality:
            return 1.0 if reported > threshold_f else 0.0
        return 1.0 if reported >= threshold_f else 0.0

    samples_reported = _asos_round_samples(mu, sigma, mc_n, rng_seed)
    if strict_inequality:
        return float(np.sum(samples_reported > threshold_f) / mc_n)
    return float(np.sum(samples_reported >= threshold_f) / mc_n)


def apply_asos_range_correction(
    lower_f: float,
    upper_f: float,
    calibrated_forecast: CalibratedForecast,
    mc_n: int = DEFAULT_MC_N,
    rng_seed: int = DEFAULT_RNG_SEED,
) -> float:
    """Monte Carlo estimate of P(lower_f <= ASOS_reported <= upper_f)."""
    mu = calibrated_forecast.mu_cal
    sigma = calibrated_forecast.sigma_cal

    if sigma <= 0:
        reported = _asos_round(mu)
        return 1.0 if lower_f <= reported <= upper_f else 0.0

    samples_reported = _asos_round_samples(mu, sigma, mc_n, rng_seed)
    in_range = (samples_reported >= lower_f) & (samples_reported <= upper_f)
    return float(np.sum(in_range) / mc_n)


def _asos_round(temp_f: float) -> float:
    """Single-value ASOS rounding: F -> 0.1C -> integer F."""
    temp_c = (temp_f - 32.0) * 5.0 / 9.0
    temp_c_rounded = round(temp_c, 1)
    temp_f_back = temp_c_rounded * 9.0 / 5.0 + 32.0
    return round(temp_f_back)


def _asos_round_samples(mu: float, sigma: float, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    samples_f = rng.normal(mu, sigma, size=n)
    samples_c = (samples_f - 32.0) * 5.0 / 9.0
    samples_c_rounded = np.round(samples_c, 1)
    samples_f_back = samples_c_rounded * 9.0 / 5.0 + 32.0
    return np.asarray(np.round(samples_f_back))


def get_dst_observation_window(
    station: str,
    target_date: date,
) -> tuple[datetime, datetime]:
    """(start_utc, end_utc) for the CLI observation window — always LST-aligned.

    NWS CLI boundaries are midnight-to-midnight in Local Standard Time
    regardless of DST state, so we subtract the station's January UTC offset
    (which is always the standard-time offset) from naive LST midnights.
    """
    tz_name = STATION_TIMEZONE.get(station)
    if not tz_name:
        logger.warning("Unknown timezone for %s; assuming America/New_York", station)
        tz_name = "America/New_York"

    tz = ZoneInfo(tz_name)
    jan1 = datetime(target_date.year, 1, 1, tzinfo=tz)
    std_utc_offset = jan1.utcoffset()
    assert std_utc_offset is not None

    start_lst = datetime(target_date.year, target_date.month, target_date.day)
    next_day = target_date + timedelta(days=1)
    end_lst = datetime(next_day.year, next_day.month, next_day.day)

    start_utc = start_lst.replace(tzinfo=UTC) - std_utc_offset
    end_utc = end_lst.replace(tzinfo=UTC) - std_utc_offset
    return start_utc, end_utc


def get_nws_bias_correction(station: str, target: str, month: int) -> float:
    """Historical (NWS_forecast - actual) bias in °F.

    Negative = NWS runs warm (over-forecasts). Station-specific overrides
    take priority over the generic seasonal table.
    """
    station_key = (station, target, month)
    if station_key in STATION_BIAS_OVERRIDES:
        return STATION_BIAS_OVERRIDES[station_key]
    return HARDCODED_BIAS_TABLE.get((target, month), 0.0)


def _dst_adjustment(
    station: str,
    target_date: date,
    is_max: bool,
) -> tuple[float, bool, list[str]]:
    """DST-window probability tweak + fall-back uncertainty flag."""
    reasons: list[str] = []
    dst_adj = 0.0
    is_high_uncertainty = False

    tz_name = STATION_TIMEZONE.get(station)
    if not tz_name:
        return dst_adj, is_high_uncertainty, reasons

    try:
        tz = ZoneInfo(tz_name)
        local_dt = datetime(
            target_date.year,
            target_date.month,
            target_date.day,
            tzinfo=tz,
        )
        utc_offset = local_dt.utcoffset()
        std_offset = local_dt.replace(month=1).utcoffset()

        if utc_offset != std_offset:
            dst_adj = 0.005 if is_max else -0.005

        day_before = target_date - timedelta(days=1)
        local_before = datetime(
            day_before.year,
            day_before.month,
            day_before.day,
            tzinfo=tz,
        )
        before_offset = local_before.utcoffset()
        if before_offset is not None and utc_offset is not None and before_offset != utc_offset:
            if before_offset > utc_offset:
                is_high_uncertainty = True
                reasons.append(
                    "DST fall-back transition: doubled hour creates ambiguous "
                    "temperature attribution",
                )
                dst_adj = 0.01 if is_max else -0.01
            else:
                reasons.append(
                    "DST spring-forward: one hour lost from observation window",
                )
    except Exception as exc:
        logger.warning("DST window computation failed for %s: %s", station, exc)
        reasons.append(f"DST computation error: {exc}")

    return dst_adj, is_high_uncertainty, reasons
