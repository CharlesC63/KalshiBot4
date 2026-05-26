"""Conviction scorer — 0-100 score for trade candidates.

Ported from KB3 `src/risk/conviction.py`. The KB3 class had no instance
state — it's just a bag of functions that operate on arguments. KB4
exposes them as pure module-level functions and keeps `ConvictionResult`.

Five weighted factors:
  - Model edge (60%): raw edge magnitude — primary driver
  - Signal agreement (10%): CombinedEdge confidence
  - Time-of-day alignment (10%): optimal trading windows per city
  - Data quality (15%): forecast freshness, ensemble spread, EMOS CRPS
  - Historical win rate (5%): per-city win rate from trade history
"""

from __future__ import annotations

from dataclasses import dataclass

# Hardcoded conservative floor. `Settings.MIN_CONVICTION` (from env) may
# *tighten* this via `_resolved_min_conviction()` but can never loosen it.
# See Finding C in the 2026-04-21 post-go-live audit for history.
MIN_CONVICTION = 60
CITY_OVERRIDES: dict[str, int] = {
    "NY": 75,
    "MIA": 75,
}


def _resolved_min_conviction() -> int:
    """Return the effective generic-city conviction threshold.

    Reads `Settings.MIN_CONVICTION` at call time (not import time) so
    tests that `monkeypatch.setenv("MIN_CONVICTION", ...)` pick up the
    override via a fresh `Settings()`. The hardcoded `MIN_CONVICTION`
    (60) is a floor — env can raise it but not lower it.
    """
    try:
        from kalshibot4.shared.config.settings import settings as _s

        env_val = int(_s.MIN_CONVICTION or 0)
    except Exception:  # noqa: BLE001 — must never block trading
        env_val = 0
    return max(MIN_CONVICTION, env_val)

WEIGHT_MODEL_EDGE = 0.60
WEIGHT_SIGNAL_AGREEMENT = 0.10
WEIGHT_TIME_OF_DAY = 0.10
WEIGHT_DATA_QUALITY = 0.15
WEIGHT_HISTORICAL_WR = 0.05

KALSHI_TAKER_FEE = 0.07
MIN_NET_EDGE = 0.03


@dataclass
class ConvictionResult:
    total_score: float
    model_edge_score: float
    signal_agreement_score: float
    time_of_day_score: float
    data_quality_score: float
    historical_wr_score: float
    raw_edge: float
    fee_adjusted_edge: float
    passes_min_edge: bool
    min_conviction_for_city: int

    @property
    def passes_conviction(self) -> bool:
        return self.total_score >= self.min_conviction_for_city and self.passes_min_edge


def _fee_drag(side: str, market_price_yes: float) -> float:
    if side == "YES":
        return KALSHI_TAKER_FEE * (1.0 - market_price_yes)
    if side == "NO":
        return KALSHI_TAKER_FEE * market_price_yes
    return KALSHI_TAKER_FEE * max(market_price_yes, 1.0 - market_price_yes)


def _time_of_day_score(local_hour: int | None) -> float:
    if local_hour is None:
        return 30.0
    if 6 <= local_hour <= 10:
        return 85.0
    if 11 <= local_hour <= 14:
        return 70.0
    if 15 <= local_hour <= 17:
        return 80.0
    if 18 <= local_hour <= 20:
        return 40.0
    if 21 <= local_hour <= 23 or 0 <= local_hour <= 2:
        return 15.0
    if 3 <= local_hour <= 5:
        return 25.0
    return 30.0


def _data_quality_score(
    emos_crps: float | None,
    ensemble_std: float | None,
    forecast_age_minutes: float | None,
) -> float:
    score = 50.0
    if emos_crps is not None:
        if emos_crps < 1.5:
            score += 20.0
        elif emos_crps < 2.5:
            score += 10.0
        elif emos_crps > 5.0:
            score -= 20.0
        elif emos_crps > 3.5:
            score -= 10.0
    if ensemble_std is not None:
        if ensemble_std < 2.0:
            score += 20.0
        elif ensemble_std < 3.0:
            score += 10.0
        elif ensemble_std > 5.0:
            score -= 15.0
    if forecast_age_minutes is not None:
        if forecast_age_minutes < 30:
            score += 10.0
        elif forecast_age_minutes < 60:
            score += 5.0
        elif forecast_age_minutes > 120:
            score -= 15.0
    return max(0.0, min(100.0, score))


def score(
    raw_edge: float,
    confidence: float,
    market_price_yes: float,
    city: str,
    side: str,
    local_hour: int | None = None,
    emos_crps: float | None = None,
    ensemble_std: float | None = None,
    forecast_age_minutes: float | None = None,
    historical_win_rate: float | None = None,
) -> ConvictionResult:
    """Score a trade candidate on 0-100 conviction scale."""
    edge = raw_edge if side == "YES" else -raw_edge
    abs_edge = abs(edge)

    fee_drag = _fee_drag(side, market_price_yes)
    fee_adjusted_edge = abs_edge - fee_drag
    passes_min_edge = fee_adjusted_edge > MIN_NET_EDGE

    if abs_edge <= 0:
        model_edge_score = 0.0
    else:
        model_edge_score = min(
            100.0,
            50.0 + abs_edge * 200.0 + min(abs_edge, 0.5) ** 0.5 * 40.0,
        )

    signal_agreement_score = min(100.0, max(0.0, confidence * 100.0))
    tod_score = _time_of_day_score(local_hour)
    dq_score = _data_quality_score(emos_crps, ensemble_std, forecast_age_minutes)
    wr_score = historical_win_rate * 100.0 if historical_win_rate is not None else 65.0

    total = (
        model_edge_score * WEIGHT_MODEL_EDGE
        + signal_agreement_score * WEIGHT_SIGNAL_AGREEMENT
        + tod_score * WEIGHT_TIME_OF_DAY
        + dq_score * WEIGHT_DATA_QUALITY
        + wr_score * WEIGHT_HISTORICAL_WR
    )

    return ConvictionResult(
        total_score=round(total, 1),
        model_edge_score=round(model_edge_score, 1),
        signal_agreement_score=round(signal_agreement_score, 1),
        time_of_day_score=round(tod_score, 1),
        data_quality_score=round(dq_score, 1),
        historical_wr_score=round(wr_score, 1),
        raw_edge=round(abs_edge, 4),
        fee_adjusted_edge=round(fee_adjusted_edge, 4),
        passes_min_edge=passes_min_edge,
        min_conviction_for_city=CITY_OVERRIDES.get(city, _resolved_min_conviction()),
    )
