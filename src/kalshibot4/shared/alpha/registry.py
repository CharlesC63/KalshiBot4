"""Alpha registry — combines independent edge signals into a single trade signal.

Ported from KB3 `src/alpha/registry.py` with three deliberate changes:

1. NO `ClassVar` shared state. Each agent builds its own `AlphaRegistry()`
   and passes it into the decision pipeline. This removes the hidden-global
   coupling that made KB3's registry hard to test and impossible to run
   two instances of in-process.
2. NO file-based `save_state`/`load_state`. Persistence moves to
   `shared.redis` + `shared.s3` (tasks 11-12). The registry is now pure
   in-memory; the agent re-hydrates it on boot from Redis/S3.
3. `SignalInputs` gains a `context: dict`. Signals that need cross-tick
   state (e.g. opening-odds cache, prior-forecast cache) read/write here
   instead of in module globals. Agent 2 owns the dict's lifecycle.

Combination math is unchanged:
    combined_edge = sum(w_i * edge_i) / sum(w_i),  w_i = signal.weight * IC_i
Confidence = fraction of total weight whose edges agree in sign with the
combined edge.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from loguru import logger

from kalshibot4.shared.models import CalibratedForecast


class SignalFamily(StrEnum):
    """Three independent information sources for alpha; diversify across families."""

    MODEL_DIVERGENCE = "MODEL_DIVERGENCE"
    OBSERVATION = "OBSERVATION"
    MICROSTRUCTURE = "MICROSTRUCTURE"


@dataclass
class SignalInputs:
    """Universal input passed to every signal's `compute`.

    Not every field is used by every signal — microstructure signals only
    need the orderbook, while model-divergence signals need the grand PDF
    and the calibrated forecast.
    """

    station: str = ""
    market_ticker: str = ""
    market_price_yes: float = 0.5
    grand_ensemble_pdf: object | None = None  # GrandEnsemblePDF (duck-typed)
    calibrated_forecast: CalibratedForecast | None = None
    metar_obs: list | None = None  # list[MetarObs]
    nws_forecast: object | None = None  # NWSForecast (duck-typed)
    orderbook: object | None = None  # kalshi.client.Orderbook (duck-typed)
    forecast_timestamp: object | None = None
    # --- Per-model forecast fields (populated by decision pipeline from
    # Redis keys written by `agents.ingestion.nbm_fetcher` and
    # `agents.ingestion.per_model_fetcher`). `None` when the fetcher has
    # not yet populated Redis; consuming signals must treat `None` as
    # "no edge" and return 0.0.
    nbm_forecast_mean: float | None = None
    nbm_forecast_std: float | None = None
    gfs_forecast_mean: float | None = None
    ecmwf_forecast_mean: float | None = None
    context: dict[str, Any] = field(default_factory=dict)
    """Per-agent cross-tick scratch space (opening-odds cache, prior-forecast cache, ...).
    Replaces KB3's module-level globals. Agent 2 owns the dict."""


@dataclass
class AlphaSignal:
    """A single discoverable edge. `compute` returns edge in [-1, 1]."""

    signal_id: str
    family: str  # values of SignalFamily
    description: str
    compute: Callable[[SignalInputs], float]
    weight: float = 1.0
    is_active: bool = True


@dataclass
class CombinedEdge:
    """Output of `AlphaRegistry.compute_combined_edge`."""

    raw_edge: float = 0.0
    confidence: float = 0.0
    dominant_signal: str = ""
    signal_breakdown: dict[str, float] = field(default_factory=dict)


class AlphaRegistry:
    """In-process registry of active alpha signals + their IC weights.

    One instance per agent process. State lives on the instance — creating
    two registries gives you two fully isolated sets of signals/ICs.
    """

    def __init__(self) -> None:
        self._signals: dict[str, AlphaSignal] = {}
        self._ic_scores: dict[str, float] = {}

    def register(self, signal: AlphaSignal) -> None:
        self._signals[signal.signal_id] = signal
        logger.debug(
            f"Registered signal: {signal.signal_id} "
            f"(family={signal.family}, weight={signal.weight:.2f})"
        )

    def get_active_signals(self) -> list[AlphaSignal]:
        active = [s for s in self._signals.values() if s.is_active and s.weight > 0]
        return sorted(active, key=lambda s: s.weight, reverse=True)

    def set_ic(self, signal_id: str, ic: float) -> None:
        self._ic_scores[signal_id] = ic

    def get_ic(self, signal_id: str) -> float:
        # Default to 0.0 — unmeasured signals must NOT contribute to combined edge.
        # Signals get real IC from alpha_miner writing to `alpha_weights:*` in Redis;
        # a measurement floor of |ic| >= 0.03 is enforced in compute_combined_edge.
        return self._ic_scores.get(signal_id, 0.0)

    def set_weight(self, signal_id: str, weight: float) -> None:
        if signal_id in self._signals:
            self._signals[signal_id].weight = weight

    def set_active(self, signal_id: str, active: bool) -> None:
        if signal_id in self._signals:
            self._signals[signal_id].is_active = active

    def compute_combined_edge(self, inputs: SignalInputs) -> CombinedEdge:
        """Weighted average of active signals' edges; w_i = signal.weight * IC_i.

        Sign convention: a negative IC means the signal is an INVERSE predictor
        — its edge contribution's sign flips. We keep the sign on `weights[sid]`
        and use `sum(abs(w))` for the normalization denominator so that
        `combined_edge = sum(edge_i * w_i) / sum(|w_i|)` stays in [-1, 1] and a
        strong inverse signal contributes its information rather than being
        silently discarded.

        WARNING — self-sealing feedback loop (do NOT remove without a migration):
        `breakdown[sid] = edges[sid] * weights[sid] / sum(|w_j|)` is what gets
        persisted into `TradeRecord.signal_contributions`. When `|ic| < 0.03`
        (measurement floor), the weight is 0 and the contribution is 0 — the
        alpha_miner IC pipeline (`agents/alpha_miner/walk_forward.compute_signal_ic`
        and `agents/decay_monitor/ic_computer.compute_live_ic`) then sees a
        constant-zero series, takes the `len(set(contributions)) == 1` branch,
        and returns `IC=0.0`. Net effect: IC-floored signals can never
        auto-promote via the automated feedback loop; they need a manual Redis
        write to alpha_weights:<sid>. Tracked in KB4_Q1_AUDIT.md.
        """
        active_signals = self.get_active_signals()
        if not active_signals:
            return CombinedEdge(dominant_signal="none")

        edges: dict[str, float] = {}
        weights: dict[str, float] = {}

        for signal in active_signals:
            try:
                edge = signal.compute(inputs)
            except Exception as e:
                logger.warning(f"Signal {signal.signal_id} computation failed: {e}")
                continue
            edge = max(-1.0, min(1.0, float(edge)))
            edges[signal.signal_id] = edge
            # IC measurement floor: signals with |ic| < 0.03 are below our noise
            # threshold (600-sample Spearman IC SE ≈ 0.04) and must not influence
            # combined edge. Default IC is 0.0 (unmeasured) which zeros out weight.
            # Sign of `effective_ic` is preserved so inverse predictors flip the
            # contribution's sign (see method docstring).
            ic = self._ic_scores.get(signal.signal_id, 0.0)
            effective_ic = ic if abs(ic) >= 0.03 else 0.0
            weights[signal.signal_id] = signal.weight * effective_ic

        if not edges:
            return CombinedEdge(dominant_signal="none")

        # Use sum(|w|) so combined_edge stays bounded in [-1, 1] when some
        # weights are negative (inverse predictors).
        total_weight_abs = sum(abs(w) for w in weights.values())
        if total_weight_abs <= 0:
            return CombinedEdge(dominant_signal="none")

        combined_edge = sum(edges[sid] * weights[sid] for sid in edges) / total_weight_abs
        breakdown = {sid: edges[sid] * weights[sid] / total_weight_abs for sid in edges}

        if combined_edge != 0:
            # A signal "agrees" when its SIGNED contribution (edge * weight)
            # has the same sign as the combined edge. For a negative-IC signal,
            # this means its raw edge points opposite the combined — correct,
            # because the inverse predictor says "fade the raw direction".
            agreement_weight = sum(
                abs(weights[sid])
                for sid in edges
                if (edges[sid] * weights[sid] > 0) == (combined_edge > 0)
            )
            confidence = agreement_weight / total_weight_abs
        else:
            confidence = 0.0

        dominant = max(breakdown, key=lambda k: abs(breakdown[k]))
        return CombinedEdge(
            raw_edge=float(combined_edge),
            confidence=float(confidence),
            dominant_signal=dominant,
            signal_breakdown=breakdown,
        )
