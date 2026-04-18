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
        return self._ic_scores.get(signal_id, 1.0)

    def set_weight(self, signal_id: str, weight: float) -> None:
        if signal_id in self._signals:
            self._signals[signal_id].weight = weight

    def set_active(self, signal_id: str, active: bool) -> None:
        if signal_id in self._signals:
            self._signals[signal_id].is_active = active

    def compute_combined_edge(self, inputs: SignalInputs) -> CombinedEdge:
        """Weighted average of active signals' edges; w_i = signal.weight * IC_i."""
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
            ic = max(self._ic_scores.get(signal.signal_id, 1.0), 0.0)
            weights[signal.signal_id] = signal.weight * ic

        if not edges:
            return CombinedEdge(dominant_signal="none")

        total_weight = sum(weights.values())
        if total_weight <= 0:
            return CombinedEdge(dominant_signal="none")

        combined_edge = sum(edges[sid] * weights[sid] for sid in edges) / total_weight
        breakdown = {sid: edges[sid] * weights[sid] / total_weight for sid in edges}

        if combined_edge != 0:
            agreement_weight = sum(
                weights[sid] for sid in edges if (edges[sid] > 0) == (combined_edge > 0)
            )
            confidence = agreement_weight / total_weight
        else:
            confidence = 0.0

        dominant = max(breakdown, key=lambda k: abs(breakdown[k]))
        return CombinedEdge(
            raw_edge=float(combined_edge),
            confidence=float(confidence),
            dominant_signal=dominant,
            signal_breakdown=breakdown,
        )
