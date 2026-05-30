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


def _ic_semantics_v2() -> bool:
    """Whether to use the corrected (V2) IC-weighting semantics.

    Read from `Settings.ALPHA_IC_SEMANTICS_V2` at call time (not import time) so
    the blend can be flipped live via env without a redeploy. Defaults to True
    (corrected) and fails safe to True if settings cannot be loaded.
    """
    try:
        from kalshibot4.shared.config.settings import settings as _s

        return bool(_s.ALPHA_IC_SEMANTICS_V2)
    except Exception:
        return True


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
        # Raw measured IC; 0.0 when unmeasured. Signals get real IC from
        # alpha_miner writing to `alpha_weights:*` in Redis. How an unmeasured IC
        # affects the blend depends on `ALPHA_IC_SEMANTICS_V2` (see
        # compute_combined_edge): V2 treats unmeasured as a 1.0 multiplier, the
        # legacy path treats it (and |ic| < 0.03) as 0 weight.
        return self._ic_scores.get(signal_id, 0.0)

    def set_weight(self, signal_id: str, weight: float) -> None:
        if signal_id in self._signals:
            self._signals[signal_id].weight = weight

    def set_active(self, signal_id: str, active: bool) -> None:
        if signal_id in self._signals:
            self._signals[signal_id].is_active = active

    def compute_combined_edge(self, inputs: SignalInputs) -> CombinedEdge:
        """Weighted average of active signals' edges; w_i = signal.weight * IC_mult.

        The IC multiplier semantics are flag-gated on `ALPHA_IC_SEMANTICS_V2`
        (read live via `_ic_semantics_v2()`); both paths normalise by `sum(|w|)`
        so `combined_edge = sum(edge_i * w_i) / sum(|w_i|)` stays in [-1, 1].

        V2 (corrected, DEFAULT) — IC is a NON-NEGATIVE confidence multiplier:
          * unmeasured signal (no IC in `_ic_scores`)  -> multiplier 1.0
            (contributes at its registered weight),
          * measured IC                                -> multiplier = IC,
          * negative IC                                -> CLAMPED to 0 (muted).
        An inverse predictor is silenced, not sign-flipped. Because unmeasured
        signals now carry weight, all weights are >= 0 and the self-sealing loop
        below does not apply.

        Legacy (ALPHA_IC_SEMANTICS_V2=false) — pre-audit behaviour:
        `effective_ic = ic if |ic| >= 0.03 else 0.0`, SIGN-PRESERVED, so an
        unmeasured/floored signal contributes 0 and a negative-IC signal flips
        its contribution's sign.

        WARNING — legacy-path self-sealing feedback loop (do NOT remove without a
        migration): under the legacy path `breakdown[sid]` (persisted into
        `TradeRecord.signal_contributions`) is 0 whenever `|ic| < 0.03`, so the
        alpha_miner IC pipeline (`agents/alpha_miner/walk_forward.compute_signal_ic`
        and `agents/decay_monitor/ic_computer.compute_live_ic`) sees a
        constant-zero series, takes the `len(set(contributions)) == 1` branch, and
        returns `IC=0.0` — IC-floored signals can never auto-promote and need a
        manual Redis write to alpha_weights:<sid>. The V2 default breaks this loop
        by giving unmeasured signals a 1.0 multiplier. Tracked in KB4_Q1_AUDIT.md.
        """
        active_signals = self.get_active_signals()
        if not active_signals:
            return CombinedEdge(dominant_signal="none")

        edges: dict[str, float] = {}
        weights: dict[str, float] = {}

        # Resolve the IC-weighting semantics once per call (see docstring).
        ic_v2 = _ic_semantics_v2()

        for signal in active_signals:
            sid = signal.signal_id
            try:
                edge = signal.compute(inputs)
            except Exception as e:
                logger.warning(f"Signal {sid} computation failed: {e}")
                continue
            edge = max(-1.0, min(1.0, float(edge)))
            edges[sid] = edge
            if ic_v2:
                # Corrected: IC is a non-negative confidence multiplier. Unmeasured
                # (not in `_ic_scores`) defaults to 1.0 so the signal contributes at
                # its registered weight; a measured IC scales it; a negative IC is
                # clamped to 0 (muted, not sign-flipped).
                if sid in self._ic_scores:
                    multiplier = max(0.0, self._ic_scores[sid])
                else:
                    multiplier = 1.0
                weights[sid] = signal.weight * multiplier
            else:
                # Legacy: |ic| < 0.03 (incl. unmeasured IC=0.0) zeroes the weight;
                # sign preserved so inverse predictors flip the contribution's sign.
                ic = self._ic_scores.get(sid, 0.0)
                effective_ic = ic if abs(ic) >= 0.03 else 0.0
                weights[sid] = signal.weight * effective_ic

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
