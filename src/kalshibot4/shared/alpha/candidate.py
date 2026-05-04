"""`CandidateSignal` — parametric (operator, feature_a, feature_b) signal tuple.

This module is the **runtime-compatible** retrofit of the original Phase 1
offline IC-eval dataclass. It solves two problems at once:

1. It exposes the `AlphaSignal` protocol (`signal_id`, `family`, `weight`,
   `is_active`, `description`, and `compute(inputs) -> float`) so that
   `AlphaRegistry.register(candidate)` no longer crashes with
   ``AttributeError: 'CandidateSignal' object has no attribute 'family'``.
2. It keeps the offline IC-eval behaviour (`extract(inputs) -> float | None`)
   so downstream coverage/IC math can still distinguish "signal said no
   opinion" (None) from "input data unavailable" (None) from "zero edge"
   (0.0).

Approach C from the retrofit spec — the live feature provider is
`FeatureDef.extract`, which is already injectable at construction time
(the feature library dispatches on name). This keeps offline and online
execution paths identical: no separate Redis/parquet sidecar, no plumbing
beyond a `feature_provider` hook for tests.

Live behaviour:
    * `compute(inputs)` always returns a float (0.0 on missing operand),
      satisfying the `AlphaSignal.compute` contract.
    * `family`, `weight`, `is_active` are mutable runtime attributes that
      the miner / decay monitor / trading bootstrap can overwrite.

Offline behaviour:
    * `extract(inputs)` returns `float | None`. Legacy callers that read
      the parquet-driven offline path should use `extract`.
    * `structural_hash`, `canonical_tuple`, `human_name` are preserved
      for dedup and reporting.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Optional

from kalshibot4.shared.alpha.features.library import FeatureDef
from kalshibot4.shared.alpha.operators import OperatorDef
from kalshibot4.shared.alpha.registry import SignalFamily, SignalInputs

# ``FeatureProvider`` is the runtime hook that lets tests/alternate backends
# swap out how a feature is extracted from a :class:`SignalInputs`. If set on
# a :class:`CandidateSignal`, it takes the feature *name* + inputs and returns
# the same shape ``FeatureDef.extract`` would (``float | None``). The default
# ``None`` provider falls back to the in-library ``FeatureDef.extract`` —
# i.e. the offline/online path behaves identically unless overridden.
FeatureProvider = Callable[[str, SignalInputs], Optional[float]]


def _candidate_signal_id(
    op: OperatorDef,
    a: FeatureDef,
    b: FeatureDef | None = None,
) -> str:
    """Construct the canonical signal id: ``cand_<op>_<a>[_<b>]``."""
    if b is None:
        return f"cand_{op.name}_{a.name}"
    return f"cand_{op.name}_{a.name}_{b.name}"


@dataclass
class CandidateSignal:
    """A depth-1 combinator candidate: ``op(feature_a [, feature_b])``.

    Runtime attributes (mutable; default-populated so registry can
    set_weight / set_active without surprise):
        * ``signal_id``    — stable id used as the Redis key suffix.
        * ``family``       — ``SignalFamily`` value; defaults to
          ``OBSERVATION`` which is a safe "no special divergence / no
          microstructure assumption" bucket for every candidate we've
          generated so far.
        * ``weight``       — runtime weight the registry respects.
        * ``is_active``    — gate: registry.get_active_signals() filters
          on ``is_active and weight > 0``.
        * ``description``  — one-line human readable string.
        * ``feature_provider`` — optional override for feature extraction.
          When None (the default) the static ``FeatureDef.extract`` path
          is used. Tests inject an in-memory dict-backed provider; an
          alternate online path (e.g. Redis-backed) can do the same.

    ``compute(inputs)`` returns a ``float`` in ``[-operator_max, ...]``
    — concrete range depends on the operator. The registry clamps to
    ``[-1, 1]`` downstream, so candidates that produce unbounded outputs
    (e.g. `ratio` returns [-10, 10]) do not need to clamp themselves.
    Missing operand → 0.0 (not None) to satisfy the ``AlphaSignal``
    protocol. For offline IC-eval that needs to distinguish missing from
    zero, call ``extract(inputs)`` which returns ``float | None``.
    """

    operator: OperatorDef
    operand_a: FeatureDef
    operand_b: FeatureDef | None = None
    signal_id: str = ""
    # Runtime-protocol fields — mutable so the registry + miner can update
    # them without reconstructing the dataclass. Defaults are deliberately
    # inactive-but-safe: `weight=0` and `is_active=False` means a candidate
    # registered without a fresh AlphaWeightRecord override will not leak
    # into the combined-edge calculation.
    family: str = field(default=SignalFamily.OBSERVATION.value)
    weight: float = 0.0
    is_active: bool = False
    description: str = ""
    # Optional dependency injection for feature extraction. See module docstring.
    feature_provider: FeatureProvider | None = None

    def __post_init__(self) -> None:
        if self.operator.arity == 1 and self.operand_b is not None:
            raise ValueError(
                f"Arity-1 operator {self.operator.name} got two operands."
            )
        if self.operator.arity == 2 and self.operand_b is None:
            raise ValueError(
                f"Arity-2 operator {self.operator.name} missing second operand."
            )
        if not self.signal_id:
            self.signal_id = _candidate_signal_id(
                self.operator, self.operand_a, self.operand_b
            )
        if not self.description:
            self.description = (
                f"Auto-generated candidate {self.signal_id}: "
                f"{self.operator.name}({self.operand_a.name}"
                + (f", {self.operand_b.name}" if self.operand_b else "")
                + ")"
            )

    # -----------------------------------------------------------------
    # Feature extraction (the "feature_provider" hook).
    # -----------------------------------------------------------------
    def _extract_operand(
        self, operand: FeatureDef, inputs: SignalInputs
    ) -> float | None:
        """Resolve a single operand value.

        Honors ``self.feature_provider`` if set, else falls back to the
        static ``FeatureDef.extract`` path (offline + default online).
        Always returns ``float | None`` (None = missing input).
        """
        if self.feature_provider is not None:
            try:
                v = self.feature_provider(operand.name, inputs)
            except Exception:  # noqa: BLE001 — provider is user-injectable
                return None
            return None if v is None else float(v)
        try:
            v = operand.extract(inputs)
        except Exception:  # noqa: BLE001 — offline extract may raise on bad rows
            return None
        return None if v is None else float(v)

    # -----------------------------------------------------------------
    # Offline IC-eval path — preserves the original `float | None` contract.
    # -----------------------------------------------------------------
    def extract(self, inputs: SignalInputs) -> float | None:
        """Offline helper. Returns None when any operand is missing."""
        a = self._extract_operand(self.operand_a, inputs)
        if a is None:
            return None
        if self.operator.arity == 1:
            try:
                return self.operator.apply(a)
            except Exception:  # noqa: BLE001
                return None
        b = (
            self._extract_operand(self.operand_b, inputs)
            if self.operand_b is not None
            else None
        )
        if b is None:
            return None
        try:
            return self.operator.apply(a, b)
        except Exception:  # noqa: BLE001
            return None

    # -----------------------------------------------------------------
    # Live AlphaSignal protocol — always returns a float.
    # -----------------------------------------------------------------
    def compute(self, inputs: SignalInputs) -> float:
        """Live `AlphaSignal.compute` contract — always returns a float."""
        v = self.extract(inputs)
        if v is None:
            return 0.0
        try:
            return float(v)
        except (TypeError, ValueError):
            return 0.0

    # -----------------------------------------------------------------
    # Dedup / hashing for candidate enumeration.
    # -----------------------------------------------------------------
    @property
    def canonical_tuple(self) -> tuple[str, ...]:
        """Normalized (operator, operand_a[, operand_b]) tuple for dedup."""
        if self.operand_b is None:
            return (self.operator.name, self.operand_a.name)
        if self.operator.commutative:
            a, b = sorted([self.operand_a.name, self.operand_b.name])
            return (self.operator.name, a, b)
        return (self.operator.name, self.operand_a.name, self.operand_b.name)

    @property
    def structural_hash(self) -> str:
        """16-hex-char truncated sha256 of the canonical tuple."""
        key = "|".join(self.canonical_tuple)
        return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]

    @property
    def human_name(self) -> str:
        """Readable ``op(a)`` / ``op(a, b)`` string."""
        op = self.operator
        sym = op.symbol or op.name
        if op.arity == 1:
            return f"{sym}({self.operand_a.name})"
        return f"{sym}({self.operand_a.name}, {self.operand_b.name})"


__all__ = [
    "CandidateSignal",
    "FeatureProvider",
    "_candidate_signal_id",
]
