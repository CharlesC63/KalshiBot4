"""Auto-generated candidate signal — DO NOT EDIT.

Candidate: (days_since_settle_hit * metar_temp_residual_vs_forecast)
Structural hash: 0170e44479c3bba2
Generated: 2026-04-21T22:41:22.652803+00:00
"""

from __future__ import annotations

from kalshibot4.shared.alpha.candidate import CandidateSignal
from kalshibot4.shared.alpha.features.library import get_feature
from kalshibot4.shared.alpha.operators import get_operator
from kalshibot4.shared.alpha.registry import SignalInputs

SIGNAL = CandidateSignal(
    operator=get_operator('product'),
    operand_a=get_feature('days_since_settle_hit'),
    operand_b=get_feature('metar_temp_residual_vs_forecast'),
)


def compute(inputs: SignalInputs) -> float:
    """Adapter so existing importers can call `.compute(inputs) -> float`.

    `CandidateSignal.compute` may return `None` when inputs are missing;
    we coerce to 0.0 at the boundary so the downstream `AlphaSignal`
    contract (float in [-1, 1]) is preserved.
    """
    v = SIGNAL.compute(inputs)
    return 0.0 if v is None else float(v)
