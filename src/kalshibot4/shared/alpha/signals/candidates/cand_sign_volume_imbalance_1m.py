"""Auto-generated candidate signal — DO NOT EDIT.

Candidate: sign(volume_imbalance_1m)
Structural hash: b63ffba920da9dd5
Generated: 2026-04-21T22:41:22.652803+00:00
"""

from __future__ import annotations

from kalshibot4.shared.alpha.candidate import CandidateSignal
from kalshibot4.shared.alpha.features.library import get_feature
from kalshibot4.shared.alpha.operators import get_operator
from kalshibot4.shared.alpha.registry import SignalInputs

SIGNAL = CandidateSignal(
    operator=get_operator('sign'),
    operand_a=get_feature('volume_imbalance_1m'),
    operand_b=None,
)


def compute(inputs: SignalInputs) -> float:
    """Adapter so existing importers can call `.compute(inputs) -> float`.

    `CandidateSignal.compute` may return `None` when inputs are missing;
    we coerce to 0.0 at the boundary so the downstream `AlphaSignal`
    contract (float in [-1, 1]) is preserved.
    """
    v = SIGNAL.compute(inputs)
    return 0.0 if v is None else float(v)
