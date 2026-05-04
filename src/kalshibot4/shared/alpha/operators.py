"""Operator library — primitive combinators used by the alpha factory.

Each `OperatorDef` wraps a pure function of 1 or 2 scalar inputs. All
operators propagate ``None``: if any input is ``None`` the result is
``None`` (meaning "no signal value this row", not 0).

Operator set (v1 — depth-1 generator only):
    Arity 2:
        diff(A, B)    -> A - B
        ratio(A, B)   -> A / (B + 1e-9), clipped to [-10, 10]
        product(A, B) -> A * B                              [commutative]
        gt(A, B)      -> +1.0 if A > B else -1.0            [anti-symmetric]

    Arity 1:
        sign(A)       -> -1/0/+1
        abs_val(A)    -> |A|
        clip_std(A)   -> clip(A, -3, 3)      (z-score-shape clipping)
        neg(A)        -> -A

Commutativity flags let the generator avoid producing both
``product(A, B)`` and ``product(B, A)`` (equivalent) while keeping both
orderings for ``diff`` / ``ratio`` (non-symmetric).

`gt` is not strictly commutative but IS perfectly anti-symmetric up to
the strict inequality — we still enumerate both orderings because
``gt(A, A)`` maps to -1.0 and the two orderings carry different info
(``A > B`` vs ``B > A`` differ only at the A==B tie, which the generator
filters out).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

_RATIO_EPS = 1e-9
_RATIO_CLIP = 10.0
_ZCLIP = 3.0


# ---------------------------------------------------------------------------
# OperatorDef
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OperatorDef:
    name: str
    arity: int                        # 1 or 2
    apply: Callable[..., float | None]
    description: str
    commutative: bool = False         # only meaningful for arity-2
    # Symbol used in human-readable candidate names — kept short.
    symbol: str = ""


# ---------------------------------------------------------------------------
# None-propagation helper
# ---------------------------------------------------------------------------


def _require(*vals) -> bool:
    return all(v is not None for v in vals)


# ---------------------------------------------------------------------------
# Arity-2 operators
# ---------------------------------------------------------------------------


def _op_diff(a: float | None, b: float | None) -> float | None:
    if not _require(a, b):
        return None
    return float(a) - float(b)


def _op_ratio(a: float | None, b: float | None) -> float | None:
    if not _require(a, b):
        return None
    r = float(a) / (float(b) + _RATIO_EPS)
    # Clip to keep downstream IC math stable vs. near-zero denominators.
    if r > _RATIO_CLIP:
        r = _RATIO_CLIP
    elif r < -_RATIO_CLIP:
        r = -_RATIO_CLIP
    return r


def _op_product(a: float | None, b: float | None) -> float | None:
    if not _require(a, b):
        return None
    return float(a) * float(b)


def _op_gt(a: float | None, b: float | None) -> float | None:
    if not _require(a, b):
        return None
    return 1.0 if float(a) > float(b) else -1.0


# ---------------------------------------------------------------------------
# Arity-1 operators
# ---------------------------------------------------------------------------


def _op_sign(a: float | None) -> float | None:
    if a is None:
        return None
    v = float(a)
    if v > 0:
        return 1.0
    if v < 0:
        return -1.0
    return 0.0


def _op_abs(a: float | None) -> float | None:
    if a is None:
        return None
    return abs(float(a))


def _op_clip_std(a: float | None) -> float | None:
    if a is None:
        return None
    v = float(a)
    if v > _ZCLIP:
        return _ZCLIP
    if v < -_ZCLIP:
        return -_ZCLIP
    return v


def _op_neg(a: float | None) -> float | None:
    if a is None:
        return None
    return -float(a)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


OPERATORS: list[OperatorDef] = [
    # Arity 2
    OperatorDef("diff", 2, _op_diff, "A - B", commutative=False, symbol="-"),
    OperatorDef("ratio", 2, _op_ratio,
                "A / (B + 1e-9), clipped to [-10, 10]",
                commutative=False, symbol="/"),
    OperatorDef("product", 2, _op_product, "A * B",
                commutative=True, symbol="*"),
    OperatorDef("gt", 2, _op_gt, "+1 if A > B else -1",
                commutative=False, symbol=">"),
    # Arity 1
    OperatorDef("sign", 1, _op_sign, "sign(A) in {-1, 0, +1}", symbol="sign"),
    OperatorDef("abs_val", 1, _op_abs, "|A|", symbol="abs"),
    OperatorDef("clip_std", 1, _op_clip_std, "clip(A, -3, 3)", symbol="zclip"),
    OperatorDef("neg", 1, _op_neg, "-A", symbol="neg"),
]


def get_operator(name: str) -> OperatorDef:
    for op in OPERATORS:
        if op.name == name:
            return op
    raise KeyError(f"Operator not registered: {name}")
