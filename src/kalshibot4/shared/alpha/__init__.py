"""Alpha registry + the 8 KB4 edge signals.

Agents construct their own `AlphaRegistry` and call `register_default_signals`
to populate it with the canonical 8 signals. Keeping registration explicit
(no import-time side effects) makes the registry trivially testable — build
an empty one, register only the signals you want, assert behavior.
"""

from __future__ import annotations

from kalshibot4.shared.alpha.registry import (
    AlphaRegistry,
    AlphaSignal,
    CombinedEdge,
    SignalFamily,
    SignalInputs,
)
from kalshibot4.shared.alpha.signals import ALL_SIGNALS


def register_default_signals(registry: AlphaRegistry) -> None:
    """Register the 8 KB4 canonical signals on `registry`."""
    for signal in ALL_SIGNALS:
        registry.register(signal)


__all__ = [
    "ALL_SIGNALS",
    "AlphaRegistry",
    "AlphaSignal",
    "CombinedEdge",
    "SignalFamily",
    "SignalInputs",
    "register_default_signals",
]
