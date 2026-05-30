"""Track-D (2026-05-01): 60-70c band-specific Kelly dampener.

The live decision pipeline shrinks the fee-aware Kelly fraction by x0.70 when the
market mid-price sits in the ``[0.60, 0.70)`` band — a band that is calibrated
correctly but historically lost money on fees + adverse selection — and leaves
every other band at 1.0. ``_band_kelly_mult`` is the pure helper extracted from
``_decide_and_execute_inner`` (called right after ``compute_fee_aware_kelly``);
these tests pin exactly that live behaviour.

NOTE: the richer per-station (FIX-EMOS-5, ``training_n/30`` shrink) and multi-band
lottery (FIX-EMOS-6, 0.5x / 0.7x bands) dampeners this file used to cover were
reverted out of src (9787dcd) and are NOT part of the live pipeline, so they are
not asserted here — prices that those bands would have shrunk (e.g. 0.25, 0.35,
0.80) correctly pass through at 1.0 under live Track-D.
"""

from __future__ import annotations

from kalshibot4.agents.trading.decision_pipeline import _band_kelly_mult


def test_band_mult_in_60_70_band_is_070() -> None:
    # Band is inclusive of 0.60 and exclusive of 0.70.
    assert _band_kelly_mult(0.60) == 0.70
    assert _band_kelly_mult(0.65) == 0.70
    assert _band_kelly_mult(0.69) == 0.70


def test_band_mult_outside_60_70_band_is_10() -> None:
    # Just outside the band on both sides (0.70 upper bound is exclusive).
    assert _band_kelly_mult(0.59) == 1.0
    assert _band_kelly_mult(0.70) == 1.0
    # Mid and extreme prices pass through.
    assert _band_kelly_mult(0.50) == 1.0
    assert _band_kelly_mult(0.40) == 1.0
    assert _band_kelly_mult(0.05) == 1.0
    assert _band_kelly_mult(0.95) == 1.0
    # Prices the reverted FIX-EMOS-6 lottery/0.30-0.40 bands would have shrunk
    # are NOT shrunk by live Track-D — they pass through unchanged.
    assert _band_kelly_mult(0.25) == 1.0
    assert _band_kelly_mult(0.35) == 1.0
    assert _band_kelly_mult(0.80) == 1.0
