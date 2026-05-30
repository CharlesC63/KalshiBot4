"""Tests for `kalshibot4.shared.alpha.registry` — signal combination + isolation."""

from __future__ import annotations

from kalshibot4.shared.alpha import (
    ALL_SIGNALS,
    AlphaRegistry,
    AlphaSignal,
    CombinedEdge,
    SignalFamily,
    SignalInputs,
    register_default_signals,
)


def _fixed_signal(signal_id: str, edge: float, weight: float = 1.0) -> AlphaSignal:
    return AlphaSignal(
        signal_id=signal_id,
        family=SignalFamily.OBSERVATION.value,
        description=f"test signal {signal_id}",
        compute=lambda _inputs, _e=edge: _e,
        weight=weight,
    )


def test_instance_isolation_two_registries_no_shared_state() -> None:
    """The KB3 ClassVar leaked state across instances; KB4 must not."""
    reg_a = AlphaRegistry()
    reg_b = AlphaRegistry()
    reg_a.register(_fixed_signal("a", 0.5))
    assert len(reg_a.get_active_signals()) == 1
    assert len(reg_b.get_active_signals()) == 0


def test_register_default_signals_installs_active_set() -> None:
    # ALL_SIGNALS now carries 11 signals; the two mined candidate signals
    # (cand_ratio_*) ship inactive at weight 0, so 9 are active by default.
    # emos_edge is among the active set (it is the EMOS model-divergence signal).
    reg = AlphaRegistry()
    register_default_signals(reg)
    assert len(ALL_SIGNALS) == 11
    active = reg.get_active_signals()
    assert len(active) == 9
    active_ids = {s.signal_id for s in active}
    assert active_ids == {s.signal_id for s in ALL_SIGNALS if s.is_active and s.weight > 0}
    assert "emos_edge" in active_ids


def test_combined_edge_empty_registry_returns_zero() -> None:
    reg = AlphaRegistry()
    result = reg.compute_combined_edge(SignalInputs())
    assert isinstance(result, CombinedEdge)
    assert result.raw_edge == 0.0
    assert result.confidence == 0.0
    assert result.dominant_signal == "none"


def test_combined_edge_equal_weights_averages() -> None:
    reg = AlphaRegistry()
    reg.register(_fixed_signal("s1", 0.4, weight=1.0))
    reg.register(_fixed_signal("s2", 0.2, weight=1.0))
    result = reg.compute_combined_edge(SignalInputs())
    # Both agree in sign → confidence 1.0; mean = 0.3
    assert abs(result.raw_edge - 0.3) < 1e-9
    assert abs(result.confidence - 1.0) < 1e-9
    assert result.dominant_signal == "s1"  # larger contribution


def test_combined_edge_weight_dominates() -> None:
    reg = AlphaRegistry()
    reg.register(_fixed_signal("big", 0.1, weight=10.0))
    reg.register(_fixed_signal("small", -0.1, weight=1.0))
    result = reg.compute_combined_edge(SignalInputs())
    # 10*0.1 + 1*-0.1 = 0.9; /11 ≈ 0.0818
    assert result.raw_edge > 0
    assert result.dominant_signal == "big"
    # agreement weight = 10 (big) / 11 (total) ≈ 0.909
    assert abs(result.confidence - 10.0 / 11.0) < 1e-9


def test_combined_edge_ic_scales_weight() -> None:
    """IC=0 on a signal zeroes its contribution entirely."""
    reg = AlphaRegistry()
    reg.register(_fixed_signal("muted", 0.8, weight=1.0))
    reg.register(_fixed_signal("live", 0.1, weight=1.0))
    reg.set_ic("muted", 0.0)
    reg.set_ic("live", 1.0)
    result = reg.compute_combined_edge(SignalInputs())
    assert abs(result.raw_edge - 0.1) < 1e-9
    assert result.dominant_signal == "live"


def test_ic_negative_treated_as_zero() -> None:
    reg = AlphaRegistry()
    reg.register(_fixed_signal("bad", 0.5, weight=1.0))
    reg.register(_fixed_signal("good", 0.2, weight=1.0))
    reg.set_ic("bad", -0.5)  # clamped to 0
    reg.set_ic("good", 1.0)
    result = reg.compute_combined_edge(SignalInputs())
    assert abs(result.raw_edge - 0.2) < 1e-9


def test_inactive_signals_excluded() -> None:
    reg = AlphaRegistry()
    reg.register(_fixed_signal("on", 0.3, weight=1.0))
    reg.register(_fixed_signal("off", 0.9, weight=1.0))
    reg.set_active("off", False)
    result = reg.compute_combined_edge(SignalInputs())
    assert abs(result.raw_edge - 0.3) < 1e-9


def test_set_weight_updates_registered_signal() -> None:
    reg = AlphaRegistry()
    reg.register(_fixed_signal("a", 0.5, weight=1.0))
    reg.set_weight("a", 0.25)
    assert reg.get_active_signals()[0].weight == 0.25


def test_failing_signal_isolated_others_continue() -> None:
    """One exception in compute() must not halt the pipeline."""
    reg = AlphaRegistry()

    def boom(_inputs: SignalInputs) -> float:
        raise RuntimeError("signal exploded")

    reg.register(
        AlphaSignal(
            signal_id="broken",
            family=SignalFamily.OBSERVATION.value,
            description="broken",
            compute=boom,
        )
    )
    reg.register(_fixed_signal("ok", 0.2, weight=1.0))
    result = reg.compute_combined_edge(SignalInputs())
    # broken signal is skipped, only "ok" contributes
    assert abs(result.raw_edge - 0.2) < 1e-9
    assert "broken" not in result.signal_breakdown


def test_edge_clamped_to_unit_interval() -> None:
    """Signals returning >1 or <-1 are clamped."""
    reg = AlphaRegistry()
    reg.register(_fixed_signal("huge", 5.0, weight=1.0))
    result = reg.compute_combined_edge(SignalInputs())
    assert result.raw_edge == 1.0


def test_confidence_measures_agreement() -> None:
    """Split 60/40 against should yield 60% confidence."""
    reg = AlphaRegistry()
    reg.register(_fixed_signal("pos", 0.5, weight=6.0))
    reg.register(_fixed_signal("neg", -0.5, weight=4.0))
    result = reg.compute_combined_edge(SignalInputs())
    assert result.raw_edge > 0
    assert abs(result.confidence - 0.6) < 1e-9
