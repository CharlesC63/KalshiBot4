"""Tests for the non-destructive weight-update policy.

Prevents the KB4 nightly regression where Track I/J signals and
Phase 3 probation candidates were wiped to zero every night because
``walk_forward.update_weights`` unconditionally overwrote any signal
whose IC came back as 0.0 from the self-sealing constant-contribution
branch of ``compute_signal_ic``.

Every test here codifies one rule from the post-incident fix.
"""

from __future__ import annotations

import pytest

from kalshibot4.agents.alpha_miner.plan_loader import PlanRecord
from kalshibot4.agents.alpha_miner.weight_policy import (
    ICStatus,
    classify_ic,
    decide,
    update_weights_safe,
)
from kalshibot4.shared.models import AlphaWeightRecord


def _rec(
    sid: str,
    weight: float,
    ic: float | None,
    is_active: bool = True,
    source: str = "ic_backtest_20260421_extended_walk_forward_30d",
) -> AlphaWeightRecord:
    return AlphaWeightRecord(
        signal_id=sid,
        weight=weight,
        is_active=is_active,
        ic=ic,
        last_updated_utc="2026-04-22T12:01:37+00:00",
        source=source,  # type: ignore[arg-type]
    )


def _plan_rec(
    sid: str,
    *,
    weight: float = 0.0,
    ic: float = 0.0,
    is_active: bool = True,
    probation: bool = False,
) -> PlanRecord:
    return PlanRecord(
        signal_id=sid,
        weight=weight,
        is_active=is_active,
        ic=ic,
        probation=probation,
    )


# ---------- classify_ic ----------


def test_classify_ic_missing_when_not_in_dict() -> None:
    status, ic = classify_ic("sig_a", {})
    assert status == ICStatus.MISSING
    assert ic == 0.0


def test_classify_ic_insufficient_on_zero() -> None:
    status, ic = classify_ic("sig_a", {"sig_a": 0.0})
    assert status == ICStatus.INSUFFICIENT
    assert ic == 0.0


def test_classify_ic_measured_on_positive() -> None:
    status, ic = classify_ic("sig_a", {"sig_a": 0.12})
    assert status == ICStatus.MEASURED
    assert ic == 0.12


def test_classify_ic_measured_on_negative() -> None:
    status, ic = classify_ic("sig_a", {"sig_a": -0.08})
    assert status == ICStatus.MEASURED
    assert ic == -0.08


# ---------- decide: preservation rules ----------


def test_insufficient_preserves_existing_record() -> None:
    """THE KB4 REGRESSION CASE.

    Track I's opening_odds had IC=0.2203 applied via the band-aid script,
    but the miner's walk-forward IC came back as 0.0 because the signal
    had only been active for a few hours and trade contributions were
    mostly zero. The old policy wiped it. The new policy must preserve.
    """
    old = _rec("opening_odds", weight=0.2203, ic=0.2203)
    current = {"opening_odds": old}
    ics = {"opening_odds": 0.0}  # INSUFFICIENT
    decision = decide("opening_odds", ics, current, plan={})
    assert decision.status == ICStatus.INSUFFICIENT
    assert decision.new_record.weight == pytest.approx(0.2203)
    assert decision.new_record.is_active is True
    assert decision.new_record.ic == 0.2203
    # Source must be preserved so ops can tell the record is stale.
    assert decision.new_record.source == old.source


def test_missing_preserves_existing_record() -> None:
    """Signal not in ics dict at all — must preserve, not wipe."""
    old = _rec("metar_momentum", weight=0.1002, ic=0.1002)
    current = {"metar_momentum": old}
    decision = decide("metar_momentum", {}, current, plan={})
    assert decision.status == ICStatus.MISSING
    assert decision.new_record.weight == pytest.approx(0.1002)
    assert decision.new_record.is_active is True


def test_measured_updates_record() -> None:
    old = _rec("emos_edge", weight=0.17, ic=0.17)
    current = {"emos_edge": old}
    ics = {"emos_edge": 0.25}
    decision = decide("emos_edge", ics, current, plan={}, denom=0.25)
    assert decision.status == ICStatus.MEASURED
    assert decision.new_record.weight == pytest.approx(1.0)
    assert decision.new_record.is_active is True
    assert decision.new_record.ic == 0.25
    assert decision.new_record.source == "miner"


def test_measured_negative_ic_deactivates() -> None:
    old = _rec("some_sig", weight=0.2, ic=0.2)
    current = {"some_sig": old}
    decision = decide("some_sig", {"some_sig": -0.08}, current, plan={})
    assert decision.status == ICStatus.MEASURED
    assert decision.new_record.is_active is False
    assert decision.new_record.weight == 0.0
    assert decision.new_record.ic == -0.08


# ---------- decide: probation cap ----------


def test_probation_caps_weight_at_half_of_ic(monkeypatch) -> None:
    """Factory-activated signals are on probation for 14 days and must
    never exceed 0.5 * |IC| even if the raw computation says otherwise.

    R4 (2026-05-04): probation signals must also appear in the
    ACTIVE_ALPHA_SIGNALS allowlist to be activated. The probation cap
    logic still applies on top of allowlist activation.
    """
    monkeypatch.setenv(
        "ACTIVE_ALPHA_SIGNALS",
        "emos_edge,opening_odds,metar_momentum,cand_new_sig",
    )
    plan = {"cand_new_sig": _plan_rec("cand_new_sig", ic=0.15, probation=True)}
    # Only one signal -> denom = 0.15 -> raw weight = 1.0. But probation
    # cap of 0.5 * 0.15 = 0.075 must win.
    decision = decide("cand_new_sig", {"cand_new_sig": 0.15}, {}, plan, denom=0.15)
    assert decision.probation_capped is True
    assert decision.new_record.weight == pytest.approx(0.075)
    assert decision.new_record.is_active is True


def test_non_probation_signals_not_capped() -> None:
    plan = {"emos_edge": _plan_rec("emos_edge", ic=0.17, probation=False)}
    decision = decide("emos_edge", {"emos_edge": 0.17}, {}, plan, denom=0.17)
    assert decision.probation_capped is False
    assert decision.new_record.weight == pytest.approx(1.0)


# ---------- decide: hydrate from plan ----------


def test_plan_only_signal_without_existing_record_gets_hydrated() -> None:
    """A plan signal that has never been written to Redis (e.g. just
    activated by auto_activate) and also has no trades yet must get a
    plan-hydrated initial record rather than a wipe stub."""
    plan = {
        "cand_new": _plan_rec("cand_new", weight=0.08, ic=0.16, probation=True)
    }
    decision = decide("cand_new", {}, {}, plan)
    assert decision.status == ICStatus.MISSING
    assert decision.new_record.weight == pytest.approx(0.08)
    assert decision.new_record.is_active is True
    assert decision.new_record.ic == 0.16
    assert decision.new_record.source == "miner_plan_hydrate"


# ---------- update_weights_safe end-to-end ----------


def test_update_weights_safe_reproduces_the_regression_scenario() -> None:
    """Exact live scenario from 2026-04-22:
    - emos_edge has ~30 days of trading history → measured IC.
    - opening_odds / gfs_ecmwf_divergence / nbm_bias / metar_momentum
      are the 4 signals applied via the band-aid this morning; they
      have no contribution history yet, so compute_signal_ic returns 0.0.
    Expected: emos_edge updates; the 4 others are PRESERVED.
    """
    current = {
        "emos_edge": _rec("emos_edge", weight=0.17, ic=0.17),
        "opening_odds": _rec("opening_odds", weight=0.2203, ic=0.2203),
        "gfs_ecmwf_divergence": _rec("gfs_ecmwf_divergence", 0.1085, -0.1085),
        "nbm_bias": _rec("nbm_bias", 0.0786, -0.0786),
        "metar_momentum": _rec("metar_momentum", 0.1002, 0.1002),
        "asos_rounding": _rec("asos_rounding", 0.0, 0.0, is_active=False),
    }
    plan = {sid: _plan_rec(sid, ic=rec.ic or 0.0) for sid, rec in current.items()}

    ics = {
        "emos_edge": 0.19,            # freshly measured
        "opening_odds": 0.0,          # insufficient (preserve)
        "gfs_ecmwf_divergence": 0.0,  # insufficient (preserve)
        "nbm_bias": 0.0,              # insufficient (preserve)
        "metar_momentum": 0.0,        # insufficient (preserve)
        "asos_rounding": 0.0,         # insufficient (preserve)
    }

    new, _decisions = update_weights_safe(current, ics, plan)

    # emos_edge: measured and updated.
    assert new["emos_edge"].ic == 0.19
    assert new["emos_edge"].is_active is True
    assert new["emos_edge"].source == "miner"

    # The 4 Track I/J signals: PRESERVED exactly.
    for sid in (
        "opening_odds",
        "gfs_ecmwf_divergence",
        "nbm_bias",
        "metar_momentum",
    ):
        assert new[sid].weight == current[sid].weight, (
            f"{sid} weight was changed — regression!"
        )
        assert new[sid].is_active == current[sid].is_active, (
            f"{sid} active flag was changed — regression!"
        )
        assert new[sid].ic == current[sid].ic, (
            f"{sid} ic was changed — regression!"
        )

    # asos_rounding was already inactive; preserve as-is.
    assert new["asos_rounding"].weight == 0.0
    assert new["asos_rounding"].is_active is False


def test_update_weights_safe_normalizes_across_measured_signals_only() -> None:
    """The denom for weight normalization must use only MEASURED signals.
    Preserved/insufficient signals don't contribute to the denom, and
    their weights pass through untouched."""
    current = {
        "a": _rec("a", weight=0.5, ic=0.5),
        "b": _rec("b", weight=0.3, ic=0.3),
        "preserved": _rec("preserved", weight=0.2, ic=0.15),
    }
    plan: dict = {}
    ics = {"a": 0.2, "b": 0.1, "preserved": 0.0}
    new, _ = update_weights_safe(current, ics, plan)
    # denom = 0.2 + 0.1 = 0.3
    assert new["a"].weight == pytest.approx(2 / 3, abs=1e-9)
    assert new["b"].weight == pytest.approx(1 / 3, abs=1e-9)
    # preserved stays at 0.2, regardless of the new normalization.
    assert new["preserved"].weight == pytest.approx(0.2)


def test_update_weights_safe_universe_is_union() -> None:
    """All signals — current, ics, and plan-only — must appear in the
    output dict so we don't silently drop plan-only additions."""
    current = {"a": _rec("a", 0.5, 0.5)}
    ics = {"b": 0.1}
    plan = {"c": _plan_rec("c", weight=0.05, ic=0.1, probation=True)}
    new, _ = update_weights_safe(current, ics, plan)
    assert set(new.keys()) == {"a", "b", "c"}


def test_update_weights_safe_marks_all_decisions() -> None:
    """Every signal in the universe produces exactly one decision."""
    current = {
        "a": _rec("a", 0.4, 0.4),
        "b": _rec("b", 0.3, 0.3),
    }
    ics = {"a": 0.2, "b": 0.0}
    _new, decisions = update_weights_safe(current, ics, {})
    sids = {d.signal_id for d in decisions}
    assert sids == {"a", "b"}
    by = {d.signal_id: d for d in decisions}
    assert by["a"].status == ICStatus.MEASURED
    assert by["b"].status == ICStatus.INSUFFICIENT


def test_update_weights_safe_applies_probation_cap_in_aggregate(monkeypatch) -> None:
    """End-to-end probation: a probation signal's weight is capped even
    when the raw normalization would give it more.

    R4 (2026-05-04): both signals must be in the allowlist for activation.
    """
    monkeypatch.setenv(
        "ACTIVE_ALPHA_SIGNALS",
        "emos_edge,opening_odds,metar_momentum,cand_p",
    )
    current: dict = {}
    plan = {
        "cand_p": _plan_rec("cand_p", ic=0.20, probation=True),
        "emos_edge": _plan_rec("emos_edge", ic=0.20, probation=False),
    }
    ics = {"cand_p": 0.20, "emos_edge": 0.20}
    # denom = 0.40 → raw weight for each = 0.5. But cand_p caps at 0.10.
    new, _ = update_weights_safe(current, ics, plan)
    assert new["cand_p"].weight == pytest.approx(0.10)  # capped
    assert new["emos_edge"].weight == pytest.approx(0.5)  # uncapped


# ---------- R4 (2026-05-04): allowlist gate ----------


def test_r4_allowlist_blocks_activation_of_non_listed_signal(monkeypatch) -> None:
    """Even with positive IC, a signal not in ACTIVE_ALPHA_SIGNALS stays inactive.

    Reproduces the 2026-05-04 regression: gfs_ecmwf_divergence had been
    deactivated by the operator (negative lifetime IC) but a positive
    short-window IC would have re-activated it overnight without R4.
    """
    monkeypatch.setenv(
        "ACTIVE_ALPHA_SIGNALS", "emos_edge,opening_odds,metar_momentum"
    )
    decision = decide(
        "gfs_ecmwf_divergence",
        {"gfs_ecmwf_divergence": 0.05},  # positive IC
        current={},
        plan={},
        denom=0.05,
    )
    assert decision.status == ICStatus.MEASURED
    assert decision.new_record.is_active is False  # blocked by allowlist
    # Weight is still computed for visibility, just not activated
    assert decision.new_record.ic == 0.05


def test_r4_allowlist_permits_activation_of_listed_signal(monkeypatch) -> None:
    """Signals in ACTIVE_ALPHA_SIGNALS activate normally on positive IC."""
    monkeypatch.setenv(
        "ACTIVE_ALPHA_SIGNALS", "emos_edge,opening_odds,metar_momentum"
    )
    decision = decide(
        "emos_edge",
        {"emos_edge": 0.17},
        current={},
        plan={},
        denom=0.17,
    )
    assert decision.status == ICStatus.MEASURED
    assert decision.new_record.is_active is True
    assert decision.new_record.weight == pytest.approx(1.0)


def test_r4_allowlist_default_when_env_unset(monkeypatch) -> None:
    """Default allowlist matches the May 4, 2026 working baseline."""
    monkeypatch.delenv("ACTIVE_ALPHA_SIGNALS", raising=False)
    # emos_edge in default → activated
    d_emos = decide("emos_edge", {"emos_edge": 0.10}, {}, {}, denom=0.10)
    assert d_emos.new_record.is_active is True
    # nbm_bias not in default → blocked
    d_nbm = decide("nbm_bias", {"nbm_bias": 0.10}, {}, {}, denom=0.10)
    assert d_nbm.new_record.is_active is False


def test_r4_allowlist_custom_env(monkeypatch) -> None:
    """Operator can extend the allowlist via env var."""
    monkeypatch.setenv("ACTIVE_ALPHA_SIGNALS", "emos_edge,new_experimental_signal")
    d_new = decide(
        "new_experimental_signal",
        {"new_experimental_signal": 0.08},
        {},
        {},
        denom=0.08,
    )
    assert d_new.new_record.is_active is True
    # Previously-allowlisted signal removed from env → blocked
    d_om = decide("opening_odds", {"opening_odds": 0.08}, {}, {}, denom=0.08)
    assert d_om.new_record.is_active is False
