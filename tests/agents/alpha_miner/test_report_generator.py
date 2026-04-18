"""Unit tests for `agents.alpha_miner.report_generator`.

Covers:
- Markdown contains expected header/summary/table fields
- >50% weight drop is flagged in the "Flags" section
- Exact-50% drop is NOT flagged (strict `<` threshold)
- Tiny prior weight (< 0.01) is not flag-eligible — noise filter
- Active count reflects `is_active` in new_weights
"""

from __future__ import annotations

from kalshibot4.agents.alpha_miner.report_generator import generate_report
from kalshibot4.shared.models import AlphaWeightRecord


def _rec(sid: str, weight: float, active: bool = True) -> AlphaWeightRecord:
    return AlphaWeightRecord(signal_id=sid, weight=weight, is_active=active)


def test_report_contains_header_summary_and_table() -> None:
    ics = {"a": 0.2, "b": -0.1}
    old = {"a": _rec("a", 0.5), "b": _rec("b", 0.5)}
    new = {"a": _rec("a", 1.0), "b": _rec("b", 0.0, active=False)}
    md = generate_report(ics, old, new, n_trades=42, as_of_date="2026-04-18")

    assert md.startswith("# Alpha Mining Report — 2026-04-18")
    assert "## Summary" in md
    assert "Trades analyzed: **42**" in md
    assert "Signals evaluated: **2**" in md
    assert "Active after update: **1**" in md
    assert "| Signal | IC | Old weight | New weight | Active | Flag |" in md
    # Both signal rows present.
    assert "`a`" in md
    assert "`b`" in md
    # IC formatted signed.
    assert "+0.2000" in md
    assert "-0.1000" in md


def test_report_flags_weight_drop_greater_than_50pct() -> None:
    ics = {"a": 0.01}
    old = {"a": _rec("a", 0.60)}
    new = {"a": _rec("a", 0.10)}  # 0.10 < 0.60 * 0.5 = 0.30 → flagged
    md = generate_report(ics, old, new, n_trades=12, as_of_date="2026-04-18")
    assert "Weight drops >50%: **1**" in md
    assert "## Flags" in md
    assert "DROP>50%" in md
    assert "`a`: weight dropped from 60.00% to 10.00% (>50% drop)" in md


def test_report_does_not_flag_exact_50pct_drop() -> None:
    ics = {"a": 0.1}
    old = {"a": _rec("a", 0.60)}
    new = {"a": _rec("a", 0.30)}  # exactly old*(1-0.5) → not flagged
    md = generate_report(ics, old, new, n_trades=12, as_of_date="2026-04-18")
    assert "Weight drops >50%: **0**" in md
    assert "DROP>50%" not in md


def test_report_does_not_flag_tiny_prior_weight() -> None:
    # Prior weight below WEIGHT_DROP_PRIOR_FLOOR (0.01) — noise-filter
    # suppresses the flag even though ratio is well beyond 50%.
    ics = {"a": 0.1}
    old = {"a": _rec("a", 0.001)}
    new = {"a": _rec("a", 0.0)}
    md = generate_report(ics, old, new, n_trades=12, as_of_date="2026-04-18")
    assert "Weight drops >50%: **0**" in md


def test_report_handles_new_signal_not_in_old_weights() -> None:
    ics = {"newcomer": 0.15}
    old: dict[str, AlphaWeightRecord] = {}
    new = {"newcomer": _rec("newcomer", 1.0)}
    md = generate_report(ics, old, new, n_trades=15, as_of_date="2026-04-18")
    # New signal → old weight renders as 0.00%, no flag (prior < floor).
    assert "`newcomer`" in md
    assert "0.00%" in md
    assert "Weight drops >50%: **0**" in md


def test_report_no_flags_section_message_when_empty() -> None:
    ics = {"a": 0.1}
    old = {"a": _rec("a", 0.5)}
    new = {"a": _rec("a", 0.5)}
    md = generate_report(ics, old, new, n_trades=10, as_of_date="2026-04-18")
    assert "_No signals exceeded the 50% drop threshold._" in md


def test_report_signal_rows_sorted_alphabetically_for_stability() -> None:
    ics = {"zeta": 0.1, "alpha": 0.2, "gamma": 0.3}
    old = {sid: _rec(sid, 1 / 3) for sid in ics}
    new = {sid: _rec(sid, 1 / 3) for sid in ics}
    md = generate_report(ics, old, new, n_trades=20, as_of_date="2026-04-18")
    alpha_pos = md.index("`alpha`")
    gamma_pos = md.index("`gamma`")
    zeta_pos = md.index("`zeta`")
    assert alpha_pos < gamma_pos < zeta_pos
