"""Tests for `shared.s3.paths` — pure key-builder functions."""

from __future__ import annotations

from kalshibot4.shared.s3 import paths as P


def test_emos_params_key() -> None:
    assert P.emos_params("KNYC", "max") == "emos_params/KNYC/max.json"


def test_alpha_weights_singleton() -> None:
    assert P.ALPHA_WEIGHTS_KEY == "alpha_store/weights.json"


def test_alpha_report_key() -> None:
    assert P.alpha_report("2026-04-18") == "reports/alpha_mining_2026-04-18.md"


def test_risk_state_key() -> None:
    assert P.risk_state("2026-04-18") == "risk_state/daily_2026-04-18.json"


def test_trade_history_key() -> None:
    assert P.trade_history("2026-04-18") == "trade_history/2026-04-18.jsonl"
