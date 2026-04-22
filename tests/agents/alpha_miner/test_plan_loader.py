"""Tests for the plan loader."""

from __future__ import annotations

import json
from pathlib import Path

from kalshibot4.agents.alpha_miner.plan_loader import PlanRecord, load_plan_records


def test_missing_plan_returns_empty_dict(tmp_path: Path) -> None:
    assert load_plan_records(tmp_path / "nope.json") == {}


def test_extended_ic_shape_parses(tmp_path: Path) -> None:
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(
        json.dumps(
            {
                "generated_utc": "2026-04-22T12:00:00+00:00",
                "records": [
                    {
                        "signal_id": "emos_edge",
                        "weight": 0.17,
                        "is_active": True,
                        "ic": 0.17,
                        "source": "ic_backtest_20260421",
                        "notes": "WF IC",
                    }
                ],
            }
        )
    )
    plan = load_plan_records(plan_path)
    assert "emos_edge" in plan
    rec = plan["emos_edge"]
    assert isinstance(rec, PlanRecord)
    assert rec.probation is False
    assert rec.intended_weight is None
    assert rec.weight == 0.17
    assert rec.ic == 0.17
    assert rec.is_active is True


def test_probation_candidate_shape_parses(tmp_path: Path) -> None:
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(
        json.dumps(
            {
                "records": [
                    {
                        "signal_id": "cand_diff_ecmwf_mean_minutes_to_settle",
                        "weight": 0.08,
                        "is_active": True,
                        "ic": 0.16,
                        "probation": True,
                        "intended_weight": 0.16,
                        "activated_at": "2026-04-21T08:00:00+00:00",
                        "probation_ends_at": "2026-05-05T08:00:00+00:00",
                        "source": "alpha_factory_phase3_auto_activate",
                    }
                ]
            }
        )
    )
    plan = load_plan_records(plan_path)
    rec = plan["cand_diff_ecmwf_mean_minutes_to_settle"]
    assert rec.probation is True
    assert rec.intended_weight == 0.16
    assert rec.is_active is True


def test_missing_signal_id_is_skipped(tmp_path: Path) -> None:
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps({"records": [{"weight": 0.5}]}))
    assert load_plan_records(plan_path) == {}
