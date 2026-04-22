"""Load the alpha weights plan file — the source of truth for which
signals exist in production.

The plan is committed to git at
``data/backtest/alpha_ic/alpha_weights_plan.json`` and is mutated by
``scripts/factory/auto_activate.py`` (Phase 3) and the backtest pipeline
(``scripts/backtest/apply_extended_alpha_weights.py``).

The nightly miner uses this file — NOT the hard-coded
``ALL_SIGNALS`` list in ``signals/__init__.py`` — to decide which
signals are live. This matters because factory-activated candidates
(``cand_*`` signals) get added to the plan without being added to the
registry's default-8 list, and prior to this change they were being
silently wiped every night.

Pure I/O + parsing; no Redis, no S3.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class PlanRecord:
    """A plan-side view of a signal's intended weight + probation flags.

    Mirrors the on-disk JSON shape produced by
    ``apply_extended_alpha_weights.build_records`` and
    ``auto_activate.build_plan_record``. Probation fields default to
    non-probation because the extended-IC pipeline doesn't emit them.
    """

    signal_id: str
    weight: float
    is_active: bool
    ic: float
    probation: bool = False
    intended_weight: float | None = None
    source: str = ""
    notes: str = ""


def load_plan_records(plan_path: Path) -> dict[str, PlanRecord]:
    """Parse plan JSON into a dict keyed by signal_id.

    Returns an empty dict if the file is missing — callers treat that
    as "no plan, fall back to registry".
    """
    if not plan_path.exists():
        return {}
    data = json.loads(plan_path.read_text())
    out: dict[str, PlanRecord] = {}
    for rec in data.get("records", []):
        sid = rec.get("signal_id")
        if not sid:
            continue
        out[sid] = PlanRecord(
            signal_id=sid,
            weight=float(rec.get("weight", 0.0) or 0.0),
            is_active=bool(rec.get("is_active", False)),
            ic=float(rec.get("ic", 0.0) or 0.0),
            probation=bool(rec.get("probation", False)),
            intended_weight=(
                float(rec["intended_weight"])
                if rec.get("intended_weight") is not None
                else None
            ),
            source=str(rec.get("source", "") or ""),
            notes=str(rec.get("notes", "") or ""),
        )
    return out
