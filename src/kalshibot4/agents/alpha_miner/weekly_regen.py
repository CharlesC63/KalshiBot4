"""Phase E.1 — Weekly factory regen.

Runs the existing alpha-miner walk-forward IC computation on an expanded
60-day lookback window and promotes the new weights only if the
walk-forward IC improves by at least :data:`MIN_IC_IMPROVEMENT_PCT`
versus the current production weights on a held-out 7-day window.

The nightly miner (``alpha_miner.main``) keeps owning the daily 30-day
update; this module is the slower, more conservative weekly loop that
catches drift the daily window misses (factor decay over the past ~6
weeks, regime breaks the 30-day window has now fully absorbed, etc.).

Promotion rule
--------------
Mean(|IC|) on the last 7 days, weighted by the candidate weights, must
exceed mean(|IC|) on the same window weighted by the current production
weights by at least 5 % (relative). If the gate refuses the candidate,
production weights are left untouched and ``status=rejected`` is logged
+ pushed to Prometheus.

This module is import-safe — it never touches Redis, S3, or Slack at
import time. ``run_weekly_regen()`` does the I/O.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from loguru import logger

from kalshibot4.agents.alpha_miner.plan_loader import load_plan_records
from kalshibot4.agents.alpha_miner.slack import post_to_slack
from kalshibot4.agents.alpha_miner.walk_forward import compute_all_ics
from kalshibot4.shared.alpha import AlphaRegistry, register_default_signals
from kalshibot4.shared.config import settings
from kalshibot4.shared.metrics.prometheus import (
    FACTORY_WEEKLY_REGEN_PROMOTED,
    push_metrics,
)
from kalshibot4.shared.models import AlphaWeightRecord, TradeRecord
from kalshibot4.shared.s3.client import S3Client

DEFAULT_LOOKBACK_DAYS = 60
HOLDOUT_DAYS = 7
MIN_IC_IMPROVEMENT_PCT = 0.05  # 5% relative improvement to promote
PROMETHEUS_JOB_NAME = "kb4_factory_weekly_regen"

_REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_PLAN_PATH = _REPO_ROOT / "data/backtest/alpha_ic/alpha_weights_plan.json"


@dataclass(frozen=True)
class PromotionDecision:
    """Outcome of the holdout-IC gate.

    ``promoted`` is the only field consumers should branch on; everything
    else is for the audit log. ``reason`` is a human-readable string
    suitable for Slack and never None.
    """

    promoted: bool
    candidate_score: float
    incumbent_score: float
    improvement_pct: float
    reason: str


def _week_id(now: datetime | None = None) -> str:
    """ISO year-week id for the current run, e.g. ``2026-W18``."""
    n = now or datetime.now(UTC)
    iso_year, iso_week, _ = n.isocalendar()
    return f"{iso_year}-W{iso_week:02d}"


def _collect_trades(s3: S3Client, days: int, end_offset: int = 0) -> list[TradeRecord]:
    """Read ``trade_history/{date}.jsonl`` between ``[end_offset, end_offset+days)``.

    Mirrors :func:`alpha_miner.main._collect_recent_trades` but with an
    end offset so we can read either the full 60-day training window or
    the 7-day holdout in isolation.
    """
    today_utc = datetime.now(UTC).date()
    out: list[TradeRecord] = []
    for offset in range(end_offset, end_offset + days):
        day = today_utc - timedelta(days=offset)
        try:
            trades = s3.read_trade_history(day.isoformat())
        except Exception as exc:
            logger.warning("weekly_regen: skip {} ({})", day.isoformat(), exc)
            continue
        out.extend(trades)
    logger.info(
        "weekly_regen: loaded {} trades from window [{}, {}) days",
        len(out),
        end_offset,
        end_offset + days,
    )
    return out


def _weighted_abs_ic(
    weights: dict[str, AlphaWeightRecord],
    ics: dict[str, float],
) -> float:
    """Sum_{sid} |IC[sid]| * weight[sid].

    Signals missing from either dict contribute 0. Scoring is intentionally
    on the magnitude of IC so a flipped sign that the policy will
    (correctly) deactivate doesn't game the gate.
    """
    score = 0.0
    for sid, rec in weights.items():
        ic = ics.get(sid, 0.0)
        score += abs(ic) * float(rec.weight)
    return score


def evaluate_promotion(
    candidate_weights: dict[str, AlphaWeightRecord],
    incumbent_weights: dict[str, AlphaWeightRecord],
    holdout_ics: dict[str, float],
    min_improvement_pct: float = MIN_IC_IMPROVEMENT_PCT,
) -> PromotionDecision:
    """Decide whether to promote the candidate weights.

    Pure function — no I/O, fully testable. ``holdout_ics`` is the IC of
    every signal computed on the 7-day held-out window only.
    """
    incumbent_score = _weighted_abs_ic(incumbent_weights, holdout_ics)
    candidate_score = _weighted_abs_ic(candidate_weights, holdout_ics)

    if incumbent_score <= 0:
        # If the incumbent is at zero, any positive candidate is an
        # improvement (the gate's job is to refuse drift, not bootstrap).
        promoted = candidate_score > 0
        improvement = float("inf") if promoted else 0.0
        reason = (
            "incumbent score is 0; promoting any positive candidate"
            if promoted
            else "both candidate and incumbent score 0 — no promotion"
        )
        return PromotionDecision(
            promoted=promoted,
            candidate_score=candidate_score,
            incumbent_score=incumbent_score,
            improvement_pct=improvement,
            reason=reason,
        )

    improvement = (candidate_score - incumbent_score) / incumbent_score
    promoted = improvement >= min_improvement_pct
    reason = (
        f"candidate beats incumbent by {improvement:.2%} "
        f"(threshold {min_improvement_pct:.0%})"
        if promoted
        else f"candidate only beats incumbent by {improvement:.2%}, "
        f"below threshold {min_improvement_pct:.0%} — keeping incumbent"
    )
    return PromotionDecision(
        promoted=promoted,
        candidate_score=candidate_score,
        incumbent_score=incumbent_score,
        improvement_pct=improvement,
        reason=reason,
    )


def _candidate_weights_from_ics(
    ics: dict[str, float],
    incumbent: dict[str, AlphaWeightRecord],
) -> dict[str, AlphaWeightRecord]:
    """Build candidate weights from positive ICs (normalized, ic-proportional).

    Mirrors the conservative path in :func:`walk_forward.update_weights`
    but stays internal to weekly regen so we don't accidentally couple to
    the daily-miner policy semantics. Signals not in ``ics`` keep their
    incumbent record verbatim.
    """
    now_iso = datetime.now(UTC).isoformat()
    positive_ics = {sid: max(0.0, ic) for sid, ic in ics.items()}
    denom = sum(positive_ics.values())
    out: dict[str, AlphaWeightRecord] = dict(incumbent)
    for sid, ic in ics.items():
        weight = (positive_ics[sid] / denom) if denom > 0 else 0.0
        out[sid] = AlphaWeightRecord(
            signal_id=sid,
            weight=weight,
            is_active=ic > 0,
            ic=ic,
            last_updated_utc=now_iso,
            source="miner",
        )
    return out


def _serialise_weights(
    weights: dict[str, AlphaWeightRecord],
) -> dict[str, dict]:
    return {
        sid: {
            "weight": rec.weight,
            "is_active": rec.is_active,
            "ic": rec.ic,
            "last_updated_utc": rec.last_updated_utc,
            "source": rec.source,
        }
        for sid, rec in weights.items()
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="weekly_factory_regen",
        description=(
            "Phase E.1 — weekly alpha factory regen. Computes ICs on a "
            "60-day window, applies a 7-day held-out IC-improvement gate, "
            "and promotes new weights only if the gate passes."
        ),
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute everything but skip the S3 write, Slack post, and Prometheus push.",
    )
    ap.add_argument(
        "--lookback-days",
        type=int,
        default=DEFAULT_LOOKBACK_DAYS,
        help="Lookback window in days for the candidate IC fit.",
    )
    ap.add_argument(
        "--holdout-days",
        type=int,
        default=HOLDOUT_DAYS,
        help="Held-out tail window for the promotion gate.",
    )
    ap.add_argument(
        "--min-improvement-pct",
        type=float,
        default=MIN_IC_IMPROVEMENT_PCT,
        help="Relative IC improvement required to promote (default 0.05 = 5%).",
    )
    ap.add_argument(
        "--plan",
        default=str(DEFAULT_PLAN_PATH),
        help="Path to alpha_weights_plan.json.",
    )
    return ap


def run_weekly_regen(argv: list[str] | None = None) -> int:
    """Weekly regen entrypoint. Returns exit code (0 on success).

    Side-effect order is the same as the nightly miner so an oncall
    reading the journal can map between them: ICs → candidate weights →
    promotion decision → S3 archive → Slack → Prometheus.
    """
    if argv is None:
        argv = []
    args = _build_arg_parser().parse_args(argv)
    started_at = time.time()
    week_id = _week_id()
    logger.info(
        "weekly_regen starting (week_id={}, dry_run={}, lookback={}, holdout={})",
        week_id,
        args.dry_run,
        args.lookback_days,
        args.holdout_days,
    )

    try:
        s3 = S3Client.from_settings()

        # 1. Build the signal universe (registry + plan, same as nightly).
        registry = AlphaRegistry()
        register_default_signals(registry)
        plan = load_plan_records(Path(args.plan))
        registry_ids = [s.signal_id for s in registry.get_active_signals()]
        signal_ids: list[str] = []
        seen: set[str] = set()
        for sid in registry_ids + list(plan.keys()):
            if sid not in seen:
                signal_ids.append(sid)
                seen.add(sid)

        # 2. Pull the 60-day training window AND the 7-day holdout.
        training_trades = _collect_trades(
            s3, days=args.lookback_days - args.holdout_days, end_offset=args.holdout_days
        )
        holdout_trades = _collect_trades(s3, days=args.holdout_days, end_offset=0)

        # 3. Compute candidate ICs on training + incumbent ICs on holdout.
        candidate_ics = compute_all_ics(training_trades, signal_ids)
        holdout_ics = compute_all_ics(holdout_trades, signal_ids)

        # 4. Build candidate + load incumbent.
        incumbent_weights = s3.get_alpha_weights()
        candidate_weights = _candidate_weights_from_ics(candidate_ics, incumbent_weights)

        # 5. Decide.
        decision = evaluate_promotion(
            candidate_weights=candidate_weights,
            incumbent_weights=incumbent_weights,
            holdout_ics=holdout_ics,
            min_improvement_pct=args.min_improvement_pct,
        )
        logger.info(
            "weekly_regen decision: promoted={} candidate={:.4f} "
            "incumbent={:.4f} improvement={:.2%} reason={}",
            decision.promoted,
            decision.candidate_score,
            decision.incumbent_score,
            decision.improvement_pct,
            decision.reason,
        )

        # 6. Always archive the candidate snapshot to S3 for forensics —
        # even when rejected. The bot reads from the canonical
        # `alpha_weights:*` Redis key, so this archive is purely audit.
        archive_key = f"factory/weekly/{week_id}/factor_weights.json"
        archive_payload = {
            "week_id": week_id,
            "decision": {
                "promoted": decision.promoted,
                "candidate_score": decision.candidate_score,
                "incumbent_score": decision.incumbent_score,
                "improvement_pct": decision.improvement_pct,
                "reason": decision.reason,
            },
            "candidate_weights": _serialise_weights(candidate_weights),
            "incumbent_weights": _serialise_weights(incumbent_weights),
            "candidate_ics": candidate_ics,
            "holdout_ics": holdout_ics,
            "generated_at_utc": datetime.now(UTC).isoformat(),
        }
        if args.dry_run:
            logger.info("weekly_regen DRY RUN: would write s3 key {}", archive_key)
        else:
            s3.put_object_json(archive_key, archive_payload)
            logger.info("weekly_regen archived candidate snapshot to {}", archive_key)

        # 7. Promote (production weights blob) only if the gate passed.
        if decision.promoted and not args.dry_run:
            s3.put_alpha_weights(candidate_weights)
            logger.info(
                "weekly_regen PROMOTED {} signals to S3 alpha_weights",
                len(candidate_weights),
            )
        elif decision.promoted and args.dry_run:
            logger.info("weekly_regen DRY RUN: would promote candidate to S3 alpha_weights")
        else:
            logger.info("weekly_regen kept incumbent weights")

        # 8. Slack note + Prometheus metric.
        slack_text = (
            f"*Weekly factory regen — {week_id}*\n"
            f"Decision: {'PROMOTED ✅' if decision.promoted else 'REJECTED ❌'}\n"
            f"Candidate score: `{decision.candidate_score:.4f}`\n"
            f"Incumbent score: `{decision.incumbent_score:.4f}`\n"
            f"Improvement: `{decision.improvement_pct:+.2%}`\n"
            f"Reason: {decision.reason}\n"
            f"Lookback: {args.lookback_days}d (holdout {args.holdout_days}d)"
        )
        if not args.dry_run:
            try:
                post_to_slack(settings.SLACK_WEBHOOK, slack_text)
            except Exception as exc:
                logger.warning("weekly_regen: Slack post failed: {}", exc)

        FACTORY_WEEKLY_REGEN_PROMOTED.labels(week_id=week_id).set(
            1.0 if decision.promoted else 0.0
        )
        if not args.dry_run:
            try:
                push_metrics(PROMETHEUS_JOB_NAME)
            except Exception as exc:
                logger.warning("weekly_regen: Prometheus push failed: {}", exc)

        elapsed = time.time() - started_at
        logger.info("weekly_regen done in {:.1f}s", elapsed)
        # Surface the candidate dict so an interactive dry-run can inspect it.
        if args.dry_run:
            print(json.dumps(archive_payload, indent=2, default=str))
        return 0

    except Exception as exc:
        logger.exception("weekly_regen failed: {}", exc)
        return 1


def main() -> None:
    sys.exit(run_weekly_regen(sys.argv[1:]))


if __name__ == "__main__":
    main()
