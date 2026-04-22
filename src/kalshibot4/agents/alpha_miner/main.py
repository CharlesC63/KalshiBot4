"""Agent 4 — Alpha Miner nightly entrypoint.

An ephemeral ECS task launched by EventBridge at 02:00 UTC. Reads the
last N days of trade history from S3, computes walk-forward Spearman IC
per signal against realized outcomes, applies a **non-destructive**
weight-update policy (see ``weight_policy.update_weights_safe``),
writes the results to both S3 (``alpha_store/weights.json``) and Redis
(``alpha_weights:{signal_id}``), emits a markdown report to S3 +
Slack, pushes Prometheus metrics, and exits.

Signals are enumerated from the **union** of:
  1. The hard-coded default registry (``ALL_SIGNALS``), and
  2. The live plan file ``data/backtest/alpha_ic/alpha_weights_plan.json``,
     which is the source of truth for factory-activated + operator-added
     signals (Track I/J and Phase 3 candidates).

This ensures the miner:
  * Never wipes a plan-only signal that lacks registry-side compute, and
  * Never overwrites a probation signal's weight without respecting the
    ``probation=True`` cap (new weight ≤ 0.5 × |IC|).

Exit codes: 0 on success, 1 on any handled failure (ECS retries via
EventBridge on non-zero exit).

CLI flags:
  --dry-run   Compute everything, print the plan diff, but do NOT write
              Redis, S3, Slack, or the pushgateway. Safe to run locally
              against the production Redis URL for a regression check.
  --plan PATH Override the plan file path (default: repo plan).
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from loguru import logger

from kalshibot4.agents.alpha_miner.plan_loader import load_plan_records
from kalshibot4.agents.alpha_miner.report_generator import generate_report
from kalshibot4.agents.alpha_miner.slack import post_to_slack
from kalshibot4.agents.alpha_miner.walk_forward import compute_all_ics
from kalshibot4.agents.alpha_miner.weight_policy import (
    ICStatus,
    update_weights_safe,
)
from kalshibot4.shared.alpha import AlphaRegistry, register_default_signals
from kalshibot4.shared.config import settings
from kalshibot4.shared.metrics.prometheus import (
    ALPHA_MINER_LAST_RUN_TIMESTAMP,
    ALPHA_SIGNAL_IC,
    push_metrics,
)
from kalshibot4.shared.models import TradeRecord
from kalshibot4.shared.redis.client import RedisClient
from kalshibot4.shared.s3.client import S3Client

# Default lookback window for trade history — 30 days matches KB3's
# walk-forward training window.
DEFAULT_LOOKBACK_DAYS = 30
PROMETHEUS_JOB_NAME = "kb4_alpha_miner"

# Plan file location. In CI / local dev this resolves relative to the
# repo root; in the ECS container the file is baked in at build time
# under /app/data/backtest/alpha_ic/alpha_weights_plan.json.
_REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_PLAN_PATH = _REPO_ROOT / "data/backtest/alpha_ic/alpha_weights_plan.json"


def _collect_recent_trades(s3: S3Client, lookback_days: int) -> list[TradeRecord]:
    """Read `trade_history/{date}.jsonl` for the last `lookback_days` days."""
    today_utc = datetime.now(UTC).date()
    all_trades: list[TradeRecord] = []
    for offset in range(lookback_days):
        day = today_utc - timedelta(days=offset)
        date_str = day.isoformat()
        try:
            trades = s3.read_trade_history(date_str)
        except Exception as exc:
            # log+continue: nightly batch, one bad day shouldn't kill the run
            logger.warning(f"Failed to read trade_history for {date_str}: {exc}")
            continue
        if trades:
            logger.debug(f"Loaded {len(trades)} trades from {date_str}")
        all_trades.extend(trades)
    logger.info(f"Loaded {len(all_trades)} trade records from last {lookback_days} days")
    return all_trades


def _resolve_signal_ids(
    registry: AlphaRegistry,
    plan_path: Path,
) -> tuple[list[str], dict]:
    """Return (all_signal_ids, plan) — union of registry + plan file.

    Signals that are in the plan but NOT in the registry still get their
    IC computed (compute_signal_ic returns 0.0 if no data, which the
    safe-update policy then maps to "preserve existing record" rather
    than wipe). The explicit enumeration ensures the miner NEVER
    silently drops a plan signal.
    """
    plan = load_plan_records(plan_path)
    if plan:
        logger.info(f"Loaded {len(plan)} signals from plan {plan_path}")
    else:
        logger.warning(
            f"No plan file at {plan_path}; falling back to registry-only"
        )

    registry_ids = [s.signal_id for s in registry.get_active_signals()]
    plan_ids = list(plan.keys())
    merged: list[str] = []
    seen: set[str] = set()
    for sid in registry_ids + plan_ids:
        if sid not in seen:
            merged.append(sid)
            seen.add(sid)
    return merged, plan


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="alpha_miner",
        description=(
            "Nightly IC mining for Agent 4. Reads trade history, computes "
            "Spearman IC per signal, and applies non-destructive updates "
            "to alpha_weights:{signal_id} in Redis + S3."
        ),
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Compute weights but do NOT touch Redis, S3, Slack, or "
            "Prometheus. Prints per-signal decisions to stdout."
        ),
    )
    ap.add_argument(
        "--plan",
        default=str(DEFAULT_PLAN_PATH),
        help="Path to alpha_weights_plan.json (source of truth).",
    )
    ap.add_argument(
        "--lookback-days",
        type=int,
        default=DEFAULT_LOOKBACK_DAYS,
        help="Lookback window in days for trade history.",
    )
    return ap


def run(argv: list[str] | None = None) -> None:
    """Agent 4 entrypoint. Exits process 0 on success, 1 on failure.

    ``argv`` — CLI args list. If ``None``, defaults to ``sys.argv[1:]``
    when invoked from the shell, or an empty list when called directly
    from a test harness. We explicitly distinguish the two by checking
    if we were invoked as ``__main__`` via the ``if __name__`` guard
    below — tests importing ``run`` get no args by default.
    """
    if argv is None:
        argv = []
    ap = _build_arg_parser()
    args = ap.parse_args(argv)
    dry_run: bool = args.dry_run
    plan_path = Path(args.plan)

    logger.info(
        f"Alpha miner starting (dry_run={dry_run}, plan={plan_path}, "
        f"lookback_days={args.lookback_days})"
    )
    started_at = time.time()

    try:
        s3 = S3Client.from_settings()
        redis = RedisClient.from_settings()

        # 1. Build registry + merge with plan for signal universe.
        registry = AlphaRegistry()
        register_default_signals(registry)
        signal_ids, plan = _resolve_signal_ids(registry, plan_path)
        logger.info(
            f"Signal universe: {len(signal_ids)} total "
            f"({len(registry.get_active_signals())} registry + "
            f"{len(plan)} plan; union)"
        )

        # 2. Pull the last N days of trade history from S3.
        trades = _collect_recent_trades(s3, args.lookback_days)

        # 3. Compute IC per signal.
        ics = compute_all_ics(trades, signal_ids)
        for sid, ic in ics.items():
            logger.info(f"  IC[{sid}] = {ic:+.4f}")

        # 4. Apply non-destructive update policy.
        #
        # Old state comes from REDIS primarily (that's the production
        # source of truth the trading agent reads from) and falls back
        # to S3. Redis and S3 can drift when an ops band-aid script like
        # scripts/backtest/apply_extended_alpha_weights.py --redis
        # writes only Redis; without this fallback the miner would read
        # a stale S3 blob and wipe the live Redis state.
        redis_weights = redis.get_all_alpha_weights()
        s3_weights = s3.get_alpha_weights()
        old_weights: dict = dict(s3_weights)
        old_weights.update(redis_weights)  # Redis wins on conflict
        logger.info(
            f"Loaded prior weights: redis={len(redis_weights)} "
            f"s3={len(s3_weights)} merged={len(old_weights)}"
        )
        new_weights, decisions = update_weights_safe(old_weights, ics, plan)

        # Log what the policy decided.
        n_measured = sum(1 for d in decisions if d.status == ICStatus.MEASURED)
        n_insufficient = sum(
            1 for d in decisions if d.status == ICStatus.INSUFFICIENT
        )
        n_missing = sum(1 for d in decisions if d.status == ICStatus.MISSING)
        n_probation_capped = sum(1 for d in decisions if d.probation_capped)
        logger.info(
            f"Policy decisions: measured={n_measured}, "
            f"insufficient={n_insufficient} (preserved), "
            f"missing={n_missing} (preserved), "
            f"probation_capped={n_probation_capped}"
        )

        # Detailed diff for preservation auditability.
        for d in decisions:
            old = d.old_record
            new = d.new_record
            if old is None:
                logger.info(
                    f"  {d.signal_id}: NEW status={d.status.value} "
                    f"weight={new.weight:.4f} active={new.is_active} "
                    f"ic={new.ic}"
                )
                continue
            if (
                old.weight == new.weight
                and old.is_active == new.is_active
                and old.ic == new.ic
            ):
                logger.debug(f"  {d.signal_id}: UNCHANGED ({d.reason})")
            else:
                logger.info(
                    f"  {d.signal_id}: {d.status.value} "
                    f"weight {old.weight:.4f}→{new.weight:.4f} "
                    f"active {old.is_active}→{new.is_active} "
                    f"ic {old.ic}→{new.ic}"
                )

        if dry_run:
            print("--- DRY RUN: no writes to Redis/S3/Slack/Prometheus ---")
            print(f"{'signal_id':<40} {'status':<14} "
                  f"{'old_weight':>10} {'new_weight':>10} "
                  f"{'old_active':>10} {'new_active':>10} {'ic':>8}")
            for d in decisions:
                old_w = d.old_record.weight if d.old_record else float("nan")
                old_a = d.old_record.is_active if d.old_record else None
                print(
                    f"{d.signal_id:<40} {d.status.value:<14} "
                    f"{old_w:>10.4f} {d.new_record.weight:>10.4f} "
                    f"{str(old_a):>10} {str(d.new_record.is_active):>10} "
                    f"{(d.new_record.ic or 0.0):>+8.4f}"
                )
            elapsed = time.time() - started_at
            print(
                f"\nDry run complete in {elapsed:.1f}s: "
                f"{len(trades)} trades, {len(new_weights)} decisions "
                f"(measured={n_measured}, preserved={n_insufficient+n_missing}, "
                f"probation_capped={n_probation_capped})"
            )
            sys.exit(0)

        # 5. Persist new weights.
        s3.put_alpha_weights(new_weights)
        for record in new_weights.values():
            redis.set_alpha_weight(record)
        logger.info(
            f"Wrote {len(new_weights)} alpha weights to S3 "
            f"and Redis (active={sum(1 for r in new_weights.values() if r.is_active)})"
        )

        # 6. Generate markdown report → S3 + Slack.
        as_of_date = datetime.now(UTC).date().isoformat()
        report = generate_report(
            ics=ics,
            old_weights=old_weights,
            new_weights=new_weights,
            n_trades=len(trades),
            as_of_date=as_of_date,
        )
        s3.put_alpha_report(as_of_date, report)
        post_to_slack(settings.SLACK_WEBHOOK, report)

        # 7. Emit Prometheus metrics via pushgateway.
        for sid, ic in ics.items():
            ALPHA_SIGNAL_IC.labels(signal_id=sid).set(ic)
        ALPHA_MINER_LAST_RUN_TIMESTAMP.set(time.time())
        try:
            push_metrics(PROMETHEUS_JOB_NAME)
        except Exception as exc:
            # Don't fail the whole run if the pushgateway is briefly down.
            logger.warning(f"Failed to push metrics to pushgateway: {exc}")

        elapsed = time.time() - started_at
        logger.info(
            f"Alpha miner complete in {elapsed:.1f}s: "
            f"{len(trades)} trades, {len(new_weights)} weights updated"
        )
        sys.exit(0)
    except Exception as exc:
        logger.exception(f"Alpha miner failed: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    run(sys.argv[1:])
