"""Markdown report generator for the alpha miner's nightly run.

Pure formatting — no I/O. Consumed by `main.py`, which writes the result
to S3 and posts it to Slack.
"""

from __future__ import annotations

from kalshibot4.shared.models import AlphaWeightRecord

# Flag a signal if its weight dropped by more than 50% relative to its
# prior weight. "Dropped >50%" is exclusive (the threshold itself is not
# flagged). Only flags when prior weight was meaningful (>= 0.01).
WEIGHT_DROP_FLAG_RATIO = 0.5
WEIGHT_DROP_PRIOR_FLOOR = 0.01


def _pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def _format_ic(ic: float) -> str:
    return f"{ic:+.4f}"


def _flag_drop(old_weight: float, new_weight: float) -> bool:
    """True if the signal's weight dropped by more than 50% vs prior."""
    if old_weight < WEIGHT_DROP_PRIOR_FLOOR:
        return False
    return new_weight < old_weight * (1.0 - WEIGHT_DROP_FLAG_RATIO)


def generate_report(
    ics: dict[str, float],
    old_weights: dict[str, AlphaWeightRecord],
    new_weights: dict[str, AlphaWeightRecord],
    n_trades: int,
    as_of_date: str,
) -> str:
    """Generate a markdown report summarizing a miner run.

    Layout:
      - H1 title with the date
      - Headline summary (n trades, n signals, n active, n flagged)
      - Signal-by-signal table: id, IC, old weight, new weight, active, flag
      - "Flags" section listing any >50% weight drops explicitly

    `ics` keys drive the table order (alphabetized for stability).
    """
    signal_ids = sorted(set(ics.keys()) | set(new_weights.keys()))
    active_count = sum(
        1 for sid in signal_ids if new_weights.get(sid) and new_weights[sid].is_active
    )

    flagged: list[tuple[str, float, float]] = []
    for sid in signal_ids:
        old = old_weights.get(sid)
        new = new_weights.get(sid)
        if new is None:
            continue
        old_w = old.weight if old is not None else 0.0
        if _flag_drop(old_w, new.weight):
            flagged.append((sid, old_w, new.weight))

    lines: list[str] = []
    lines.append(f"# Alpha Mining Report — {as_of_date}")
    lines.append("")
    lines.append("## Summary")
    lines.append(f"- Trades analyzed: **{n_trades}**")
    lines.append(f"- Signals evaluated: **{len(signal_ids)}**")
    lines.append(f"- Active after update: **{active_count}**")
    lines.append(f"- Weight drops >50%: **{len(flagged)}**")
    lines.append("")
    lines.append("## Signal weights")
    lines.append("")
    lines.append("| Signal | IC | Old weight | New weight | Active | Flag |")
    lines.append("|---|---|---|---|---|---|")

    for sid in signal_ids:
        ic = ics.get(sid, 0.0)
        old = old_weights.get(sid)
        new = new_weights.get(sid)
        old_w = old.weight if old is not None else 0.0
        new_w = new.weight if new is not None else 0.0
        active = "yes" if (new is not None and new.is_active) else "no"
        flag = "DROP>50%" if _flag_drop(old_w, new_w) else ""
        lines.append(
            f"| `{sid}` | {_format_ic(ic)} | {_pct(old_w)} | {_pct(new_w)} | {active} | {flag} |"
        )

    lines.append("")
    lines.append("## Flags")
    if flagged:
        for sid, old_w, new_w in flagged:
            lines.append(
                f"- `{sid}`: weight dropped from {_pct(old_w)} to {_pct(new_w)} (>50% drop)"
            )
    else:
        lines.append("_No signals exceeded the 50% drop threshold._")
    lines.append("")

    return "\n".join(lines)
