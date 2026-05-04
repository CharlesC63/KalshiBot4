"""EMOS edge — primary alpha driver. Returns `p_yes - market_price_yes`.

This signal is the PRIMARY source of trading edge for KB4. It measures
the difference between our EMOS-calibrated probability that the market
settles YES (computed by `compute_settlement_probability` with all
ASOS-rounding, DST, and station-bias corrections applied) and the
market's current implied probability (orderbook mid).

Validated on 60-day 2026 OOS backtest (`scripts/backtest/analyze_ic_v3.py`):
  - Spearman IC = 0.335 at 12h-before-close decision horizon
  - Out-of-sample win rate: 87.3% at |edge| >= 0.03, mid_prob in [0.05, 0.95]

The computation is done in the decision pipeline (needs `title` and
`target_date` not exposed by `SignalInputs`) and stashed in
`inputs.context["settlement_p_yes"]` before this signal runs.
"""

from __future__ import annotations

from kalshibot4.shared.alpha.registry import AlphaSignal, SignalFamily, SignalInputs

# Clamp edge to [-1, 1] per registry contract, but realistic values are in [-0.5, 0.5].
MAX_EDGE = 1.0


def compute(inputs: SignalInputs) -> float:
    """Return `p_yes - market_price_yes`. Requires pipeline to stash p_yes first."""
    p_yes = inputs.context.get("settlement_p_yes")
    if p_yes is None:
        return 0.0
    edge = float(p_yes) - float(inputs.market_price_yes)
    return max(-MAX_EDGE, min(MAX_EDGE, edge))


SIGNAL = AlphaSignal(
    signal_id="emos_edge",
    family=SignalFamily.MODEL_DIVERGENCE.value,
    description=(
        "EMOS calibrated P(YES) minus market mid — primary KB4 edge driver, "
        "Spearman IC=0.335 OOS, win rate 87% at |edge|>=0.03"
    ),
    compute=compute,
    weight=1.0,
)
