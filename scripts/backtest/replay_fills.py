"""§4.1b — Fill-by-fill replay driver for the KB4 backtest gate.

Per the §4.0 audit (`kb4_audit/section4_inventory.md` §6), the S3 orderbook
prefix has 0% hit-rate against the fill corpus. This driver therefore uses
**fills-as-synthetic-orderbook**: each fill payload carries
``yes_price_dollars`` / ``no_price_dollars`` directly, which is exactly what
``simulate_pnl.synthesise_fill`` would derive from a snapshot mid. This makes
the replay self-consistent.

The driver is intentionally thin:

* It does **not** rewrite ``simulate_pnl()`` — it imports ``_prob_above`` and
  ``kelly_fraction`` from ``scripts.backtest.simulate_pnl`` and uses them
  unchanged.
* It does **not** modify trading-bot decision logic. It is a pure
  post-hoc PnL replay over the captured fill corpus.
* It defaults to Kelly fraction 0.30 and min-edge 0.05 per the user-approved
  unblock plan. ``contracts_actual`` is the executed ``count_fp``;
  ``kelly_contracts_intended`` is informational only.

Usage::

    python scripts/backtest/replay_fills.py \\
        --fills /tmp/kalshi_all_fills.json \\
        --settlements /tmp/kalshi_all_settlements.json \\
        --predictions data/backtest/results/section4_unified_predictions.parquet \\
        --alpha-weights /tmp/working_baseline_20260504.json \\
        --output data/backtest/results/section4_replay/replay_results.parquet \\
        --kelly-fraction 0.30 \\
        --min-edge 0.05 \\
        --fee-cents-per-contract 1.0
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from loguru import logger
from scipy.stats import norm

# Re-use the existing primitives — do NOT re-implement.
from scripts.backtest.simulate_pnl import _prob_above, kelly_fraction

# ----------------------------------------------------------------------------
# Ticker parsing
# ----------------------------------------------------------------------------

# Per §4.0 inventory, only KXHIGH* (max-temp) markets are in the 15-station
# universe. Everything else (KXSOLD/KXPGA/KXXRP/KXNBA — 41 fills) is dropped
# as out-of-universe. PHIL (Philadelphia) and TLV (Tel Aviv) are also out of
# the 15-station universe and are dropped.
CITY_TO_STATION = {
    "NY": "KNYC",
    "CHI": "KMDW",
    "LAX": "KLAX",
    "MIA": "KMIA",
    "DEN": "KDEN",
    "TSEA": "KSEA",
    "TSFO": "KSFO",
}
DROP_CITIES = {"PHIL", "TLV"}

# Strike-type semantics:
#   T = above-strike   -> P(yes) = P(T >= strike)
#   B = between-strike -> P(yes) = P(strike-0.5 <= T < strike+0.5)
#   A = also between (per spec — verify in corpus)
# In the verified fill corpus (5,824 fills) only T and B are observed for
# KXHIGH* tickers; L/D appear only in non-KXHIGH (out-of-universe) tickers.
STRIKE_TYPE_ABOVE = "T"
STRIKE_TYPES_BETWEEN = ("B", "A")

# Pattern: ``KXHIGH<CITY>-<YYMMDD>-<TYPE><STRIKE>``
# Examples: KXHIGHNY-26MAY03-B61.5 ; KXHIGHCHI-26MAY03-T66
_TICKER_RE = re.compile(
    r"^KXHIGH(?P<city>[A-Z]+)-"
    r"(?P<datepart>\d{2}[A-Z]{3}\d{2})-"
    r"(?P<stype>[A-Z])"
    r"(?P<strike>[0-9]+(?:\.[0-9]+)?)$"
)

_MONTHS = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
    "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}


@dataclass(frozen=True)
class ParsedTicker:
    """Result of parsing a Kalshi market ticker.

    ``dropped_reason`` is None when parsing succeeds; otherwise it is one of
    ``unparseable_ticker`` or ``out_of_universe``.
    """

    station: str | None
    settlement_date: str | None
    target: str | None
    strike: float | None
    strike_type: str | None
    dropped_reason: str | None


def parse_ticker(ticker: str) -> ParsedTicker:
    """Parse a Kalshi market ticker into ``(station, date, target, strike, type)``.

    Returns a :class:`ParsedTicker` with ``dropped_reason`` set when the
    ticker is unparseable or out-of-universe.
    """
    if not isinstance(ticker, str):
        return ParsedTicker(None, None, None, None, None, "unparseable_ticker")

    m = _TICKER_RE.match(ticker)
    if m is None:
        # Non-KXHIGH* prefix or malformed.
        return ParsedTicker(None, None, None, None, None, "out_of_universe")

    city = m.group("city")
    if city in DROP_CITIES:
        return ParsedTicker(None, None, None, None, None, "out_of_universe")
    if city not in CITY_TO_STATION:
        return ParsedTicker(None, None, None, None, None, "out_of_universe")

    station = CITY_TO_STATION[city]
    datepart = m.group("datepart")
    try:
        yy = int(datepart[0:2])
        mon = _MONTHS[datepart[2:5]]
        dd = int(datepart[5:7])
    except (KeyError, ValueError):
        return ParsedTicker(None, None, None, None, None, "unparseable_ticker")
    settlement_date = f"20{yy:02d}-{mon:02d}-{dd:02d}"

    stype = m.group("stype")
    if stype != STRIKE_TYPE_ABOVE and stype not in STRIKE_TYPES_BETWEEN:
        # Unknown strike-type letter — out of universe.
        return ParsedTicker(None, None, None, None, None, "out_of_universe")

    strike = float(m.group("strike"))
    return ParsedTicker(station, settlement_date, "max", strike, stype, None)


# ----------------------------------------------------------------------------
# Model probability for B-strike (between-strike) markets
# ----------------------------------------------------------------------------

EPSILON = 0.01


def _prob_between(mu: float, sigma: float, strike: float, halfwidth: float = 0.5) -> float:
    """P(strike - halfwidth <= T < strike + halfwidth) for a Gaussian forecast."""
    sigma = max(float(sigma), float(np.sqrt(EPSILON)))
    lo = (strike - halfwidth - mu) / sigma
    hi = (strike + halfwidth - mu) / sigma
    return float(norm.cdf(hi) - norm.cdf(lo))


def model_p_yes(mu: float, sigma: float, strike: float, strike_type: str) -> float:
    """Model probability the market settles YES, conditioned on the strike type."""
    if strike_type == STRIKE_TYPE_ABOVE:
        # Use the existing simulate_pnl helper for T-strikes.
        return _prob_above(mu, sigma, strike)
    if strike_type in STRIKE_TYPES_BETWEEN:
        return _prob_between(mu, sigma, strike)
    raise ValueError(f"Unsupported strike_type {strike_type!r}")


# ----------------------------------------------------------------------------
# Loaders
# ----------------------------------------------------------------------------


def load_fills(path: Path) -> list[dict[str, Any]]:
    """Load the Kalshi fills JSON list."""
    with open(path) as fh:
        fills = json.load(fh)
    if not isinstance(fills, list):
        raise ValueError(f"{path} does not contain a JSON list")
    return fills


def load_settlements(path: Path) -> dict[str, dict[str, Any]]:
    """Load settlements JSON list and return a ``ticker -> settlement`` map."""
    with open(path) as fh:
        settlements = json.load(fh)
    return {s["ticker"]: s for s in settlements if "ticker" in s}


def load_predictions(
    primary: Path | None,
    fallback_stage4: Path | None,
    fallback_stage2: Path,
    fallback_stage1: Path,
) -> pd.DataFrame:
    """Load EMOS μ_cal/σ_cal predictions, falling back to stage4 → stage2 → stage1.

    Returns a DataFrame with columns ``[date, station, target, mu_cal, sigma_cal]``
    de-duplicated on ``(station, date, target)``. Source precedence:
    ``primary > stage4 > stage2 > stage1``. ``stage4`` is the daily-cadence
    Feb 20 – Apr 20 2026 parquet, which closes most of the fill-window gap that
    the weekly-cadence stage2/stage1 parquets leave.

    ``date`` is normalised to ISO string ``YYYY-MM-DD``.
    """
    frames: list[pd.DataFrame] = []

    # Always layer all available sources; precedence below resolves overlaps
    # in favour of ``primary > stage4 > stage2 > stage1``. Primary may be
    # sparse (e.g. weekly-cadence stage1 union); supplementing with stage4
    # closes the daily-cadence gaps without overriding primary values.
    if primary is not None and Path(primary).exists():
        df_p = pd.read_parquet(primary)
        df_p["__src"] = "primary"
        frames.append(df_p)
        logger.info("Loaded primary predictions parquet: {} rows", len(df_p))
    else:
        if primary is not None:
            logger.warning(
                "Primary predictions parquet missing: {} — layering stage4/2/1 only",
                primary,
            )

    if fallback_stage4 is not None and Path(fallback_stage4).exists():
        df4 = pd.read_parquet(fallback_stage4)
        df4["__src"] = "stage4"
        frames.append(df4)
        logger.info("Loaded stage4 parquet: {} rows", len(df4))
    if fallback_stage2 is not None and Path(fallback_stage2).exists():
        df2 = pd.read_parquet(fallback_stage2)
        df2["__src"] = "stage2"
        frames.append(df2)
        logger.info("Loaded stage2 parquet: {} rows", len(df2))
    if fallback_stage1 is not None and Path(fallback_stage1).exists():
        df1 = pd.read_parquet(fallback_stage1)
        df1["__src"] = "stage1"
        frames.append(df1)
        logger.info("Loaded stage1 parquet: {} rows", len(df1))

    if not frames:
        raise FileNotFoundError(
            "No predictions parquets available (primary + all fallbacks missing)."
        )

    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["station"] = df["station"].astype(str)
    df["target"] = df["target"].astype(str)

    # Source precedence: primary > stage4 > stage2 > stage1.
    src_order = {"primary": 0, "stage4": 1, "stage2": 2, "stage1": 3}
    df["__src_rank"] = df["__src"].map(src_order).fillna(99).astype(int)
    df = df.sort_values(
        ["station", "date", "target", "__src_rank"], kind="stable"
    )
    df = df.drop_duplicates(subset=["station", "date", "target"], keep="first")
    return df[["date", "station", "target", "mu_cal", "sigma_cal"]].reset_index(drop=True)


def alpha_weights_signature(path: Path) -> str:
    """SHA-256 of the alpha-weights file (for reproducibility tracking)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------
# Per-fill replay
# ----------------------------------------------------------------------------


@dataclass
class ReplayRow:
    """One processed fill, ready for the output parquet."""

    fill_id: str
    order_id: str
    ticker: str
    station: str | None
    settlement_date: str | None
    target: str | None
    strike: float | None
    strike_type: str | None
    fill_ts: pd.Timestamp | None
    side: str
    action: str
    count_fp: float
    fill_price_dollars: float
    mu_cal: float | None
    sigma_cal: float | None
    p_yes_model: float | None
    p_market: float | None
    edge: float | None
    kelly_contracts_intended: float | None
    contracts_actual: float
    cost_basis_dollars: float
    realized_pnl_dollars: float
    fees_paid_dollars: float
    pnl_net_fees_dollars: float
    settlement_value: float | None
    settlement_market_result: str | None
    is_winner: bool | None
    alpha_weights_signature: str
    dropped_reason: str | None


def _to_float(x: Any) -> float:
    if x is None or x == "":
        return 0.0
    return float(x)


def _settlement_yes_value(settlement: dict[str, Any] | None) -> float | None:
    """Per-contract YES payout in dollars: $1.00 if YES, $0.00 if NO."""
    if settlement is None:
        return None
    res = (settlement.get("market_result") or "").lower()
    if res == "yes":
        return 1.0
    if res == "no":
        return 0.0
    return None


def replay(
    fills: list[dict[str, Any]],
    settlements: dict[str, dict[str, Any]],
    predictions: pd.DataFrame,
    *,
    alpha_signature: str,
    kelly_fraction_scale: float = 0.30,
    min_edge: float = 0.05,
    fee_cents_per_contract: float = 1.0,
    bankroll_dollars: float = 100.0,
) -> tuple[list[ReplayRow], dict[str, int]]:
    """Replay every fill as a synthetic-orderbook PnL event.

    Returns ``(rows, drop_counters)``. ``rows`` includes one row per fill, even
    dropped fills (with ``dropped_reason`` set) — that way the parquet is a
    complete audit trail.
    """
    # Index predictions for fast lookup.
    pred_idx = predictions.set_index(["station", "date", "target"])
    drop_counters: dict[str, int] = collections.Counter()

    # FIFO state: (ticker, side) -> deque of {qty, price}
    fifo: dict[tuple[str, str], collections.deque[dict[str, float]]] = (
        collections.defaultdict(collections.deque)
    )

    # Sort fills by ts to make FIFO pairing meaningful.
    fills_sorted = sorted(fills, key=lambda f: f.get("ts", 0))

    rows: list[ReplayRow] = []

    for fill in fills_sorted:
        ticker = fill.get("market_ticker") or fill.get("ticker") or ""
        side = (fill.get("side") or "").lower()
        action = (fill.get("action") or "").lower()
        count_fp = _to_float(fill.get("count_fp"))
        yes_px = _to_float(fill.get("yes_price_dollars"))
        no_px = _to_float(fill.get("no_price_dollars"))
        fill_price = yes_px if side == "yes" else no_px
        fee_cost = _to_float(fill.get("fee_cost"))
        # Use fill-supplied fee if present and >0; else fall back to per-contract default.
        if fee_cost > 0:
            fees_paid = fee_cost
        else:
            fees_paid = (fee_cents_per_contract / 100.0) * count_fp

        # Parse timestamp.
        ts_unix = fill.get("ts")
        try:
            fill_ts = (
                pd.Timestamp(int(ts_unix), unit="s", tz="UTC") if ts_unix is not None else None
            )
        except (TypeError, ValueError):
            fill_ts = None

        # Defaults for the row.
        row_kwargs: dict[str, Any] = dict(
            fill_id=str(fill.get("fill_id", "")),
            order_id=str(fill.get("order_id", "")),
            ticker=ticker,
            station=None,
            settlement_date=None,
            target=None,
            strike=None,
            strike_type=None,
            fill_ts=fill_ts,
            side=side,
            action=action,
            count_fp=count_fp,
            fill_price_dollars=fill_price,
            mu_cal=None,
            sigma_cal=None,
            p_yes_model=None,
            p_market=None,
            edge=None,
            kelly_contracts_intended=None,
            contracts_actual=count_fp,
            cost_basis_dollars=0.0,
            realized_pnl_dollars=0.0,
            fees_paid_dollars=fees_paid,
            pnl_net_fees_dollars=-fees_paid,
            settlement_value=None,
            settlement_market_result=None,
            is_winner=None,
            alpha_weights_signature=alpha_signature,
            dropped_reason=None,
        )

        # 1) Parse ticker.
        parsed = parse_ticker(ticker)
        if parsed.dropped_reason is not None:
            row_kwargs["dropped_reason"] = parsed.dropped_reason
            drop_counters[parsed.dropped_reason] += 1
            rows.append(ReplayRow(**row_kwargs))
            continue
        row_kwargs.update(
            station=parsed.station,
            settlement_date=parsed.settlement_date,
            target=parsed.target,
            strike=parsed.strike,
            strike_type=parsed.strike_type,
        )

        # 2) Look up EMOS.
        try:
            pred = pred_idx.loc[(parsed.station, parsed.settlement_date, parsed.target)]
            mu_cal = float(pred["mu_cal"])
            sigma_cal = float(pred["sigma_cal"])
        except KeyError:
            row_kwargs["dropped_reason"] = "no_emos"
            drop_counters["no_emos"] += 1
            rows.append(ReplayRow(**row_kwargs))
            continue
        row_kwargs.update(mu_cal=mu_cal, sigma_cal=sigma_cal)

        # 3) Model prob.
        p_yes_model = model_p_yes(mu_cal, sigma_cal, parsed.strike, parsed.strike_type)
        # 4) Market prob from synthetic orderbook (the fill payload).
        # For yes/buy:  p_market = yes_price_dollars; trader's "model side prob" = p_yes
        # For no/buy:   p_market = no_price_dollars; trader's prob of NO = 1 - p_yes
        # For sell legs we still record the same edge for diagnostics.
        if side == "yes":
            p_market = yes_px
            edge = p_yes_model - p_market
        else:
            p_market = no_px
            edge = (1.0 - p_yes_model) - p_market
        row_kwargs.update(p_yes_model=p_yes_model, p_market=p_market, edge=edge)

        # 5) Kelly intent (informational only — actual contracts = count_fp).
        if 0.0 < p_market < 1.0:
            payout = (1.0 - p_market) / p_market
            # Use side-aligned probabilities for Kelly.
            if side == "yes":
                kf_full = kelly_fraction(p_yes_model, p_market, payout)
            else:
                kf_full = kelly_fraction(1.0 - p_yes_model, p_market, payout)
            kf_scaled = kf_full * kelly_fraction_scale
            # Only flag intent if abs(edge) clears the min-edge floor.
            if abs(edge) >= min_edge and kf_scaled > 0 and fill_price > 0:
                kelly_contracts_intended = (
                    bankroll_dollars * kf_scaled / max(fill_price, 1e-6)
                )
            else:
                kelly_contracts_intended = 0.0
        else:
            kelly_contracts_intended = 0.0
        row_kwargs["kelly_contracts_intended"] = kelly_contracts_intended

        # 6) Settlement lookup.
        settlement = settlements.get(ticker)
        if settlement is None:
            row_kwargs["dropped_reason"] = "no_settlement"
            drop_counters["no_settlement"] += 1
            rows.append(ReplayRow(**row_kwargs))
            continue
        market_result = (settlement.get("market_result") or "").lower() or None
        per_contract_yes_value = _settlement_yes_value(settlement)
        row_kwargs.update(
            settlement_value=_to_float(settlement.get("value")),
            settlement_market_result=market_result,
        )

        # 7) Realized PnL.
        # Buys add to FIFO. Sells consume from FIFO; any residual unpaired
        # sell quantity falls back to the per-contract settlement value
        # (open-short / short-cover edge cases — extremely rare).
        if action == "buy":
            # Cost basis: contracts * fill price (in dollars).
            cost_basis = count_fp * fill_price
            # Settlement payout for this side per contract.
            if per_contract_yes_value is not None:
                if side == "yes":
                    payout_per = per_contract_yes_value  # $1 if yes, else $0
                else:
                    payout_per = 1.0 - per_contract_yes_value  # $1 if no, else $0
                gross = count_fp * payout_per
                realized = gross - cost_basis
                is_winner = gross > cost_basis
            else:
                # No market_result — leave realized at 0 (settlement neutral).
                realized = 0.0
                is_winner = None

            # Push entire buy quantity to FIFO (sells will close).
            fifo[(ticker, side)].append({"qty": count_fp, "price": fill_price})

            row_kwargs.update(
                cost_basis_dollars=cost_basis,
                realized_pnl_dollars=realized,
                pnl_net_fees_dollars=realized - fees_paid,
                is_winner=is_winner,
            )

        elif action == "sell":
            # Pair against FIFO buys (same ticker, same side).
            queue = fifo[(ticker, side)]
            remaining = count_fp
            paired_pnl = 0.0
            paired_cost = 0.0  # weighted-avg buy cost actually closed
            while remaining > 0 and queue:
                head = queue[0]
                take = min(remaining, head["qty"])
                paired_pnl += take * (fill_price - head["price"])
                paired_cost += take * head["price"]
                head["qty"] -= take
                remaining -= take
                if head["qty"] <= 1e-9:
                    queue.popleft()

            unpaired = remaining
            if unpaired > 0 and per_contract_yes_value is not None:
                # Open-short: receive sell price now, owe payout at settlement.
                # PnL per contract = sell_price - payout_at_settlement (if YES side).
                if side == "yes":
                    payout_per = per_contract_yes_value
                else:
                    payout_per = 1.0 - per_contract_yes_value
                paired_pnl += unpaired * (fill_price - payout_per)
                paired_cost += unpaired * payout_per  # imputed cost basis

            is_winner = paired_pnl > 0 if paired_pnl != 0 else None
            row_kwargs.update(
                cost_basis_dollars=paired_cost,
                realized_pnl_dollars=paired_pnl,
                pnl_net_fees_dollars=paired_pnl - fees_paid,
                is_winner=is_winner,
            )
        else:
            # Unknown action — drop.
            row_kwargs["dropped_reason"] = "unparseable_ticker"
            drop_counters["unparseable_ticker"] += 1
            rows.append(ReplayRow(**row_kwargs))
            continue

        rows.append(ReplayRow(**row_kwargs))

    return rows, dict(drop_counters)


# ----------------------------------------------------------------------------
# Aggregation / summary
# ----------------------------------------------------------------------------


EDGE_BUCKETS = [
    ("<0", lambda e: e is not None and e < 0.0),
    ("0-0.025", lambda e: e is not None and 0.0 <= e < 0.025),
    ("0.025-0.05", lambda e: e is not None and 0.025 <= e < 0.05),
    ("0.05-0.10", lambda e: e is not None and 0.05 <= e < 0.10),
    ("0.10-0.20", lambda e: e is not None and 0.10 <= e < 0.20),
    (">0.20", lambda e: e is not None and e >= 0.20),
]


def summarize(rows: list[ReplayRow], drop_counters: dict[str, int]) -> dict[str, Any]:
    """Compute summary statistics over replay rows."""
    total = len(rows)
    kept = [r for r in rows if r.dropped_reason is None]
    dropped = total - len(kept)

    pnls = np.array([r.pnl_net_fees_dollars for r in kept], dtype=float)
    total_pnl = float(pnls.sum()) if pnls.size else 0.0
    mean_pnl = float(pnls.mean()) if pnls.size else 0.0
    std_pnl = float(pnls.std(ddof=1)) if pnls.size > 1 else 0.0
    win_rate = (
        float(np.mean([1.0 if (r.is_winner is True) else 0.0 for r in kept]))
        if kept else 0.0
    )

    # Edge bucket counts.
    edge_buckets = {name: 0 for name, _ in EDGE_BUCKETS}
    for r in kept:
        for name, pred in EDGE_BUCKETS:
            if pred(r.edge):
                edge_buckets[name] += 1
                break

    # Hit rate at edge >= +0.05 (gate (a) preview).
    flagged = [r for r in kept if r.edge is not None and r.edge >= 0.05]
    hit_rate_005 = (
        float(np.mean([1.0 if r.is_winner is True else 0.0 for r in flagged]))
        if flagged else 0.0
    )

    # Per-station.
    per_station: dict[str, dict[str, Any]] = {}
    by_station = collections.defaultdict(list)
    for r in kept:
        if r.station:
            by_station[r.station].append(r)
    for st, rs in sorted(by_station.items()):
        ps = np.array([r.pnl_net_fees_dollars for r in rs], dtype=float)
        per_station[st] = {
            "fills": len(rs),
            "pnl_total": float(ps.sum()),
            "pnl_mean": float(ps.mean()) if ps.size else 0.0,
            "win_rate": float(
                np.mean([1.0 if r.is_winner is True else 0.0 for r in rs])
            ),
        }

    # Per-day PnL curve.
    by_day: dict[str, float] = collections.defaultdict(float)
    for r in kept:
        if r.fill_ts is not None:
            d = r.fill_ts.strftime("%Y-%m-%d")
            by_day[d] += r.pnl_net_fees_dollars
    per_day = [{"date": d, "pnl": v} for d, v in sorted(by_day.items())]

    return {
        "total_fills": total,
        "kept": len(kept),
        "dropped": dropped,
        "drop_reasons": drop_counters,
        "pnl": {
            "total": total_pnl,
            "mean_per_fill": mean_pnl,
            "std": std_pnl,
            "win_rate": win_rate,
        },
        "edge_buckets": edge_buckets,
        "edge_ge_005": {
            "n_fills": len(flagged),
            "hit_rate": hit_rate_005,
        },
        "per_station": per_station,
        "per_day": per_day,
    }


# ----------------------------------------------------------------------------
# Output writer
# ----------------------------------------------------------------------------


def rows_to_dataframe(rows: list[ReplayRow]) -> pd.DataFrame:
    """Convert replay rows to a pandas DataFrame matching the spec schema."""
    records: list[dict[str, Any]] = []
    for r in rows:
        records.append(
            {
                "fill_id": r.fill_id,
                "order_id": r.order_id,
                "ticker": r.ticker,
                "station": r.station,
                "settlement_date": r.settlement_date,
                "target": r.target,
                "strike": r.strike,
                "strike_type": r.strike_type,
                "fill_ts": r.fill_ts,
                "side": r.side,
                "action": r.action,
                "count_fp": r.count_fp,
                "fill_price_dollars": r.fill_price_dollars,
                "mu_cal": r.mu_cal,
                "sigma_cal": r.sigma_cal,
                "p_yes_model": r.p_yes_model,
                "p_market": r.p_market,
                "edge": r.edge,
                "kelly_contracts_intended": r.kelly_contracts_intended,
                "contracts_actual": r.contracts_actual,
                "cost_basis_dollars": r.cost_basis_dollars,
                "realized_pnl_dollars": r.realized_pnl_dollars,
                "fees_paid_dollars": r.fees_paid_dollars,
                "pnl_net_fees_dollars": r.pnl_net_fees_dollars,
                "settlement_value": r.settlement_value,
                "settlement_market_result": r.settlement_market_result,
                "is_winner": r.is_winner,
                "alpha_weights_signature": r.alpha_weights_signature,
                "dropped_reason": r.dropped_reason,
            }
        )
    return pd.DataFrame.from_records(records)


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------


def _parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Fill-by-fill replay driver (§4.1b) using fills-as-synthetic-orderbook.",
    )
    p.add_argument("--fills", required=True, type=Path)
    p.add_argument("--settlements", required=True, type=Path)
    p.add_argument(
        "--predictions",
        type=Path,
        default=Path("data/backtest/results/section4_unified_predictions.parquet"),
        help="Primary EMOS predictions parquet (from §4.1a). Falls back to stage2+stage1.",
    )
    p.add_argument(
        "--fallback-stage4",
        type=Path,
        default=Path(
            "data/backtest/results/stage4_full_2yr_v7_tw365_with_2026/predictions.parquet"
        ),
        help="Daily-cadence Feb 20 – Apr 20 2026 fallback parquet.",
    )
    p.add_argument(
        "--fallback-stage2",
        type=Path,
        default=Path(
            "data/backtest/results/phase3_20260504_stage2_fixed/stage2_microclimate/predictions.parquet"
        ),
    )
    p.add_argument(
        "--fallback-stage1",
        type=Path,
        default=Path("data/backtest/results/phase2_20260504/stage1_seasonal/predictions.parquet"),
    )
    p.add_argument("--alpha-weights", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--summary-output", type=Path, default=None)
    p.add_argument("--kelly-fraction", type=float, default=0.30)
    p.add_argument("--min-edge", type=float, default=0.05)
    p.add_argument("--fee-cents-per-contract", type=float, default=1.0)
    p.add_argument("--bankroll-dollars", type=float, default=100.0)
    return p.parse_args(list(argv) if argv is not None else None)


def main(argv: Iterable[str] | None = None) -> int:
    args = _parse_args(argv)

    logger.info("Loading fills from {}", args.fills)
    fills = load_fills(args.fills)
    logger.info("Loaded {} fills", len(fills))

    logger.info("Loading settlements from {}", args.settlements)
    settlements = load_settlements(args.settlements)
    logger.info("Loaded {} settlements", len(settlements))

    logger.info(
        "Loading predictions (primary={}, fallback_stage4={}, fallback_stage2={}, fallback_stage1={})",
        args.predictions, args.fallback_stage4, args.fallback_stage2, args.fallback_stage1,
    )
    predictions = load_predictions(
        args.predictions if args.predictions and Path(args.predictions).exists() else None,
        args.fallback_stage4,
        args.fallback_stage2,
        args.fallback_stage1,
    )
    logger.info("Predictions index: {} rows", len(predictions))

    sig = alpha_weights_signature(args.alpha_weights)
    logger.info("Alpha-weights SHA-256: {}", sig[:16])

    logger.info(
        "Replaying with kelly_fraction={}, min_edge={}, fee_cents_per_contract={}",
        args.kelly_fraction, args.min_edge, args.fee_cents_per_contract,
    )
    rows, drop_counters = replay(
        fills,
        settlements,
        predictions,
        alpha_signature=sig,
        kelly_fraction_scale=args.kelly_fraction,
        min_edge=args.min_edge,
        fee_cents_per_contract=args.fee_cents_per_contract,
        bankroll_dollars=args.bankroll_dollars,
    )

    df = rows_to_dataframe(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.output, index=False)
    logger.info("Wrote {} rows to {}", len(df), args.output)

    summary = summarize(rows, drop_counters)
    summary_path = args.summary_output or (args.output.parent / "replay_summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w") as fh:
        json.dump(summary, fh, indent=2, default=str)
    logger.info("Wrote summary to {}", summary_path)

    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
