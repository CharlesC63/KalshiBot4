"""P&L simulation using calibrated forecasts and Kalshi orderbook snapshots.

Takes a calibrated Gaussian distribution (μ, σ) + an orderbook snapshot for
a temperature strike and computes:
1. Model's P(T > strike) using the Gaussian CDF.
2. Kelly fraction (fractional Kelly for risk management).
3. Synthesised fill at mid ± slippage haircut.
4. Realised P&L when the outcome is known.

``prob_above`` semantics follow Agent 2 (KB4 v1) conventions:
    P_above = 1 - Φ((strike - μ) / σ)

Isolation note: ``prob_above`` is **re-implemented locally** (one line
using scipy.stats.norm.cdf) to avoid importing production Agent 2 code.

References
----------
Kelly (1956) "A New Interpretation of Information Rate." Bell System
    Technical Journal 35, 917–926.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from loguru import logger
from scipy.stats import norm

from scripts.backtest.data_model import OrderbookSnapshot

EPSILON = 0.01
DEFAULT_SLIPPAGE_HAIRCUT = 0.20  # 20% of half-spread

# --------------------------------------------------------------------------
# Settlement-truth selection (#11)
# --------------------------------------------------------------------------

SettlementSource = Literal["hf_asos", "iem_asos", "auto"]

# Expected 2-min HF-ASOS samples across a 24-hour UTC day.
HF_ASOS_SAMPLES_PER_DAY = 24 * 60 // 2  # 720
DEFAULT_HF_COVERAGE_THRESHOLD = 0.5     # 50% coverage on the settlement day
DEFAULT_HF_TOLERANCE = pd.Timedelta("2min")


@dataclass
class FillRecord:
    """One synthesised fill in the P&L simulation.

    Attributes:
        ticker: Kalshi market ticker.
        date: ISO date string.
        side: "yes" or "no".
        fill_price_cents: Synthesised fill price in cents.
        contracts: Number of contracts.
        edge_pct: Model edge = |P_model - P_market|.
        kelly_fraction: Raw Kelly fraction before fractional scaling.
        pnl_cents: Realised P&L at settlement (None if not yet settled).
    """

    ticker: str
    date: str
    side: str
    fill_price_cents: float
    contracts: float
    edge_pct: float
    kelly_fraction: float
    pnl_cents: float | None = None


@dataclass
class SimPnLResult:
    """Aggregate P&L simulation result for a single backtest row.

    Attributes:
        fills: List of synthesised fills.
        total_pnl_cents: Net P&L across all fills.
        win: Whether the outcome matched the traded direction.
    """

    fills: list[FillRecord] = field(default_factory=list)
    total_pnl_cents: float = 0.0
    win: bool = False


def _prob_above(mu: float, sigma: float, threshold: float) -> float:
    """P(T > threshold) for a Gaussian forecast.  Local re-implementation."""
    sigma = max(sigma, float(np.sqrt(EPSILON)))
    return float(1.0 - norm.cdf(threshold, loc=mu, scale=sigma))


def kelly_fraction(
    prob_model: float,
    prob_market: float,
    payout_ratio: float = 1.0,
) -> float:
    """Compute the full Kelly fraction for a binary bet.

    For a Kalshi YES contract at price p_market (in [0,1]):
    - If we trade YES: edge = p_model - p_market; payout = (1 - p_market) / p_market
    - Kelly f = edge / payout_ratio  (simplified symmetric case)

    Args:
        prob_model: Our probability estimate.
        prob_market: Implied probability from market mid-price.
        payout_ratio: (1 - p_market) / p_market (net odds).

    Returns:
        Kelly fraction in [-1, 1] (negative = trade NO).
    """
    edge = prob_model - prob_market
    if payout_ratio <= 0:
        return 0.0
    return float(np.clip(edge / payout_ratio, -1.0, 1.0))


def synthesise_fill(
    snapshot: OrderbookSnapshot,
    side: str,
    slippage_haircut: float = DEFAULT_SLIPPAGE_HAIRCUT,
) -> float:
    """Compute a synthesised fill price with slippage haircut.

    Args:
        snapshot: Orderbook snapshot.
        side: "yes" or "no".
        slippage_haircut: Fraction of half-spread to add as market impact.

    Returns:
        Fill price in cents.
    """
    if side == "yes":
        bid = float(snapshot.yes_bid)
        ask = float(snapshot.yes_ask)
    else:
        bid = float(snapshot.no_bid)
        ask = float(snapshot.no_ask)

    mid = 0.5 * (bid + ask)
    half_spread = 0.5 * max(0.0, ask - bid)
    # We cross the spread to fill; slippage is an additional haircut.
    return mid + half_spread * (1.0 + slippage_haircut)


def simulate_pnl(
    mu_cal: float,
    sigma_cal: float,
    observation: float,
    snapshots: list[OrderbookSnapshot],
    strike: float,
    bankroll_cents: float = 10_000_00,  # $10 000 in cents
    kelly_scale: float = 0.25,          # fractional Kelly (quarter-Kelly)
    slippage_haircut: float = DEFAULT_SLIPPAGE_HAIRCUT,
    min_edge_pct: float = 0.03,        # minimum 3% edge to trade
    max_contracts: int = 100,
) -> SimPnLResult:
    """Simulate one trading decision on a single forecast / orderbook pair.

    Args:
        mu_cal: Calibrated mean in °F.
        sigma_cal: Calibrated std in °F.
        observation: Realised temperature in °F.
        snapshots: Kalshi orderbook snapshots for this (station, date, strike).
        strike: Temperature strike in °F.
        bankroll_cents: Total bankroll in cents (for Kelly sizing).
        kelly_scale: Fractional Kelly multiplier (0.25 = quarter-Kelly).
        slippage_haircut: Fraction of half-spread added as market impact.
        min_edge_pct: Minimum absolute edge to place a trade.
        max_contracts: Maximum contracts per trade.

    Returns:
        :class:`SimPnLResult`.
    """
    result = SimPnLResult()

    if not snapshots:
        logger.debug("simulate_pnl: no orderbook snapshots; skipping.")
        return result

    p_model = _prob_above(mu_cal, sigma_cal, strike)
    outcome_yes = float(observation) >= strike  # YES settles at 100 if true

    for snap in snapshots:
        mid_cents = float(snap.mid)
        p_market = mid_cents / 100.0  # convert cents to probability

        # Determine payout ratio for YES trade.
        payout_yes = (100.0 - mid_cents) / mid_cents if mid_cents > 0 else 0.0
        kf = kelly_fraction(p_model, p_market, max(payout_yes, 1e-6))

        edge_pct = abs(p_model - p_market)
        if edge_pct < min_edge_pct:
            logger.debug(
                "simulate_pnl: edge {:.2%} < min {:.2%}; skip.", edge_pct, min_edge_pct
            )
            continue

        # Determine side and contracts.
        if kf > 0:
            side = "yes"
        else:
            side = "no"
            kf = -kf  # use magnitude

        kf_scaled = kf * kelly_scale
        # Size = bankroll × fractional Kelly / (fill_price / 100)
        fill_price = synthesise_fill(snap, side, slippage_haircut)
        if fill_price <= 0:
            continue

        risk_per_contract = fill_price  # cents at risk per contract
        n_contracts = int(
            min(max_contracts, bankroll_cents * kf_scaled / max(risk_per_contract, 1.0))
        )
        if n_contracts < 1:
            continue

        # Compute realised P&L.
        if side == "yes":
            pnl = n_contracts * (100.0 - fill_price) if outcome_yes else -n_contracts * fill_price
        else:
            pnl = n_contracts * (100.0 - fill_price) if not outcome_yes else -n_contracts * fill_price

        fill = FillRecord(
            ticker=snap.ticker,
            date="",
            side=side,
            fill_price_cents=fill_price,
            contracts=n_contracts,
            edge_pct=edge_pct,
            kelly_fraction=kf_scaled,
            pnl_cents=pnl,
        )
        result.fills.append(fill)
        result.total_pnl_cents += pnl

    result.win = result.total_pnl_cents > 0
    return result


# --------------------------------------------------------------------------
# Settlement-truth helpers (#11)
# --------------------------------------------------------------------------


@dataclass
class SettlementResolution:
    """Result of resolving the settling observation for one contract.

    Attributes:
        observation: Settling observation value (NaN if unavailable).
        source: ``"hf_asos"``, ``"iem_asos"``, or ``"none"`` when no truth
            was available.
        coverage: Fractional HF-ASOS coverage on the settlement day (0–1).
    """

    observation: float
    source: str
    coverage: float = 0.0


def hf_asos_coverage(
    hf_asos_obs: pd.DataFrame,
    station: str,
    settlement_date: str,
    samples_per_day: int = HF_ASOS_SAMPLES_PER_DAY,
) -> float:
    """Compute fractional HF-ASOS coverage for one station on one day.

    Args:
        hf_asos_obs: DataFrame with columns ``station``, ``timestamp_utc``,
            ``air_temp_c`` (matching the HF-ASOS backfill schema).
        station: Station identifier.
        settlement_date: ISO ``YYYY-MM-DD`` date (UTC) of the contract.
        samples_per_day: Expected number of 2-min samples on a full day.

    Returns:
        Coverage fraction in ``[0, 1]``.
    """
    if hf_asos_obs is None or hf_asos_obs.empty:
        return 0.0
    df = hf_asos_obs
    ts = pd.to_datetime(df["timestamp_utc"], utc=True)
    date = ts.dt.strftime("%Y-%m-%d")
    mask = (df["station"].astype(str) == str(station)) & (date == settlement_date)
    n = int(mask.sum())
    return float(min(1.0, n / max(samples_per_day, 1)))


def _lookup_hf_asos(
    hf_asos_obs: pd.DataFrame,
    station: str,
    close_time_utc: pd.Timestamp,
    tolerance: pd.Timedelta = DEFAULT_HF_TOLERANCE,
) -> float:
    """Return the HF-ASOS ``air_temp_c`` closest to ``close_time_utc``.

    Returns NaN when no sample falls within ``tolerance``.
    """
    if hf_asos_obs is None or hf_asos_obs.empty:
        return float("nan")
    df = hf_asos_obs
    mask = df["station"].astype(str) == str(station)
    sub = df[mask]
    if sub.empty:
        return float("nan")
    ts = pd.to_datetime(sub["timestamp_utc"], utc=True)
    diffs = (ts - close_time_utc).abs()
    idx = diffs.idxmin()
    if diffs.loc[idx] > tolerance:
        return float("nan")
    val = sub.loc[idx, "air_temp_c"]
    return float(val) if pd.notna(val) else float("nan")


def _lookup_iem_asos(
    iem_asos_obs: pd.DataFrame,
    station: str,
    settlement_date: str,
    target: str,
) -> float:
    """Return the IEM ASOS daily max/min for (station, date, target).

    Expects the schema produced by ``backfill_obs.py``:
    ``[station, date, target, obs]``.
    """
    if iem_asos_obs is None or iem_asos_obs.empty:
        return float("nan")
    df = iem_asos_obs
    mask = (
        (df["station"].astype(str) == str(station))
        & (df["date"].astype(str) == settlement_date)
        & (df["target"].astype(str) == target)
    )
    sub = df[mask]
    if sub.empty:
        return float("nan")
    return float(sub.iloc[0]["obs"])


def resolve_settlement_truth(
    *,
    source: SettlementSource,
    station: str,
    settlement_date: str,
    close_time_utc: pd.Timestamp | str | None,
    target: str = "max",
    hf_asos_obs: pd.DataFrame | None = None,
    iem_asos_obs: pd.DataFrame | None = None,
    coverage_threshold: float = DEFAULT_HF_COVERAGE_THRESHOLD,
    tolerance: pd.Timedelta = DEFAULT_HF_TOLERANCE,
) -> SettlementResolution:
    """Resolve the observation that should be used to settle one contract.

    The ``auto`` policy prefers HF-ASOS when the settlement-day coverage
    for ``station`` meets ``coverage_threshold`` and an in-tolerance sample
    exists at ``close_time_utc``. It otherwise falls back to the hourly
    IEM ASOS daily max/min observation.

    Args:
        source: ``"hf_asos"``, ``"iem_asos"``, or ``"auto"``.
        station: Station identifier.
        settlement_date: ISO ``YYYY-MM-DD`` date (UTC).
        close_time_utc: Contract close time. Required for HF-ASOS lookups;
            ignored when falling back to IEM daily max/min.
        target: ``"max"`` or ``"min"`` — relevant for IEM fallback.
        hf_asos_obs: HF-ASOS 2-min observations.
        iem_asos_obs: IEM ASOS daily max/min observations.
        coverage_threshold: Minimum HF-ASOS coverage to prefer HF-ASOS in
            ``auto`` mode. Defaults to 0.5 (50%).
        tolerance: HF-ASOS asof tolerance window.

    Returns:
        :class:`SettlementResolution` describing the chosen truth value.
    """
    if close_time_utc is not None:
        close_ts = pd.Timestamp(close_time_utc)
        if close_ts.tzinfo is None:
            close_ts = close_ts.tz_localize("UTC")
        else:
            close_ts = close_ts.tz_convert("UTC")
    else:
        close_ts = pd.Timestamp(settlement_date, tz="UTC")

    coverage = hf_asos_coverage(hf_asos_obs, station, settlement_date) if hf_asos_obs is not None else 0.0

    def _resolve_hf() -> SettlementResolution:
        val = _lookup_hf_asos(hf_asos_obs, station, close_ts, tolerance)
        if np.isnan(val):
            return SettlementResolution(float("nan"), "none", coverage)
        return SettlementResolution(val, "hf_asos", coverage)

    def _resolve_iem() -> SettlementResolution:
        val = _lookup_iem_asos(iem_asos_obs, station, settlement_date, target)
        if np.isnan(val):
            return SettlementResolution(float("nan"), "none", coverage)
        return SettlementResolution(val, "iem_asos", coverage)

    if source == "hf_asos":
        res = _resolve_hf()
        logger.debug(
            "resolve_settlement_truth: forced hf_asos for {} @ {} -> {} (cov={:.2f})",
            station, settlement_date, res.observation, coverage,
        )
        return res
    if source == "iem_asos":
        res = _resolve_iem()
        logger.debug(
            "resolve_settlement_truth: forced iem_asos for {} @ {} -> {}",
            station, settlement_date, res.observation,
        )
        return res
    if source != "auto":
        raise ValueError(
            f"Unknown settlement-truth source {source!r}; "
            "expected one of 'hf_asos', 'iem_asos', 'auto'."
        )

    # auto policy
    if coverage >= coverage_threshold:
        res = _resolve_hf()
        if res.source == "hf_asos":
            logger.debug(
                "resolve_settlement_truth[auto]: HF-ASOS selected for {} @ {} "
                "(coverage={:.2f} >= {:.2f})",
                station, settlement_date, coverage, coverage_threshold,
            )
            return res
        logger.debug(
            "resolve_settlement_truth[auto]: HF coverage {:.2f} ok but no in-tolerance "
            "sample at {} for {} — falling back to IEM.",
            coverage, close_ts, station,
        )

    res = _resolve_iem()
    logger.debug(
        "resolve_settlement_truth[auto]: IEM selected for {} @ {} (coverage={:.2f})",
        station, settlement_date, coverage,
    )
    return res


def resolve_truths_dataframe(
    contracts: pd.DataFrame,
    *,
    source: SettlementSource = "auto",
    hf_asos_obs: pd.DataFrame | None = None,
    iem_asos_obs: pd.DataFrame | None = None,
    coverage_threshold: float = DEFAULT_HF_COVERAGE_THRESHOLD,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Resolve settlement truths for many contracts and return counters.

    ``contracts`` must contain columns ``station``, ``settlement_date``,
    and ``target``. It may optionally include ``close_time_utc``.

    Returns the input DataFrame with three new columns — ``observation``,
    ``truth_source``, ``hf_coverage`` — plus a summary dict with keys
    ``hf_asos``, ``iem_asos``, ``none``.
    """
    if contracts is None or contracts.empty:
        return contracts, {"hf_asos": 0, "iem_asos": 0, "none": 0}

    out = contracts.copy()
    out["observation"] = float("nan")
    out["truth_source"] = "none"
    out["hf_coverage"] = 0.0

    counters = {"hf_asos": 0, "iem_asos": 0, "none": 0}
    for idx, row in out.iterrows():
        res = resolve_settlement_truth(
            source=source,
            station=str(row["station"]),
            settlement_date=str(row["settlement_date"]),
            close_time_utc=row.get("close_time_utc"),
            target=str(row.get("target", "max")),
            hf_asos_obs=hf_asos_obs,
            iem_asos_obs=iem_asos_obs,
            coverage_threshold=coverage_threshold,
        )
        out.at[idx, "observation"] = res.observation
        out.at[idx, "truth_source"] = res.source
        out.at[idx, "hf_coverage"] = res.coverage
        counters[res.source] = counters.get(res.source, 0) + 1

    logger.info(
        "Settled via HF-ASOS: {}, via IEM: {}, unresolved: {}",
        counters.get("hf_asos", 0),
        counters.get("iem_asos", 0),
        counters.get("none", 0),
    )
    return out, counters


# --------------------------------------------------------------------------
# CLI entry point (#11)
# --------------------------------------------------------------------------


def _load_parquet_or_partitioned(path: Path) -> pd.DataFrame:
    """Load a parquet file or a partitioned HF-ASOS directory."""
    if path is None or not path.exists():
        return pd.DataFrame()
    if path.is_file():
        return pd.read_parquet(path)
    parts = sorted(path.glob("station=*/date=*/data.parquet"))
    if not parts:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Resolve settlement truths and log per-source counters."
    )
    parser.add_argument(
        "--contracts",
        required=True,
        help="Parquet path containing contract rows "
        "(station, settlement_date, target[, close_time_utc]).",
    )
    parser.add_argument("--hf-asos-dir", default=None)
    parser.add_argument("--iem-asos", default=None)
    parser.add_argument(
        "--settlement-truth",
        choices=["hf_asos", "iem_asos", "auto"],
        default="auto",
    )
    parser.add_argument(
        "--coverage-threshold",
        type=float,
        default=DEFAULT_HF_COVERAGE_THRESHOLD,
    )
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    contracts = pd.read_parquet(args.contracts)
    hf_asos = _load_parquet_or_partitioned(Path(args.hf_asos_dir)) if args.hf_asos_dir else None
    iem_asos = _load_parquet_or_partitioned(Path(args.iem_asos)) if args.iem_asos else None

    resolved, counters = resolve_truths_dataframe(
        contracts,
        source=args.settlement_truth,
        hf_asos_obs=hf_asos,
        iem_asos_obs=iem_asos,
        coverage_threshold=args.coverage_threshold,
    )
    logger.info(
        "Settled via HF-ASOS: {}, via IEM: {}",
        counters.get("hf_asos", 0),
        counters.get("iem_asos", 0),
    )
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        resolved.to_parquet(args.output, index=False)
        logger.info("Wrote resolved truths to {}", args.output)


if __name__ == "__main__":
    main()
