"""Dataclasses for backtest rows and orderbook snapshots."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class OrderbookSnapshot:
    """A single Kalshi orderbook snapshot for one strike at one time.

    Attributes:
        ticker: Kalshi market ticker.
        timestamp_utc: ISO-8601 timestamp.
        yes_ask: Best ask on the YES side (cents).
        yes_bid: Best bid on the YES side (cents).
        no_ask: Best ask on the NO side (cents).
        no_bid: Best bid on the NO side (cents).
        mid: Mid-price (cents).
        depth_yes: Number of contracts available at best ask.
    """

    ticker: str
    timestamp_utc: str
    yes_ask: int
    yes_bid: int
    no_ask: int
    no_bid: int
    mid: float
    depth_yes: int = 0


@dataclass
class BacktestRow:
    """One forecast / observation pair for the backtest.

    Represents a single (date, station, target) triple with everything
    needed to compute metrics and simulate P&L.

    Attributes:
        date: ISO date string (the valid date of the forecast).
        station: ICAO station identifier.
        target: "max" or "min".
        ensemble_mean: Grand-ensemble mean in °F.
        ensemble_std: Grand-ensemble standard deviation in °F.
        obs: Observed temperature in °F (NaN if not yet available).
        doy: Day-of-year (1–365).
        covariates: Dict of named covariate values (Open-Meteo variables).
        regime: Detected regime label (if applicable).
        orderbook_snapshots: List of orderbook snapshots for this day.
        mu_cal: Calibrated mean from the model (filled in after fit).
        sigma_cal: Calibrated std from the model.
        crps: CRPS score (filled after scoring).
        fold_idx: Which fold this row belongs to.
    """

    date: str
    station: str
    target: str
    ensemble_mean: float
    ensemble_std: float
    obs: float
    doy: int
    covariates: dict[str, float] = field(default_factory=dict)
    regime: str | None = None
    orderbook_snapshots: list[OrderbookSnapshot] = field(default_factory=list)
    mu_cal: float = float("nan")
    sigma_cal: float = float("nan")
    crps: float = float("nan")
    fold_idx: int = -1
