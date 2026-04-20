"""Backtest configuration dataclass.

All fields have sensible defaults matching the KB4 station list and
standard evaluation window (2022–2024).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kalshibot4.shared.calibration.v2.gbm import GBMConfig


@dataclass
class BacktestConfig:
    """Configuration for a single backtest run.

    Attributes:
        stations: ICAO station identifiers to include.
        start_date: ISO date string for the start of the evaluation window.
        end_date: ISO date string for the end of the evaluation window.
        fold_strategy: One of "walk_forward", "leave_one_year_out",
            "rolling_expanding", "k_fold_by_regime".
        output_dir: Directory to write results parquet files.
        strike_list: Kalshi temperature strike values in °F.
        train_window_days: Number of days in the rolling training window
            (for walk_forward strategy).
        n_folds_regime: Number of folds for k_fold_by_regime strategy.
        stage: Calibration stage to evaluate (1–5).
        offline: If True, skip all network calls and use fixture data.
        fixture_path: Path to offline fixture parquet (used when offline=True).
        gbm_config: Optional Stage 4 :class:`GBMConfig` override. Plumbed
            through ``run_stage_n`` to ``run_stage_4``. Drivers running
            short training windows (e.g. tw=180 — ~180 samples/fold, below
            the default ``min_samples=500``) should set this to
            ``GBMConfig(min_samples=100)`` or similar to avoid silent
            microclimate fallback. Ignored for stages 1/2/3/5.
    """

    stations: list[str] = field(default_factory=lambda: [
        "KNYC", "KMDW", "KMIA", "KLAX", "KDEN",
        "KATL", "KBOS", "KORD", "KDFW", "KIAH",
        "KLAS", "KPHX", "KSEA", "KSFO", "KDCA",
    ])
    start_date: str = "2022-01-01"
    end_date: str = "2024-12-31"
    fold_strategy: str = "walk_forward"
    output_dir: Path = Path("data/backtest/results")
    strike_list: list[int] = field(default_factory=lambda: [32, 70, 75, 80, 85, 90, 95])
    train_window_days: int = 30
    n_folds_regime: int = 5
    stage: int = 1
    offline: bool = False
    fixture_path: Path | None = None
    # Optional override for the root directory that backfill outputs
    # (obs/, ensembles/, microclimate/, ...) live under. When ``None``
    # (default), stage runners use the legacy hardcoded
    # ``data/backtest/full_1yr`` layout — bit-for-bit identical to the
    # pre-PR-C behaviour. Set to ``Path("data/backtest/full_2yr")`` for
    # the extended 2-year training window.
    data_root: Path | None = None
    # String-annotated at runtime thanks to ``from __future__ import
    # annotations``; the TYPE_CHECKING block above satisfies static
    # analysis without forcing a gbm import at config-load time.
    gbm_config: GBMConfig | None = None

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)
        if self.fixture_path is not None:
            self.fixture_path = Path(self.fixture_path)
        if self.data_root is not None:
            self.data_root = Path(self.data_root)
        if self.fold_strategy not in {
            "walk_forward",
            "leave_one_year_out",
            "rolling_expanding",
            "k_fold_by_regime",
        }:
            raise ValueError(f"Unknown fold_strategy: {self.fold_strategy!r}")
        if self.stage not in {1, 2, 3, 4, 5}:
            raise ValueError(f"stage must be 1-5, got {self.stage}")
