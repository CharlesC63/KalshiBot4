"""Backtest runner CLI.

Loads data, assembles folds, fits the specified calibration stage on
train folds, predicts on test folds, and writes results to Parquet.

Usage
-----
::

    python scripts/backtest/run_backtest.py \\
        --stage 1 \\
        --fold-strategy walk_forward \\
        --station KNYC \\
        --start 2022-01-01 --end 2024-12-31 \\
        --output-dir data/backtest/results/stage1
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from loguru import logger

if TYPE_CHECKING:
    from kalshibot4.shared.calibration.v2.gbm import GBMConfig

from scripts.backtest.config import BacktestConfig
from scripts.backtest.folds import make_folds
from scripts.backtest.metrics import crps_gaussian_batch

# Default location of the partitioned microclimate covariate parquet tree
# emitted by ``scripts/backtest/backfill_microclimate.py``. Override at test
# time via ``load_microclimate_for_station(..., root=...)`` or at the CLI
# via the ``--data-root`` flag (which resolves to ``<data_root>/microclimate``).
#
# NOTE: The hardcoded ``full_1yr`` default is kept for legacy compatibility.
# A 2-year run should pass ``--data-root data/backtest/full_2yr`` on the
# CLI, which will flip this module global before the pipeline starts.
# See PR C (full_2yr retarget) for context.
MICROCLIMATE_ROOT = Path("data/backtest/full_1yr/microclimate")

# Stations that have already been logged with a "no microclimate data" warning
# for this process (we only want to warn once per station, not per fold).
_MICROCLIMATE_WARNED: set[str] = set()

# Same pattern, but for the Stage 4 GBM runner. Kept as a distinct set so
# Stage 2 and Stage 4 warnings don't suppress each other when both run in
# the same process.
_GBM_WARNED: set[str] = set()


def _date_to_ordinal(dates: pd.Series) -> np.ndarray:
    """Convert ISO date strings to integer ordinals for fold generation."""
    return np.array(
        [pd.Timestamp(d).toordinal() for d in dates], dtype=np.int64
    )


def _date_to_year(dates: pd.Series) -> np.ndarray:
    return np.array([int(str(d)[:4]) for d in dates], dtype=np.int32)


def _date_to_doy(dates: pd.Series) -> np.ndarray:
    return np.array([pd.Timestamp(d).timetuple().tm_yday for d in dates], dtype=np.int32)


def run_stage_1(
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Fit Stage 1 Seasonal EMOS on train, predict on test."""
    from kalshibot4.shared.calibration.v2.seasonal import fit_seasonal, predict_seasonal

    train = df.iloc[train_idx]
    test = df.iloc[test_idx]

    # FIX-STAGE2-MICRO (2026-05-04): Fix #2 (no_old_coefs_factor=1.0) was
    # REVERTED — it caused a regression by shrinking var_intercept toward
    # var_prior=10.0, inflating sigma_cal mean from 1.56 → 3.38. Ridge stays
    # OFF on cold-start walk-forward folds. Keeping Fix #1 (hour_utc) only.

    try:
        params = fit_seasonal(
            ensemble_mean=train["ensemble_mean"].values,
            ensemble_std=train["ensemble_std"].values,
            doy=_date_to_doy(train["date"]),
            observations=train["obs"].values,
            station=df["station"].iloc[0] if "station" in df.columns else "",
            target=df["target"].iloc[0] if "target" in df.columns else "",
        )
    except ValueError as exc:
        logger.warning("Stage 1 fit failed: {}; using identity params.", exc)
        from kalshibot4.shared.models import EMOSParamsV2
        params = EMOSParamsV2()

    mus, sigmas = [], []
    test_doy = _date_to_doy(test["date"])
    for _i, (mu_e, sig_e, doy_i) in enumerate(
        zip(test["ensemble_mean"].values, test["ensemble_std"].values, test_doy, strict=False)
    ):
        mu, sigma = predict_seasonal(float(mu_e), float(sig_e), int(doy_i), params)
        mus.append(mu)
        sigmas.append(sigma)
    family = getattr(params, "distribution_family", "gaussian") or "gaussian"
    return np.array(mus), np.array(sigmas), family


def load_microclimate_for_station(
    station: str,
    root: Path | None = None,
) -> pd.DataFrame | None:
    """Load the full per-station microclimate DataFrame, indexed by date.

    Walks the ``station={ICAO}/year=YYYY/month=MM/data.parquet`` layout and
    concatenates every shard. Returns ``None`` if the station directory is
    missing or empty.

    The resulting frame has a ``date`` string column (YYYY-MM-DD, local tz)
    plus one column per raw Open-Meteo variable the feature module declares.
    """
    base = Path(root) if root is not None else MICROCLIMATE_ROOT
    station_dir = base / f"station={station.upper()}"
    if not station_dir.exists():
        return None

    shards = sorted(station_dir.glob("year=*/month=*/data.parquet"))
    if not shards:
        return None

    frames = [pd.read_parquet(p) for p in shards]
    df = pd.concat(frames, ignore_index=True)
    if "date" not in df.columns:
        return None
    df = df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
    return df


# FIX-STAGE2-MICRO-V2 (2026-05-04): per-station UTC hour for each target.
# Must match _STATION_HOUR_SLICES in scripts/backtest/backfill_microclimate.py.
# Daily-MAX uses afternoon-peak hour; daily-MIN uses pre-dawn hour.
_STATION_TARGET_HOUR: dict[str, dict[str, int]] = {
    "KMDW": {"max": 19, "min": 9},
    "KDEN": {"max": 21, "min": 9},
    "KLAX": {"max": 21, "min": 9},
    "KMIA": {"max": 19, "min": 9},
    "KNYC": {"max": 19, "min": 9},
}


def _slice_feature_data(
    station: str,
    mc_df: pd.DataFrame | None,
    dates: pd.Series,
    target: str = "",
) -> dict[str, np.ndarray] | None:
    """Build the ``feature_data`` dict expected by ``fit_microclimate``.

    Returns ``None`` if the microclimate frame is missing, the station has
    no feature module, or any requested date is absent from the shard. The
    ``None`` case triggers the existing seasonal-only fallback inside
    ``fit_microclimate``.

    FIX-STAGE2-MICRO (2026-05-04): inject ``hour_utc`` so KMDW lake-breeze
    gate (``time_gate = (hour ∈ [18,21]) UTC``) fires for daily MAX targets.

    FIX-STAGE2-MICRO-V2 (2026-05-04): when the microclimate parquet contains
    per-UTC-hour columns ``{var}_h{HH}`` (new schema from
    ``backfill_microclimate.py``), substitute them for the daily-mean values.
    This gives the feature modules the **actual** value at the target's
    relevant hour rather than a 24-hour mean that washes out the diurnal
    signal. Falls back to daily means for variables without an hour column
    (backwards compatible with the legacy parquet).
    """
    from kalshibot4.shared.calibration.v2.features import get_open_meteo_variables

    variables = get_open_meteo_variables(station)
    if not variables:
        return None
    if mc_df is None or mc_df.empty:
        return None

    requested = [str(pd.Timestamp(d).strftime("%Y-%m-%d")) for d in dates]
    indexed = mc_df.set_index("date")
    if any(d not in indexed.index for d in requested):
        return None

    sliced = indexed.loc[requested]

    # FIX-STAGE2-MICRO-V2: pick the target's hour for this station.
    target_lower = str(target).lower()
    station_upper = str(station).upper()
    target_hour: int | None = (
        _STATION_TARGET_HOUR.get(station_upper, {}).get(target_lower)
    )

    out: dict[str, np.ndarray] = {}
    for var in variables:
        # Prefer the hour-specific column if present and target_hour is set.
        hour_col = f"{var}_h{target_hour:02d}" if target_hour is not None else None
        if hour_col and hour_col in sliced.columns:
            arr = np.asarray(sliced[hour_col].values, dtype=np.float64)
            if np.any(np.isnan(arr)):
                # Fall through to daily mean — hour-slice may be missing for
                # one timestamp due to API gap. Use daily mean as a fallback.
                pass
            else:
                out[var] = arr
                continue
        if var not in sliced.columns:
            return None
        arr = np.asarray(sliced[var].values, dtype=np.float64)
        if np.any(np.isnan(arr)):
            return None
        out[var] = arr

    # Inject ``hour_utc`` matching the variable substitution above.
    n = len(requested)
    if target_hour is not None:
        out["hour_utc"] = np.full(n, float(target_hour), dtype=np.float64)
    elif target_lower == "max":
        out["hour_utc"] = np.full(n, 19.0, dtype=np.float64)  # afternoon peak
    else:
        out["hour_utc"] = np.full(n, 9.0, dtype=np.float64)   # pre-dawn
    return out


def run_stage_2(
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    df: pd.DataFrame,
    microclimate_root: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Fit Stage 2 Microclimate EMOS (falls back to seasonal for non-overlap stations).

    If a microclimate parquet exists under ``microclimate_root`` (default
    ``MICROCLIMATE_ROOT``) for this station **and** covers every train+test
    date, covariates are passed into ``fit_microclimate`` and
    ``predict_microclimate``. Otherwise we silently fall back to Stage 1
    (seasonal-only), logging one warning per station per process.
    """
    from kalshibot4.shared.calibration.v2.microclimate import (
        fit_microclimate,
        predict_microclimate,
    )

    train = df.iloc[train_idx]
    test = df.iloc[test_idx]
    station = df["station"].iloc[0] if "station" in df.columns else ""

    target_str = df["target"].iloc[0] if "target" in df.columns else ""
    mc_df = load_microclimate_for_station(station, root=microclimate_root)
    train_feature_data = _slice_feature_data(station, mc_df, train["date"], target=target_str)
    test_feature_data = _slice_feature_data(station, mc_df, test["date"], target=target_str)

    if train_feature_data is None and station and station not in _MICROCLIMATE_WARNED:
        _MICROCLIMATE_WARNED.add(station)
        logger.warning(
            "Stage 2: no microclimate covariates for {} — falling back to "
            "seasonal-only (Stage 1).",
            station,
        )

    # FIX-STAGE2-MICRO (2026-05-04): Fix #2 REVERTED — see run_stage_1 above.
    # Keeping Fix #1 (hour_utc injection in _slice_feature_data) only.
    # FIX-STAGE2-EXP1 (2026-05-04): pure-L2 ridge on extra_mu coefficients.
    # Tunable via STAGE2_LAM_EXTRA_L2 env var (default 0.0 = legacy off).
    # FIX-STAGE2-SIGMA-BLOWUP (2026-05-04): STAGE2_COLD_START_FACTOR default
    # was 1.0 — that re-enabled the same regression run_stage_1 reverted
    # (var_intercept shrunk toward var_prior=10.0, sigma_cal 1.56 → 3.38).
    # Default now 0.0 to match Stage 1 behaviour. Phase 3 control vs jointEN
    # vs EXP1 all clustered −16 to −18% precisely because of this.
    import os as _os
    from kalshibot4.shared.calibration.v2.seasonal import SeasonalEMOSConfig as _S2Cfg
    _stage2_cfg = _S2Cfg(
        lam_extra_l2=float(_os.environ.get("STAGE2_LAM_EXTRA_L2", "0.0")),
        no_old_coefs_factor=float(_os.environ.get("STAGE2_COLD_START_FACTOR", "0.0")),
    )

    # FIX-STAGE2-REGIME-C2 (PHASE_C2, 2026-05-05): env-gated regime-conditional
    # EMOS branch. When STAGE2_REGIME_GATE=1 and the station has a classifier
    # (KDEN/KLAX/KMDW/KNYC/KMIA), we fit one EMOS per regime label and dispatch
    # at predict time. Falls back to single-fit when:
    #   - the station has no classifier, OR
    #   - feature_data is missing, OR
    #   - the minority regime is < 40% / < 30 samples (PHASE_B §3 guard).
    use_regime_gate = _os.environ.get("STAGE2_REGIME_GATE", "0") == "1"
    train_regime_labels = None
    if use_regime_gate and train_feature_data is not None:
        from kalshibot4.shared.calibration.v2.regimes import (
            compute_regime_labels,
            regime_split_is_viable,
            fit_per_regime,
            predict_per_regime,
        )
        train_regime_labels = compute_regime_labels(
            station, target_str, train_feature_data
        )
        if train_regime_labels is None:
            logger.info(
                "Stage 2 regime gate: {} has no classifier; using single fit.",
                station,
            )
            use_regime_gate = False
        elif not regime_split_is_viable(train_regime_labels):
            logger.info(
                "Stage 2 regime gate: {} train regime split not viable "
                "(< 40% minority or < 30 samples); using single fit.",
                station,
            )
            use_regime_gate = False

    if use_regime_gate:
        try:
            params_by_regime = fit_per_regime(
                ensemble_mean=train["ensemble_mean"].values,
                ensemble_std=train["ensemble_std"].values,
                doy=_date_to_doy(train["date"]),
                observations=train["obs"].values,
                regime_labels=train_regime_labels,
                station=station,
                target=target_str,
                feature_data=train_feature_data,
                config=_stage2_cfg,
            )
        except ValueError as exc:
            logger.warning("Stage 2 regime-gated fit failed: {}; falling back.", exc)
            params_by_regime = None
            use_regime_gate = False

    if not use_regime_gate:
        try:
            params = fit_microclimate(
                ensemble_mean=train["ensemble_mean"].values,
                ensemble_std=train["ensemble_std"].values,
                doy=_date_to_doy(train["date"]),
                observations=train["obs"].values,
                station=station,
                feature_data=train_feature_data,
                target=target_str,
                config=_stage2_cfg,
            )
        except ValueError as exc:
            logger.warning("Stage 2 fit failed: {}; using identity params.", exc)
            from kalshibot4.shared.models import EMOSParamsV2
            params = EMOSParamsV2()

    mus, sigmas = [], []
    test_doy = _date_to_doy(test["date"])
    test_iter = zip(
        test["ensemble_mean"].values,
        test["ensemble_std"].values,
        test_doy,
        strict=False,
    )
    for i, (mu_e, sig_e, doy_i) in enumerate(test_iter):
        # ``predict_microclimate`` expects a per-row dict of length-1 arrays.
        # Looping row-by-row is simpler than batching; correctness beats speed
        # for the backtest harness.
        per_row: dict[str, np.ndarray] | None = None
        if test_feature_data is not None:
            per_row = {k: v[i : i + 1] for k, v in test_feature_data.items()}
        if use_regime_gate:
            # Build a metar_state dict from the per-row covariates and dispatch.
            metar_state = {
                k: float(v[i])
                for k, v in (test_feature_data or {}).items()
            }
            metar_state["target"] = target_str
            mu, sigma, _regime = predict_per_regime(
                ensemble_mean=float(mu_e),
                ensemble_std=float(sig_e),
                doy=int(doy_i),
                metar_state=metar_state,
                params_by_regime=params_by_regime,
                station=station,
                feature_data=per_row,
            )
        else:
            mu, sigma = predict_microclimate(
                float(mu_e), float(sig_e), int(doy_i), params, feature_data=per_row
            )
        mus.append(mu)
        sigmas.append(sigma)

    if use_regime_gate:
        # Use the pooled fallback's family for the row metadata (all per-regime
        # fits share the same distribution family in the current implementation).
        family_params = params_by_regime.get("_pooled")
        family = getattr(family_params, "distribution_family", "gaussian") or "gaussian"
    else:
        family = getattr(params, "distribution_family", "gaussian") or "gaussian"
    return np.array(mus), np.array(sigmas), family


def run_stage_4(
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    df: pd.DataFrame,
    microclimate_root: Path | None = None,
    gbm_config: GBMConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Fit Stage 4 EMOS-GB (LightGBM) and predict per-row.

    Mirrors the Stage 2 wiring: loads the per-station microclimate parquet
    (if present), slices train/test feature_data dicts aligned to the given
    indices, and passes them into ``fit_gbm`` / ``predict_gbm``.

    LightGBM is an optional dependency. When it is unavailable (or the
    sample count is below ``GBMConfig.min_samples``, or training raises),
    ``fit_gbm`` silently returns microclimate-fallback params and
    ``predict_gbm`` detects the missing booster attributes and delegates
    to the seasonal predictor. This runner does not need to special-case
    either branch — both are handled inside the gbm module.

    Args:
        gbm_config: Optional :class:`GBMConfig` override. Drivers running
            backtests with short training windows (e.g. tw=180, which gives
            ~180 samples/fold — below the default ``min_samples=500``)
            should pass ``GBMConfig(min_samples=100)`` or similar to avoid
            the microclimate fallback on every fold. When ``None``, the
            default config is used inside ``fit_gbm``.
    """
    from kalshibot4.shared.calibration.v2.gbm import fit_gbm, predict_gbm

    train = df.iloc[train_idx]
    test = df.iloc[test_idx]
    station = df["station"].iloc[0] if "station" in df.columns else ""
    target_str = df["target"].iloc[0] if "target" in df.columns else ""

    mc_df = load_microclimate_for_station(station, root=microclimate_root)
    train_feature_data = _slice_feature_data(station, mc_df, train["date"], target=target_str)
    test_feature_data = _slice_feature_data(station, mc_df, test["date"], target=target_str)

    if train_feature_data is None and station and station not in _GBM_WARNED:
        _GBM_WARNED.add(station)
        logger.warning(
            "Stage 4: no microclimate covariates for {} — GBM will fit on "
            "seasonal features only (or fall back to microclimate EMOS).",
            station,
        )

    try:
        params = fit_gbm(
            ensemble_mean=train["ensemble_mean"].values,
            ensemble_std=train["ensemble_std"].values,
            doy=_date_to_doy(train["date"]),
            observations=train["obs"].values,
            station=station,
            target=df["target"].iloc[0] if "target" in df.columns else "",
            feature_data=train_feature_data,
            gbm_config=gbm_config,
        )
    except ValueError as exc:
        logger.warning("Stage 4 fit failed: {}; using identity params.", exc)
        from kalshibot4.shared.models import EMOSParamsV2
        params = EMOSParamsV2()

    mus, sigmas = [], []
    test_doy = _date_to_doy(test["date"])
    test_iter = zip(
        test["ensemble_mean"].values,
        test["ensemble_std"].values,
        test_doy,
        strict=False,
    )
    for i, (mu_e, sig_e, doy_i) in enumerate(test_iter):
        # ``predict_gbm`` takes feature_data as a dict of length-1 arrays.
        # Loop per row to keep the shape contract simple and match the
        # existing Stage 2 harness convention.
        per_row: dict[str, np.ndarray] | None = None
        if test_feature_data is not None:
            per_row = {k: v[i : i + 1] for k, v in test_feature_data.items()}
        mu, sigma = predict_gbm(
            float(mu_e), float(sig_e), int(doy_i), params, feature_data=per_row
        )
        mus.append(mu)
        sigmas.append(sigma)
    family = getattr(params, "distribution_family", "gaussian") or "gaussian"
    return np.array(mus), np.array(sigmas), family


def run_stage_5(
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    df: pd.DataFrame,
    non_gaussian_config=None,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Fit Stage 5 non-Gaussian EMOS and predict per-row.

    Calls ``fit_non_gaussian`` + ``predict_non_gaussian_as_forecast`` from
    ``kalshibot4.shared.calibration.v2.distributions``. The predict sibling
    returns a ``CalibratedForecast``; we extract ``.mu_cal`` / ``.sigma_cal``
    to match the harness's ``(mus, sigmas, family)`` contract.

    Stations outside ``NonGaussianConfig.stations`` (default: KDEN, KLAX)
    silently fall back to Gaussian seasonal EMOS inside ``fit_non_gaussian``;
    the returned params still flow through the same predict path.
    """
    from kalshibot4.shared.calibration.v2.distributions import (
        fit_non_gaussian,
        predict_non_gaussian_as_forecast,
    )

    train = df.iloc[train_idx]
    test = df.iloc[test_idx]
    station = df["station"].iloc[0] if "station" in df.columns else ""
    target = df["target"].iloc[0] if "target" in df.columns else ""

    try:
        params = fit_non_gaussian(
            ensemble_mean=train["ensemble_mean"].values,
            ensemble_std=train["ensemble_std"].values,
            doy=_date_to_doy(train["date"]),
            observations=train["obs"].values,
            station=station,
            target=target,
            config=non_gaussian_config,
        )
    except ValueError as exc:
        logger.warning("Stage 5 fit failed: {}; using identity params.", exc)
        from kalshibot4.shared.models import EMOSParamsV2
        params = EMOSParamsV2()

    mus, sigmas = [], []
    for mu_e, sig_e in zip(
        test["ensemble_mean"].values,
        test["ensemble_std"].values,
        strict=False,
    ):
        fc = predict_non_gaussian_as_forecast(float(mu_e), float(sig_e), params)
        mus.append(float(fc.mu_cal))
        sigmas.append(float(fc.sigma_cal))
    family = getattr(params, "distribution_family", "gaussian") or "gaussian"
    return np.array(mus), np.array(sigmas), family


def run_stage_n(
    stage: int,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    df: pd.DataFrame,
    gbm_config: GBMConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Dispatch to the correct stage runner.

    ``gbm_config`` is threaded through to ``run_stage_4`` only; other
    stages ignore it. Drivers supply the override via ``BacktestConfig``.
    """
    if stage == 1:
        return run_stage_1(train_idx, test_idx, df)
    if stage == 2:
        return run_stage_2(train_idx, test_idx, df)
    if stage == 4:
        return run_stage_4(train_idx, test_idx, df, gbm_config=gbm_config)
    if stage == 5:
        return run_stage_5(train_idx, test_idx, df)
    # Stage 3: fall back to Stage 2 in offline/fixture mode
    # (full Stage 3 requires live atmospheric covariates).
    logger.info("Stage {}: using Stage 2 as proxy in offline/fixture mode.", stage)
    return run_stage_2(train_idx, test_idx, df)


def run_backtest(config: BacktestConfig) -> None:
    """Execute the full backtest pipeline for one config."""
    if config.offline and config.fixture_path and config.fixture_path.exists():
        data = pd.read_parquet(config.fixture_path)
    else:
        logger.error(
            "No data source available. Use --offline with --fixture, or "
            "run backfill_obs.py + backfill_ensembles.py first."
        )
        return

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results = []

    stations = config.stations
    if "station" in data.columns:
        stations = [s for s in stations if s in data["station"].unique()]

    for station in stations:
        for target in ["max", "min"]:
            mask = (data["station"] == station) & (data["target"] == target)
            df = data[mask].sort_values("date").reset_index(drop=True)
            if df.empty:
                continue

            logger.info("Running stage {} for {}/{}", config.stage, station, target)

            dates_ord = _date_to_ordinal(df["date"])
            years = _date_to_year(df["date"])

            try:
                folds = make_folds(
                    dates=dates_ord,
                    years=years,
                    strategy=config.fold_strategy,
                    window_days=config.train_window_days,
                )
            except ValueError as exc:
                logger.warning("Fold generation failed for {}/{}: {}", station, target, exc)
                continue

            for fold_i, (train_idx, test_idx) in enumerate(folds):
                try:
                    mus, sigmas, family = run_stage_n(
                        config.stage,
                        train_idx,
                        test_idx,
                        df,
                        gbm_config=config.gbm_config,
                    )
                except Exception as exc:
                    logger.warning("Stage {} failed for fold {}: {}", config.stage, fold_i, exc)
                    continue

                obs = df.iloc[test_idx]["obs"].values
                crps_vals = crps_gaussian_batch(mus, sigmas, obs)

                for i, idx in enumerate(test_idx):
                    row = df.iloc[idx]
                    all_results.append({
                        "date": row["date"],
                        "station": station,
                        "target": target,
                        "fold_idx": fold_i,
                        "ensemble_mean": float(row["ensemble_mean"]),
                        "ensemble_std": float(row["ensemble_std"]),
                        "mu_cal": float(mus[i]) if i < len(mus) else float("nan"),
                        "sigma_cal": float(sigmas[i]) if i < len(sigmas) else float("nan"),
                        "obs": float(obs[i]) if i < len(obs) else float("nan"),
                        "crps": float(crps_vals[i]) if i < len(crps_vals) else float("nan"),
                        "distribution_family": family,
                    })

    if all_results:
        result_df = pd.DataFrame(all_results)
        out_path = output_dir / "predictions.parquet"
        result_df.to_parquet(out_path, index=False)
        logger.info("Saved {} predictions to {}", len(result_df), out_path)
    else:
        logger.warning("No predictions generated.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run KB4 backtest for a single stage.")
    parser.add_argument("--stage", type=int, default=1)
    parser.add_argument("--station", default=None)
    parser.add_argument("--fold-strategy", default="walk_forward")
    parser.add_argument("--start", default="2022-01-01")
    parser.add_argument("--end", default="2024-12-31")
    parser.add_argument("--output-dir", default="data/backtest/results/stage1")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--fixture", default=None)
    parser.add_argument(
        "--data-root",
        default=None,
        help=(
            "Root under which backfill outputs live (e.g. "
            "'data/backtest/full_2yr'). When set, the module-global "
            "MICROCLIMATE_ROOT is reassigned to '<data_root>/microclimate' "
            "so all stage runners pick up the 2yr tree. Defaults to None "
            "— legacy 'data/backtest/full_1yr/microclimate' layout."
        ),
    )
    args = parser.parse_args()

    if args.data_root is not None:
        # Reassign the module-global before any stage runner reads it.
        # This matches the pre-existing `root=None` fallback pattern in
        # ``load_microclimate_for_station`` — callers that pass an
        # explicit ``root=`` still win.
        global MICROCLIMATE_ROOT
        MICROCLIMATE_ROOT = Path(args.data_root) / "microclimate"
        logger.info("--data-root override: MICROCLIMATE_ROOT={}", MICROCLIMATE_ROOT)

    config = BacktestConfig(
        start_date=args.start,
        end_date=args.end,
        fold_strategy=args.fold_strategy,
        output_dir=Path(args.output_dir),
        stage=args.stage,
        offline=args.offline,
        fixture_path=Path(args.fixture) if args.fixture else None,
        data_root=Path(args.data_root) if args.data_root else None,
    )
    if args.station:
        config.stations = [s.strip().upper() for s in args.station.split(",")]

    run_backtest(config)


if __name__ == "__main__":
    main()
