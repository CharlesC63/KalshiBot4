"""Feature library for the KB4 alpha factory (Phase 1).

Defines a uniform `FeatureDef` wrapper around data access on `SignalInputs`.
Each feature's `extract(inputs) -> float | None` safely pulls a scalar; if
the underlying data isn't populated on this `SignalInputs` (e.g. a backtest
row lacks microstructure), it returns `None` — never crashes.

Design-doc categories (Phase 1):
  * forecast       — model means / spreads / ages
  * market         — orderbook-derived quoted prices & depth
  * microstructure — trade-tape derived signals
  * temporal       — calendar / clock features
  * observation    — METAR / real-time sensor data

Features whose upstream data is NOT yet available on `SignalInputs` are
INCLUDED with extractors that return `None` and an ``available=False``
flag. This keeps the enumeration surface stable across phases; the
candidate generator filters them out at write-time if their parquet
coverage is <10%.

Do NOT invent fields on SignalInputs. If the extractor can't find its
data, return None and leave a TODO comment.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from kalshibot4.shared.alpha.registry import SignalInputs

# ---------------------------------------------------------------------------
# FeatureDef
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FeatureDef:
    name: str
    category: str  # 'forecast' | 'market' | 'microstructure' | 'temporal' | 'observation'
    extract: Callable[[SignalInputs], float | None]
    description: str
    available: bool = True  # False ⇒ upstream data not yet plumbed; generator may skip
    tags: tuple[str, ...] = field(default_factory=tuple)


def _safe_float(x: Any) -> float | None:
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    # Reject NaN / inf explicitly.
    if v != v or v in (float("inf"), float("-inf")):
        return None
    return v


# ---------------------------------------------------------------------------
# Helpers used by several extractors
# ---------------------------------------------------------------------------


def _emos_mean(inputs: SignalInputs) -> float | None:
    cf = inputs.calibrated_forecast
    if cf is None:
        return None
    return _safe_float(getattr(cf, "mean", None))


def _emos_std(inputs: SignalInputs) -> float | None:
    cf = inputs.calibrated_forecast
    if cf is None:
        return None
    return _safe_float(getattr(cf, "std", None))


def _best_bid_cents(inputs: SignalInputs) -> float | None:
    ob = inputs.orderbook
    if ob is None:
        return None
    return _safe_float(getattr(ob, "best_bid", None))


def _best_ask_cents(inputs: SignalInputs) -> float | None:
    ob = inputs.orderbook
    if ob is None:
        return None
    return _safe_float(getattr(ob, "best_ask", None))


def _parse_forecast_ts(inputs: SignalInputs) -> datetime | None:
    ts = inputs.forecast_timestamp
    if ts is None:
        return None
    if isinstance(ts, datetime):
        return ts
    if isinstance(ts, str):
        try:
            # pandas/ISO8601 with optional 'Z'
            return datetime.fromisoformat(ts.replace("Z", "+00:00"))
        except ValueError:
            return None
    return None


# Rough UTC→local offsets (hours) per KB4 weather station. Only used for
# the `hour_local_city` feature — does NOT need to be DST-exact for alpha
# discovery (small consistent shifts wash out in IC).
_STATION_UTC_OFFSET: dict[str, int] = {
    "KNYC": -5, "KLGA": -5, "KJFK": -5, "KEWR": -5,
    "KBOS": -5, "KPHL": -5, "KBWI": -5, "KDCA": -5,
    "KATL": -5, "KMIA": -5,
    "KORD": -6, "KMDW": -6, "KDFW": -6, "KIAH": -6, "KAUS": -6,
    "KMSP": -6, "KMCI": -6,
    "KDEN": -7, "KSLC": -7, "KPHX": -7,
    "KLAX": -8, "KSFO": -8, "KSAN": -8, "KSEA": -8, "KPDX": -8, "KLAS": -8,
}


def _metar_temps(inputs: SignalInputs) -> list[float] | None:
    obs = inputs.metar_obs
    if not obs:
        return None
    out: list[float] = []
    for o in obs:
        t = None
        if isinstance(o, dict):
            t = o.get("temp_f") or o.get("temperature_f") or o.get("tmpf")
        else:
            t = getattr(o, "temp_f", None) or getattr(o, "temperature_f", None)
        v = _safe_float(t)
        if v is not None:
            out.append(v)
    return out if out else None


# ---------------------------------------------------------------------------
# Forecast features (8)
# ---------------------------------------------------------------------------


def _f_emos_mean(inputs: SignalInputs) -> float | None:
    return _emos_mean(inputs)


def _f_emos_std(inputs: SignalInputs) -> float | None:
    return _emos_std(inputs)


def _f_nbm_mean(inputs: SignalInputs) -> float | None:
    return _safe_float(inputs.nbm_forecast_mean)


def _f_gfs_mean(inputs: SignalInputs) -> float | None:
    return _safe_float(inputs.gfs_forecast_mean)


def _f_ecmwf_mean(inputs: SignalInputs) -> float | None:
    return _safe_float(inputs.ecmwf_forecast_mean)


def _f_model_spread_ensemble(inputs: SignalInputs) -> float | None:
    """max - min across the 4 model means (EMOS, NBM, GFS, ECMWF)."""
    vals = [
        _emos_mean(inputs),
        _safe_float(inputs.nbm_forecast_mean),
        _safe_float(inputs.gfs_forecast_mean),
        _safe_float(inputs.ecmwf_forecast_mean),
    ]
    vals = [v for v in vals if v is not None]
    if len(vals) < 2:
        return None
    return max(vals) - min(vals)


def _f_forecast_age_minutes(_inputs: SignalInputs) -> float | None:
    # TODO(phase2): SignalInputs has `forecast_timestamp` but no "now" reference.
    # Agent-side wall clock needed. Dataset lacks this, so leave None.
    return None


def _f_lead_time_days(inputs: SignalInputs) -> float | None:
    """Days from forecast_timestamp to market's settlement day.

    We parse the settle date out of `market_ticker` Kalshi format
    `...-YYMMMDD-...` (e.g. `KXHIGHNY-26APR18-T68`). Returns None if
    either side can't be derived.
    """
    ft = _parse_forecast_ts(inputs)
    if ft is None:
        return None
    tk = inputs.market_ticker or ""
    parts = tk.split("-")
    date_part: str | None = None
    for p in parts:
        if len(p) == 7 and p[:2].isdigit() and p[5:].isdigit() and p[2:5].isalpha():
            date_part = p
            break
    if date_part is None:
        return None
    try:
        settle = datetime.strptime(date_part, "%y%b%d")
    except ValueError:
        return None
    try:
        diff_s = (settle - ft.replace(tzinfo=None)).total_seconds()
    except Exception:
        return None
    return diff_s / 86400.0


# ---------------------------------------------------------------------------
# Market features (7)
# ---------------------------------------------------------------------------


def _f_yes_mid(inputs: SignalInputs) -> float | None:
    return _safe_float(inputs.market_price_yes)


def _f_no_mid(inputs: SignalInputs) -> float | None:
    ym = _safe_float(inputs.market_price_yes)
    if ym is None:
        return None
    return 1.0 - ym


def _f_spread_cents(inputs: SignalInputs) -> float | None:
    bb = _best_bid_cents(inputs)
    ba = _best_ask_cents(inputs)
    if bb is None or ba is None:
        return None
    return ba - bb


def _f_mid_prob(inputs: SignalInputs) -> float | None:
    # Same as yes_mid under current SignalInputs (market_price_yes IS the mid prob).
    # Kept as distinct feature so operator combinations can reference both —
    # useful once live adds a separate "last trade prob" etc.
    return _safe_float(inputs.market_price_yes)


def _f_depth_yes_cents(_inputs: SignalInputs) -> float | None:
    # TODO(phase2): orderbook mock only has best_bid/ask. Real Kalshi
    # orderbook carries full ladder — wire through when available.
    return None


def _f_depth_no_cents(_inputs: SignalInputs) -> float | None:
    # TODO(phase2): see _f_depth_yes_cents.
    return None


def _f_minutes_to_settle(inputs: SignalInputs) -> float | None:
    # A `_sim_hours_to_close` value is stashed in context by the IC
    # harness (`compute_alpha_ic.build_signal_inputs`). Live runs
    # similarly populate it in the decision pipeline.
    h = inputs.context.get("_sim_hours_to_close")
    v = _safe_float(h)
    if v is None:
        return None
    return v * 60.0


# ---------------------------------------------------------------------------
# Microstructure features (5) — NOT populated in backtest parquet
# ---------------------------------------------------------------------------


def _f_last_trade_side(_inputs: SignalInputs) -> float | None:
    # TODO(phase2): trade-tape not in SignalInputs. Needs new field.
    return None


def _f_trades_per_min(_inputs: SignalInputs) -> float | None:
    # TODO(phase2): as above.
    return None


def _f_volume_imbalance_1m(_inputs: SignalInputs) -> float | None:
    # TODO(phase2): as above.
    return None


def _f_bid_changes_1m(_inputs: SignalInputs) -> float | None:
    # TODO(phase2): orderbook only snapshot; need change-counter stream.
    return None


def _f_ask_changes_1m(_inputs: SignalInputs) -> float | None:
    # TODO(phase2): as above.
    return None


# ---------------------------------------------------------------------------
# Temporal features (4)
# ---------------------------------------------------------------------------


def _f_hour_utc(inputs: SignalInputs) -> float | None:
    dt = _parse_forecast_ts(inputs)
    if dt is None:
        return None
    return float(dt.hour)


def _f_hour_local_city(inputs: SignalInputs) -> float | None:
    dt = _parse_forecast_ts(inputs)
    if dt is None:
        return None
    off = _STATION_UTC_OFFSET.get(inputs.station)
    if off is None:
        return None
    return float((dt.hour + off) % 24)


def _f_day_of_week(inputs: SignalInputs) -> float | None:
    dt = _parse_forecast_ts(inputs)
    if dt is None:
        return None
    return float(dt.weekday())  # 0=Mon


def _f_days_since_settle_hit(_inputs: SignalInputs) -> float | None:
    # TODO(phase2): requires per-market historical settlement outcomes —
    # lives in Redis / audit parquet, not SignalInputs.
    return None


# ---------------------------------------------------------------------------
# Observation features (4)
# ---------------------------------------------------------------------------


def _f_metar_temp(inputs: SignalInputs) -> float | None:
    temps = _metar_temps(inputs)
    if not temps:
        return None
    return temps[0]  # latest obs


def _f_metar_temp_trend_3h(inputs: SignalInputs) -> float | None:
    """Latest minus oldest across first 3 obs (matching observation signal)."""
    temps = _metar_temps(inputs)
    if not temps or len(temps) < 2:
        return None
    window = temps[: min(3, len(temps))]
    return window[0] - window[-1]


def _f_metar_temp_residual_vs_forecast(inputs: SignalInputs) -> float | None:
    temps = _metar_temps(inputs)
    fm = _emos_mean(inputs)
    if not temps or fm is None:
        return None
    return temps[0] - fm


def _f_metar_fresh_seconds(_inputs: SignalInputs) -> float | None:
    # TODO(phase2): metar_obs list doesn't carry per-obs timestamps on
    # SignalInputs shape used by IC harness (temps only). Add when agent
    # plumbs obs dicts with `.timestamp`.
    return None


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


FEATURES: list[FeatureDef] = [
    # forecast (8)
    FeatureDef("emos_mean", "forecast", _f_emos_mean,
               "Calibrated EMOS forecast mean (°F)."),
    FeatureDef("emos_std", "forecast", _f_emos_std,
               "Calibrated EMOS forecast std (°F)."),
    FeatureDef("nbm_mean", "forecast", _f_nbm_mean,
               "NBM model forecast mean (°F)."),
    FeatureDef("gfs_mean", "forecast", _f_gfs_mean,
               "GFS model forecast mean (°F)."),
    FeatureDef("ecmwf_mean", "forecast", _f_ecmwf_mean,
               "ECMWF model forecast mean (°F)."),
    FeatureDef("model_spread_ensemble", "forecast", _f_model_spread_ensemble,
               "max - min of {EMOS, NBM, GFS, ECMWF} means (°F); disagreement proxy."),
    FeatureDef("forecast_age_minutes", "forecast", _f_forecast_age_minutes,
               "Minutes since forecast_timestamp. Phase 2.", available=False),
    FeatureDef("lead_time_days", "forecast", _f_lead_time_days,
               "Days between forecast_timestamp and market settle date (parsed from ticker)."),
    # market (7)
    FeatureDef("yes_mid", "market", _f_yes_mid,
               "Mid-market probability for YES side."),
    FeatureDef("no_mid", "market", _f_no_mid,
               "1 - yes_mid."),
    FeatureDef("spread_cents", "market", _f_spread_cents,
               "best_ask - best_bid in cents."),
    FeatureDef("mid_prob", "market", _f_mid_prob,
               "Market mid as probability — currently mirrors yes_mid."),
    FeatureDef("depth_yes_cents", "market", _f_depth_yes_cents,
               "Aggregate size on YES side. Phase 2.", available=False),
    FeatureDef("depth_no_cents", "market", _f_depth_no_cents,
               "Aggregate size on NO side. Phase 2.", available=False),
    FeatureDef("minutes_to_settle", "market", _f_minutes_to_settle,
               "Minutes until market settles (derived from context['_sim_hours_to_close'])."),
    # microstructure (5) — all Phase 2
    FeatureDef("last_trade_side", "microstructure", _f_last_trade_side,
               "+1/-1/0 for buyer/seller-initiated last trade. Phase 2.", available=False),
    FeatureDef("trades_per_min", "microstructure", _f_trades_per_min,
               "Rolling 1-minute trade count. Phase 2.", available=False),
    FeatureDef("volume_imbalance_1m", "microstructure", _f_volume_imbalance_1m,
               "(buy_vol - sell_vol) / total over last minute. Phase 2.", available=False),
    FeatureDef("bid_changes_1m", "microstructure", _f_bid_changes_1m,
               "Count of best-bid changes in last minute. Phase 2.", available=False),
    FeatureDef("ask_changes_1m", "microstructure", _f_ask_changes_1m,
               "Count of best-ask changes in last minute. Phase 2.", available=False),
    # temporal (4)
    FeatureDef("hour_utc", "temporal", _f_hour_utc,
               "Hour of day in UTC (0-23), from forecast_timestamp."),
    FeatureDef("hour_local_city", "temporal", _f_hour_local_city,
               "Hour of day in station's local timezone (approx, DST not applied)."),
    FeatureDef("day_of_week", "temporal", _f_day_of_week,
               "Weekday 0-6 (Monday=0)."),
    FeatureDef("days_since_settle_hit", "temporal", _f_days_since_settle_hit,
               "Days since last YES outcome on this ticker. Phase 2.", available=False),
    # observation (4)
    FeatureDef("metar_temp", "observation", _f_metar_temp,
               "Latest METAR temperature (°F)."),
    FeatureDef("metar_temp_trend_3h", "observation", _f_metar_temp_trend_3h,
               "Latest - 3h-old METAR temperature (°F)."),
    FeatureDef("metar_temp_residual_vs_forecast", "observation",
               _f_metar_temp_residual_vs_forecast,
               "Latest METAR temp minus calibrated forecast mean (°F)."),
    FeatureDef("metar_fresh_seconds", "observation", _f_metar_fresh_seconds,
               "Seconds since latest METAR obs. Phase 2.", available=False),
]


def get_feature(name: str) -> FeatureDef:
    for f in FEATURES:
        if f.name == name:
            return f
    raise KeyError(f"Feature not registered: {name}")
