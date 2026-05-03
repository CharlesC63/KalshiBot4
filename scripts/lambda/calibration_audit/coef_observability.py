"""FIX-EMOS-7: per-station EMOS coefficient observability.

Self-contained helper module that the ``kb4-calibration-audit`` nightly
Lambda calls once per run (after the legacy Brier/ECE audit and after
FIX-EMOS-4's freshness emit). Pulls every v2 EMOS coefficient JSON from
``s3://{S3_BUCKET}/emos_params_v2/{station}/{target}.json`` and emits to
the existing CloudWatch namespace ``KB4/Calibration``:

* ``StationCoefBoundPegged`` (Station, Target, Bound) — 1 if any
  bounded coefficient is within :data:`EMOS_PEG_TOL` of its bound,
  else 0. The ``Bound`` dimension distinguishes which one (e.g.
  ``cos_doy_lower``, ``var_slope_upper``).
* ``StationCRPSHoldout`` (Station, Target) — the ``crps_holdout`` field
  persisted by the v2 refit Lambda once FIX-EMOS-3 ships. Only emitted
  when present.
* ``StationCoefAge`` (Station, Target) — hours since ``last_refit`` (or
  ``fitted_date`` fallback).
* ``StationCoefBoundPeggedAny`` (no dimensions) — alarm-friendly rollup,
  ``1`` iff any (station, target, bound) is pegged this run. CloudWatch
  metric alarms reject ``SEARCH()`` expressions, so we publish an
  aggregated metric the alarm can watch directly.

These metrics are *additive* and intentionally distinct from the
freshness metrics owned by FIX-EMOS-4 (``TrainingSampleAge``,
``StationTrainingN``). Do not duplicate those names from this module.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import os
from typing import Any, Iterable

import boto3
from botocore.exceptions import ClientError

LOG = logging.getLogger(__name__)

# --- Config -----------------------------------------------------------------

REGION = os.environ.get("AWS_REGION", "us-east-1")
S3_BUCKET = os.environ.get("S3_BUCKET", "kalshibot4-staging")
METRIC_NAMESPACE = os.environ.get("METRIC_NAMESPACE", "KB4/Calibration")

EMOS_PARAMS_V2_PREFIX = os.environ.get("EMOS_PARAMS_V2_PREFIX", "emos_params_v2")
EMOS_STATIONS = [
    s.strip()
    for s in os.environ.get(
        "EMOS_STATIONS",
        "KATL,KBOS,KDCA,KDEN,KDFW,KHOU,KLAS,KLAX,KMDW,KMIA,KMSP,KNYC,KPHX,KSEA,KSFO",
    ).split(",")
    if s.strip()
]
EMOS_TARGETS = [
    t.strip()
    for t in os.environ.get("EMOS_TARGETS", "max,min").split(",")
    if t.strip()
]
# Peg tolerance — absolute distance from a bound below which a coefficient
# is treated as pegged. Matches the FIX-EMOS-7 spec (1e-3).
EMOS_PEG_TOL = float(os.environ.get("EMOS_PEG_TOL", "1e-3"))

# v2 schema bounds. Must mirror ``SeasonalEMOSConfig`` defaults in
# ``kalshibot4.shared.calibration.v2.seasonal``. Keep keys in sync if the
# defaults change. The ``var_intercept`` lower bound uses the runtime
# variance floor (~1e-6).
_EMOS_EPSILON = 1e-6
EMOS_V2_BOUNDS: dict[str, tuple[float, float]] = {
    "intercept":     (-30.0, 30.0),
    "mu_slope":      (0.1, 2.0),
    "sin_doy":       (-15.0, 15.0),
    "cos_doy":       (-15.0, 15.0),
    "sin_doy2":      (-10.0, 10.0),
    "cos_doy2":      (-10.0, 10.0),
    "var_intercept": (_EMOS_EPSILON, 200.0),
    "var_slope":     (0.0, 20.0),
    "var_sin_doy":   (-50.0, 50.0),
    "var_cos_doy":   (-50.0, 50.0),
}
# Legacy v1 schema bounds (a, b, c, d) — retained so a v1 leftover still
# emits a sensible peg signal during transition.
EMOS_V1_BOUNDS: dict[str, tuple[float, float]] = {
    "a": (-20.0, 20.0),
    "b": (0.5, 1.5),
    "c": (_EMOS_EPSILON, 100.0),
    "d": (0.1, 10.0),
}

# Lazy clients so the module is import-safe in tests that monkey-patch boto3.
_s3 = None
_cw = None


def _s3_client():
    global _s3
    if _s3 is None:
        _s3 = boto3.client("s3", region_name=REGION)
    return _s3


def _cw_client():
    global _cw
    if _cw is None:
        _cw = boto3.client("cloudwatch", region_name=REGION)
    return _cw


# --- Helpers ----------------------------------------------------------------


def _load_coef(station: str, target: str) -> dict[str, Any] | None:
    """Return parsed coef JSON for ``(station, target)`` or ``None``.

    Best-effort: a single missing/corrupt object never aborts the audit.
    """
    key = f"{EMOS_PARAMS_V2_PREFIX}/{station}/{target}.json"
    try:
        obj = _s3_client().get_object(Bucket=S3_BUCKET, Key=key)
        return json.loads(obj["Body"].read())
    except ClientError as e:
        LOG.warning(
            "emos coef missing s3://%s/%s: %s",
            S3_BUCKET, key, e.response.get("Error", {}).get("Code"),
        )
        return None
    except Exception as e:  # noqa: BLE001 -- audit must not abort
        LOG.warning("emos coef parse failure %s/%s: %s", station, target, e)
        return None


def _bounds_for(coef_doc: dict[str, Any]) -> tuple[dict[str, tuple[float, float]], dict[str, Any]]:
    """Return ``(bounds_map, coefficients_dict)`` for a coef document."""
    schema = str(coef_doc.get("schema_version", "1"))
    if schema == "2":
        return EMOS_V2_BOUNDS, coef_doc.get("coefficients", {}) or {}
    # v1 stored coefficients flat on the document.
    return EMOS_V1_BOUNDS, coef_doc


def _peg_records(coef_doc: dict[str, Any]) -> Iterable[tuple[str, str, float, float, int]]:
    """Yield ``(coef_name, side, bound_value, value, pegged)`` per coef.

    ``pegged`` is ``1`` when ``|value - bound| < EMOS_PEG_TOL``, else ``0``.
    Both lower and upper sides are always emitted so the ``Bound``
    dimension covers every distinct ``(coef, side)`` combination.
    """
    bounds_map, coefs = _bounds_for(coef_doc)
    for name, (lo, hi) in bounds_map.items():
        if name not in coefs:
            continue
        try:
            v = float(coefs[name])
        except (TypeError, ValueError):
            continue
        yield name, "lower", lo, v, 1 if abs(v - lo) < EMOS_PEG_TOL else 0
        yield name, "upper", hi, v, 1 if abs(v - hi) < EMOS_PEG_TOL else 0


def _coef_age_hours(coef_doc: dict[str, Any], now: dt.datetime) -> float | None:
    """Hours since ``last_refit`` / ``fitted_date``, or ``None`` if absent.

    Tries ``last_refit`` first (FIX-EMOS-7 spec wording) and falls back
    to ``fitted_date`` (the field actually persisted by the v2 refit
    Lambda). Either an ISO timestamp or a YYYY-MM-DD date string is
    accepted; bare dates are treated as UTC midnight.
    """
    raw = coef_doc.get("last_refit") or coef_doc.get("fitted_date")
    if not raw:
        return None
    try:
        if "T" in str(raw):
            t = dt.datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        else:
            t = dt.datetime.fromisoformat(str(raw)).replace(tzinfo=dt.timezone.utc)
        if t.tzinfo is None:
            t = t.replace(tzinfo=dt.timezone.utc)
        return max(0.0, (now - t).total_seconds() / 3600.0)
    except Exception:
        return None


# --- Entry point ------------------------------------------------------------


def emit_coef_observability(now: dt.datetime | None = None) -> dict[str, Any]:
    """Pull all v2 coef JSONs and emit per-(station, target) coef metrics.

    Returns a snapshot dict with the structure::

        {
            "emitted_at": ISO timestamp,
            "namespace": "KB4/Calibration",
            "stations": {station: {target: {"pegs": [...], "crps_holdout": ...,
                                            "coef_age_hours": ...}}},
            "peg_count": int,
            "any_peg": 0 | 1,
            "missing": ["KATL/max", ...],
        }

    Used by the Lambda handler for observability; the durable signal is
    the published CloudWatch metrics.
    """
    ts = now or dt.datetime.now(dt.timezone.utc)
    payload: list[dict[str, Any]] = []
    any_peg = 0
    snapshot: dict[str, Any] = {
        "emitted_at": ts.isoformat(),
        "namespace": METRIC_NAMESPACE,
        "stations": {},
        "peg_count": 0,
        "missing": [],
    }
    for station in EMOS_STATIONS:
        snapshot["stations"][station] = {}
        for target in EMOS_TARGETS:
            coef = _load_coef(station, target)
            if coef is None:
                snapshot["missing"].append(f"{station}/{target}")
                continue
            entry: dict[str, Any] = {"pegs": [], "crps_holdout": None, "coef_age_hours": None}

            # 1) Bound-peg metric: one datum per (coef, side).
            for name, side, bound, value, pegged in _peg_records(coef):
                bound_label = f"{name}_{side}"
                payload.append({
                    "MetricName": "StationCoefBoundPegged",
                    "Timestamp": ts,
                    "Value": float(pegged),
                    "Unit": "None",
                    "Dimensions": [
                        {"Name": "Station", "Value": station},
                        {"Name": "Target", "Value": target},
                        {"Name": "Bound", "Value": bound_label},
                    ],
                })
                if pegged:
                    entry["pegs"].append({
                        "coef": name, "side": side, "bound": bound, "value": value,
                    })
                    snapshot["peg_count"] += 1
                    any_peg = 1

            # 2) StationCRPSHoldout — emit only when present (FIX-EMOS-3).
            crps_h = coef.get("crps_holdout")
            if crps_h is not None:
                try:
                    crps_v = float(crps_h)
                    payload.append({
                        "MetricName": "StationCRPSHoldout",
                        "Timestamp": ts,
                        "Value": crps_v,
                        "Unit": "None",
                        "Dimensions": [
                            {"Name": "Station", "Value": station},
                            {"Name": "Target", "Value": target},
                        ],
                    })
                    entry["crps_holdout"] = crps_v
                except (TypeError, ValueError):
                    pass

            # 3) StationCoefAge — hours since last_refit / fitted_date.
            age_h = _coef_age_hours(coef, ts)
            if age_h is not None:
                payload.append({
                    "MetricName": "StationCoefAge",
                    "Timestamp": ts,
                    "Value": float(age_h),
                    "Unit": "None",
                    "Dimensions": [
                        {"Name": "Station", "Value": station},
                        {"Name": "Target", "Value": target},
                    ],
                })
                entry["coef_age_hours"] = age_h

            snapshot["stations"][station][target] = entry

    # Alarm-friendly rollup so a plain (non-search) CloudWatch alarm can
    # fire on "any peg anywhere" across consecutive nightly evaluations.
    payload.append({
        "MetricName": "StationCoefBoundPeggedAny",
        "Timestamp": ts,
        "Value": float(any_peg),
        "Unit": "None",
    })
    snapshot["any_peg"] = any_peg

    # CloudWatch PutMetricData accepts up to 1000 datapoints / 1 MB per
    # call. 30 station-targets × ~21 datapoints ≈ 630 — chunk to be safe.
    cw = _cw_client()
    for i in range(0, len(payload), 20):
        try:
            cw.put_metric_data(
                Namespace=METRIC_NAMESPACE, MetricData=payload[i:i + 20]
            )
        except Exception as e:  # noqa: BLE001 -- never block the rest of the audit
            LOG.warning("FIX-EMOS-7 put_metric_data chunk %d failed: %s", i, e)

    LOG.info(
        "FIX-EMOS-7 emitted %d datapoints; peg_count=%d any_peg=%d missing=%d",
        len(payload), snapshot["peg_count"], any_peg, len(snapshot["missing"]),
    )
    return snapshot


__all__ = [
    "EMOS_PARAMS_V2_PREFIX",
    "EMOS_PEG_TOL",
    "EMOS_STATIONS",
    "EMOS_TARGETS",
    "EMOS_V1_BOUNDS",
    "EMOS_V2_BOUNDS",
    "emit_coef_observability",
]
