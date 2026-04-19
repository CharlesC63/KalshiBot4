"""Tests for the ``--provider historical-forecast`` path of
``scripts.backtest.backfill_ensembles``.

All tests run offline; the network is never touched. HTTP I/O is
exercised only through a fake session whose ``get`` method records the
URL + params and returns a canned JSON payload.

Rationale and tradeoff
----------------------
The Open-Meteo **Ensemble API** serves only the most-recent ~6 months
of issue dates; older windows return HTTP 400. The Historical Forecast
API (``customer-historical-forecast-api.open-meteo.com/v1/forecast``)
covers years of initialized forecasts but returns a single
deterministic series per model (no ``_memberNN`` columns). These tests
pin the resulting contract:

* Single-model historical-forecast -> ``ensemble_std = NaN`` (spread
  unknown) rather than ``0.0``.
* Multi-model historical-forecast -> each model is one pseudo-member
  and std is the real sample std across models.

See GitHub issue #30.
"""

from __future__ import annotations

import math
import pathlib
import sys
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import pandas as pd
import pytest

_REPO = pathlib.Path(__file__).parent.parent.parent
sys.path.insert(0, str(_REPO))

from scripts.backtest.backfill_ensembles import (  # noqa: E402
    DEFAULT_MODEL,
    PROVIDER_ENSEMBLE,
    PROVIDER_HISTORICAL_FORECAST,
    backfill_ensembles,
    build_parser,
    extract_member_frame,
    fetch_station_members,
    reduce_members_to_daily,
)

# ---------------------------------------------------------------------------
# Fixtures / fakes
# ---------------------------------------------------------------------------


def _hist_payload(
    station_tz_offset_s: int = -14400,
    start_day: str = "2024-08-01",
) -> dict[str, Any]:
    """Minimal Historical Forecast API payload (no ``_memberNN`` columns)."""
    # 48 hourly points across two UTC days, single deterministic series.
    times = pd.date_range(f"{start_day}T00:00:00", periods=48, freq="h")
    temps = [60.0 + i * 0.1 for i in range(48)]
    return {
        "latitude": 40.78,
        "longitude": -73.97,
        "timezone": "America/New_York",
        "utc_offset_seconds": station_tz_offset_s,
        "hourly": {
            "time": [t.strftime("%Y-%m-%dT%H:%M") for t in times],
            "temperature_2m": temps,
        },
    }


class FakeResponse:
    def __init__(self, payload: dict[str, Any], status_code: int = 200):
        self._payload = payload
        self.status_code = status_code
        self.text = ""

    def json(self) -> dict[str, Any]:
        return self._payload


class FakeSession:
    """Captures ``get`` calls and returns canned payloads."""

    def __init__(self, payload: dict[str, Any] | list[dict[str, Any]]):
        self.payload = payload
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def get(self, url: str, params: dict[str, Any], timeout: int = 0) -> FakeResponse:
        self.calls.append((url, dict(params)))
        # If a list of payloads was supplied, peel them off one per call.
        if isinstance(self.payload, list):
            idx = min(len(self.calls) - 1, len(self.payload) - 1)
            return FakeResponse(self.payload[idx])
        return FakeResponse(self.payload)


# ---------------------------------------------------------------------------
# 1. Argparse default
# ---------------------------------------------------------------------------


def test_provider_flag_defaults_to_ensemble():
    parser = build_parser()
    args = parser.parse_args([])
    assert args.provider == PROVIDER_ENSEMBLE
    # And the choice list admits historical-forecast.
    args2 = parser.parse_args(["--provider", "historical-forecast"])
    assert args2.provider == PROVIDER_HISTORICAL_FORECAST


# ---------------------------------------------------------------------------
# 2. URL selection
# ---------------------------------------------------------------------------


def test_historical_forecast_url_selection(monkeypatch: pytest.MonkeyPatch):
    """With an API key set, the historical-forecast provider must resolve
    to ``customer-historical-forecast-api.open-meteo.com/v1/forecast``
    (the Pro host). With no key, the free historical-forecast host.
    """
    monkeypatch.setenv("OPEN_METEO_API_KEY", "test")
    session = FakeSession(_hist_payload())
    frame = fetch_station_members(
        station="KNYC",
        start="2024-08-01",
        end="2024-08-02",
        models=[DEFAULT_MODEL],
        api_key="test",
        session=session,  # type: ignore[arg-type]
        provider=PROVIDER_HISTORICAL_FORECAST,
    )
    assert not frame.empty
    assert len(session.calls) == 1
    url, _params = session.calls[0]
    host = urlparse(url).netloc
    assert host == "customer-historical-forecast-api.open-meteo.com"
    assert urlparse(url).path == "/v1/forecast"


def test_historical_forecast_free_host_when_no_api_key(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv("OPEN_METEO_API_KEY", raising=False)
    session = FakeSession(_hist_payload())
    _ = fetch_station_members(
        station="KNYC",
        start="2024-08-01",
        end="2024-08-02",
        models=[DEFAULT_MODEL],
        api_key=None,
        session=session,  # type: ignore[arg-type]
        provider=PROVIDER_HISTORICAL_FORECAST,
    )
    url, params = session.calls[0]
    assert urlparse(url).netloc == "historical-forecast-api.open-meteo.com"
    assert "apikey" not in params


# ---------------------------------------------------------------------------
# 3. Request params
# ---------------------------------------------------------------------------


def test_historical_forecast_request_params_match_api(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv("OPEN_METEO_API_KEY", raising=False)
    session = FakeSession(_hist_payload())
    _ = fetch_station_members(
        station="KNYC",
        start="2024-08-01",
        end="2024-08-02",
        models=[DEFAULT_MODEL],
        api_key=None,
        session=session,  # type: ignore[arg-type]
        provider=PROVIDER_HISTORICAL_FORECAST,
    )
    url, params = session.calls[0]
    assert params["models"] == "gfs_seamless"
    assert params["hourly"] == "temperature_2m"
    assert params["temperature_unit"] == "fahrenheit"
    assert params["timezone"] == "auto"
    assert params["start_date"] == "2024-08-01"
    assert params["end_date"] == "2024-08-02"
    # Ensure the request is form-encodable by ``requests`` cleanly.
    import requests  # type: ignore[import-untyped]

    prep = requests.Request("GET", url, params=params).prepare()
    q = parse_qs(urlparse(prep.url).query)
    assert q["models"] == ["gfs_seamless"]


# ---------------------------------------------------------------------------
# 4. Single-member reduction -> NaN std
# ---------------------------------------------------------------------------


def test_historical_forecast_single_member_reduction():
    """Given a single-series historical-forecast payload, the reducer
    must emit ``ensemble_std = NaN`` when called with
    ``single_member_std=nan`` (the code path selected by
    ``--provider historical-forecast``).
    """
    payload = _hist_payload()
    frame = extract_member_frame(payload)
    assert list(frame.columns) == ["temperature_2m"]
    out = reduce_members_to_daily(
        {"KNYC": frame}, single_member_std=float("nan")
    )
    # We have 2 days x 2 targets = up to 4 rows (subject to resample).
    assert not out.empty
    assert set(out.columns) == {
        "station",
        "date",
        "target",
        "ensemble_mean",
        "ensemble_std",
    }
    # Every row must have NaN std (single member).
    for std in out["ensemble_std"]:
        assert math.isnan(std), f"expected NaN std, got {std!r}"
    # And the mean must be populated (finite).
    for mean in out["ensemble_mean"]:
        assert math.isfinite(mean), f"expected finite mean, got {mean!r}"
    # Both targets present.
    assert set(out["target"].unique()) == {"max", "min"}


def test_historical_forecast_multi_model_real_std():
    """With \u22652 models each treated as one pseudo-member, the std is a
    real sample standard deviation (not NaN).
    """
    # Build a members-by-station frame with 3 "model" columns (one
    # constant per model), simulating the multi-model historical-forecast
    # path after column renaming.
    idx = pd.date_range("2024-08-01", periods=24, freq="h")
    frame = pd.DataFrame(
        {
            "gfs_seamless__temperature_2m": [70.0] * 24,
            "ecmwf_ifs025__temperature_2m": [72.0] * 24,
            "icon_seamless__temperature_2m": [71.0] * 24,
        },
        index=idx,
    )
    out = reduce_members_to_daily(
        {"KNYC": frame}, single_member_std=float("nan")
    )
    assert not out.empty
    # With 3 pseudo-members, std must be finite and non-NaN.
    for std in out["ensemble_std"]:
        assert math.isfinite(std) and std > 0.0


# ---------------------------------------------------------------------------
# 5. End-to-end: writes parquet with expected schema
# ---------------------------------------------------------------------------


def test_historical_forecast_writes_partitioned_or_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv("OPEN_METEO_API_KEY", raising=False)
    session = FakeSession(_hist_payload())

    # Patch the session factory used inside backfill_ensembles.
    import scripts.backtest.backfill_ensembles as mod

    monkeypatch.setattr(mod.requests, "Session", lambda: session)
    # Neutralize the inter-request delay.
    monkeypatch.setattr(mod.time, "sleep", lambda *_a, **_k: None)

    output = tmp_path / "ens_hist.parquet"
    result = backfill_ensembles(
        stations=["KNYC"],
        start="2024-08-01",
        end="2024-08-02",
        output=output,
        models=[DEFAULT_MODEL],
        offline=False,
        fixture=None,
        api_key=None,
        use_checkpoint=False,
        provider=PROVIDER_HISTORICAL_FORECAST,
    )
    assert output.exists(), "parquet file should be written"
    loaded = pd.read_parquet(output)
    expected_cols = {
        "station",
        "date",
        "target",
        "ensemble_mean",
        "ensemble_std",
    }
    assert set(loaded.columns) == expected_cols
    assert set(result.columns) == expected_cols
    # Single-model historical-forecast -> all std rows NaN.
    assert loaded["ensemble_std"].isna().all()
    # And we actually hit the historical-forecast host.
    url, _ = session.calls[0]
    assert urlparse(url).netloc == "historical-forecast-api.open-meteo.com"


# ---------------------------------------------------------------------------
# 6. Missing API key is a warning, not an error
# ---------------------------------------------------------------------------


def test_historical_forecast_missing_api_key_logs_warning_not_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    """The historical-forecast free tier does not require an API key.
    Running without ``OPEN_METEO_API_KEY`` must succeed (no exception,
    parquet written); at most a warning may be emitted.
    """
    monkeypatch.delenv("OPEN_METEO_API_KEY", raising=False)
    session = FakeSession(_hist_payload())

    import scripts.backtest.backfill_ensembles as mod

    monkeypatch.setattr(mod.requests, "Session", lambda: session)
    monkeypatch.setattr(mod.time, "sleep", lambda *_a, **_k: None)

    output = tmp_path / "ens_hist.parquet"
    # Must not raise.
    result = backfill_ensembles(
        stations=["KNYC"],
        start="2024-08-01",
        end="2024-08-02",
        output=output,
        models=[DEFAULT_MODEL],
        offline=False,
        fixture=None,
        api_key=None,
        use_checkpoint=False,
        provider=PROVIDER_HISTORICAL_FORECAST,
    )
    assert output.exists()
    assert not result.empty
    # No ERROR-level records for a successful free-tier run.
    error_records = [r for r in caplog.records if r.levelname == "ERROR"]
    assert error_records == [], (
        f"expected no ERROR logs, got {[r.getMessage() for r in error_records]}"
    )
