"""Tests for ``scripts.backtest.backfill_ensembles``.

All tests run offline; the network is never touched. The one path that
exercises ``requests.Session.get`` uses a fake session injected into
``fetch_with_retry`` so no real HTTP happens.
"""

from __future__ import annotations

import json
import pathlib
import sys
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
import pytest

_REPO = pathlib.Path(__file__).parent.parent.parent
sys.path.insert(0, str(_REPO))

from scripts.backtest.backfill_ensembles import (  # noqa: E402
    DEFAULT_MODEL,
    OPEN_METEO_ENSEMBLE_URL,
    STATION_COORDS,
    backfill_ensembles,
    build_parser,
    build_request_params,
    checkpoint_exists,
    extract_member_frame,
    fetch_station_members,
    fetch_with_retry,
    reduce_members_to_daily,
    write_checkpoint,
)

FIXTURE = _REPO / "tests" / "backtest" / "fixtures" / "ensembles" / "tiny_response.json"


# ---------------------------------------------------------------------------
# URL / params construction
# ---------------------------------------------------------------------------


class TestRequestParams:
    def test_contains_valid_model_not_ensemble_mean(self):
        p = build_request_params(40.0, -73.0, "2024-08-01", "2024-08-02", "gfs_seamless")
        assert p["models"] == "gfs_seamless"
        assert p["models"] != "ensemble_mean"

    def test_temperature_unit_fahrenheit(self):
        p = build_request_params(40.0, -73.0, "2024-08-01", "2024-08-02", "gfs_seamless")
        assert p["temperature_unit"] == "fahrenheit"

    def test_hourly_variable(self):
        p = build_request_params(40.0, -73.0, "2024-08-01", "2024-08-02", "gfs_seamless")
        assert p["hourly"] == "temperature_2m"

    def test_apikey_only_when_provided(self):
        p_no = build_request_params(40.0, -73.0, "2024-08-01", "2024-08-02", "gfs_seamless")
        assert "apikey" not in p_no
        p_yes = build_request_params(
            40.0, -73.0, "2024-08-01", "2024-08-02", "gfs_seamless", api_key="secret"
        )
        assert p_yes["apikey"] == "secret"

    def test_url_construction_via_requests_prep(self):
        """The final URL built by ``requests`` must contain the expected
        query params and must NOT contain ``models=ensemble_mean``."""
        import requests  # type: ignore[import-untyped]

        p = build_request_params(
            40.78, -73.97, "2024-08-01", "2024-08-02", DEFAULT_MODEL
        )
        req = requests.Request("GET", OPEN_METEO_ENSEMBLE_URL, params=p).prepare()
        assert req.url is not None
        q = parse_qs(urlparse(req.url).query)
        assert q["models"] == ["gfs_seamless"]
        assert q["temperature_unit"] == ["fahrenheit"]
        assert q["hourly"] == ["temperature_2m"]
        assert "ensemble_mean" not in (req.url or "")


# ---------------------------------------------------------------------------
# Member-frame extraction + reduction
# ---------------------------------------------------------------------------


class TestExtractMemberFrame:
    def test_empty_when_no_hourly(self):
        assert extract_member_frame({}).empty
        assert extract_member_frame({"hourly": {}}).empty

    def test_includes_control_and_members(self):
        payload = json.loads(FIXTURE.read_text())["KNYC"]
        df = extract_member_frame(payload)
        # control temperature_2m + 2 members
        assert set(df.columns) == {
            "temperature_2m",
            "temperature_2m_member01",
            "temperature_2m_member02",
        }
        assert len(df) == 8


class TestMemberReduction:
    def test_member_reduction_mean_and_std(self):
        """Hand-built 5-member frame: verify mean/std to 1e-6 rtol."""
        # 1 day, 2 hours, 5 members
        idx = pd.to_datetime(["2024-08-01T00:00", "2024-08-01T12:00"])
        data = {
            "m1": [70.0, 80.0],
            "m2": [71.0, 82.0],
            "m3": [69.0, 78.0],
            "m4": [72.0, 85.0],
            "m5": [68.0, 75.0],
        }
        frame = pd.DataFrame(data, index=idx)
        frame.index.name = "valid_time"
        out = reduce_members_to_daily({"KNYC": frame})
        # One day, two targets => 2 rows.
        assert len(out) == 2
        row_max = out[out["target"] == "max"].iloc[0]
        row_min = out[out["target"] == "min"].iloc[0]
        # Per-member daily max: [80, 82, 78, 85, 75]
        expected_max_mean = float(np.mean([80, 82, 78, 85, 75]))
        expected_max_std = float(np.std([80, 82, 78, 85, 75], ddof=1))
        # Per-member daily min: [70, 71, 69, 72, 68]
        expected_min_mean = float(np.mean([70, 71, 69, 72, 68]))
        expected_min_std = float(np.std([70, 71, 69, 72, 68], ddof=1))
        assert row_max["ensemble_mean"] == pytest.approx(expected_max_mean, rel=1e-6)
        assert row_max["ensemble_std"] == pytest.approx(expected_max_std, rel=1e-6)
        assert row_min["ensemble_mean"] == pytest.approx(expected_min_mean, rel=1e-6)
        assert row_min["ensemble_std"] == pytest.approx(expected_min_std, rel=1e-6)

    def test_single_member_std_is_zero(self):
        idx = pd.to_datetime(["2024-08-01T00:00", "2024-08-01T12:00"])
        frame = pd.DataFrame({"m1": [70.0, 80.0]}, index=idx)
        frame.index.name = "valid_time"
        out = reduce_members_to_daily({"KNYC": frame})
        assert (out["ensemble_std"] == 0.0).all()

    def test_empty_frame_drops(self):
        out = reduce_members_to_daily({"KNYC": pd.DataFrame()})
        assert out.empty
        assert list(out.columns) == [
            "station",
            "date",
            "target",
            "ensemble_mean",
            "ensemble_std",
        ]


# ---------------------------------------------------------------------------
# End-to-end fixture parse (offline)
# ---------------------------------------------------------------------------


class TestOfflineFixture:
    def test_response_parsing_from_fixture(self, tmp_path: Path):
        out = tmp_path / "ens.parquet"
        df = backfill_ensembles(
            stations=["KNYC", "KDEN"],
            start="2024-08-01",
            end="2024-08-02",
            output=out,
            offline=True,
            fixture=FIXTURE,
        )
        assert not df.empty
        assert set(df.columns) == {
            "station",
            "date",
            "target",
            "ensemble_mean",
            "ensemble_std",
        }
        # 2 stations × 2 days × {max, min} = 8 rows
        assert len(df) == 8
        # All means within a reasonable temperature window.
        assert df["ensemble_mean"].between(40, 110).all()
        # Std should be finite and non-negative.
        assert (df["ensemble_std"] >= 0).all()
        # File written.
        assert out.exists()
        round_trip = pd.read_parquet(out)
        assert len(round_trip) == len(df)

    def test_offline_station_filter(self, tmp_path: Path):
        out = tmp_path / "ens.parquet"
        df = backfill_ensembles(
            stations=["KNYC"],
            start="2024-08-01",
            end="2024-08-02",
            output=out,
            offline=True,
            fixture=FIXTURE,
        )
        assert set(df["station"].unique()) == {"KNYC"}


# ---------------------------------------------------------------------------
# Multiple-models concat
# ---------------------------------------------------------------------------


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict[str, Any] | str):
        self.status_code = status_code
        self._payload = payload
        self.text = payload if isinstance(payload, str) else json.dumps(payload)

    def json(self) -> Any:
        if isinstance(self._payload, str):
            raise ValueError("not json")
        return self._payload


class _FakeSession:
    def __init__(self, responses: list[_FakeResponse]):
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def get(self, url: str, params: dict[str, Any] | None = None, timeout: int = 60):
        self.calls.append({"url": url, "params": dict(params or {})})
        return self._responses.pop(0)


def _tiny_payload(offset: float = 0.0) -> dict[str, Any]:
    return {
        "hourly": {
            "time": [
                "2024-08-01T00:00",
                "2024-08-01T12:00",
                "2024-08-02T00:00",
                "2024-08-02T12:00",
            ],
            "temperature_2m":          [70.0 + offset, 85.0 + offset, 72.0 + offset, 86.0 + offset],
            "temperature_2m_member01": [69.0 + offset, 84.0 + offset, 71.0 + offset, 85.0 + offset],
            "temperature_2m_member02": [71.0 + offset, 86.0 + offset, 73.0 + offset, 87.0 + offset],
        }
    }


class TestMultipleModels:
    def test_multiple_models_concat(self):
        session = _FakeSession([
            _FakeResponse(200, _tiny_payload(0.0)),
            _FakeResponse(200, _tiny_payload(1.0)),
        ])
        frame = fetch_station_members(
            "KNYC",
            "2024-08-01",
            "2024-08-02",
            models=["gfs_seamless", "icon_seamless"],
            api_key=None,
            session=session,  # type: ignore[arg-type]
        )
        # 3 columns per model × 2 models = 6 member columns.
        assert frame.shape[1] == 6
        assert any(c.startswith("gfs_seamless__") for c in frame.columns)
        assert any(c.startswith("icon_seamless__") for c in frame.columns)
        # Each call used the matching model id.
        assert session.calls[0]["params"]["models"] == "gfs_seamless"
        assert session.calls[1]["params"]["models"] == "icon_seamless"


# ---------------------------------------------------------------------------
# Retry
# ---------------------------------------------------------------------------


class TestRetry:
    def test_retry_on_500_succeeds_on_retry(self):
        session = _FakeSession([
            _FakeResponse(500, "boom"),
            _FakeResponse(200, _tiny_payload()),
        ])
        slept: list[float] = []
        out = fetch_with_retry(
            session,  # type: ignore[arg-type]
            OPEN_METEO_ENSEMBLE_URL,
            {"latitude": 1, "longitude": 2},
            sleep_fn=slept.append,
        )
        assert out is not None
        assert "hourly" in out
        # Exactly one backoff before the successful retry.
        assert len(slept) == 1

    def test_retry_on_429(self):
        session = _FakeSession([
            _FakeResponse(429, "slow down"),
            _FakeResponse(200, _tiny_payload()),
        ])
        slept: list[float] = []
        out = fetch_with_retry(
            session,  # type: ignore[arg-type]
            OPEN_METEO_ENSEMBLE_URL,
            {"latitude": 1, "longitude": 2},
            sleep_fn=slept.append,
        )
        assert out is not None
        assert len(slept) == 1

    def test_non_retriable_400_returns_none(self):
        session = _FakeSession([_FakeResponse(400, "invalid model")])
        slept: list[float] = []
        out = fetch_with_retry(
            session,  # type: ignore[arg-type]
            OPEN_METEO_ENSEMBLE_URL,
            {"latitude": 1, "longitude": 2},
            sleep_fn=slept.append,
        )
        assert out is None
        assert slept == []

    def test_gives_up_after_max_attempts(self):
        session = _FakeSession([_FakeResponse(500, "err")] * 5)
        slept: list[float] = []
        out = fetch_with_retry(
            session,  # type: ignore[arg-type]
            OPEN_METEO_ENSEMBLE_URL,
            {"latitude": 1, "longitude": 2},
            sleep_fn=slept.append,
            max_attempts=5,
        )
        assert out is None
        # 4 backoffs between 5 attempts.
        assert len(slept) == 4


# ---------------------------------------------------------------------------
# Checkpoint skip
# ---------------------------------------------------------------------------


class TestCheckpoint:
    def test_skip_checkpoint(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        output = tmp_path / "ens.parquet"
        output.parent.mkdir(parents=True, exist_ok=True)
        write_checkpoint(tmp_path, "KNYC", "2024-08-01", "2024-08-02")
        assert checkpoint_exists(tmp_path, "KNYC", "2024-08-01", "2024-08-02")

        # If the network were touched we'd blow up — patch session constructor.
        called: list[bool] = []

        class _Boom:
            def get(self, *a: Any, **k: Any):  # pragma: no cover — should never fire
                called.append(True)
                raise AssertionError("network should not be called when checkpoint exists")

        import scripts.backtest.backfill_ensembles as mod

        monkeypatch.setattr(mod.requests, "Session", lambda: _Boom())
        df = backfill_ensembles(
            stations=["KNYC"],
            start="2024-08-01",
            end="2024-08-02",
            output=output,
            models=["gfs_seamless"],
            offline=False,
            api_key=None,
            use_checkpoint=True,
        )
        # Empty because the only station was skipped; crucially: no HTTP.
        assert df.empty
        assert called == []


# ---------------------------------------------------------------------------
# CLI parser
# ---------------------------------------------------------------------------


class TestCLI:
    def test_default_model(self):
        ns = build_parser().parse_args([])
        assert ns.models == DEFAULT_MODEL

    def test_models_flag(self):
        ns = build_parser().parse_args(["--models", "gfs_seamless,icon_seamless"])
        assert ns.models == "gfs_seamless,icon_seamless"

    def test_station_table_intact(self):
        assert len(STATION_COORDS) == 15
        assert "KNYC" in STATION_COORDS


# ---------------------------------------------------------------------------
# Host routing (#41 — Pro per-API subdomains)
# ---------------------------------------------------------------------------


class _RecordingSession:
    """Fake ``requests.Session`` that records the URL of each call and
    returns an empty hourly payload so ``fetch_station_members`` exits
    cleanly without touching the network."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def get(self, url: str, params: dict[str, Any], timeout: int):  # noqa: ARG002
        self.calls.append((url, dict(params)))

        class _Resp:
            status_code = 200

            def json(self_inner):  # noqa: N805
                return {"hourly": {}}

        return _Resp()


class TestHostRouting:
    """Verify that ``fetch_station_members`` hits the free host when no key
    is present and the Pro per-API subdomain when the key is set. No real
    network I/O is performed — a ``_RecordingSession`` fake is injected.
    """

    def test_free_host_when_no_key(self, monkeypatch):
        monkeypatch.delenv("OPEN_METEO_API_KEY", raising=False)
        sess = _RecordingSession()
        fetch_station_members(
            station="KNYC",
            start="2024-08-01",
            end="2024-08-02",
            models=["gfs_seamless"],
            api_key=None,
            session=sess,  # type: ignore[arg-type]
        )
        assert len(sess.calls) == 1
        url, params = sess.calls[0]
        assert url == "https://ensemble-api.open-meteo.com/v1/ensemble"
        assert "apikey" not in params

    def test_pro_host_when_key_set(self, monkeypatch):
        monkeypatch.delenv("OPEN_METEO_API_KEY", raising=False)
        sess = _RecordingSession()
        fetch_station_members(
            station="KNYC",
            start="2024-08-01",
            end="2024-08-02",
            models=["gfs_seamless"],
            api_key="secret-pro-key",
            session=sess,  # type: ignore[arg-type]
        )
        assert len(sess.calls) == 1
        url, params = sess.calls[0]
        assert url == "https://customer-ensemble-api.open-meteo.com/v1/ensemble"
        assert params["apikey"] == "secret-pro-key"

    def test_pro_host_via_env_var(self, monkeypatch):
        monkeypatch.setenv("OPEN_METEO_API_KEY", "env-pro-key")
        sess = _RecordingSession()
        fetch_station_members(
            station="KNYC",
            start="2024-08-01",
            end="2024-08-02",
            models=["gfs_seamless"],
            api_key="env-pro-key",  # what backfill_ensembles reads from os.environ
            session=sess,  # type: ignore[arg-type]
        )
        url, _ = sess.calls[0]
        assert url == "https://customer-ensemble-api.open-meteo.com/v1/ensemble"

    def test_module_level_url_constant_unchanged(self):
        # Backward-compat: the module-level constant still points at the
        # free host so existing imports (including this test file) keep
        # working. The runtime URL is selected dynamically.
        assert OPEN_METEO_ENSEMBLE_URL == "https://ensemble-api.open-meteo.com/v1/ensemble"
