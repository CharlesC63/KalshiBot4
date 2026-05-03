"""Tests for FIX-EMOS-1 training_samples backfill bridge."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_PATH = REPO_ROOT / "scripts" / "backfill" / "backfill_emos_training_samples.py"

# Import the script as a module
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "backfill_emos_training_samples", str(SCRIPT_PATH)
)
mod = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(mod)

from kalshibot4.shared.models import TrainingSample  # noqa: E402

STATIONS = ["KAAA", "KBBB", "KCCC"]
TARGETS = ["max", "min"]
DATES = ["2026-04-01", "2026-04-02", "2026-04-03", "2026-04-04", "2026-04-05"]


@pytest.fixture
def tiny_archive(tmp_path: Path) -> tuple[Path, Path]:
    """Synthesize a tiny ensembles+obs archive: 3 stations x 5 dates x 164
    members -> already aggregated to (mean,std) at write time."""
    rng_state = 0
    rows_e = []
    for st in STATIONS:
        for tg in TARGETS:
            for i, d in enumerate(DATES):
                # mean/std representative of 164 members
                rng_state += 1
                base = 60.0 + (10.0 if tg == "max" else -10.0) + i + hash(st) % 7
                rows_e.append(
                    dict(
                        station=st,
                        date=d,
                        target=tg,
                        ensemble_mean=base,
                        ensemble_std=2.0 + (i * 0.1),
                    )
                )
    ens_path = tmp_path / "ens.parquet"
    pd.DataFrame(rows_e).to_parquet(ens_path)

    rows_o = []
    for st in STATIONS:
        for tg in TARGETS:
            for d in DATES:
                rows_o.append(
                    dict(
                        station=st,
                        date=d,
                        target=tg,
                        obs=70.0 if tg == "max" else 50.0,
                    )
                )
    obs_path = tmp_path / "obs.parquet"
    pd.DataFrame(rows_o).to_parquet(obs_path)
    return ens_path, obs_path


def _base_argv(ens: Path, obs: Path, **extra) -> list[str]:
    argv = [
        "--ensembles",
        str(ens),
        "--obs",
        str(obs),
        "--bucket",
        "test-bucket",
        "--prefix",
        "training_samples",
        "--start",
        "2026-04-01",
        "--end",
        "2026-04-05",
        "--stations",
        ",".join(STATIONS),
        "--targets",
        ",".join(TARGETS),
    ]
    for k, v in extra.items():
        argv.append(f"--{k.replace('_', '-')}")
        if v is not True:
            argv.append(str(v))
    return argv


# ----------------------------- Tests ----------------------------- #


def test_dry_run_no_s3_calls(tiny_archive, monkeypatch):
    """In --dry-run mode boto3 must never be invoked."""
    ens, obs = tiny_archive

    calls = []

    def boom(*args, **kwargs):  # pragma: no cover - defensive
        calls.append((args, kwargs))
        raise RuntimeError("boto3 should not be touched in dry-run")

    monkeypatch.setattr(mod.boto3, "client", boom)

    rc = mod.main(_base_argv(ens, obs, dry_run=True))
    assert rc == 0
    assert calls == []


def test_schema_matches_live_format(tiny_archive):
    """Generated payloads parse cleanly into TrainingSample with schema_version='1'."""
    ens, obs = tiny_archive
    ens_df = mod.load_ensembles([ens])
    obs_df = mod.load_obs([obs])
    payloads, _audit = mod.build_payloads(
        ens_df,
        obs_df,
        stations=STATIONS,
        targets=TARGETS,
        start="2026-04-01",
        end="2026-04-05",
    )
    assert len(payloads) == len(STATIONS) * len(TARGETS) * len(DATES)
    for p in payloads:
        # exact keys from the live KNYC/max/2026-04-30.json sample
        assert set(p.keys()) == {
            "station",
            "target",
            "valid_date",
            "ensemble_mean",
            "ensemble_std",
            "observation",
            "schema_version",
        }
        assert p["schema_version"] == "1"
        assert p["target"] in {"max", "min"}
        # round-trip into the typed model the Lambda expects
        ts = TrainingSample(
            station=p["station"],
            target=p["target"],
            valid_date=p["valid_date"],
            ensemble_mean=p["ensemble_mean"],
            ensemble_std=p["ensemble_std"],
            observation=p["observation"],
            schema_version=p["schema_version"],
        )
        round_trip = json.loads(json.dumps(asdict(ts)))
        assert round_trip == asdict(ts)


def test_skips_when_obs_missing(tmp_path: Path):
    """A date with ensemble but no obs must NOT produce a payload, and the
    audit row must show status='missing_obs'."""
    ens = pd.DataFrame(
        [
            dict(
                station="KAAA",
                date="2026-04-01",
                target="max",
                ensemble_mean=60.0,
                ensemble_std=2.0,
            ),
            dict(
                station="KAAA",
                date="2026-04-02",
                target="max",
                ensemble_mean=61.0,
                ensemble_std=2.0,
            ),
        ]
    )
    obs = pd.DataFrame(
        [dict(station="KAAA", date="2026-04-01", target="max", obs=70.0)]
    )
    ens_p = tmp_path / "ens.parquet"
    obs_p = tmp_path / "obs.parquet"
    ens.to_parquet(ens_p)
    obs.to_parquet(obs_p)

    ens_df = mod.load_ensembles([ens_p])
    obs_df = mod.load_obs([obs_p])
    payloads, audit = mod.build_payloads(
        ens_df,
        obs_df,
        stations=["KAAA"],
        targets=["max"],
        start="2026-04-01",
        end="2026-04-02",
    )
    assert len(payloads) == 1
    assert payloads[0]["valid_date"] == "2026-04-01"
    statuses = sorted(r["status"] for r in audit)
    assert statuses == ["missing_obs", "planned"]


def test_idempotent_skip_existing(tiny_archive, monkeypatch):
    """If a remote object already matches, we don't issue a PutObject."""
    ens, obs = tiny_archive

    # mock S3 client
    class FakeClient:
        def __init__(self):
            self.put_calls: list[tuple[str, bytes]] = []
            self.get_calls: list[str] = []

        def get_object(self, Bucket, Key):
            self.get_calls.append(Key)
            # build a payload that matches what build_payloads will produce.
            # FIRST station/target/date deterministically: KAAA/max/2026-04-01
            station, target, valid = (
                Key.split("/")[1],
                Key.split("/")[2],
                Key.split("/")[3].replace(".json", ""),
            )
            # synthesize the same payload the script will build
            ens_df = mod.load_ensembles([ens])
            obs_df = mod.load_obs([obs])
            payloads, _ = mod.build_payloads(
                ens_df,
                obs_df,
                stations=STATIONS,
                targets=TARGETS,
                start="2026-04-01",
                end="2026-04-05",
            )
            for p in payloads:
                if (
                    p["station"] == station
                    and p["target"] == target
                    and p["valid_date"] == valid
                ):
                    body = json.dumps(p, sort_keys=True).encode()

                    class Body:
                        def read(self_inner, _body=body):
                            return _body

                    return {"Body": Body()}
            from botocore.exceptions import ClientError

            raise ClientError(
                {"Error": {"Code": "NoSuchKey", "Message": "x"}}, "GetObject"
            )

        def put_object(self, **kwargs):
            self.put_calls.append((kwargs["Key"], kwargs["Body"]))
            return {}

    fake = FakeClient()
    monkeypatch.setattr(mod.boto3, "client", lambda *a, **kw: fake)

    rc = mod.main(_base_argv(ens, obs))
    assert rc == 0
    assert fake.put_calls == []  # everything skipped because content matches
    assert len(fake.get_calls) == len(STATIONS) * len(TARGETS) * len(DATES)


def test_idempotent_overwrite_with_force(tiny_archive, monkeypatch):
    """--force overwrites even when content differs."""
    ens, obs = tiny_archive

    class FakeClient:
        def __init__(self):
            self.put_calls: list[str] = []
            self.get_calls: list[str] = []

        def get_object(self, Bucket, Key):
            self.get_calls.append(Key)
            # return a stale payload (different ensemble_mean) so it doesn't
            # match — exercises the overwrite path.
            stale = {
                "station": Key.split("/")[1],
                "target": Key.split("/")[2],
                "valid_date": Key.split("/")[3].replace(".json", ""),
                "ensemble_mean": -999.0,
                "ensemble_std": -999.0,
                "observation": -999.0,
                "schema_version": "1",
            }
            body = json.dumps(stale).encode()

            class Body:
                def read(self_inner):
                    return body

            return {"Body": Body()}

        def put_object(self, **kwargs):
            self.put_calls.append(kwargs["Key"])
            return {}

    fake = FakeClient()
    monkeypatch.setattr(mod.boto3, "client", lambda *a, **kw: fake)

    rc = mod.main(_base_argv(ens, obs, force=True))
    assert rc == 0
    assert len(fake.put_calls) == len(STATIONS) * len(TARGETS) * len(DATES)


def test_no_force_does_not_overwrite_live_content(tiny_archive, monkeypatch):
    """Without --force, even MISMATCHING remote content is NOT overwritten —
    that protects live-ingestion-written objects from being clobbered by
    backfill replays."""
    ens, obs = tiny_archive

    class FakeClient:
        def __init__(self):
            self.put_calls: list[str] = []

        def get_object(self, Bucket, Key):
            stale = {
                "station": Key.split("/")[1],
                "target": Key.split("/")[2],
                "valid_date": Key.split("/")[3].replace(".json", ""),
                "ensemble_mean": -999.0,
                "ensemble_std": -999.0,
                "observation": -999.0,
                "schema_version": "1",
            }
            body = json.dumps(stale).encode()

            class B:
                def read(self_inner):
                    return body

            return {"Body": B()}

        def put_object(self, **kwargs):
            self.put_calls.append(kwargs["Key"])
            return {}

    fake = FakeClient()
    monkeypatch.setattr(mod.boto3, "client", lambda *a, **kw: fake)

    rc = mod.main(_base_argv(ens, obs))
    assert rc == 0
    assert fake.put_calls == []
