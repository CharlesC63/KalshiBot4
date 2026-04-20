"""Offline tests for ``scripts/backtest/assemble_backtest_dataset.py``.

All tests are fully offline: no subprocesses are actually executed, no
network is touched, and no real backfill modules are imported. We
``monkeypatch`` ``subprocess.run`` where needed and verify the
orchestrator's plan, consolidation, and report shape against fake
parquet inputs on a temp filesystem.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

# Load the orchestrator as a module (not importable from sys.path by default).
SCRIPT_PATH = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "backtest"
    / "assemble_backtest_dataset.py"
)
_spec = importlib.util.spec_from_file_location(
    "kb4_assemble_backtest_dataset", SCRIPT_PATH
)
assert _spec is not None and _spec.loader is not None
assembler = importlib.util.module_from_spec(_spec)
sys.modules["kb4_assemble_backtest_dataset"] = assembler
_spec.loader.exec_module(assembler)


STATIONS = ["KNYC", "KLAX", "KDEN"]
START = "2024-07-01"
END = "2024-07-03"


def _params(tmp_path: Path) -> object:
    return assembler.RunParams(
        stations=list(STATIONS),
        start=START,
        end=END,
        output_dir=tmp_path,
    )


# ---------------------------------------------------------------------------
# Plan / CLI behaviour
# ---------------------------------------------------------------------------


def test_plan_output_dry_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--dry-run`` prints the plan and exits 0 without running subprocesses."""
    argv = [
        "--stations",
        ",".join(STATIONS),
        "--start",
        START,
        "--end",
        END,
        "--output-dir",
        str(tmp_path),
        "--dry-run",
    ]
    rc = assembler.main(argv)
    assert rc == 0

    captured = capsys.readouterr().out
    assert "=== assemble_backtest_dataset.py plan ===" in captured
    # All 6 canonical sources appear, in order.
    expected = [
        "ensembles",
        "obs",
        "era5",
        "nbm",
        "goes",
        "kalshi_historical",
    ]
    for name in expected:
        assert name in captured
    # No assembly_report.json or consolidated parquet written on dry-run.
    assert not (tmp_path / "assembly_report.json").exists()
    assert not (tmp_path / "consolidated.parquet").exists()


def test_only_filter_limits_sources(tmp_path: Path) -> None:
    """``--only ensembles,obs`` marks other sources as skip:only."""
    plan = assembler.build_plan(
        _params(tmp_path),
        only=["ensembles", "obs"],
        skip_cached=False,
    )
    actions = {entry["name"]: entry["action"] for entry in plan}
    assert actions["ensembles"] == "execute"
    assert actions["obs"] == "execute"
    for name in ("era5", "nbm", "goes", "kalshi_historical"):
        assert actions[name] == "skip:only"


def test_skip_cached_respects_sentinel(tmp_path: Path) -> None:
    """Existing ensembles.parquet makes ensembles skip as cached."""
    # Create a non-empty sentinel file for the ensembles output.
    ens_path = tmp_path / "ensembles" / "ensembles.parquet"
    ens_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "station": ["KNYC"],
            "date": ["2024-07-01"],
            "target": ["max"],
            "ensemble_mean": [82.0],
            "ensemble_std": [3.0],
        }
    ).to_parquet(ens_path, index=False)

    plan = assembler.build_plan(
        _params(tmp_path),
        only=None,
        skip_cached=True,
    )
    actions = {entry["name"]: entry["action"] for entry in plan}
    assert actions["ensembles"] == "skip:cached"
    # Other sources that have no sentinel still get 'execute'.
    assert actions["obs"] == "execute"


def test_klax_only_source_skipped_when_klax_absent(tmp_path: Path) -> None:
    params = assembler.RunParams(
        stations=["KNYC", "KDEN"],
        start=START,
        end=END,
        output_dir=tmp_path,
    )
    plan = assembler.build_plan(params, only=None, skip_cached=False)
    actions = {entry["name"]: entry["action"] for entry in plan}
    assert actions["goes"] == "skip:klax-not-in-stations"


# ---------------------------------------------------------------------------
# Consolidation
# ---------------------------------------------------------------------------


def _seed_daily_parquets(out: Path) -> None:
    """Seed ensembles + obs parquets covering the full test window."""
    dates = pd.date_range(START, END, freq="D").strftime("%Y-%m-%d").tolist()
    ens_rows: list[dict] = []
    obs_rows: list[dict] = []
    for st in STATIONS:
        for d in dates:
            for tgt, mu, o in (("max", 82.0, 81.5), ("min", 65.0, 64.2)):
                ens_rows.append(
                    {
                        "station": st,
                        "date": d,
                        "target": tgt,
                        "ensemble_mean": mu,
                        "ensemble_std": 3.0,
                    }
                )
                obs_rows.append(
                    {"station": st, "date": d, "target": tgt, "obs": o}
                )
    (out / "ensembles").mkdir(parents=True, exist_ok=True)
    (out / "obs").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(ens_rows).to_parquet(out / "ensembles" / "ensembles.parquet", index=False)
    pd.DataFrame(obs_rows).to_parquet(out / "obs" / "obs.parquet", index=False)


def test_consolidate_schema(tmp_path: Path) -> None:
    """Given ensembles + obs parquets, consolidator yields the expected schema."""
    _seed_daily_parquets(tmp_path)
    merged, gaps = assembler.consolidate(tmp_path, STATIONS, START, END)

    expected_cols = {"station", "target", "date", "ensemble_mean", "ensemble_std", "obs"}
    assert expected_cols.issubset(set(merged.columns))

    # 3 days × 3 stations × 2 targets = 18 rows.
    assert len(merged) == 18
    # No NaN in any column — perfect coverage.
    assert merged[["ensemble_mean", "ensemble_std", "obs"]].isna().sum().sum() == 0
    # No per-station or per-column gaps reported.
    assert gaps == []


def test_consolidate_reports_gaps_when_obs_missing(tmp_path: Path) -> None:
    """Missing obs rows are reported in the gaps list (not an exception)."""
    _seed_daily_parquets(tmp_path)
    # Drop all obs for KLAX on 2024-07-02.
    obs_path = tmp_path / "obs" / "obs.parquet"
    obs = pd.read_parquet(obs_path)
    obs = obs[~((obs["station"] == "KLAX") & (obs["date"] == "2024-07-02"))]
    obs.to_parquet(obs_path, index=False)

    merged, gaps = assembler.consolidate(tmp_path, STATIONS, START, END)
    # Row for (KLAX, 2024-07-02, max/min) still exists — obs is NaN.
    klax_missing = merged[
        (merged["station"] == "KLAX") & (merged["date"] == "2024-07-02")
    ]
    assert len(klax_missing) == 2
    assert klax_missing["obs"].isna().all()
    # 2 NaN obs reported.
    assert any("obs: 2 NaN row(s)" in g for g in gaps)


# ---------------------------------------------------------------------------
# Report shape
# ---------------------------------------------------------------------------


def test_report_json_shape(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Full main() flow with subprocess.run monkeypatched writes a well-formed report."""
    # Ensure the live-credential guards don't swallow 'execute' plans here —
    # force 'ok' results by bypassing both the env-var check and subprocess.
    _seed_daily_parquets(tmp_path)
    # Create sentinel parquets for every source so the orchestrator marks
    # them as cached (no subprocess needed, no env var check triggered).
    for sub in ("era5", "nbm", "goes", "kalshi_historical"):
        d = tmp_path / sub
        d.mkdir(parents=True, exist_ok=True)
        # Partitioned-style single file is enough to trip _output_exists("dir").
        part = d / "station=KNYC" / "date=2024-07-01"
        part.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"x": [1, 2]}).to_parquet(part / "data.parquet", index=False)

    rc = assembler.main(
        [
            "--stations",
            ",".join(STATIONS),
            "--start",
            START,
            "--end",
            END,
            "--output-dir",
            str(tmp_path),
            "--skip-live-if-cached",
        ]
    )
    assert rc == 0

    report_path = tmp_path / "assembly_report.json"
    assert report_path.is_file()
    report = json.loads(report_path.read_text())

    # Top-level keys required by the brief.
    for key in ("run_utc", "window", "stations", "sources", "consolidated", "backtest_run"):
        assert key in report
    assert report["window"] == {"start": START, "end": END}
    assert report["stations"] == STATIONS

    # Every source we expect appears in the report, each with a status.
    expected_sources = {
        "ensembles",
        "obs",
        "era5",
        "nbm",
        "goes",
        "kalshi_historical",
    }
    assert expected_sources.issubset(set(report["sources"].keys()))
    for name, rec in report["sources"].items():
        assert "status" in rec, f"source {name} missing 'status'"
        assert "wall_s" in rec, f"source {name} missing 'wall_s'"

    # Consolidated parquet was written with the expected row count.
    cons_path = tmp_path / "consolidated.parquet"
    assert cons_path.is_file()
    cons = pd.read_parquet(cons_path)
    assert len(cons) == 18  # 3 stations × 3 days × 2 targets
    assert set(cons.columns) >= {
        "station",
        "target",
        "date",
        "ensemble_mean",
        "ensemble_std",
        "obs",
    }
    assert report["consolidated"]["rows"] == 18


def test_consolidate_fallback_from_nbm_and_era5(tmp_path: Path) -> None:
    """When ensembles/obs primaries are empty, NBM + ERA5 fill in.

    Simulates the exact failure observed in the 60-day live run: Open-Meteo
    4XX'd (empty ensembles) and IEM rate-limited KLAX/KDEN (obs has only
    KNYC). NBM + ERA5 should promote and produce a non-empty consolidated
    frame.
    """
    # Empty ensembles parquet at the primary location.
    ens_path = tmp_path / "ensembles" / "ensembles.parquet"
    ens_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        columns=["station", "date", "target", "ensemble_mean", "ensemble_std"]
    ).to_parquet(ens_path, index=False)

    # obs covers only KNYC (like the real IEM rate-limit scenario).
    obs_path = tmp_path / "obs" / "obs.parquet"
    obs_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {"station": "NYC", "date": "2024-07-01", "target": "max", "obs": 82.0},
            {"station": "NYC", "date": "2024-07-01", "target": "min", "obs": 65.0},
        ]
    ).to_parquet(obs_path, index=False)

    # Seed NBM partition with enough hourly rows to derive a daily stat.
    nbm_dir = tmp_path / "nbm" / "station=KLAX" / "issue_date=2024-07-01" / "cycle=00"
    nbm_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "station": ["KLAX"] * 4,
            "valid_time_utc": pd.to_datetime(
                [
                    "2024-07-01 03:00",
                    "2024-07-01 09:00",
                    "2024-07-01 15:00",
                    "2024-07-01 21:00",
                ],
                utc=True,
            ),
            "t_f": [72.0, 68.0, 85.0, 79.0],
        }
    ).to_parquet(nbm_dir / "data.parquet", index=False)

    # Seed ERA5 daily partition for KLAX + KDEN.
    for st in ("KLAX", "KDEN"):
        era5_dir = tmp_path / "era5" / f"station={st}" / "year=2024" / "month=07"
        era5_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "station": [st],
                "date": ["2024-07-01"],
                "t_high_f": [84.5],
                "t_low_f": [64.0],
            }
        ).to_parquet(era5_dir / "data.parquet", index=False)

    merged, gaps = assembler.consolidate(
        tmp_path, ["KNYC", "KLAX", "KDEN"], "2024-07-01", "2024-07-01"
    )

    # Fallback promotions reported in gaps.
    assert any("NBM" in g or "fallback" in g for g in gaps)
    assert any("ERA5" in g for g in gaps)
    # KNYC obs comes from primary (NYC → KNYC canonicalisation); KLAX/KDEN
    # from ERA5 fallback.
    for st in ("KNYC", "KLAX", "KDEN"):
        st_rows = merged[merged["station"] == st]
        assert len(st_rows) == 2, f"expected max+min rows for {st}"


def test_missing_env_skips_live_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When required env vars are absent, the source is marked skipped:no-credentials.

    ``kalshi_historical`` requires ``KALSHI_API_KEY_ID`` and
    ``KALSHI_PRIVATE_KEY_PATH`` — with those vars cleared, the plan still
    says "execute" but ``execute_plan`` short-circuits before the
    subprocess runs and records ``skipped:no-credentials``.
    """
    monkeypatch.delenv("KALSHI_API_KEY_ID", raising=False)
    monkeypatch.delenv("KALSHI_PRIVATE_KEY_PATH", raising=False)

    plan = assembler.build_plan(
        _params(tmp_path),
        only=["kalshi_historical"],
        skip_cached=False,
    )

    # subprocess.run must NOT be called for a no-creds source.
    def _forbid(*_a: object, **_kw: object) -> None:
        raise AssertionError("subprocess.run should not be called for a no-creds source")

    monkeypatch.setattr(assembler.subprocess, "run", _forbid)

    log_dir = tmp_path / "logs"
    results = assembler.execute_plan(plan, log_dir, per_source_timeout_s=10)
    assert results["kalshi_historical"]["status"] == "skipped:no-credentials"


# ---------------------------------------------------------------------------
# --data-root / --output-root parameterization (PR C: full_2yr retarget)
# ---------------------------------------------------------------------------


def test_data_root_override_routes_inputs_to_separate_tree(tmp_path: Path) -> None:
    """When ``data_root`` is set, per-source ``out_path`` is prefixed by it.

    The writable ``output_dir`` is independent from ``data_root``: it's
    where the consolidated parquet + report land, while ``data_root`` is
    the input tree that each backfill writes to and consolidation reads
    from. Exercises the PR C parameterization (full_2yr retarget) without
    running any subprocess.
    """
    out_root = tmp_path / "reports"
    data_root = tmp_path / "full_2yr"

    params = assembler.RunParams(
        stations=list(STATIONS),
        start=START,
        end=END,
        output_dir=out_root,
        data_root=data_root,
    )
    # input_root property delegates to data_root when set.
    assert params.input_root == data_root

    plan = assembler.build_plan(params, only=None, skip_cached=False)
    paths_by_name = {entry["name"]: Path(entry["output"]) for entry in plan}
    # Every source's out_path lives under ``data_root``, not ``output_dir``.
    for name, out_path in paths_by_name.items():
        assert data_root in out_path.parents or out_path.parent == data_root, (
            f"{name} out_path {out_path} not under data_root {data_root}"
        )
        assert out_root not in out_path.parents, (
            f"{name} out_path {out_path} unexpectedly under output_dir {out_root}"
        )


def test_default_behaviour_preserved_without_data_root(tmp_path: Path) -> None:
    """Without ``data_root``, inputs live under ``output_dir`` (legacy layout)."""
    params = assembler.RunParams(
        stations=list(STATIONS),
        start=START,
        end=END,
        output_dir=tmp_path,
    )
    assert params.input_root == tmp_path

    plan = assembler.build_plan(params, only=None, skip_cached=False)
    for entry in plan:
        out_path = Path(entry["output"])
        assert tmp_path in out_path.parents or out_path.parent == tmp_path


def test_resolve_roots_requires_at_least_one_root() -> None:
    """The CLI helper errors out if none of the three root flags are given."""
    with pytest.raises(SystemExit):
        assembler._resolve_roots(None, None, None)


def test_resolve_roots_data_root_fallback(tmp_path: Path) -> None:
    """If only ``--data-root`` is given, it doubles as the writable root."""
    target = tmp_path / "full_2yr"
    out_dir, data_root = assembler._resolve_roots(None, str(target), None)
    assert out_dir == target
    assert data_root == target


def test_resolve_roots_output_and_data_separate(tmp_path: Path) -> None:
    """``--output-dir`` and ``--data-root`` remain distinct when both set."""
    reports = tmp_path / "reports"
    data = tmp_path / "full_2yr"
    out_dir, data_root = assembler._resolve_roots(str(reports), str(data), None)
    assert out_dir == reports
    assert data_root == data
