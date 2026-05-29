# CLAUDE.md — KalshiBot4

Guidance for Claude Code working in this repo. Read this before making changes.

## What this is
KalshiBot4 is a **live, real-money** automated trading bot for Kalshi daily high/low **temperature** prediction markets across ~15 US cities. It produces a calibrated temperature forecast per city, converts it to bucket probabilities, computes edge vs. market price, sizes with Kelly, and places orders. Because it trades real money, **safety and reviewability beat speed.**

## Golden rules (do not violate)
1. **One change per branch/PR.** Keep diffs small and reviewable. Do not bundle unrelated fixes.
2. **Flag-gated + backward-compatible.** New behavior goes behind a setting in `src/kalshibot4/shared/config/settings.py` (the `Settings` class). Default new risky behavior to OFF or shadow. Never silently change traded behavior.
3. **No production side effects from a dev session.** Do **not** deploy, do **not** write to live Redis / S3 / AWS, do **not** `terraform apply`. `infra-*` make targets are off-limits unless the operator explicitly asks.
4. **Backfill scripts are dry-run by default** and must never overwrite existing production S3 objects without an explicit, separate, approved run. Use HEAD-before-PUT idempotency.
5. **Never write canonical EMOS params without the promotion gate.** Refits write a *candidate* (`emos_params_candidate:*`), which is verified (out-of-sample CRPS must beat the incumbent and a naive baseline) before being promoted to canonical `emos_params:*`. A stranded/un-promoted fit once caused a large loss day. Do not "simplify" by writing canonical directly.
6. **Daily high/low is station-local, not UTC.** Any code computing daily extremes must group by the station's local calendar day (timezones in `src/kalshibot4/shared/config/stations.yaml`). Kalshi settles on the local-day extreme.
7. **No secrets in code or commits.** API keys (e.g. `OPEN_METEO_API_KEY`) and credentials come from settings/env only. Never print or hardcode them.
8. **Don't trade uncalibrated markets.** A `(station, target)` with passthrough/identity EMOS params (`a=0,b=1,c=1,d=1`) or insufficient training data must be gated out, not traded as if calibrated.

## Commands (verified against this repo)
- Install dev deps: `make install-dev`  (`pip install -e ".[dev]"`)
- Tests: `make test`  (`pytest -v`) — subsets: `make test-shared`, `make test-agents`
- Lint: `make lint`  (`ruff check src tests`)
- Format: `make format`  (`ruff format src tests`)
- Types: `make typecheck`  (`mypy src`)
- Python 3.11; ruff line-length 100. Note: CI runs an import smoke test (`python scripts/ci/import_smoke.py`) and `ruff check src tests`; mypy is currently non-blocking in CI but **run it locally and keep it clean** for changed files.

## Definition of done (every task)
- Behavior is flag-gated and backward-compatible.
- New/updated unit tests cover the change (and the flag-off path).
- `make lint`, `make typecheck`, and `make test` are green locally.
- No prod writes, no deploys, no secrets in the diff.
- Open a PR with a clear description; for probability/sizing/risk changes, include a before/after example.

## Repo map
- `src/kalshibot4/agents/` — runnable agents: `trading/` (live loop, `decision_pipeline.py`), `ingestion/` (`ensemble_fetcher.py`, `nbm_fetcher.py`, `emos_predict.py`, `post_close.py`, `main.py`), `emos_refit/`, `orchestrator/`, `decay_monitor/`, `alpha_miner/`.
- `src/kalshibot4/shared/` — libraries: `calibration/` (EMOS), `settlement/` (`intelligence.py` probabilities, `tail_calibration.py`), `ingestion/` (`ensemble.py`), `risk/` (`kelly.py`, `controls.py`), `alpha/` (`registry.py`, `signals/`), `redis/` (`client.py`, `keys.py`), `metrics/` (`prometheus.py`), `config/` (`settings.py`, `stations.yaml`), `models.py`.
- `tests/` mirrors `src/` (`tests/shared`, `tests/agents`, `tests/backtest`, ...).
- `scripts/backtest/` and `scripts/backfill/` — data backfill + backtest harness. `scripts/lambda/calibration_audit/` — audit/promotion Lambda. `infra/` — Terraform (do not apply from dev).

## Architecture facts (so you don't relearn them)
- **Live model is the v1 4-parameter EMOS** per `(station, target)`: `emos_params:{station}:{target}` = `{a,b,c,d}`, with `mu_cal = a + b*ensemble_mean` and `sigma_cal = sqrt(c + d*ensemble_std^2)`. The v2 (seasonal/microclimate/GBM) machinery exists but is **deliberately disabled** — do not re-enable without the operator.
- **Probabilities**: `shared/settlement/intelligence.py::compute_settlement_probability` (Gaussian CDF on `sigma_cal`, via `CalibratedForecast.prob_above/below/in_range` in `shared/models.py`). `CalibratedForecast` is a **mutable** `@dataclass` — assign fields directly. ASOS rounding handled by `apply_asos_rounding_correction`.
- **Trade decision**: `agents/trading/decision_pipeline.py` (`_decide_and_execute_inner`). The traded edge is a **blend** of ~9 signals via `shared/alpha/registry.py` (`compute_combined_edge`), with `emos_edge` the primary signal. Sizing in `shared/risk/kelly.py`; gates in `shared/risk/controls.py`.
- **Forecast inputs** come from a grand ensemble (GFS/ECMWF/NBM via Open-Meteo Pro) plus HRRR. HRRR is currently fetched but unused.

## Conventions
- New settings: add to the `Settings` class in `shared/config/settings.py` with a sensible default.
- New metrics: add a `Counter` in `shared/metrics/prometheus.py` following the existing pattern; a `heartbeat(agent)` helper already exists there.
- Redis keys: define prefixes/builders in `shared/redis/keys.py`; access via `RedisClient` in `shared/redis/client.py`.
- Prefer extending existing scripts/modules over adding parallel ones; match the existing schema for `training_samples/{station}/{target}/{date}.json`.

## When unsure
Stop and ask rather than guess on anything that touches money flow (probability, edge, sizing, risk, order placement), canonical params, or production state.
