# kb4-calibration-audit Lambda — FIX-EMOS-7 additions

This directory tracks **only the FIX-EMOS-7 contribution** to the
`kb4-calibration-audit` nightly Lambda
(`arn:aws:lambda:us-east-1:569016464204:function:kb4-calibration-audit`).
The rest of the Lambda (legacy 30d/7d Brier/ECE/BSS audit + FIX-EMOS-4
freshness metrics) is owned by other PRs.

## What this PR adds

A self-contained module, [`coef_observability.py`](./coef_observability.py),
exposing one entry point:

```python
def emit_coef_observability(now=None) -> dict: ...
```

It pulls all v2 EMOS coefficient JSONs from
`s3://kalshibot4-staging/emos_params_v2/{station}/{target}.json` and emits
to CloudWatch namespace `KB4/Calibration`:

| Metric | Dimensions | Meaning |
| --- | --- | --- |
| `StationCoefBoundPegged` | `Station`, `Target`, `Bound` | `1` if the named coef is within 1e-3 of the labelled bound, else `0`. `Bound` values: `<coef>_lower` / `<coef>_upper` (e.g. `cos_doy_upper`, `var_slope_lower`). |
| `StationCRPSHoldout` | `Station`, `Target` | `crps_holdout` value persisted by the v2 refit Lambda (FIX-EMOS-3). Emitted only when present. |
| `StationCoefAge` | `Station`, `Target` | Hours since `last_refit` (or `fitted_date` fallback). |
| `StationCoefBoundPeggedAny` | _none_ | Dimensionless rollup, `1` iff any `(station, target, bound)` is pegged this run. Used by the alarm because CW alarms reject `SEARCH()` expressions. |

These metrics are **additive** to and intentionally distinct from the
freshness metrics owned by FIX-EMOS-4 (`TrainingSampleAge`,
`StationTrainingN`).

## Integration point

`lambda_function.py` belongs to FIX-EMOS-4's PR; merging FIX-EMOS-7
requires one additional call inside `lambda_handler()` after
`_put_metrics(metrics)`:

```python
from coef_observability import emit_coef_observability  # FIX-EMOS-7

# ... after _put_metrics(metrics) ...
try:
    coef_snapshot = emit_coef_observability(now=now)
except Exception:
    LOG.exception("FIX-EMOS-7 coef observability emit failed; continuing")
    coef_snapshot = {"error": "emit failed; see logs"}

# Optionally surface in the return dict:
#   "emos_per_station": {
#       "peg_count": coef_snapshot.get("peg_count"),
#       "any_peg": coef_snapshot.get("any_peg"),
#       "missing": coef_snapshot.get("missing", []),
#   }
```

The call is best-effort — failures must not block the rest of the
audit. See [`integration_patch.md`](./integration_patch.md) for the
exact diff.

## IAM addition

The Lambda role `kb4-calibration-audit-role` needs **`s3:GetObject`**
on `arn:aws:s3:::kalshibot4-staging/emos_params_v2/*`. Append the
`ReadEmosParamsV2` statement from
[`iam_policy_addition.json`](./iam_policy_addition.json) to the
existing `kb4-calibration-audit-policy` inline policy.

## Alarm

`kb4-emos-coef-bound-pegged-persistent`: triggers if
`StationCoefBoundPeggedAny > 0.5` on ≥ 2 of the last 3 nightly
evaluations (period 86400s, 2 of 3 datapoints, threshold 0.5,
`treatMissingData=breaching` — P0.7: a missing nightly emit means the
audit Lambda failed and must page, not be ignored). Action: SNS
`arn:aws:sns:us-east-1:569016464204:kb4-alerts`. Created via
`aws cloudwatch put-metric-alarm` — see
[`alarm.json`](./alarm.json).

## Dashboard widgets

Three widgets to append to FIX-EMOS-4's `kb4-emos-calibration`
dashboard (rows ≥ 18 are reserved for FIX-EMOS-7 per FIX-EMOS-4's
layout): see
[`/home/user/workspace/kb4_emos_fix7_widgets.json`](../../../../../home/user/workspace/kb4_emos_fix7_widgets.json)
in the operator workspace, or copy them from
[`dashboard_widgets.json`](./dashboard_widgets.json) here.

## Cross-check (FIX-EMOS-7 acceptance)

Ran against the 30 v2 coefficient JSONs as of 2026-05-03:

- 25 bound pegs detected across 17 (station, target) pairs.
- All 25 emitted with value `1` in CloudWatch; non-pegged bounds emit `0`.
- `StationCoefBoundPeggedAny = 1` (rollup correct).

The plan's Phase F note about "52 bound-clip warnings" reflects that
each fit logged warnings repeatedly during the bound-tightening sweep;
the steady-state nightly count is the 25 pegs above.
