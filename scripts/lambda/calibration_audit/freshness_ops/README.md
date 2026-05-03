# FIX-EMOS-4 ops scripts (training-sample freshness)

These scripts manage the CloudWatch alarms + dashboard that consume the
per-station-target metrics emitted by `lambda_function.py`'s
`_emit_freshness_metrics()` block. They are ops-only — running them is
**idempotent** (uses `put_metric_alarm` / `put_dashboard`) but should be
performed by a human against the staging account.

## Resources owned by FIX-EMOS-4

| Kind | Name |
|---|---|
| CloudWatch metric | `KB4/Calibration:TrainingSampleAge` (Station, Target) |
| CloudWatch metric | `KB4/Calibration:StationTrainingN` (Station, Target) |
| Composite alarm | `kb4-training-sample-stale` |
| Composite alarm | `kb4-training-n-below-floor` |
| Underlying alarms | `kb4-training-sample-stale-{Station}-{Target}` × 30 (action-less) |
| Underlying alarms | `kb4-training-n-below-floor-{Station}-{Target}` × 30 (action-less) |
| Dashboard | `kb4-emos-calibration` |
| Lambda IAM policy | `kb4-calibration-audit-policy` (adds `s3:ListBucket` scoped to `training_samples/*`) |

## Files

- `create_alarms.py` — provision the 60 underlying simple alarms + 2 composite alarms.
- `build_dashboard.py` — render the dashboard JSON and `put_dashboard` to CW.
- `dashboard.json` — pre-rendered dashboard body (matches `kb4_emos_fix4_dashboard.json`).
- `iam_policy.json` — full inline policy currently attached to `kb4-calibration-audit-role`.

## Reapply

```bash
set -a; . ~/workspace/kb4/.env.local; set +a; export AWS_DEFAULT_REGION=us-east-1
python scripts/lambda/calibration_audit/freshness_ops/create_alarms.py
python scripts/lambda/calibration_audit/freshness_ops/build_dashboard.py
aws iam put-role-policy \
  --role-name kb4-calibration-audit-role \
  --policy-name kb4-calibration-audit-policy \
  --policy-document file://scripts/lambda/calibration_audit/freshness_ops/iam_policy.json
```

## Coordination with FIX-EMOS-7

FIX-EMOS-7 will append two metric widgets to `kb4-emos-calibration`
(`StationCoefBoundPegged`, `StationCoefAge`). Reserved layout positions
y=22 and y=30, both 24 wide / 8 high. To extend, append two
`{"type":"metric", ...}` blocks to the dashboard widgets list and
re-`put_dashboard`. The header markdown widget already references
FIX-EMOS-7 as the future owner of those panels.
