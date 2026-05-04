"""Phase C orchestrator agents: cross-cutting self-healing and drift
detection that sit alongside the per-(station,target) refit pipeline.

Each module here is its own Lambda entrypoint:

* ``aggregate_rollback`` — hourly; reads CloudWatch CRPS metrics, reverts
  the most recent coef set if degradation crosses thresholds.
* ``coef_drift_detector`` — nightly; classical Z-score + ML
  IsolationForest on rolling coef vectors.
* ``weekly_deep_refit`` — Sundays 03:00 UTC; full 60-day window EMOS
  refit, holdout-gated, written to a separate ``coefs/v2/weekly_60d/``
  prefix so the hourly-cadence pipeline isn't perturbed.
"""
