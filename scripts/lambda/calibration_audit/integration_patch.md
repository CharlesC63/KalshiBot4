# FIX-EMOS-7 — integration patch into `lambda_function.py`

The `lambda_function.py` itself is owned by FIX-EMOS-4's PR (it adds
`_emit_freshness_metrics`). FIX-EMOS-7 keeps its logic in a sibling
module — [`coef_observability.py`](./coef_observability.py) — so that
the two PRs merge without a textual conflict.

After both PRs are merged, the only edit to `lambda_function.py` is
the call below. Add it once and ship.

```diff
@@ in lambda_handler(event, context) @@
     _put_metrics(metrics)

     # FIX-EMOS-4: emit per-station-target freshness metrics. Best-effort
     # — failures are logged but do not break the calibration audit.
     try:
         freshness_snapshots = _emit_freshness_metrics(now=now)
     except Exception:
         LOG.exception("FIX-EMOS-4 freshness metric emit failed; continuing")
         freshness_snapshots = []

+    # FIX-EMOS-7: emit per-station coefficient observability metrics.
+    # Best-effort — failures are logged but do not break the audit.
+    try:
+        from coef_observability import emit_coef_observability
+        coef_snapshot = emit_coef_observability(now=now)
+    except Exception:
+        LOG.exception("FIX-EMOS-7 coef observability emit failed; continuing")
+        coef_snapshot = {"error": "emit failed; see logs"}

     key = f"{S3_PREFIX}/{now.strftime('%Y%m%d')}.md"
     ...

     return {
         ...
         "freshness": freshness_snapshots,
+        # FIX-EMOS-7: surface coef observability summary for log replay.
+        "emos_per_station": (
+            {
+                "peg_count": coef_snapshot.get("peg_count"),
+                "any_peg": coef_snapshot.get("any_peg"),
+                "missing": coef_snapshot.get("missing", []),
+            }
+            if isinstance(coef_snapshot, dict) else None
+        ),
     }
```

## Already deployed

For the **2026-05-03 deploy** of FIX-EMOS-7 we patched the running
Lambda directly with the same changes inlined into `lambda_function.py`
(rather than splitting into a sibling module) so the metrics were live
before the IaC merge. The next packaged deployment cycle should adopt
the sibling-module layout shown above to keep PRs cleanly diffable.

The deployed version + verification snapshot are recorded in
`/home/user/workspace/kb4_emos_fix7_metrics_snapshot.json`.
