# KalshiBot4 — Production Deployment Guide

This is the **only** way to update `/opt/kalshibot4` on the trading and
ingestion EC2 instances after 2026-05-26. Hand-editing the prod tree is the
root cause documented in `kb4_audit/incident_2026_05_26/track_c_drift_root_cause.md`,
where main fell 5 weeks and 40 files behind reality. Don't recreate that mess.

---

## TL;DR

```
push to main  ─►  GH Actions build  ─►  S3 (tarball + md5)
                                        │
                                        ▼
                              `production` env approval
                                        │
                                        ▼
                     SSM → deploy_prod.sh on ingestion
                                        │
                                        ▼  (wait 30s, verify)
                     SSM → deploy_prod.sh on trading
                                        │
                                        ▼  (wait 30s, verify)
                            services restarted clean
```

Every 6 hours: `kb4-drift-check.timer` runs `scripts/ops/drift_check.sh` and
emits CloudWatch metric `KalshiBot4 / kb4.drift.detected` (0 = clean, 1 = drift
or unknown).

---

## What gets deployed

The `build` job in `.github/workflows/deploy-prod.yml` packages:

- `src/`
- `scripts/`
- `pyproject.toml`
- `requirements*.txt` (any matching glob)
- `Makefile`
- `VERSION` (if present)

**Never in the tarball, never overwritten:**

- `/opt/kalshibot4/.venv/`  — Python virtualenv (Python 3.11)
- `/etc/kb4/kb4.env`        — runtime env, including `DRY_RUN`,
  `MAX_EDGE_ABS=0.20`, `MID_PROB_LO=0.15`, `MIN_NET_EDGE=0.03`,
  `KALSHI_TAKER_FEE=0.07`, `REDIS_TTL_ENSEMBLE=600`. These are operator-managed
  on the EC2 by design.

`/opt/kalshibot4/.git_sha` is written by `deploy_prod.sh` after a successful
deploy and is the authoritative pointer used by `drift_check.sh`.

---

## Triggering a deploy

### Normal path (recommended)

1. Open a PR to `main`. CI must be green (`test.yml`).
2. Squash-merge.
3. If the merged commit touches paths under `src/`, `pyproject.toml`,
   `requirements*.txt`, `scripts/deploy/**`, `Makefile`, or `VERSION`, the
   `deploy-prod` workflow fires automatically.
4. The `build` job uploads `s3://kalshibot4-staging/main/<sha>.tar.gz` (and a
   `latest.tar.gz` pointer) plus a `.md5` next to each.
5. The `deploy-prod` job pauses for **manual approval** in the GitHub UI
   (environment `production`). The change does NOT go live until a reviewer
   approves.
6. On approval: SSM runs `deploy_prod.sh ingestion <sha> <md5>` against the
   ingestion EC2. If it returns 0, waits 30 s, then runs the same against
   trading.

### Manual override (do not use unless approval-path is broken)

```
gh workflow run deploy-prod -f sha=<full-commit-sha>
```

Still gated on the `production` environment approval.

---

## Required GitHub configuration

Repository secrets (Settings → Secrets and variables → Actions):

- `AWS_ACCESS_KEY_ID`
- `AWS_SECRET_ACCESS_KEY`

Same IAM principal that the session has been using for SSM + S3. Scope at
minimum:

- `s3:PutObject`, `s3:GetObject` on `arn:aws:s3:::kalshibot4-staging/main/*`
- `ssm:SendCommand`, `ssm:GetCommandInvocation` on the two instance IDs
- `cloudwatch:PutMetricData` for namespace `KalshiBot4` (drift metric)

Environment (Settings → Environments → `production`):

- Required reviewers: at least one human operator (**critical** — without this
  the deploy job runs immediately on every merge to main)
- (Optional) wait timer, deployment branches `main` only

### EC2 instance roles

The deploy script runs on the EC2 (invoked by SSM) and must be able to read
the tarball from S3 from the EC2 itself. Both `i-07d83e38740dcd7c0`
(ingestion) and `i-0a1a161cc85220ef7` (trading) currently lack this. Add to
the attached instance role:

```
{
  "Effect": "Allow",
  "Action": ["s3:GetObject"],
  "Resource": "arn:aws:s3:::kalshibot4-staging/main/*"
}
```

If instance-role changes are blocked, an alternative is to inject
`AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY` into the SSM `commands` payload
before the `aws s3 cp` — but that's a fallback, not the recommended path.

---

## What `deploy_prod.sh` does on each EC2

`scripts/deploy/deploy_prod.sh <role> <sha> <md5> [--dry-run|--rollback]`

1. `aws s3 cp` the SHA-keyed tarball
2. Verify md5 matches the GH Actions-published value (exit 2 on mismatch)
3. Extract to a staging dir under `/opt/kalshibot4`
4. `python3 -m py_compile` every `.py` (exit 3 on failure; **prod untouched** —
   we haven't moved `/opt/kalshibot4/src` yet)
5. Back up `/opt/kalshibot4/src` → `/opt/kalshibot4/.backup_predeploy_<TS>`
   (keep last 5)
6. Swap in the new src directory (atomic rename)
7. Sync `scripts/`, `pyproject.toml`, `Makefile`, `VERSION`, `requirements*.txt`
8. Write `/opt/kalshibot4/.git_sha` atomically
9. `systemctl restart kb4-<role>.service`
10. Wait 30 s, check `is-active`, grep last 30 s of journal for
    `ERROR|Traceback|ImportError|ValueError`
11. On any failure: restore most-recent backup, restart, exit non-zero

Service unit names: `kb4-ingestion.service`, `kb4-trading.service`.

---

## Rollback

### Same-host rollback (fastest)

```
ssh <host> sudo /opt/kalshibot4/scripts/deploy/deploy_prod.sh \
    <role> rollback rollback --rollback
```

(`<role>` is `ingestion` or `trading`. The two `rollback` positionals are
arg-parity placeholders — the script ignores them in `--rollback` mode.) This
restores the most recent `/opt/kalshibot4/.backup_predeploy_*` and restarts
the service.

### Re-deploy a previous SHA

```
gh workflow run deploy-prod -f sha=<previous-good-sha>
```

The `build` job re-publishes the tarball under that SHA, then the normal
`deploy-prod` job redeploys (still gated on approval).

### Manual S3 + SSM (last resort)

`s3://kalshibot4-staging/main/<sha>.tar.gz` contains every production-deployed
SHA. To redeploy by hand:

```
aws ssm send-command \
  --instance-ids <id> \
  --document-name AWS-RunShellScript \
  --parameters 'commands=[
    "set -e; T=$(mktemp -d); aws s3 cp s3://kalshibot4-staging/main/<sha>.tar.gz $T/k.tar.gz; tar -xzf $T/k.tar.gz -C $T scripts/deploy/deploy_prod.sh; bash $T/scripts/deploy/deploy_prod.sh <role> <sha> <md5>"
  ]'
```

---

## Drift detection

`scripts/ops/drift_check.sh` runs every 6 hours via `kb4-drift-check.timer`:

1. Computes a stable hash of `/opt/kalshibot4/src` (all `.py`, sorted, sha256)
2. Reads `/opt/kalshibot4/.git_sha`
3. Shallow-clones `CharlesC63/KalshiBot4` at that SHA, computes the same hash
4. Compares. If different, writes:
   - `/var/lib/kb4/drift_state.json` (status + list of differing files)
   - Appends a JSON line to `/var/log/kb4_drift.log`
   - CloudWatch metric `KalshiBot4 / kb4.drift.detected` = `1`
5. Exits non-zero.

The user (Charles) should set up a CloudWatch alarm:

```
Namespace: KalshiBot4
Metric:    kb4.drift.detected
Statistic: Maximum over 1h
Threshold: >= 1
Action:    SNS topic of choice (Slack, email, PagerDuty, ...)
```

This was deferred to operator setup because the agent's CloudWatch role is
metric-publish only, not alarm-create.

Install the timer (idempotent, done by SSM during the first deploy):

```
sudo /opt/kalshibot4/scripts/ops/install_drift_check.sh
```

---

## Hard rules (per operator policy 2026-05-26)

1. **Do NOT edit `/opt/kalshibot4` by hand.** Period. The drift check will
   catch you within 6 hours; the on-call rotation will not be amused.
2. Do NOT modify trading decision logic, `_band_kelly_mult`, `emos_edge.py`,
   `conviction.py`, the v1 fitter, or alpha-watchdog without explicit operator
   sign-off documented in `kb4_audit/SESSION_PERSISTENT_LOG.md`.
3. Do NOT touch the runtime constants in `/etc/kb4/kb4.env` (DRY_RUN,
   MAX_EDGE_ABS, MID_PROB_LO, MIN_NET_EDGE, KALSHI_TAKER_FEE,
   REDIS_TTL_ENSEMBLE) through this pipeline. They live outside the
   deployable tarball on purpose.
4. Miner suite stays disabled. PRISM stays out.

---

## Known pre-existing test collection failures (NOT a deploy gate)

The 2026-05-26 remediation merged the prod-snapshot state into main as-is.
Four test files fail at collection time on that snapshot:

| Test file                                          | Missing symbol                                |
|----------------------------------------------------|-----------------------------------------------|
| `tests/agents/alpha_miner/test_weekly_regen.py`    | `FACTORY_WEEKLY_REGEN_PROMOTED` (prometheus)  |
| `tests/agents/emos_refit/test_fit.py`              | `BoundPegRejected`                            |
| `tests/agents/orchestrator/test_weekly_deep_refit.py` | `HOLDOUT_DAYS`                              |
| `tests/agents/trading/test_kelly_dampeners.py`     | `_band_kelly_mult` (held in `decision_pipeline`) |

These are pre-existing test/code drift, **not** introduced by the CI/CD
remediation, and Quant 3's validation report (`incident_2026_05_26/quant3_validation_report.md`)
explicitly excludes them from the PR #119 acceptance gate. The CI test job
(`.github/workflows/test.yml`) runs the rest of the suite. A separate
cleanup workstream should either implement the missing symbols or delete the
stale tests; do **not** combine that with deploy-pipeline changes.

---

## Reference

- Drift forensics: `kb4_audit/incident_2026_05_26/track_c_drift_root_cause.md`
- PR #119 validation: `kb4_audit/incident_2026_05_26/quant3_validation_report.md`
- This task's report:  `kb4_audit/incident_2026_05_26/dev4_cicd_report.md`
- Archive of old main: branch `archive/main-pre-2026-05-26`,
  tag `archive/main-pre-2026-05-26-tag` (both at commit `193a56e`)

---

## Drift-check PAT (Secrets Manager)

`scripts/ops/drift_check.sh` clones the repo at the recorded `.git_sha` to
compute a reference hash. Because the repo is private, it needs a GitHub PAT:

- **Secret name (default):** `kb4/drift-check/github-pat` (override with
  `KB4_DRIFT_PAT_SECRET` env).
- **Secret value:** JSON `{"github_pat":"ghp_..."}`
- **PAT scope:** fine-grained, **Contents: Read** on `CharlesC63/KalshiBot4`.

The EC2 instance roles (`kalshibot4-staging-trading`,
`kalshibot4-staging-ingestion`) have read access to this secret via the
managed policy `kalshibot4-staging-secrets-read`.

To rotate the PAT:

```bash
aws secretsmanager put-secret-value \
  --secret-id kb4/drift-check/github-pat \
  --secret-string '{"github_pat":"ghp_new_value"}'
```

No EC2 restart needed — the script reads the secret on each run.
