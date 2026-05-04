# `scripts/deploy/wrappers` — Phase D.2 Secrets Manager runtime fetch

## **DO NOT DEPLOY UNTIL USER VERIFIES.** This branch must be exercised in dry-run on a non-trading instance before any deployment plan is suggested.

## What changes

The current deploy (`scripts/deploy/ec2_bootstrap.sh`) pulls secrets from
AWS Secrets Manager **once at instance bootstrap** and writes them to
`/etc/kb4/kb4.env` (chmod 0600) plus the Kalshi private key to
`/etc/kb4/kalshi_private_key.pem` (chmod 0600). The systemd unit then
reads `/etc/kb4/kb4.env` via `EnvironmentFile=` and a thin shim wrapper
shells out to `cat` the PEM into `KALSHI_API_SECRET_RSA`.

This works, but has three issues:

1. **Disk PEM.** A snapshot of the boot volume = a copy of the Kalshi
   private key. AMIs, EBS snapshots, and accidentally-shared volumes all
   become potential leak vectors.
2. **No rotation flow.** Rotating a secret in Secrets Manager has no
   effect until someone re-runs the bootstrap or copies the new value
   into `/etc/kb4/kb4.env` by hand.
3. **`/etc/kb4/kb4.env` mixes secret + non-secret config.** The whole
   file is 0600 but most of it (S3 bucket name, log level, dry-run
   flag) is fine to be world-readable.

## What this PR does

Introduces a **wrapper-based** start path. Files in this directory:

| File                          | Goes to                                     | Purpose                                                                 |
|-------------------------------|---------------------------------------------|-------------------------------------------------------------------------|
| `kb4-trading-wrapper.sh`      | `/usr/local/bin/kb4-trading-wrapper`        | Pulls secrets from Secrets Manager into env vars at every service start, then `exec`s the bot. PEM never touches disk. |
| `kb4-ingestion-wrapper.sh`    | `/usr/local/bin/kb4-ingestion-wrapper`      | Same pattern for the ingestion agent.                                   |
| `kb4-trading.service`         | `/etc/systemd/system/kb4-trading.service`   | Updated systemd unit. `ExecStart=/usr/local/bin/kb4-trading-wrapper`. Adds `ProtectSystem=strict`, `PrivateTmp=true`. |
| `kb4-ingestion.service`       | `/etc/systemd/system/kb4-ingestion.service` | Same.                                                                   |
| `install_wrapper.sh`          | (run on instance via SSM)                   | Idempotent installer with `--apply` flag. Backs up current files, writes new files, restarts service, verifies 30s of `active`, rolls back on failure. |

After install, a `systemctl restart kb4-trading.service` rotates secrets
end-to-end with no other action.

## Properties

- **Kalshi private key never on disk.** The wrapper holds it in shell
  variable + `export KALSHI_API_SECRET_RSA=...` then `exec`s the bot.
  If the wrapper exits with a fetch failure, no PEM was ever written.
- **Restart = rotate.** Every `systemctl restart` re-fetches every
  secret. If a rotation has happened in Secrets Manager, the new
  values take effect immediately.
- **Fail loudly, never stale.** On Secrets Manager fetch failure
  (network, IAM, missing secret, placeholder value) the wrapper exits
  with a distinct non-zero code and systemd's `Restart=on-failure` will
  retry. We do **not** fall back to a stale on-disk copy.
- **Sanity-check the PEM.** Wrapper validates that `KALSHI_API_SECRET_RSA`
  starts with `-----BEGIN ` to catch put-via-console quoting bugs.
- **Old PEM gets shredded.** First successful start under the new wrapper
  removes `/etc/kb4/kalshi_private_key.pem` if present, so we don't
  carry stale copies forward.
- **Non-sensitive env split.** New file `/etc/kb4/kb4.env.nonsecret`
  (chmod 0644) carries `AWS_REGION`, `S3_BUCKET`, `LOG_LEVEL`, `DRY_RUN`,
  etc. The wrapper sources its own secrets; the non-secret env file is
  consumed by systemd via `EnvironmentFile=`.

## Smoke test (dry-run, before any deployment)

```bash
# On the trading box, as root via SSM:
cd /opt/kalshibot4
git fetch origin phase-d2/secrets-manager-migration
git checkout phase-d2/secrets-manager-migration

# 1) Verify wrapper compiles + can fetch secrets without exec-ing the bot.
KB4_TEST_NO_EXEC=1 bash -c '
  set -e
  source scripts/deploy/wrappers/kb4-trading-wrapper.sh </dev/null \
    && echo "SHOULD NOT REACH HERE — wrapper exec'\''d the bot"
' 2>&1 | head -20
# (Or just grep through the wrapper's `set -x` trace to confirm the
# fetch happened.)

# 2) Run the unit tests in this PR.
pytest tests/test_secrets_wrapper.py -q

# 3) Use the install_wrapper.sh in DRY-RUN mode (no --apply):
sudo AGENT_NAME=trading bash scripts/deploy/wrappers/install_wrapper.sh

# Only after operator review: --apply on ONE instance, watch for 1 hour.
```

## Rollback

`install_wrapper.sh --apply` backs up the current `kb4-<agent>.service`
to `/etc/kb4/backups/<UTC>/` before overwriting and self-rolls-back if
the new service can't stay active for 30 seconds. To roll back manually
later:

```bash
sudo cp /etc/kb4/backups/<UTC>/kb4-trading.service /etc/systemd/system/kb4-trading.service
sudo systemctl daemon-reload
sudo systemctl restart kb4-trading.service
```

The legacy `/etc/kb4/kb4.env` is also backed up; restoring it brings
the old EnvironmentFile path back online.

## Out of scope / follow-ups

- Secrets Manager **rotation Lambdas** for Kalshi API key & RSA private
  key. Real rotation requires re-registering keys with Kalshi, so this
  is a manual workflow until we wire automated rotation.
- Caching secrets in a lambda extension or local file with short TTL —
  not done; we accept one Secrets Manager API call per restart.
- Secrets Manager regional replicas (needed for D.4 us-west-2 failover)
  — tracked as follow-up there.
