#!/usr/bin/env bash
# scripts/deploy/deploy_prod.sh
# ---------------------------------------------------------------------------
# Production deploy runner for kalshibot4.
# Invoked on each EC2 by AWS SSM. Idempotent. Self-bootstrapped:
# the GitHub Actions workflow extracts THIS script from the tarball into
# a tempdir and runs it; this script then performs the full deploy into
# /opt/kalshibot4.
#
# Usage:
#   deploy_prod.sh <role> <sha> <expected_md5> [--dry-run | --rollback]
#
#   role           = "ingestion" or "trading" (selects systemd unit)
#   sha            = git SHA being deployed (also used as S3 object key)
#   expected_md5   = md5 of the tarball, published by the workflow
#
#   --dry-run      Download + extract + py_compile, but do NOT replace
#                  /opt/kalshibot4/src and do NOT restart the service.
#                  Useful for verifying without touching live trading.
#   --rollback     Restore the most recent backup under
#                  /opt/kalshibot4/.backup_predeploy_* and restart the service.
#                  Ignores sha/md5 (those args are still required for arg
#                  parity with the normal path; pass any non-empty values).
#
# Invariants honored:
#   - Preserves /opt/kalshibot4/.venv
#   - Never touches /etc/kb4/kb4.env (DRY_RUN, gate constants live there)
#   - Writes /opt/kalshibot4/.git_sha (atomic)
#   - Keeps last 5 backups under /opt/kalshibot4/.backup_predeploy_*
#   - On py_compile / service-active / log-error failure: restore most-recent
#     backup, restart, exit non-zero.
#
# Exit codes:
#   0  success
#   2  md5 mismatch
#   3  py_compile failed (rolled back)
#   4  service not active after restart (rolled back)
#   5  errors found in journal (rolled back)
#   6  invalid args
#   7  rollback completed (only with --rollback, success path returns 0)
# ---------------------------------------------------------------------------

set -euo pipefail

PREFIX=/opt/kalshibot4
S3_BUCKET=kalshibot4-staging
AWS_REGION=us-east-1
LOG_PREFIX="[deploy_prod]"

log() { echo "${LOG_PREFIX} $(date -u +%Y-%m-%dT%H:%M:%SZ) $*"; }
die() { log "FATAL: $*"; exit "${2:-1}"; }

# -------- arg parse --------
[ $# -ge 3 ] || die "usage: deploy_prod.sh <role> <sha> <md5> [--dry-run|--rollback]" 6
ROLE="$1"; SHA="$2"; EXPECTED_MD5="$3"; FLAG="${4:-}"

case "$ROLE" in
  ingestion) UNIT="kb4-ingestion.service" ;;
  trading)   UNIT="kb4-trading.service" ;;
  *) die "role must be 'ingestion' or 'trading' (got: $ROLE)" 6 ;;
esac

case "$FLAG" in
  ""|--dry-run|--rollback) : ;;
  *) die "flag must be empty, --dry-run, or --rollback (got: $FLAG)" 6 ;;
esac

DRY_RUN=0; ROLLBACK=0
[ "$FLAG" = "--dry-run"  ] && DRY_RUN=1
[ "$FLAG" = "--rollback" ] && ROLLBACK=1

log "role=$ROLE unit=$UNIT sha=$SHA md5=$EXPECTED_MD5 dry_run=$DRY_RUN rollback=$ROLLBACK"

# -------- helpers --------
restore_backup() {
  local latest
  latest=$(ls -1dt "${PREFIX}/.backup_predeploy_"* 2>/dev/null | head -1 || true)
  if [ -z "$latest" ]; then
    log "no backup to restore from"
    return 1
  fi
  log "restoring backup: $latest"
  rm -rf "${PREFIX}/src.failed_$(date -u +%Y%m%dT%H%M%SZ)" || true
  mv "${PREFIX}/src" "${PREFIX}/src.failed_$(date -u +%Y%m%dT%H%M%SZ)" || true
  cp -a "$latest/src" "${PREFIX}/src"
  if [ -f "$latest/.git_sha" ]; then
    cp -a "$latest/.git_sha" "${PREFIX}/.git_sha"
  fi
  log "restored. restarting $UNIT"
  systemctl restart "$UNIT"
  return 0
}

verify_service() {
  # Returns 0 if service active + no errors in last 30s journal.
  sleep 30
  if ! systemctl is-active --quiet "$UNIT"; then
    log "service $UNIT NOT active"
    systemctl status "$UNIT" --no-pager -l | tail -40 || true
    return 4
  fi
  log "service $UNIT active. scanning last 30s of journal..."
  local errs
  errs=$(journalctl -u "$UNIT" --since "30 seconds ago" --no-pager 2>/dev/null \
         | grep -E "ERROR|Traceback|ImportError|ValueError" || true)
  if [ -n "$errs" ]; then
    log "ERRORS detected in journal:"
    echo "$errs" | head -20
    return 5
  fi
  log "service $UNIT verified clean"
  return 0
}

# -------- rollback path --------
if [ "$ROLLBACK" = "1" ]; then
  log "rollback requested"
  if restore_backup; then
    verify_service || die "service unhealthy after rollback" 7
    log "rollback complete"
    exit 0
  else
    die "no backup available to roll back to" 7
  fi
fi

# -------- normal path --------
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

TARBALL="${TMP}/kb4.tar.gz"
S3_URI="s3://${S3_BUCKET}/main/${SHA}.tar.gz"

log "downloading $S3_URI"
aws s3 cp "$S3_URI" "$TARBALL" --region "$AWS_REGION" --quiet

ACTUAL_MD5=$(md5sum "$TARBALL" | awk '{print $1}')
if [ "$ACTUAL_MD5" != "$EXPECTED_MD5" ]; then
  die "md5 mismatch: expected $EXPECTED_MD5 got $ACTUAL_MD5" 2
fi
log "md5 verified: $ACTUAL_MD5"

# Extract into staging dir under PREFIX (not in /tmp — keeps it on same fs as
# target for atomic mv, and avoids cross-device-link errors).
STAGE="${PREFIX}/.deploy_stage_$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$STAGE"
tar -xzf "$TARBALL" -C "$STAGE"
log "extracted tarball to $STAGE"

# -------- py_compile sanity check --------
log "running py_compile across $STAGE/src ..."
COMP_LOG=$(mktemp)
if ! find "$STAGE/src" -type f -name '*.py' -print0 \
      | xargs -0 -n50 python3 -m py_compile 2>"$COMP_LOG"; then
  log "py_compile FAILED:"
  head -50 "$COMP_LOG"
  rm -rf "$STAGE"
  die "py_compile failed (NO CHANGE TO PROD)" 3
fi
log "py_compile clean across $(find "$STAGE/src" -type f -name '*.py' | wc -l) files"

# -------- dry-run: stop here --------
if [ "$DRY_RUN" = "1" ]; then
  log "DRY RUN: skipping backup/replace/restart. staging left at $STAGE"
  echo "dry_run_ok sha=$SHA md5=$ACTUAL_MD5 stage=$STAGE"
  exit 0
fi

# -------- backup current /opt/kalshibot4/src --------
TS=$(date -u +%Y%m%dT%H%M%SZ)
BACKUP="${PREFIX}/.backup_predeploy_${TS}"
mkdir -p "$BACKUP"
if [ -d "${PREFIX}/src" ]; then
  cp -a "${PREFIX}/src" "$BACKUP/src"
fi
if [ -f "${PREFIX}/.git_sha" ]; then
  cp -a "${PREFIX}/.git_sha" "$BACKUP/.git_sha"
fi
log "backed up /opt/kalshibot4/src -> $BACKUP"

# Trim old backups (keep most recent 5).
ls -1dt "${PREFIX}/.backup_predeploy_"* 2>/dev/null | tail -n +6 \
  | xargs -r rm -rf
log "old backups trimmed (keeping last 5)"

# -------- replace /opt/kalshibot4/src --------
# We do a swap, not an in-place overwrite, to keep the change as atomic as
# possible. Files not under src/ (scripts/, pyproject.toml, etc.) are merged
# in place — these have small footprint and don't affect live decision logic.
if [ -d "$STAGE/src" ]; then
  OLDSRC="${PREFIX}/src.old_${TS}"
  if [ -d "${PREFIX}/src" ]; then
    mv "${PREFIX}/src" "$OLDSRC"
  fi
  mv "$STAGE/src" "${PREFIX}/src"
  rm -rf "$OLDSRC" || true
  log "replaced /opt/kalshibot4/src"
fi

# Sync other deployable assets (scripts/, pyproject.toml, Makefile, requirements*.txt,
# VERSION). Anything not in the tarball is untouched. /etc/kb4/kb4.env and .venv are
# never inside the tarball by construction.
for path in scripts pyproject.toml Makefile VERSION; do
  if [ -e "$STAGE/$path" ]; then
    rm -rf "${PREFIX:?}/$path"
    cp -a "$STAGE/$path" "${PREFIX}/$path"
  fi
done
# requirements*.txt (glob — copy any matches)
shopt -s nullglob
for r in "$STAGE"/requirements*.txt; do
  cp -a "$r" "${PREFIX}/"
done
shopt -u nullglob

# -------- write .git_sha atomically --------
echo "$SHA" > "${PREFIX}/.git_sha.new"
mv "${PREFIX}/.git_sha.new" "${PREFIX}/.git_sha"
log "wrote /opt/kalshibot4/.git_sha = $SHA"

# Cleanup stage dir.
rm -rf "$STAGE"

# -------- restart service --------
log "restarting $UNIT"
systemctl restart "$UNIT"

# -------- verify --------
if ! verify_service; then
  rc=$?
  log "post-restart verification FAILED (rc=$rc). rolling back."
  restore_backup || log "rollback also failed — MANUAL INTERVENTION REQUIRED"
  exit "$rc"
fi

log "deploy SUCCESS: sha=$SHA role=$ROLE unit=$UNIT"
echo "deploy_ok sha=$SHA role=$ROLE md5=$ACTUAL_MD5"
exit 0
