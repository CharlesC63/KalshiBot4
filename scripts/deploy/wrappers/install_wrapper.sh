#!/bin/bash
# install_wrapper.sh
#
# Idempotent installer for the Phase D.2 wrapper-based deploy. Run on a
# target instance (trading or ingestion) to switch from the legacy
# bootstrap-style setup to the wrapper-style setup.
#
# DRY RUN by default — pass `--apply` to actually swap. The dry run prints
# the diff between the current state and the target state and bails.
#
# This script is the user-confirmed cutover for D.2. The PR review can
# eyeball it; the operator runs it via SSM RunCommand on a single instance
# at a time.

set -euo pipefail

AGENT_NAME="${AGENT_NAME:-}"
APPLY=false
for arg in "$@"; do
  case "$arg" in
    --apply) APPLY=true ;;
    --agent=*) AGENT_NAME="${arg#--agent=}" ;;
  esac
done

if [[ -z "$AGENT_NAME" ]]; then
  echo "Usage: AGENT_NAME=trading $0 [--apply]" >&2
  exit 64
fi
if [[ "$AGENT_NAME" != "trading" && "$AGENT_NAME" != "ingestion" ]]; then
  echo "AGENT_NAME must be 'trading' or 'ingestion'" >&2
  exit 64
fi

log() { echo "[install-wrapper:$AGENT_NAME] $*"; }

REPO_ROOT="${REPO_ROOT:-/opt/kalshibot4}"
SRC_DIR="$REPO_ROOT/scripts/deploy/wrappers"
WRAPPER_BIN="/usr/local/bin/kb4-${AGENT_NAME}-wrapper"
SERVICE="/etc/systemd/system/kb4-${AGENT_NAME}.service"
NONSECRET_ENV=/etc/kb4/kb4.env.nonsecret

if [[ "$APPLY" == false ]]; then
  log "DRY RUN — pass --apply to actually swap. Plan:"
  log "  1) install $SRC_DIR/kb4-${AGENT_NAME}-wrapper.sh -> $WRAPPER_BIN (0755)"
  log "  2) install $SRC_DIR/kb4-${AGENT_NAME}.service     -> $SERVICE       (0644)"
  log "  3) write   $NONSECRET_ENV from current /etc/kb4/kb4.env minus secret keys"
  log "  4) systemctl daemon-reload"
  log "  5) systemctl restart kb4-${AGENT_NAME}.service"
  log "  6) verify systemd reports service active for 30s; if not, roll back"
  log "Current files (for diff awareness):"
  ls -la "$WRAPPER_BIN" "$SERVICE" "$NONSECRET_ENV" 2>/dev/null || true
  exit 0
fi

log "APPLYING. Backups go to /etc/kb4/backups/$(date +%Y%m%dT%H%M%SZ)/"
BACKUP_DIR="/etc/kb4/backups/$(date +%Y%m%dT%H%M%SZ)"
mkdir -p "$BACKUP_DIR"

# Backup current files before touching anything.
[[ -f "$SERVICE" ]] && cp -p "$SERVICE" "$BACKUP_DIR/" || true
[[ -f /etc/kb4/kb4.env ]] && cp -p /etc/kb4/kb4.env "$BACKUP_DIR/" || true

# 1) install wrapper script
install -m 0755 "$SRC_DIR/kb4-${AGENT_NAME}-wrapper.sh" "$WRAPPER_BIN"

# 2) install systemd unit
install -m 0644 "$SRC_DIR/kb4-${AGENT_NAME}.service" "$SERVICE"

# 3) write non-sensitive env file from existing kb4.env
mkdir -p /etc/kb4
{
  echo "# Non-sensitive env, written by install_wrapper.sh."
  echo "# Secrets are pulled by the wrapper from Secrets Manager at every start."
  if [[ -f /etc/kb4/kb4.env ]]; then
    grep -E '^(AWS_REGION|S3_BUCKET|PROMETHEUS_PUSHGATEWAY|LOG_LEVEL|DRY_RUN|KELLY_FRACTION|MIN_CONVICTION|MIN_EDGE_PCT|KB4_SECRET_PREFIX)=' /etc/kb4/kb4.env || true
  else
    echo "AWS_REGION=us-east-1"
    echo "LOG_LEVEL=INFO"
    echo "DRY_RUN=true"
  fi
} > "$NONSECRET_ENV"
chmod 0644 "$NONSECRET_ENV"

log "non-sensitive env file written:"
cat "$NONSECRET_ENV"

# 4-5) reload + restart
systemctl daemon-reload
systemctl restart "kb4-${AGENT_NAME}.service"

# 6) verify it stays up for 30s
sleep 30
if ! systemctl is-active --quiet "kb4-${AGENT_NAME}.service"; then
  log "ERROR: service failed to stay active for 30s. Rolling back."
  cp -p "$BACKUP_DIR/kb4-${AGENT_NAME}.service" "$SERVICE" 2>/dev/null || true
  systemctl daemon-reload
  systemctl restart "kb4-${AGENT_NAME}.service" || true
  log "rolled back to backup at $BACKUP_DIR"
  exit 1
fi

log "OK. Service has been active for 30s after wrapper swap."
log "Recent logs:"
journalctl -u "kb4-${AGENT_NAME}.service" --no-pager -n 30 || true
