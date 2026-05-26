#!/usr/bin/env bash
# scripts/ops/drift_check.sh
# ---------------------------------------------------------------------------
# Detect drift between /opt/kalshibot4/src and the git SHA recorded in
# /opt/kalshibot4/.git_sha.
#
# Strategy:
#   1. Compute a stable hash of /opt/kalshibot4/src (all .py files, sorted by
#      path, sha256 each, then sha256 of the concatenated list).
#   2. Read the recorded SHA from /opt/kalshibot4/.git_sha.
#   3. In a temp clone of the GitHub repo at that SHA, compute the same hash
#      over the corresponding src/ subtree.
#   4. On mismatch, write a list of differing files to a state file,
#      append a JSON record to /var/log/kb4_drift.log, optionally publish a
#      CloudWatch metric, and exit non-zero.
#
# Designed to be run as a systemd timer every 6 hours.
#
# Required env (or sensible defaults):
#   KB4_REPO        defaults to https://github.com/CharlesC63/KalshiBot4
#   KB4_STATE_FILE  defaults to /var/lib/kb4/drift_state.json
#   KB4_LOG_FILE    defaults to /var/log/kb4_drift.log
#   AWS_REGION      defaults to us-east-1
#   KB4_CW_NAMESPACE defaults to KalshiBot4 (CloudWatch namespace)
#   KB4_CW_DISABLE   set to "1" to skip CloudWatch put-metric-data
# ---------------------------------------------------------------------------

set -euo pipefail

# Disable git's auto-GC: with partial/shallow clones, gc spawns background
# pack-objects processes that survive past the trap cleanup. Suppress them.
export GIT_CONFIG_COUNT=1
export GIT_CONFIG_KEY_0=gc.auto
export GIT_CONFIG_VALUE_0=0

PREFIX=/opt/kalshibot4
REPO_URL="${KB4_REPO:-https://github.com/CharlesC63/KalshiBot4}"
STATE="${KB4_STATE_FILE:-/var/lib/kb4/drift_state.json}"
LOGF="${KB4_LOG_FILE:-/var/log/kb4_drift.log}"
AWS_REGION="${AWS_REGION:-us-east-1}"
NS="${KB4_CW_NAMESPACE:-KalshiBot4}"

mkdir -p "$(dirname "$STATE")" "$(dirname "$LOGF")"

ts() { date -u +%Y-%m-%dT%H:%M:%SZ; }
log() { echo "[drift_check $(ts)] $*"; }

publish_metric() {
  # publish_metric <value 0|1>
  local v="$1"
  if [ "${KB4_CW_DISABLE:-0}" = "1" ]; then
    return 0
  fi
  if ! command -v aws >/dev/null 2>&1; then
    log "aws cli not present, skipping CloudWatch publish"
    return 0
  fi
  aws cloudwatch put-metric-data \
    --region "$AWS_REGION" \
    --namespace "$NS" \
    --metric-name kb4.drift.detected \
    --value "$v" \
    --unit Count \
    --timestamp "$(ts)" 2>/dev/null || log "cloudwatch publish failed (non-fatal)"
}

if [ ! -f "${PREFIX}/.git_sha" ]; then
  log "ERROR: ${PREFIX}/.git_sha missing — cannot determine expected SHA"
  echo '{"status":"unknown","reason":"missing_git_sha","ts":"'$(ts)'"}' \
    | tee "$STATE" >> "$LOGF"
  publish_metric 1
  exit 2
fi
EXPECTED=$(tr -d '[:space:]' < "${PREFIX}/.git_sha")
log "expected SHA: $EXPECTED"

# 1) Local hash.
LOCAL_HASH=$(cd "${PREFIX}" && find src -type f -name '*.py' -not -path '*/.backup_*/*' -not -path '*/__pycache__/*' | LC_ALL=C sort \
            | xargs sha256sum | sha256sum | awk '{print $1}')
log "local hash:  $LOCAL_HASH"

# 2) Clone repo at expected SHA (shallow).
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
# Fetch PAT from Secrets Manager (2026-05-26: repo is private).
# PAT must have Contents:Read on the repo. Secret JSON: {"github_pat":"ghp_..."}
PAT=$(aws secretsmanager get-secret-value \
  --region "$AWS_REGION" \
  --secret-id "${KB4_DRIFT_PAT_SECRET:-kb4/drift-check/github-pat}" \
  --query SecretString --output text 2>/dev/null \
  | python3 -c 'import sys,json; print(json.load(sys.stdin)["github_pat"])' 2>/dev/null) || {
    log "ERROR: could not fetch GitHub PAT from Secrets Manager"
    publish_metric 1
    exit 2
}
AUTH_URL="https://x-access-token:${PAT}@${REPO_URL#https://}"
log "fetching $REPO_URL@$EXPECTED into $TMP"
# Shallow init + fetch only the specific commit, then check out.
# (Earlier --filter=blob:none + git checkout caused gc.auto to spawn
# pack-objects processes that hung past the trap cleanup.)
mkdir -p "$TMP/repo"
git -C "$TMP/repo" init --quiet
git -C "$TMP/repo" remote add origin "$AUTH_URL"
git -C "$TMP/repo" fetch --quiet --depth=1 origin "$EXPECTED" \
  || { log "fetch SHA failed"; publish_metric 1; exit 2; }
git -C "$TMP/repo" checkout --quiet FETCH_HEAD -- src \
  || { log "checkout src failed"; publish_metric 1; exit 2; }

REPO_HASH=$(cd "$TMP/repo" && find src -type f -name '*.py' -not -path '*/.backup_*/*' -not -path '*/__pycache__/*' | LC_ALL=C sort \
           | xargs sha256sum | sha256sum | awk '{print $1}')
log "repo hash:   $REPO_HASH"

if [ "$LOCAL_HASH" = "$REPO_HASH" ]; then
  log "NO DRIFT"
  {
    printf '{"status":"clean","sha":"%s","hash":"%s","ts":"%s"}\n' \
      "$EXPECTED" "$LOCAL_HASH" "$(ts)"
  } | tee "$STATE" >> "$LOGF"
  publish_metric 0
  exit 0
fi

# 3) Find which files differ.
log "DRIFT DETECTED — enumerating differing files"
DIFFS=$(
  diff <(cd "$PREFIX"       && find src -type f -name '*.py' -not -path '*/.backup_*/*' -not -path '*/__pycache__/*' | LC_ALL=C sort \
          | xargs sha256sum | awk '{print $2"  "$1}') \
       <(cd "$TMP/repo"     && find src -type f -name '*.py' -not -path '*/.backup_*/*' -not -path '*/__pycache__/*' | LC_ALL=C sort \
          | xargs sha256sum | awk '{print $2"  "$1}') \
  | grep -E "^[<>]" || true
)
DIFF_FILES=$(printf '%s\n' "$DIFFS" | awk '/^[<>]/{print $2}' | LC_ALL=C sort -u)
DIFF_COUNT=$(printf '%s\n' "$DIFF_FILES" | grep -c . || true)
log "differing files: $DIFF_COUNT"
printf '%s\n' "$DIFF_FILES" | head -20 | sed 's/^/  /'

# 4) Write state + log + metric.
{
  printf '{"status":"drift","sha":"%s","local_hash":"%s","repo_hash":"%s","diff_count":%s,"ts":"%s","diff_files":[' \
    "$EXPECTED" "$LOCAL_HASH" "$REPO_HASH" "$DIFF_COUNT" "$(ts)"
  printf '%s' "$DIFF_FILES" \
    | awk 'BEGIN{first=1} NF{if(!first)printf","; printf "\"%s\"", $0; first=0}'
  printf ']}\n'
} | tee "$STATE" >> "$LOGF"
publish_metric 1
exit 1
