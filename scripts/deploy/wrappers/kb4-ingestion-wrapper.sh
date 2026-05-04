#!/bin/bash
# kb4-ingestion-wrapper.sh — same shape as kb4-trading-wrapper.sh but
# with the ingestion agent's secret list (no Kalshi key; needs Synoptic
# token + Open-Meteo API key).
#
# See kb4-trading-wrapper.sh for the design rationale.
set -euo pipefail

REGION="${AWS_REGION:-us-east-1}"
SECRET_PREFIX="${KB4_SECRET_PREFIX:-kalshibot4-staging}"

log() { echo "[kb4-ingestion-wrapper] $*" >&2; }

fetch_secret() {
  aws secretsmanager get-secret-value \
    --region "$REGION" --secret-id "$SECRET_PREFIX/$1" \
    --query SecretString --output text
}

require_secret() {
  local name="$1" var="$2"
  local value
  if ! value="$(fetch_secret "$name")"; then
    log "ERROR: failed to fetch $SECRET_PREFIX/$name; refusing to start"
    exit 11
  fi
  if [[ -z "$value" || "$value" == "PLACEHOLDER_SET_VIA_CONSOLE" ]]; then
    log "ERROR: secret $SECRET_PREFIX/$name is empty/placeholder; refusing to start"
    exit 12
  fi
  printf -v "$var" '%s' "$value"
  export "$var"
}

log "fetching secrets from $SECRET_PREFIX in $REGION"
require_secret redis_url          REDIS_URL
require_secret synoptic_token     SYNOPTIC_TOKEN
require_secret open_meteo_api_key OPEN_METEO_API_KEY

log "secrets loaded; exec-ing kalshibot4-ingestion"
exec /opt/kalshibot4/.venv/bin/kalshibot4-ingestion "$@"
