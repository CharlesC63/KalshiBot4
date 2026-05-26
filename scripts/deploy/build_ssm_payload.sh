#!/usr/bin/env bash
# scripts/deploy/build_ssm_payload.sh
# ---------------------------------------------------------------------------
# Emits an AWS SSM send-command JSON payload (for --cli-input-json) that
# bootstraps and runs scripts/deploy/deploy_prod.sh on a single EC2.
#
# Usage:
#   ROLE=<ingestion|trading> ./build_ssm_payload.sh \
#       <instance-id> <sha> <md5> <s3-bucket> <aws-region>
#
# Output: JSON on stdout.
#
# The inner script is rendered into a tempfile via heredoc, then JSON-encoded
# with python3 (reading from disk) — this is the only quoting strategy that
# survives multi-line scripts with awk, $1, etc.
#
# SSM on Ubuntu runs commands with /bin/sh (dash). We therefore make the
# bootstrap script itself dash-compatible (POSIX shell only) and let
# deploy_prod.sh use its own bash shebang.
# ---------------------------------------------------------------------------

set -euo pipefail

ROLE="${ROLE:?ROLE env var required (ingestion|trading)}"
INSTANCE="${1:?instance id required}"
SHA="${2:?sha required}"
MD5="${3:?md5 required}"
S3_BUCKET="${4:?s3 bucket required}"
AWS_REGION="${5:?aws region required}"

case "$ROLE" in
  ingestion|trading) : ;;
  *) echo "ROLE must be ingestion or trading" >&2; exit 1 ;;
esac

INNER_FILE=$(mktemp)
trap 'rm -f "$INNER_FILE"' EXIT

# Dash-safe bootstrap (no set -o pipefail, no bashisms).
cat > "$INNER_FILE" <<INNER_EOF
#!/bin/sh
set -eu
T=\$(mktemp -d)
trap 'rm -rf "\$T"' EXIT INT TERM
aws s3 cp s3://${S3_BUCKET}/main/${SHA}.tar.gz "\$T/kb4.tar.gz" --region ${AWS_REGION} --quiet
ACT=\$(md5sum "\$T/kb4.tar.gz" | awk '{print \$1}')
if [ "\$ACT" != "${MD5}" ]; then
  echo "md5_mismatch expected=${MD5} actual=\$ACT" >&2
  exit 2
fi
tar -xzf "\$T/kb4.tar.gz" -C "\$T" scripts/deploy/deploy_prod.sh
chmod +x "\$T/scripts/deploy/deploy_prod.sh"
"\$T/scripts/deploy/deploy_prod.sh" ${ROLE} ${SHA} ${MD5}
INNER_EOF

INSTANCE="$INSTANCE" SHA="$SHA" ROLE="$ROLE" INNER_FILE="$INNER_FILE" \
python3 <<'PYEOF'
import json, os
inner = open(os.environ["INNER_FILE"]).read()
payload = {
  "InstanceIds": [os.environ["INSTANCE"]],
  "DocumentName": "AWS-RunShellScript",
  "Comment": f"kb4 deploy {os.environ['SHA']} ({os.environ['ROLE']})",
  "Parameters": {
    "commands": [inner],
    "executionTimeout": ["600"]
  }
}
print(json.dumps(payload))
PYEOF
