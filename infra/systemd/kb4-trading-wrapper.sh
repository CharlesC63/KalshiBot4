#!/bin/bash
set -e
export KALSHI_API_SECRET_RSA="$(cat /etc/kb4/kalshi_private_key.pem)"
exec /opt/kalshibot4/.venv/bin/kb4-run-trading "$@"
