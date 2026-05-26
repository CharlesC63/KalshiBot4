#!/usr/bin/env bash
# Installs the drift-check systemd timer on the local EC2.
# Idempotent. Run as root via SSM.
set -euo pipefail

SRC_DIR="/opt/kalshibot4/scripts/ops"
SYSD=/etc/systemd/system

[ -f "${SRC_DIR}/kb4-drift-check.service" ] || { echo "service file missing"; exit 1; }
[ -f "${SRC_DIR}/kb4-drift-check.timer"   ] || { echo "timer file missing"; exit 1; }
[ -x "${SRC_DIR}/drift_check.sh"          ] || chmod +x "${SRC_DIR}/drift_check.sh"

install -m 0644 "${SRC_DIR}/kb4-drift-check.service" "${SYSD}/kb4-drift-check.service"
install -m 0644 "${SRC_DIR}/kb4-drift-check.timer"   "${SYSD}/kb4-drift-check.timer"

mkdir -p /var/lib/kb4
touch /var/log/kb4_drift.log

systemctl daemon-reload
systemctl enable --now kb4-drift-check.timer
systemctl status kb4-drift-check.timer --no-pager | head -15
echo "drift-check timer installed."
