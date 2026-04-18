#!/bin/bash
# Cloud-init for Agent 1 (ingestion) — also runs the Prometheus pushgateway
# and Grafana so the other agents have somewhere to ship metrics + a
# dashboard to inspect them. The ingestion agent itself is installed by a
# follow-up systemd unit (deployed out-of-band; this userdata only lays
# down the observability sidecars).
#
# Access pattern:
#   * Pushgateway on :9091 — other agents push via the VPC
#     (security-group rule opens 9091 within the app SG).
#   * Grafana on :3000 — NOT exposed to the VPC SG; reach it via SSM
#     Session Manager port forwarding:
#       aws ssm start-session --target <instance-id> \
#         --document-name AWS-StartPortForwardingSession \
#         --parameters '{"portNumber":["3000"],"localPortNumber":["3000"]}'
#     then http://localhost:3000 (admin / ${grafana_admin_password}).
set -euo pipefail

# --- Docker Engine + compose plugin --------------------------------------
apt-get update -y
apt-get install -y ca-certificates curl gnupg
install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
chmod a+r /etc/apt/keyrings/docker.asc
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] \
  https://download.docker.com/linux/ubuntu jammy stable" \
  > /etc/apt/sources.list.d/docker.list
apt-get update -y
apt-get install -y docker-ce docker-ce-cli containerd.io docker-compose-plugin

systemctl enable --now docker

# --- SSM Agent (pre-installed on Ubuntu Jammy AMIs but ensure it's up) ---
snap install amazon-ssm-agent --classic || true
systemctl enable --now snap.amazon-ssm-agent.amazon-ssm-agent.service || true

# --- Grafana provisioning: data source + starter dashboard ---------------
mkdir -p /etc/kb4/grafana/provisioning/datasources
mkdir -p /etc/kb4/grafana/provisioning/dashboards
mkdir -p /etc/kb4/grafana/dashboards

cat > /etc/kb4/grafana/provisioning/datasources/prometheus.yml <<'DATASOURCE'
apiVersion: 1
datasources:
  - name: Prometheus
    type: prometheus
    access: proxy
    url: http://prometheus:9090
    isDefault: true
DATASOURCE

cat > /etc/kb4/grafana/provisioning/dashboards/kb4.yml <<'DASHBOARDCFG'
apiVersion: 1
providers:
  - name: kb4
    orgId: 1
    folder: KalshiBot4
    type: file
    options:
      path: /var/lib/grafana/dashboards
DASHBOARDCFG

cat > /etc/kb4/grafana/dashboards/kb4-overview.json <<'DASHBOARD'
{
  "title": "KB4 Agent Overview",
  "schemaVersion": 38,
  "version": 1,
  "refresh": "30s",
  "panels": [
    {
      "type": "stat",
      "title": "Agent errors (5m rate)",
      "targets": [{"expr": "sum by (agent) (rate(kb4_agent_errors_total[5m]))"}],
      "gridPos": {"x": 0, "y": 0, "w": 12, "h": 6}
    },
    {
      "type": "timeseries",
      "title": "EMOS refit CRPS",
      "targets": [{"expr": "kb4_emos_fit_crps"}],
      "gridPos": {"x": 12, "y": 0, "w": 12, "h": 6}
    },
    {
      "type": "timeseries",
      "title": "Alpha signal live IC",
      "targets": [{"expr": "kb4_alpha_live_ic"}],
      "gridPos": {"x": 0, "y": 6, "w": 24, "h": 8}
    }
  ]
}
DASHBOARD

# --- Prometheus scrape config (scrapes pushgateway) ---------------------
mkdir -p /etc/kb4/prometheus
cat > /etc/kb4/prometheus/prometheus.yml <<'PROMCFG'
global:
  scrape_interval: 30s
  evaluation_interval: 30s
scrape_configs:
  - job_name: pushgateway
    honor_labels: true
    static_configs:
      - targets: ['pushgateway:9091']
PROMCFG

# --- docker-compose stack ------------------------------------------------
mkdir -p /etc/kb4/stack
cat > /etc/kb4/stack/docker-compose.yml <<'COMPOSE'
services:
  pushgateway:
    image: prom/pushgateway:v1.9.0
    restart: unless-stopped
    ports:
      - "9091:9091"

  prometheus:
    image: prom/prometheus:v2.54.1
    restart: unless-stopped
    volumes:
      - /etc/kb4/prometheus:/etc/prometheus:ro
      - prometheus_data:/prometheus
    command:
      - --config.file=/etc/prometheus/prometheus.yml
      - --storage.tsdb.path=/prometheus
      - --storage.tsdb.retention.time=15d
    expose:
      - "9090"

  grafana:
    image: grafana/grafana:11.1.4
    restart: unless-stopped
    ports:
      - "127.0.0.1:3000:3000"
    environment:
      - GF_SECURITY_ADMIN_PASSWORD=${grafana_admin_password}
      - GF_USERS_ALLOW_SIGN_UP=false
      - GF_AUTH_ANONYMOUS_ENABLED=false
    volumes:
      - /etc/kb4/grafana/provisioning:/etc/grafana/provisioning:ro
      - /etc/kb4/grafana/dashboards:/var/lib/grafana/dashboards:ro
      - grafana_data:/var/lib/grafana

volumes:
  prometheus_data:
  grafana_data:
COMPOSE

# --- systemd unit: bring the stack up at boot ---------------------------
cat > /etc/systemd/system/kb4-observability.service <<'UNIT'
[Unit]
Description=KB4 observability stack (pushgateway + prometheus + grafana)
Requires=docker.service
After=docker.service

[Service]
Type=oneshot
RemainAfterExit=yes
WorkingDirectory=/etc/kb4/stack
ExecStart=/usr/bin/docker compose up -d
ExecStop=/usr/bin/docker compose down

[Install]
WantedBy=multi-user.target
UNIT

systemctl daemon-reload
systemctl enable --now kb4-observability.service

echo "KB4 observability stack bootstrapped."
