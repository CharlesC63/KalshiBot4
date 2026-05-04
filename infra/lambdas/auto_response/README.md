# `infra/lambdas/auto_response`

Single dispatcher Lambda that subscribes to the `kb4-alerts` SNS topic and
runs alarm-specific recovery actions. One Lambda, many handlers — keeps
deploys simple and lets us share helper code (SSM RunCommand, Slack post,
metric publishing) across all responses.

## Why one Lambda, not one-per-alarm

The original task spec floated "an auto-response Lambda for each existing
CloudWatch alarm". With ~50 alarms in the account today (most of them
station-level training-N below-floor signals that are *not* good
auto-response targets), that pattern would create:

- 50 Lambda functions, 50 IAM roles, 50 log groups, 50 alarms-on-alarms
  for the auto-responders themselves.
- Wide variation in code freshness — bug fixes in shared logic (SSM call,
  Slack notification) wouldn't land everywhere.
- Real fan-out latency: each alarm → SNS → its own Lambda. A single
  dispatcher with a route table is faster, simpler, cheaper, and easier
  to test.

So we ship one dispatcher with a routing table mapping AlarmName → handler
function. Adding a new auto-response is one Python function + one entry
in the table.

## Auto-response handler matrix

| Alarm                                 | What it means                          | Handler                                 | Action                                                                                          |
|---------------------------------------|----------------------------------------|-----------------------------------------|-------------------------------------------------------------------------------------------------|
| `kb4-ec2-status-instance`             | Trading instance status check failed   | `restart_trading_instance`              | EC2 reboot + Slack notify; if 3 reboots in 1h → escalate (no auto-action, page).                 |
| `kb4-ec2-status-system`               | Underlying host failed                 | `stop_start_trading_instance`           | Stop+start (forces re-host). Slack notify. Two attempts, then escalate.                          |
| `kb4-trading-no-logs`                 | Bot may be hung                        | `restart_trading_service`               | SSM RunCommand: `systemctl restart kb4-trading.service` + post Slack with last 50 journal lines. |
| `kb4-ingestion-no-logs`               | Ingestion may be hung                  | `restart_ingestion_service`             | Same pattern, ingestion box.                                                                     |
| `kb4-ec2-disk-used`                   | Disk ≥80% on trading                   | `clean_trading_disk`                    | SSM: prune old log files in `/var/log/journal`, `/tmp/kb4_*`. Re-check; if still ≥80% → escalate. |
| `kb4-ec2-mem-used-ingestion`          | RAM ≥90% on ingestion                  | `restart_ingestion_service`             | Restart service to drop leaked memory. Won't auto-resize the instance (would need a stop/start). |
| `kb4-lambda-dlq-depth`                | DLQ has messages                       | `redrive_lambda_dlq`                    | Inspect first message, post to Slack with payload + invoking function. Optional auto-redrive (off by default — opt-in via env var). |
| `kb4-lambda-errors-*`                 | A Lambda is throwing                   | `notify_only`                           | No auto-action; rich Slack notify with error count, recent log link.                             |
| `kb4-emos-undertrained`               | EMOS skipped a refit cycle             | `notify_only`                           | No auto-action; this is data-shape, not infra.                                                   |
| `kb4-training-n-below-floor-*`        | Per-station training depth too low     | `notify_only`                           | No auto-action; covered by the existing manual backfill workflow.                                |
| (default fallback)                    | Anything else                          | `notify_only`                           | Slack-only notify with the raw SNS payload.                                                      |

Patterns that the spec explicitly called out:

- **bot crash → restart** ✓ (`restart_trading_service`, `restart_ingestion_service`).
- **Redis OOM → expand instance** — Redis is **external Redis Cloud** (not
  ElastiCache), so we cannot resize from AWS APIs. Listed as an honest gap;
  `notify_only` for now. If we move to ElastiCache later, this becomes a
  `modify_replication_group_size` handler.
- **S3 ingestion stall → trigger backfill** — covered by
  `kb4-ingestion-no-logs` → restart, plus a separate planned handler
  `trigger_backfill` (left as a stub in the table — wiring it requires
  knowing the existing backfill entrypoint, which lives in
  `scripts/backfill/` and runs as an ECS task).

## Idempotency / loop protection

Every handler:

1. Reads its own action history from a DynamoDB table
   (`kb4-auto-response-history`, table created by the terraform module).
2. Refuses to act if it has already acted on the same alarm within the
   cooldown window (default 15 min) or has triggered ≥3 times in the
   last hour.
3. Always posts to Slack on both action and refusal-to-act.

This prevents the classic anti-pattern: bot is wedged → log alarm fires
→ auto-restart → restart fails the same way → alarm fires again →
restart loop.

## Permissions

The dispatcher's role needs:

- `ssm:SendCommand`, `ssm:GetCommandInvocation` on the two managed
  instances (tag-conditioned).
- `ec2:RebootInstances`, `ec2:StopInstances`, `ec2:StartInstances` on the
  same two instances (resource-arn-conditioned).
- `sqs:ReceiveMessage`, `sqs:DeleteMessage`, `sqs:SendMessage` on the DLQ.
- `dynamodb:GetItem`, `PutItem`, `UpdateItem` on the history table.
- `secretsmanager:GetSecretValue` on the slack_webhook secret.
- Standard CloudWatch Logs basic exec.

All defined in `infra/modules/auto_response/main.tf`.

## Testing

`tests/test_auto_response.py` covers handler routing, idempotency, and
cooldown logic against a mocked `boto3` (no live AWS). See the test file
header for how to add a new alarm handler with full coverage.

## How to add a new auto-response

1. Add a handler function in `handlers.py` taking `(alarm_payload, ctx)`.
2. Register it in the `ROUTES` dict in `dispatcher.py`.
3. Add a unit test in `tests/test_auto_response.py`.
4. Document it in the matrix above.
