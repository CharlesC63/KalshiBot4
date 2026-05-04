# KB4 Trading Bot — us-east-1 → us-west-2 Failover Runbook

**Recovery target:** ≤ 15 minutes from declaration to first trade considered.
**Owner:** Phase D track D.4
**Last updated:** 2026-05-04

This runbook covers a regional outage of the trading agent (`i-0a1a161cc85220ef7`,
us-east-1). The ingestion box is *not* covered here — the trading agent can run
against stale weather data for 60-90 minutes and the markets it serves are sub-hourly
to daily expiry, so ingestion failover is intentionally a separate, lower-urgency
path.

> **STOP.** Before launching anything in us-west-2, confirm us-east-1 is actually
> down (status page + your own EC2 control-plane probe). Two-region drift on the
> trading agent is the single worst failure mode — both regions trying to manage
> the same Kalshi positions will race each other and almost certainly lose money.

## 0. Prerequisites (verify quarterly)

- [ ] AMI `kalshibot4-trading-<git_ref>-*` is replicated to us-west-2 (Packer
      template publishes to both regions in one build).
- [ ] Secrets Manager secrets are replicated to us-west-2 (terraform multi-region
      replica configured in PR D.3 / D.4).
- [ ] S3 bucket `kalshibot4-staging` cross-region-replicates to
      `kalshibot4-staging-dr` in us-west-2 (PR D.3).
- [ ] Redis Cloud endpoint is region-agnostic (Redis Cloud is on us-east-1 by
      default; the failover plan accepts this and assumes Redis is reachable from
      us-west-2 over public internet — same as today). If Redis Cloud itself is
      regional and us-east-1, our state recovery falls back to the S3 risk_state/
      snapshot — see step 4.
- [ ] An IAM instance profile `kalshibot4-staging-trading` exists in us-west-2
      with the same policies as us-east-1 (terraform applied to a `dr` workspace
      OR cross-region role replication).

## 1. Declare the outage (target: T+0 to T+2 min)

1. Confirm via two independent signals before failing over:
   - AWS Health Dashboard or status.aws.amazon.com shows us-east-1 EC2 impaired.
   - `aws --region us-east-1 ec2 describe-instances` from outside the region
     either times out or returns 5xx for ≥ 60 seconds.
2. Page the on-call. Post in `#kb4-alerts` Slack: "Failing trading bot to us-west-2".
3. Note the exact UTC timestamp — this is T+0.

## 2. Stop the primary if reachable (target: T+2 to T+4 min)

The single most important step: **do not let the us-east-1 instance come back
online during failover.** If the instance is reachable at all:

```bash
export AWS_PROFILE=kb4-ops   # SSO; or the kb4-ops-admin keys if SSO is also down
aws --region us-east-1 ec2 stop-instances --instance-ids i-0a1a161cc85220ef7
# If stop-instances itself fails, attempt the SSM kill:
aws --region us-east-1 ssm send-command \
  --instance-ids i-0a1a161cc85220ef7 \
  --document-name AWS-RunShellScript \
  --parameters 'commands=["systemctl stop kb4-trading.service"]'
```

If neither call returns a success, proceed — but mark the instance as
"presumed-running, may resume on region recovery". The first action after
us-east-1 is restored is to stop it before doing anything else (see §7).

## 3. Launch in us-west-2 from AMI (target: T+4 to T+8 min)

We launch a new t3.medium from the latest replicated AMI, with cloud-init
user-data that bootstraps the env file and starts `kb4-trading.service`.

```bash
export AWS_REGION=us-west-2

# Find the latest replicated AMI.
AMI_ID=$(aws ec2 describe-images \
  --filters "Name=tag:Project,Values=kalshibot4" \
            "Name=tag:Agent,Values=trading" \
            "Name=state,Values=available" \
  --query 'reverse(sort_by(Images,&CreationDate))[0].ImageId' \
  --output text)
echo "Using AMI: $AMI_ID"

# Get the DR subnet + SG + instance profile (created by terraform in
# the dr workspace — see infra/modules/ami_dr).
SUBNET_ID=$(aws ssm get-parameter --name /kalshibot4/dr/trading_subnet_id --query Parameter.Value --output text)
SG_ID=$(aws ssm get-parameter --name /kalshibot4/dr/app_security_group_id --query Parameter.Value --output text)
INSTANCE_PROFILE=kalshibot4-staging-trading

aws ec2 run-instances \
  --image-id "$AMI_ID" \
  --instance-type t3.medium \
  --subnet-id "$SUBNET_ID" \
  --security-group-ids "$SG_ID" \
  --iam-instance-profile Name="$INSTANCE_PROFILE" \
  --metadata-options HttpEndpoint=enabled,HttpTokens=required,HttpPutResponseHopLimit=2 \
  --tag-specifications 'ResourceType=instance,Tags=[
    {Key=Name,Value=kalshibot4-staging-trading-dr},
    {Key=Project,Value=kalshibot4},
    {Key=Agent,Value=trading},
    {Key=Environment,Value=staging},
    {Key=Failover,Value=true}
  ]' \
  --user-data file://infra/packer/files/firstboot_dr.sh
```

The first-boot user-data (`firstboot_dr.sh`, in this PR) does:

1. Fetches secrets from us-west-2 Secrets Manager (replicated copies).
2. Writes `/etc/kb4/kb4.env` and `/etc/kb4/kalshi_private_key.pem` (0600).
3. `systemctl enable --now kb4-trading.service`.

The trading bot starts in **DRY_RUN=true** by default for failover (set via the
`DR_FAILOVER` env var injected into the env file). This is intentional — see §6
for the live cutover.

## 4. State recovery (target: T+8 to T+12 min)

### 4a. Redis state (preferred path)

If Redis Cloud is still reachable from us-west-2 (independent of AWS regional
outage), the bot reconnects automatically and reads:

- Open positions hash
- Realised P&L counters
- Per-station EMOS params cache

No action needed.

### 4b. S3 risk_state snapshot (fallback)

If Redis is unreachable, Phase B added a nightly Redis-snapshot dump to
`s3://kalshibot4-staging/risk_state/redis_snapshot_<UTC date>.rdb`. With the
S3 cross-region replication from D.3, the same dump is in
`s3://kalshibot4-staging-dr/risk_state/`.

```bash
LATEST=$(aws s3 ls s3://kalshibot4-staging-dr/risk_state/ \
  | grep redis_snapshot_ | sort | tail -1 | awk '{print $NF}')

aws s3 cp "s3://kalshibot4-staging-dr/risk_state/$LATEST" /tmp/snapshot.rdb

# SSH (SSM) to the new instance and load it. The bot supports a
# --bootstrap-from-rdb flag added in Phase B.
aws --region us-west-2 ssm start-session --target <new-instance-id>
sudo systemctl stop kb4-trading
sudo cp /tmp/snapshot.rdb /var/lib/redis-local/dump.rdb   # only if running local Redis
sudo /opt/kalshibot4/.venv/bin/kalshibot4-trading --bootstrap-from-rdb /tmp/snapshot.rdb --check-only
```

The risk_state snapshot is at most 24h stale. The bot's reconciliation pass
on startup will diff against live Kalshi positions and surface any drift before
considering trades.

## 5. DNS / ELB cutover (target: N/A for trading)

**The trading bot is not behind an ELB or DNS record.** It pushes outbound to
Kalshi over HTTPS and to Slack/Prometheus pushgateway. There is no inbound
endpoint to cut over. This step is a no-op for the trading agent.

If a future ingestion-side dashboard (Grafana) is included in DR scope, the
DNS record `grafana.kalshibot4.internal` (Route53 private zone) would
weight-shift to the us-west-2 ALB — out of scope here.

## 6. Live trading cutover (manual, separate confirmation)

Once the DR bot is healthy in DRY_RUN mode and the operator has visually
confirmed:

- Positions hash matches Kalshi REST `GET /portfolio/positions`.
- Open orders count matches Kalshi.
- P&L counters look sane vs. last known good Slack digest.

Then, and only then, flip live trading on:

```bash
aws --region us-west-2 ssm send-command \
  --instance-ids <new-instance-id> \
  --document-name AWS-RunShellScript \
  --parameters 'commands=[
    "sed -i s/DRY_RUN=true/DRY_RUN=false/ /etc/kb4/kb4.env",
    "systemctl restart kb4-trading.service"
  ]'
```

This separation (technical failover vs. live-trading flip) is the single most
important property of this runbook. Do not collapse them into one step.

## 7. After us-east-1 is restored

1. **Do not start** `i-0a1a161cc85220ef7`. Confirm it is `stopped` (or
   terminate it if there's any chance it could auto-start). Two regions running
   the same trading bot live = bad.
2. Take a final snapshot of the us-east-1 instance for post-mortem.
3. Decide whether to fail back (only if us-west-2 is significantly more expensive
   to leave running, or if the operator is more comfortable in us-east-1). Failback
   is the same procedure in reverse — most importantly, it requires another
   DRY_RUN validation step.
4. Update this runbook with anything that surprised you.

## 8. Time-budget breakdown

| Step                          | Target window | Cumulative |
|-------------------------------|---------------|------------|
| §1 declare                    | T+0 → T+2     | 2 min      |
| §2 stop primary               | T+2 → T+4     | 4 min      |
| §3 launch from AMI            | T+4 → T+8     | 8 min      |
| §4 state recovery             | T+8 → T+12    | 12 min     |
| §6 DRY_RUN validation + flip  | T+12 → T+15   | 15 min     |

The first 12 minutes are scriptable. The final 3 minutes are deliberately
manual (operator visually confirms positions before the live flip).

## 9. Drill schedule

- Quarterly: launch the AMI in us-west-2 in a sandbox VPC, run with
  `DRY_RUN=true` for 30 minutes, verify it can read every replicated secret
  and S3 path. Tear down. Update this runbook.
- Annually: full failover drill on a Saturday. Stop the us-east-1 instance,
  fail over to us-west-2, run live-DRY for 1 hour, then fail back. Note any
  metric that exceeds the 15-minute target.

## 10. Open issues / known gaps

- Ingestion failover is not covered. If us-east-1 is down for > 90 minutes the
  ingestion box also needs DR; punted to a separate Phase E item.
- Redis Cloud regional dependency: we accept that if Redis Cloud's us-east-1
  control plane is down, we run from S3 snapshot only. Considered acceptable
  given the snapshot freshness (≤24h) and the bot's reconciliation pass.
- The Packer build itself is currently manual; CI integration (`packer build`
  on tag) is a follow-up.
- Kalshi rate-limit handling during failover: the reconciliation pass on
  startup makes ~20 REST calls. We do not currently throttle these. At the
  default 60 req/min Kalshi limit this is fine, but worth flagging.
