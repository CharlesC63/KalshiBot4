# `infra/packer/` — KB4 trading-agent AMI build

## What's here

- `kb4-trading.pkr.hcl` — Packer template. Bakes Ubuntu 22.04 + Python 3.11 +
  the repo at a pinned git ref + venv + CloudWatch agent + the
  `kb4-trading.service` systemd unit (left disabled).
- `files/kb4-trading.service` — systemd unit baked in.
- `files/kb4-trading-wrapper.sh` — wrapper that loads the Kalshi PEM into
  `KALSHI_API_SECRET_RSA` before exec'ing the entrypoint.
- `files/firstboot_dr.sh` — cloud-init user-data for a us-west-2 launch.
  Materialises secrets, drops the env file in DRY_RUN mode, starts the
  service.

## Build (NOT executed in this PR — planning only)

```bash
cd infra/packer
packer init kb4-trading.pkr.hcl
packer build \
  -var "git_ref=$(git rev-parse HEAD)" \
  kb4-trading.pkr.hcl
```

The build:

1. Spins up a temporary t3.medium in us-east-1.
2. Installs all dependencies and clones the repo at the given git_ref.
3. Snapshots the EBS volume into an AMI in us-east-1.
4. Copies the AMI to us-west-2 (encrypted snapshot).
5. Tags both copies with `Project=kalshibot4`, `Agent=trading`,
   `GitRef=<sha>`, `BuiltBy=packer`.

## Why bake the repo into the AMI

The bootstrap-from-script approach in `scripts/deploy/ec2_bootstrap.sh`
takes 5–8 minutes for a fresh instance (apt update, deadsnakes PPA install,
pip install of the full ML stack). For DR we need cold-launch in
≤ 2 minutes; baking the repo + venv into the AMI gets us there because
first-boot is reduced to "fetch secrets, write env file, systemctl start".

## What's NOT baked

- **No secrets.** Kalshi keys, Redis URL, Slack webhook, etc. are pulled at
  first-boot from Secrets Manager via the instance role. This is unchanged
  from today's deploy script.
- **No environment-specific config.** The `staging` vs. `prod` distinction
  is set at first-boot via the env file.
- **No Slack credentials, no Redis URL.** Same reason.

## Image lifecycle

- Build a new AMI on every release tag (CI-driven; not in this PR).
- Keep the last 5 AMIs in each region; older ones are deregistered + their
  snapshots deleted by a future Lambda. (Out of scope here; tracked as
  cleanup item in the failover runbook §10.)

## Why this PR doesn't run the build

A packer build creates a real AMI in the account, takes ~10 minutes, and
costs (small) money. The CI integration ("build AMI on tag") is a
follow-up. Reviewing the template in static form is sufficient signal at
this stage.
