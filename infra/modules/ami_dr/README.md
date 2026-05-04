# `infra/modules/ami_dr` — DR-region scaffolding for the trading AMI

This module is **a stub**, intentionally not wired into `infra/main.tf` yet.

## Why a stub

The Phase D.4 PR keeps a deliberate blast-radius cap: nothing in this PR can
provision a live us-west-2 footprint. Standing up a full secondary VPC,
subnets, security groups, and a parallel IAM stack in us-west-2 is a real
chunk of work that deserves its own review and its own apply window. This
stub records exactly what would need to exist, named so the failover runbook
can reference real SSM Parameter Store keys.

## Required follow-up before failover is real

To actually be able to launch the trading AMI in us-west-2 from cold, the
following must exist in us-west-2:

1. **Network** — a VPC with at least one public subnet (mirror of
   `infra/modules/network` against the `dr` workspace, or a smaller
   single-subnet variant given that DR is single-AZ-acceptable for this
   workload).
2. **IAM** — `kalshibot4-staging-trading` instance profile cloned to us-west-2.
   IAM is global so the *role* is reusable, but the *instance profile* is
   region-bound for `RunInstances`. Workaround: re-import the same role into
   a new instance profile in us-west-2.
3. **Secrets Manager** — secrets replicated from us-east-1. Cleanest path:
   add `replica { region = "us-west-2" }` to each `aws_secretsmanager_secret`
   in `infra/modules/secrets/main.tf`. (Out of scope here; tracked as
   follow-up in the D.4 PR description.)
4. **S3** — replication rule us-east-1 → us-west-2 (covered by Phase D.3).
5. **SSM Parameters** — the runbook uses
   `/kalshibot4/dr/trading_subnet_id` and
   `/kalshibot4/dr/app_security_group_id` so the operator's `run-instances`
   call doesn't hard-code IDs.

## Minimal terraform sketch (NOT applied)

```hcl
provider "aws" {
  alias  = "dr"
  region = "us-west-2"
}

module "network_dr" {
  providers = { aws = aws.dr }
  source    = "../network"
  # …mirror of staging…
}

resource "aws_ssm_parameter" "trading_subnet_id" {
  provider = aws.dr
  name     = "/kalshibot4/dr/trading_subnet_id"
  type     = "String"
  value    = module.network_dr.public_subnet_ids[0]
}

resource "aws_ssm_parameter" "app_security_group_id" {
  provider = aws.dr
  name     = "/kalshibot4/dr/app_security_group_id"
  type     = "String"
  value    = module.network_dr.app_security_group_id
}
```

## Honest gap (recorded; not patched in this PR)

Today, with this module unwired, the failover runbook §3 cannot run as
written — there's no DR network. The runbook is correct as a *design*; the
operator should not attempt to actually fail over until the follow-up PR
described above is applied. The packer template + firstboot script + IAM
JSONs from D.1 + the runbook itself are the half of D.4 that's safe to land
without a live us-west-2 footprint.
