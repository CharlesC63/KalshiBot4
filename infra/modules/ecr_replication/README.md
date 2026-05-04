# `infra/modules/ecr_replication`

ECR registry-level replication. Replicates every repository in the account
whose name starts with `kalshibot4-staging-` (configurable) into the DR
region.

## What it provisions

- One `aws_ecr_replication_configuration` resource (account-level —
  there's no module-managed bucket or role; ECR uses an AWS-managed
  service-linked role behind the scenes).

## Repos in scope today

Verified via `aws ecr describe-repositories`:

- `kalshibot4-staging-lambdas`
- `kalshibot4-staging-alpha-miner`

Both will be replicated to `us-west-2` once enabled.

## How to enable

Same toggle as S3 replication:

```hcl
# infra/staging.tfvars
enable_replication = true
```

`terraform apply`. The replication kicks in on the **next push** —
existing images are not back-filled by AWS automatically. To pre-populate
the DR region, do one no-op push per image you care about (e.g. retag the
existing `:9f65e1b` image and push).

## How to verify

```bash
aws ecr describe-registry --region us-east-1
# Then push something:
docker tag kalshibot4-staging-lambdas:9f65e1b 569016464204.dkr.ecr.us-east-1.amazonaws.com/kalshibot4-staging-lambdas:repl-test
docker push 569016464204.dkr.ecr.us-east-1.amazonaws.com/kalshibot4-staging-lambdas:repl-test
sleep 60
aws ecr describe-images --repository-name kalshibot4-staging-lambdas \
  --region us-west-2 --query 'imageDetails[?imageTags[?contains(@,`repl-test`)]]'
```

## Why this might fail

- The DR-region repository must exist or AWS will create it on first
  replication. ECR creates it with default settings (mutable tags, no
  scan-on-push). If you want scan-on-push on the DR copy, create the
  destination repos explicitly via terraform in the DR provider \u2014 not
  in scope here.
- Lifecycle policies on the source repo do **not** replicate. If we
  prune the last 10 images on source, the DR repo keeps everything
  forever unless we set its own lifecycle. Tracked as a follow-up.
