# `infra/modules/s3_replication`

Cross-region replication for the KB4 S3 bucket. Default DR region is
`us-west-2`. Off by default — gated by `var.enable_replication` in the
root module so this PR can land without flipping replication on.

## What it provisions

- A destination bucket `<source>-dr` in the DR region (versioning, SSE-S3,
  public-block, same lifecycle as source).
- An IAM role + policy that S3 replication assumes to read source / write
  destination.
- A bucket-replication configuration on the *source* bucket replicating
  every prefix as STANDARD_IA storage class with delete-marker replication.

## How to enable

```hcl
# infra/staging.tfvars
enable_replication = true
```

Then `terraform plan` (review the destination bucket name + replication
role!) and `terraform apply`.

## How to verify after apply

```bash
aws s3api get-bucket-replication --bucket kalshibot4-staging
aws s3 ls s3://kalshibot4-staging-dr/ --region us-west-2
# Touch a small file in source, watch it appear in dest within ~1 minute.
echo "$(date)" > /tmp/repl-test.txt
aws s3 cp /tmp/repl-test.txt s3://kalshibot4-staging/replication-test/
sleep 90
aws s3 ls s3://kalshibot4-staging-dr/replication-test/ --region us-west-2
```

## Cost note

Replication doubles storage cost on replicated objects, plus inter-region
data transfer ($0.02/GB out of us-east-1). Source bucket lifecycle moves
items to STANDARD_IA at 30d → Glacier at 90d; destination uses the same
lifecycle so cold tiering applies on both sides.

## Why we don't replicate to KMS

Source bucket is SSE-S3 (AES256). Destination matches. If a future PR
moves source to SSE-KMS, this module needs the destination KMS key arn
plus the replication role needs `kms:Decrypt` on source key + `kms:Encrypt`
on dest key. Not in scope today.
