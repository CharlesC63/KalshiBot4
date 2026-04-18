# KalshiBot 4.0 infrastructure

Terraform baseline for the five-agent architecture. This is Wave 0 scope —
network, storage, secrets, IAM roles, observability. Per-agent compute
modules (EC2 units, Lambdas, ECS task) land alongside each agent in Wave 1.

## Layout

```
infra/
├── versions.tf            # provider pins
├── providers.tf           # AWS provider + default tags
├── backend.tf             # S3-remote-state + DynamoDB lock
├── variables.tf
├── main.tf                # wires modules
├── outputs.tf
├── staging.tfvars.example   # copy to staging.tfvars and edit
├── prod.tfvars.example      # copy to prod.tfvars and edit
└── modules/
    ├── network/           # VPC, 2-AZ public/private subnets, NAT, SGs
    ├── s3/                # durable-artifact bucket, versioned, tiered
    ├── redis/             # ElastiCache single-node replication group, AUTH
    ├── secrets/           # placeholder Secrets Manager entries + redis_auth
    ├── iam/               # 5 agent roles with least-privilege S3/Secrets
    └── observability/     # CloudWatch log groups per agent
```

## Bootstrap (one-time per AWS account)

The S3 state bucket and DynamoDB lock table must exist before the first
`terraform init`. They are NOT managed by this workspace (that would create
a chicken-and-egg on destroy).

```bash
aws s3api create-bucket --bucket kalshibot4-tfstate --region us-east-1
aws s3api put-bucket-versioning --bucket kalshibot4-tfstate \
    --versioning-configuration Status=Enabled
aws dynamodb create-table --table-name kalshibot4-tflock \
    --attribute-definitions AttributeName=LockID,AttributeType=S \
    --key-schema AttributeName=LockID,KeyType=HASH \
    --billing-mode PAY_PER_REQUEST --region us-east-1
```

## Workflow

```bash
cd infra
cp staging.tfvars.example staging.tfvars   # edit as needed; not committed
terraform init
terraform workspace new staging            # first time only
terraform workspace select staging
terraform plan  -var-file=staging.tfvars
terraform apply -var-file=staging.tfvars
```

Same pattern for `prod` with `prod.tfvars`.

The Makefile exposes shortcuts: `make infra-plan`, `make infra-apply`,
`make infra-destroy` (all default to the staging workspace).

## After first apply

Populate secrets (TF intentionally leaves placeholders so nothing sensitive
lives in tfstate):

```bash
PREFIX=kalshibot4-staging
aws secretsmanager put-secret-value --secret-id $PREFIX/kalshi_api_key     --secret-string "<value>"
aws secretsmanager put-secret-value --secret-id $PREFIX/kalshi_private_key --secret-string "$(cat keys/kalshi_private_key.pem)"
aws secretsmanager put-secret-value --secret-id $PREFIX/synoptic_token     --secret-string "<value>"
aws secretsmanager put-secret-value --secret-id $PREFIX/open_meteo_api_key --secret-string "<value>"
aws secretsmanager put-secret-value --secret-id $PREFIX/slack_webhook      --secret-string "<url>"
```

The Redis AUTH token is already populated from the `redis` module; rotate
by running `terraform apply` again (new random value, stored in
`$PREFIX/redis_auth_token`).

Agents then read their config with something like:

```bash
REDIS_URL=rediss://:$(aws secretsmanager get-secret-value --secret-id $PREFIX/redis_auth_token --query SecretString --output text)@$(terraform output -raw redis_primary_endpoint):6379/0
S3_BUCKET=$(terraform output -raw s3_bucket_name)
```

## Wave 1 hookups (not yet landed)

Each of the following modules will be added in the matching agent's build
task and consumed from `main.tf`:

- `modules/ec2_agent/` — AMI + systemd + CloudWatch agent (ingestion, trading)
- `modules/lambda_agent/` — zip + EventBridge rule (emos_refit, decay_monitor)
- `modules/ecs_alpha_miner/` — ECS task + scheduled rule

They'll reference outputs already exposed here: `agent_role_arns`,
`private_subnet_ids`, `public_subnet_ids`, `app_security_group_id`,
`redis_primary_endpoint`, `s3_bucket_name`, `log_group_names`.
