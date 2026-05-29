locals {
  name_prefix = "${var.project}-${terraform.workspace}"
  bucket_name = var.s3_bucket_suffix == "" ? local.name_prefix : "${local.name_prefix}-${var.s3_bucket_suffix}"
}

module "network" {
  source = "./modules/network"

  name_prefix        = local.name_prefix
  vpc_cidr           = var.vpc_cidr
  availability_zones = var.availability_zones
}

module "s3" {
  source = "./modules/s3"

  bucket_name = local.bucket_name
}

# Cross-region replication for the source S3 bucket. Off by default —
# flip `enable_replication=true` in staging.tfvars (and run apply with
# operator approval) to provision the DR bucket + replication role.
# See docs/runbooks/failover_runbook.md §4b for how the DR bucket is used
# during a region outage.
data "aws_caller_identity" "current" {}

module "s3_replication" {
  source = "./modules/s3_replication"
  count  = var.enable_replication ? 1 : 0

  providers = {
    aws    = aws
    aws.dr = aws.dr
  }

  source_bucket_name = module.s3.bucket_name
  dr_region          = var.dr_region
}

# ECR registry replication. Account-level config, takes effect on the
# next push to any matching repo. Same on/off toggle as S3.
module "ecr_replication" {
  source = "./modules/ecr_replication"
  count  = var.enable_replication ? 1 : 0

  account_id  = data.aws_caller_identity.current.account_id
  dr_region   = var.dr_region
  repo_prefix = "${local.name_prefix}-"
}

# Redis Cloud (external managed Redis, public internet) — replaces the
# VPC-internal ElastiCache that used to live here. The REDIS_URL value is
# stored in Secrets Manager (encrypted, versioned) and also injected directly
# into agent env vars. Keeping both lets us rotate by updating only the
# variable + re-deploying, while tooling that only reads Secrets Manager
# (manual ops scripts, Grafana, etc.) still has a single source of truth.
module "secrets" {
  source = "./modules/secrets"

  name_prefix = local.name_prefix
  redis_url   = var.redis_url
}

module "iam" {
  source = "./modules/iam"

  name_prefix   = local.name_prefix
  s3_bucket_arn = module.s3.bucket_arn
  secret_arns   = module.secrets.secret_arns
}

module "observability" {
  source = "./modules/observability"

  name_prefix        = local.name_prefix
  log_retention_days = var.log_retention_days

  # P0.7 observability alarms publish to kb4-alerts. Thresholds use the module
  # defaults; override per-workspace in *.tfvars if needed.
  alerts_sns_topic_arn = var.alerts_sns_topic_arn
}

# Grafana admin password — generated once per workspace, persisted in
# Secrets Manager so ops can look it up (`aws secretsmanager get-secret-value
# --secret-id <prefix>/grafana_admin_password`). The plaintext is also
# interpolated into the ingestion user_data, which is only readable from
# inside the instance (IMDSv2 required) and from Terraform state.
resource "random_password" "grafana_admin" {
  length  = 24
  special = false
}

resource "aws_secretsmanager_secret" "grafana_admin" {
  name        = "${local.name_prefix}/grafana_admin_password"
  description = "Admin password for the Grafana instance on Agent 1's box. Reach Grafana via SSM port forwarding to 127.0.0.1:3000."
}

resource "aws_secretsmanager_secret_version" "grafana_admin" {
  secret_id     = aws_secretsmanager_secret.grafana_admin.id
  secret_string = random_password.grafana_admin.result
}

locals {
  ingestion_user_data = templatefile("${path.module}/templates/observability_userdata.sh.tpl", {
    grafana_admin_password = random_password.grafana_admin.result
  })
}

module "ingestion" {
  source = "./modules/ec2_agent"

  name                      = "ingestion"
  name_prefix               = local.name_prefix
  instance_type             = "t3.small"
  subnet_id                 = module.network.public_subnet_ids[0]
  security_group_ids        = [module.network.app_security_group_id]
  iam_instance_profile_name = module.iam.ec2_instance_profile_names["ingestion"]
  metrics_port              = 9101
  log_group_name            = module.observability.log_group_names["ingestion"]
  user_data                 = local.ingestion_user_data
}

# Other agents push metrics to the pushgateway running on Agent 1. Root
# ignores `var.prometheus_pushgateway_url` when non-empty (escape hatch for
# pointing at an external gateway during an outage).
locals {
  pushgateway_url = var.prometheus_pushgateway_url != "" ? var.prometheus_pushgateway_url : "http://${module.ingestion.private_ip}:9091"
}

module "trading" {
  source = "./modules/ec2_agent"

  name                      = "trading"
  name_prefix               = local.name_prefix
  instance_type             = "t3.medium"
  subnet_id                 = module.network.public_subnet_ids[0]
  security_group_ids        = [module.network.app_security_group_id]
  iam_instance_profile_name = module.iam.ec2_instance_profile_names["trading"]
  metrics_port              = 9102
  log_group_name            = module.observability.log_group_names["trading"]
}

# Shared ECR repository for both Lambda agents (emos_refit, decay_monitor).
# Same image content, different `image_config.command` per function — see
# modules/lambda_agent/main.tf.
resource "aws_ecr_repository" "lambdas" {
  name                 = "${local.name_prefix}-lambdas"
  image_tag_mutability = "MUTABLE"

  image_scanning_configuration {
    scan_on_push = true
  }
}

resource "aws_ecr_lifecycle_policy" "lambdas" {
  repository = aws_ecr_repository.lambdas.name

  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "Keep the 10 most recent images; expire the rest."
      selection = {
        tagStatus   = "any"
        countType   = "imageCountMoreThan"
        countNumber = 10
      }
      action = { type = "expire" }
    }]
  })
}

locals {
  lambda_image_uri = "${aws_ecr_repository.lambdas.repository_url}:${var.lambda_image_tag}"
}

module "emos_refit" {
  source = "./modules/lambda_agent"

  name           = "emos_refit"
  name_prefix    = local.name_prefix
  handler        = "kalshibot4.agents.emos_refit.main.handler"
  image_uri      = local.lambda_image_uri
  role_arn       = module.iam.agent_role_arns["emos_refit"]
  log_group_name = module.observability.log_group_names["emos_refit"]

  schedule_expression = "rate(6 hours)"
  timeout             = 600
  memory_size         = 1024

  vpc_config = {
    subnet_ids         = module.network.private_subnet_ids
    security_group_ids = [module.network.app_security_group_id]
  }

  environment_variables = {
    S3_BUCKET              = module.s3.bucket_name
    REDIS_URL              = var.redis_url
    PROMETHEUS_PUSHGATEWAY = local.pushgateway_url
    # AWS_REGION is reserved by the Lambda runtime and auto-populated.
  }
}

# ECS execution role for the alpha miner task — separate from the task role
# (application perms). Only needs to pull the image and ship logs.
data "aws_iam_policy_document" "alpha_miner_exec_assume" {
  statement {
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["ecs-tasks.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "alpha_miner_exec" {
  name               = "${local.name_prefix}-alpha-miner-exec"
  assume_role_policy = data.aws_iam_policy_document.alpha_miner_exec_assume.json
}

resource "aws_iam_role_policy_attachment" "alpha_miner_exec" {
  role       = aws_iam_role.alpha_miner_exec.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy"
}

resource "aws_ecr_repository" "alpha_miner" {
  name                 = "${local.name_prefix}-alpha-miner"
  image_tag_mutability = "MUTABLE"

  image_scanning_configuration {
    scan_on_push = true
  }
}

resource "aws_ecr_lifecycle_policy" "alpha_miner" {
  repository = aws_ecr_repository.alpha_miner.name

  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "Keep the 10 most recent images; expire the rest."
      selection = {
        tagStatus   = "any"
        countType   = "imageCountMoreThan"
        countNumber = 10
      }
      action = { type = "expire" }
    }]
  })
}

module "alpha_miner" {
  source = "./modules/ecs_alpha_miner"

  name               = "${local.name_prefix}-alpha-miner"
  subnet_ids         = module.network.private_subnet_ids
  security_group_ids = [module.network.app_security_group_id]
  task_role_arn      = module.iam.agent_role_arns["alpha_miner"]
  execution_role_arn = aws_iam_role.alpha_miner_exec.arn
  log_group_name     = "/kalshibot4/alpha_miner"
  aws_region         = var.aws_region
  image              = "${aws_ecr_repository.alpha_miner.repository_url}:${var.alpha_miner_image_tag}"

  env = {
    REDIS_URL              = var.redis_url
    S3_BUCKET              = local.bucket_name
    AWS_REGION             = var.aws_region
    PROMETHEUS_PUSHGATEWAY = local.pushgateway_url
    SLACK_WEBHOOK          = module.secrets.secret_arns["slack_webhook"]
  }
}

# Phase E.1 — slower, more conservative weekly regen of the alpha factory.
# Reuses the alpha_miner image + IAM roles; the only differences are the
# command (entry point) and the cron expression (Sunday 04:00 UTC). The
# script reads 60d of trade history, computes candidate weights, and
# only promotes if walk-forward IC improves >=5% on a 7d holdout.
module "weekly_factory_regen" {
  source = "./modules/ecs_alpha_miner"

  name               = "${local.name_prefix}-weekly-factory-regen"
  subnet_ids         = module.network.private_subnet_ids
  security_group_ids = [module.network.app_security_group_id]
  task_role_arn      = module.iam.agent_role_arns["alpha_miner"]
  execution_role_arn = aws_iam_role.alpha_miner_exec.arn
  log_group_name     = "/kalshibot4/weekly_factory_regen"
  aws_region         = var.aws_region
  image              = "${aws_ecr_repository.alpha_miner.repository_url}:${var.alpha_miner_image_tag}"

  schedule_expression = "cron(0 4 ? * SUN *)"
  command             = ["python", "-m", "kalshibot4.agents.alpha_miner.weekly_regen"]

  env = {
    REDIS_URL              = var.redis_url
    S3_BUCKET              = local.bucket_name
    AWS_REGION             = var.aws_region
    PROMETHEUS_PUSHGATEWAY = local.pushgateway_url
    SLACK_WEBHOOK          = module.secrets.secret_arns["slack_webhook"]
  }
}

module "decay_monitor" {
  source = "./modules/lambda_agent"

  name           = "decay_monitor"
  name_prefix    = local.name_prefix
  handler        = "kalshibot4.agents.decay_monitor.main.handler"
  image_uri      = local.lambda_image_uri
  role_arn       = module.iam.agent_role_arns["decay_monitor"]
  log_group_name = module.observability.log_group_names["decay_monitor"]

  schedule_expression = "rate(1 hour)"
  timeout             = 120
  memory_size         = 512

  vpc_config = {
    subnet_ids         = module.network.private_subnet_ids
    security_group_ids = [module.network.app_security_group_id]
  }

  environment_variables = {
    REDIS_URL              = var.redis_url
    SLACK_WEBHOOK          = module.secrets.secret_arns["slack_webhook"]
    PROMETHEUS_PUSHGATEWAY = local.pushgateway_url
  }
}

# ---------- Auto-response dispatcher (Phase D.5) -------------------------
# Subscribes to kb4-alerts SNS and runs alarm-specific recovery actions.
# Off by default — flip enable_auto_response=true in staging.tfvars to apply.
# See infra/lambdas/auto_response/README.md for the handler matrix and
# the explicit honest gaps (Redis OOM → expand: not feasible since Redis
# is external Redis Cloud, not ElastiCache).

data "aws_caller_identity" "auto_response" {}

module "auto_response" {
  source = "./modules/auto_response"
  count  = var.enable_auto_response ? 1 : 0

  aws_region               = var.aws_region
  account_id               = data.aws_caller_identity.auto_response.account_id
  trading_instance_id      = var.trading_instance_id
  ingestion_instance_id    = var.ingestion_instance_id
  alerts_topic_arn         = var.alerts_sns_topic_arn
  lambda_dlq_url           = var.lambda_dlq_url
  slack_webhook_secret_id  = "${local.name_prefix}/slack_webhook"
  slack_webhook_secret_arn = module.secrets.secret_arns["slack_webhook"]
}
