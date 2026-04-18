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

module "redis" {
  source = "./modules/redis"

  name_prefix        = local.name_prefix
  node_type          = var.redis_node_type
  subnet_ids         = module.network.private_subnet_ids
  security_group_ids = [module.network.redis_security_group_id]
}

module "secrets" {
  source = "./modules/secrets"

  name_prefix      = local.name_prefix
  redis_auth_token = module.redis.auth_token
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
}

# Agent 5 — Decay Monitor (hourly Lambda).
#
# NOTE: `./modules/lambda_agent` is owned by Agent 3 and may not exist
# yet in this worktree. The module block below is the contract Agent 5
# expects — Agent 3's module must accept these inputs, or this block
# will need a small adapter edit at merge time. Skip `terraform
# validate` locally until Agent 3 lands.
module "decay_monitor" {
  source = "./modules/lambda_agent"

  name                = "${local.name_prefix}-decay-monitor"
  handler             = "kalshibot4.agents.decay_monitor.main.handler"
  role_arn            = module.iam.agent_role_arns["decay_monitor"]
  log_group_name      = module.observability.log_group_names["decay_monitor"]
  subnet_ids          = module.network.private_subnet_ids
  security_group_ids  = [module.network.app_security_group_id]
  schedule_expression = "rate(1 hour)"

  environment_variables = {
    # Redis endpoint is private — Lambda reaches it via the private subnets + app SG.
    REDIS_URL = "redis://${module.redis.primary_endpoint}:${module.redis.port}/0"
    # The webhook URL itself is stored in Secrets Manager; the Lambda role
    # already has read access via the shared `secrets-read` policy. Pass
    # the secret ARN here; the agent resolves it on boot.
    SLACK_WEBHOOK          = module.secrets.secret_arns["slack_webhook"]
    PROMETHEUS_PUSHGATEWAY = var.prometheus_pushgateway_url
  }
}
