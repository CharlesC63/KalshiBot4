# One role per agent. Policies follow the plan's least-privilege split:
#
#   ingestion     → S3 read (emos_params, risk_state) + all secrets read
#   trading       → S3 rw (risk_state/, trade_history/) + all secrets read
#   emos_refit    → S3 rw (emos_params/) + Lambda basic exec
#   alpha_miner   → S3 rw (alpha_store/, reports/, trade_history/) + ECS task
#   decay_monitor → S3 read (trade_history/, alpha_store/) + Lambda basic exec
#
# Redis access is ambient via SG + AUTH token (in Secrets Manager) — no
# IAM policy needed for ElastiCache data-plane calls.

locals {
  agents = {
    ingestion     = { trust = "ec2" }
    trading       = { trust = "ec2" }
    emos_refit    = { trust = "lambda" }
    alpha_miner   = { trust = "ecs-tasks" }
    decay_monitor = { trust = "lambda" }
  }

  trust_services = {
    "ec2"       = "ec2.amazonaws.com"
    "lambda"    = "lambda.amazonaws.com"
    "ecs-tasks" = "ecs-tasks.amazonaws.com"
  }
}

data "aws_iam_policy_document" "assume" {
  for_each = local.agents

  statement {
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = [local.trust_services[each.value.trust]]
    }
  }
}

resource "aws_iam_role" "agent" {
  for_each = local.agents

  name               = "${var.name_prefix}-${each.key}"
  assume_role_policy = data.aws_iam_policy_document.assume[each.key].json
}

# Attach Lambda basic exec where applicable (CloudWatch Logs write access).
resource "aws_iam_role_policy_attachment" "lambda_basic" {
  for_each = { for k, v in local.agents : k => v if v.trust == "lambda" }

  role       = aws_iam_role.agent[each.key].name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole"
}

# VPC-attached Lambdas need ec2:CreateNetworkInterface / Describe / Delete
# to manage their ENIs. Both KB4 Lambdas run in the private subnets so they
# can reach Redis + S3 via VPC endpoints.
resource "aws_iam_role_policy_attachment" "lambda_vpc" {
  for_each = { for k, v in local.agents : k => v if v.trust == "lambda" }

  role       = aws_iam_role.agent[each.key].name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AWSLambdaVPCAccessExecutionRole"
}

# SSM so EC2 agents can be reached via Session Manager (no SSH keys).
resource "aws_iam_role_policy_attachment" "ssm" {
  for_each = { for k, v in local.agents : k => v if v.trust == "ec2" }

  role       = aws_iam_role.agent[each.key].name
  policy_arn = "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore"
}

# Scoped S3 policies per agent. Prefix-restricted with s3:* on the bucket.
data "aws_iam_policy_document" "s3_ingestion" {
  # Read v1 + v2 EMOS params (predict path)
  statement {
    actions = ["s3:GetObject"]
    resources = [
      "${var.s3_bucket_arn}/emos_params/*",
      "${var.s3_bucket_arn}/emos_params_v2/*",
    ]
  }
  # Write training samples (consumed by emos_refit Lambda)
  statement {
    actions   = ["s3:PutObject"]
    resources = ["${var.s3_bucket_arn}/training_samples/*"]
  }
  statement {
    actions   = ["s3:ListBucket"]
    resources = [var.s3_bucket_arn]
    condition {
      test     = "StringLike"
      variable = "s3:prefix"
      values = [
        "emos_params/*",
        "emos_params_v2/*",
        "training_samples/*",
      ]
    }
  }
}

data "aws_iam_policy_document" "s3_trading" {
  statement {
    actions = ["s3:GetObject", "s3:PutObject"]
    resources = [
      "${var.s3_bucket_arn}/risk_state/*",
      "${var.s3_bucket_arn}/trade_history/*",
    ]
  }
  statement {
    actions   = ["s3:GetObject"]
    resources = ["${var.s3_bucket_arn}/alpha_store/*"]
  }
  statement {
    actions   = ["s3:ListBucket"]
    resources = [var.s3_bucket_arn]
  }
}

data "aws_iam_policy_document" "s3_emos_refit" {
  # Read training samples (produced by Agent 1 ingestion), read/write
  # legacy v1 + v2 EMOS params.
  statement {
    actions   = ["s3:GetObject"]
    resources = ["${var.s3_bucket_arn}/training_samples/*"]
  }
  statement {
    actions = ["s3:GetObject", "s3:PutObject"]
    resources = [
      "${var.s3_bucket_arn}/emos_params/*",
      "${var.s3_bucket_arn}/emos_params_v2/*",
    ]
  }
  # ListBucket with prefix conditions for each directory the refit reads.
  statement {
    actions   = ["s3:ListBucket"]
    resources = [var.s3_bucket_arn]
    condition {
      test     = "StringLike"
      variable = "s3:prefix"
      values = [
        "emos_params/*",
        "emos_params_v2/*",
        "training_samples/*",
      ]
    }
  }
}

data "aws_iam_policy_document" "s3_alpha_miner" {
  statement {
    actions = ["s3:GetObject", "s3:PutObject"]
    resources = [
      "${var.s3_bucket_arn}/alpha_store/*",
      "${var.s3_bucket_arn}/reports/*",
    ]
  }
  statement {
    actions   = ["s3:GetObject"]
    resources = ["${var.s3_bucket_arn}/trade_history/*"]
  }
  statement {
    actions   = ["s3:ListBucket"]
    resources = [var.s3_bucket_arn]
  }
}

data "aws_iam_policy_document" "s3_decay_monitor" {
  statement {
    actions = ["s3:GetObject"]
    resources = [
      "${var.s3_bucket_arn}/trade_history/*",
      "${var.s3_bucket_arn}/alpha_store/*",
    ]
  }
  statement {
    actions   = ["s3:ListBucket"]
    resources = [var.s3_bucket_arn]
  }
}

resource "aws_iam_policy" "s3" {
  for_each = {
    ingestion     = data.aws_iam_policy_document.s3_ingestion.json
    trading       = data.aws_iam_policy_document.s3_trading.json
    emos_refit    = data.aws_iam_policy_document.s3_emos_refit.json
    alpha_miner   = data.aws_iam_policy_document.s3_alpha_miner.json
    decay_monitor = data.aws_iam_policy_document.s3_decay_monitor.json
  }

  name   = "${var.name_prefix}-${each.key}-s3"
  policy = each.value
}

resource "aws_iam_role_policy_attachment" "s3" {
  for_each = aws_iam_policy.s3

  role       = aws_iam_role.agent[each.key].name
  policy_arn = each.value.arn
}

# Secrets Manager: every agent reads the secrets relevant to its job.
# All agents need REDIS AUTH; ingestion/trading need external-API creds;
# alpha_miner + decay_monitor need SLACK.
data "aws_iam_policy_document" "secrets_common" {
  statement {
    actions   = ["secretsmanager:GetSecretValue", "secretsmanager:DescribeSecret"]
    resources = values(var.secret_arns)
  }
}

resource "aws_iam_policy" "secrets_read" {
  name   = "${var.name_prefix}-secrets-read"
  policy = data.aws_iam_policy_document.secrets_common.json
}

resource "aws_iam_role_policy_attachment" "secrets_read" {
  for_each = aws_iam_role.agent

  role       = each.value.name
  policy_arn = aws_iam_policy.secrets_read.arn
}

# P0.7: EC2 agents (ingestion, trading) mirror operational liveness/risk
# signals into CloudWatch (the ops-metrics flush in ops_cloudwatch.py) so the
# kb4-alerts alarms can page. cloudwatch:PutMetricData has no resource-level
# scoping, so we constrain it to the KB4 ops namespaces via a condition.
data "aws_iam_policy_document" "cloudwatch_put" {
  statement {
    actions   = ["cloudwatch:PutMetricData"]
    resources = ["*"]

    condition {
      test     = "StringEquals"
      variable = "cloudwatch:namespace"
      values   = ["KB4/Trading", "KB4/Ingestion"]
    }
  }
}

resource "aws_iam_policy" "cloudwatch_put" {
  name   = "${var.name_prefix}-cloudwatch-put"
  policy = data.aws_iam_policy_document.cloudwatch_put.json
}

resource "aws_iam_role_policy_attachment" "cloudwatch_put" {
  for_each = { for k, v in local.agents : k => v if v.trust == "ec2" }

  role       = aws_iam_role.agent[each.key].name
  policy_arn = aws_iam_policy.cloudwatch_put.arn
}

# EC2 agents need an instance profile wrapper.
resource "aws_iam_instance_profile" "ec2" {
  for_each = { for k, v in local.agents : k => v if v.trust == "ec2" }

  name = "${var.name_prefix}-${each.key}"
  role = aws_iam_role.agent[each.key].name
}
