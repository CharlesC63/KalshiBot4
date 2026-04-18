# Reusable Lambda agent module.
#
# Packages `source_dir` into a zip, creates the function, wires it to a
# pre-existing CloudWatch log group, and schedules it with EventBridge.
# EC2/ECS agents use different modules — this is Lambda-only (Agents 3, 5).
#
# Runtime deps (numpy/scipy for Agent 3) are NOT handled here — Wave 2 will
# add a Docker-based build that lands wheels next to the source tree before
# `archive_file` runs. For now the zip shape is correct and Terraform
# validate/plan succeed without executing the build.

locals {
  function_name = "${var.name_prefix}-${var.name}"
  build_zip     = "${path.module}/build/${local.function_name}.zip"
}

data "archive_file" "lambda" {
  type        = "zip"
  source_dir  = var.source_dir
  output_path = local.build_zip
}

# Look up the pre-created log group by name (owned by modules/observability).
data "aws_cloudwatch_log_group" "agent" {
  name = var.log_group_name
}

resource "aws_lambda_function" "this" {
  function_name = local.function_name
  role          = var.role_arn
  handler       = var.handler
  runtime       = var.runtime
  timeout       = var.timeout
  memory_size   = var.memory_size

  filename         = data.archive_file.lambda.output_path
  source_code_hash = data.archive_file.lambda.output_base64sha256

  logging_config {
    log_format = "JSON"
    log_group  = data.aws_cloudwatch_log_group.agent.name
  }

  dynamic "vpc_config" {
    for_each = var.vpc_config == null ? [] : [var.vpc_config]
    content {
      subnet_ids         = vpc_config.value.subnet_ids
      security_group_ids = vpc_config.value.security_group_ids
    }
  }

  environment {
    variables = var.environment_variables
  }

  tags = var.tags
}

resource "aws_cloudwatch_event_rule" "schedule" {
  name                = "${local.function_name}-schedule"
  description         = "EventBridge schedule for ${var.name} Lambda (${var.schedule_expression})."
  schedule_expression = var.schedule_expression
  tags                = var.tags
}

resource "aws_cloudwatch_event_target" "schedule" {
  rule      = aws_cloudwatch_event_rule.schedule.name
  target_id = "${local.function_name}-target"
  arn       = aws_lambda_function.this.arn
}

resource "aws_lambda_permission" "events" {
  statement_id  = "AllowEventBridgeInvoke-${local.function_name}"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.this.function_name
  principal     = "events.amazonaws.com"
  source_arn    = aws_cloudwatch_event_rule.schedule.arn
}
