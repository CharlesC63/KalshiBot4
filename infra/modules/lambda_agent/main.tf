# Reusable container-image Lambda module (Agents 3, 5).
#
# The image is built + pushed out-of-band (see `make lambda-image-push`);
# Terraform only references an image URI. This keeps `terraform apply`
# fast and deterministic — no `archive_file` time bomb, no "works on my
# laptop" zips, and scipy/numpy binary wheels ship cleanly.
#
# Handler selection: both functions share one image (same deps, same
# source tree); `image_config.command` picks the handler per-function.

locals {
  function_name = "${var.name_prefix}-${var.name}"
}

# Log group is created by modules/observability; we only reference the name.
# Avoid a data source here because plan-time reads would fail on a fresh
# workspace where the log group doesn't exist yet (chicken-and-egg).

resource "aws_lambda_function" "this" {
  function_name = local.function_name
  role          = var.role_arn
  package_type  = "Image"
  image_uri     = var.image_uri
  timeout       = var.timeout
  memory_size   = var.memory_size

  image_config {
    command = [var.handler]
  }

  logging_config {
    log_format = "JSON"
    log_group  = var.log_group_name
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
