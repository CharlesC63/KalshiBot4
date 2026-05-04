# KB4 auto-response infrastructure.
#
# Wires:
#   * One Lambda function (the dispatcher) — packaged from infra/lambdas/auto_response/.
#   * SNS subscription from the existing `kb4-alerts` topic to the Lambda.
#   * IAM role with narrow permissions: SSM RunCommand + EC2 reboot/stop/start
#     on the two managed instances (tag-conditioned), SQS read/write on the
#     Lambda DLQ, DynamoDB on the action-history table, Secrets Manager
#     read on the slack_webhook secret, and standard Logs basic-exec.
#   * DynamoDB table `kb4-auto-response-history` for the loop-guard.
#
# The SNS topic itself (`kb4-alerts`) is currently NOT terraform-managed —
# it was created in the console along with the alarms. We import-by-arn
# rather than re-creating it. A separate (future) PR can pull the topic +
# alarms into terraform.

# ---------- Package the Lambda zip -------------------------------------

data "archive_file" "auto_response" {
  type        = "zip"
  source_dir  = "${path.module}/../../lambdas/auto_response"
  output_path = "${path.module}/auto_response.zip"

  excludes = [
    "tests",
    "__pycache__",
    "*.pyc",
    "README.md",
  ]
}

# ---------- DynamoDB history table -------------------------------------

resource "aws_dynamodb_table" "history" {
  name         = "kb4-auto-response-history"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "alarm_name"
  range_key    = "timestamp"

  attribute {
    name = "alarm_name"
    type = "S"
  }
  attribute {
    name = "timestamp"
    type = "N"
  }

  ttl {
    attribute_name = "ttl"
    enabled        = true
  }

  point_in_time_recovery {
    enabled = false
  }
}

# ---------- IAM role for the Lambda ------------------------------------

data "aws_iam_policy_document" "assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "auto_response" {
  name               = "kb4-auto-response"
  assume_role_policy = data.aws_iam_policy_document.assume.json
}

resource "aws_iam_role_policy_attachment" "basic_exec" {
  role       = aws_iam_role.auto_response.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole"
}

# Narrow per-resource permissions.
data "aws_iam_policy_document" "permissions" {
  statement {
    sid = "ManageManagedInstances"
    actions = [
      "ec2:RebootInstances",
      "ec2:StopInstances",
      "ec2:StartInstances",
      "ec2:DescribeInstances",
    ]
    resources = ["*"]
    condition {
      test     = "StringEquals"
      variable = "ec2:ResourceTag/Project"
      values   = ["kalshibot4"]
    }
  }

  statement {
    sid = "DescribeInstancesUnconditional"
    # Describe needs * resource and can't be tag-conditioned without
    # breaking the SDK call shape.
    actions   = ["ec2:DescribeInstanceStatus"]
    resources = ["*"]
  }

  statement {
    sid = "RunSSMCommands"
    actions = [
      "ssm:SendCommand",
      "ssm:GetCommandInvocation",
      "ssm:ListCommandInvocations",
    ]
    resources = [
      "arn:aws:ec2:${var.aws_region}:${var.account_id}:instance/${var.trading_instance_id}",
      "arn:aws:ec2:${var.aws_region}:${var.account_id}:instance/${var.ingestion_instance_id}",
      "arn:aws:ssm:${var.aws_region}::document/AWS-RunShellScript",
      "arn:aws:ssm:${var.aws_region}:${var.account_id}:*",
    ]
  }

  statement {
    sid = "DLQAccess"
    actions = [
      "sqs:ReceiveMessage",
      "sqs:DeleteMessage",
      "sqs:SendMessage",
      "sqs:GetQueueAttributes",
    ]
    resources = [
      "arn:aws:sqs:${var.aws_region}:${var.account_id}:kb4-lambda-dlq",
      # Upstream queues for redrive (auto-redrive is opt-in via env var).
      "arn:aws:sqs:${var.aws_region}:${var.account_id}:kb4-lambda-*",
    ]
  }

  statement {
    sid = "HistoryTable"
    actions = [
      "dynamodb:GetItem",
      "dynamodb:PutItem",
      "dynamodb:UpdateItem",
      "dynamodb:Query",
    ]
    resources = [aws_dynamodb_table.history.arn]
  }

  statement {
    sid = "ReadSlackWebhook"
    actions = [
      "secretsmanager:GetSecretValue",
      "secretsmanager:DescribeSecret",
    ]
    resources = [var.slack_webhook_secret_arn]
  }
}

resource "aws_iam_policy" "auto_response" {
  name   = "kb4-auto-response"
  policy = data.aws_iam_policy_document.permissions.json
}

resource "aws_iam_role_policy_attachment" "auto_response" {
  role       = aws_iam_role.auto_response.name
  policy_arn = aws_iam_policy.auto_response.arn
}

# ---------- Lambda function --------------------------------------------

resource "aws_cloudwatch_log_group" "auto_response" {
  name              = "/aws/lambda/kb4-auto-response"
  retention_in_days = 30
}

resource "aws_lambda_function" "auto_response" {
  function_name    = "kb4-auto-response"
  role             = aws_iam_role.auto_response.arn
  filename         = data.archive_file.auto_response.output_path
  source_code_hash = data.archive_file.auto_response.output_base64sha256
  handler          = "dispatcher.lambda_handler"
  runtime          = "python3.11"
  timeout          = 60
  memory_size      = 256

  environment {
    variables = {
      TRADING_INSTANCE_ID            = var.trading_instance_id
      INGESTION_INSTANCE_ID          = var.ingestion_instance_id
      LAMBDA_DLQ_URL                 = var.lambda_dlq_url
      SLACK_WEBHOOK_SECRET_ID        = var.slack_webhook_secret_id
      HISTORY_TABLE_NAME             = aws_dynamodb_table.history.name
      ALLOW_AUTO_REDRIVE             = "false"
      AUTO_RESPONSE_COOLDOWN_SECONDS = "900"
      AUTO_RESPONSE_MAX_PER_HOUR     = "3"
      LOG_LEVEL                      = "INFO"
    }
  }

  depends_on = [
    aws_iam_role_policy_attachment.basic_exec,
    aws_iam_role_policy_attachment.auto_response,
    aws_cloudwatch_log_group.auto_response,
  ]
}

# ---------- Subscribe to SNS -------------------------------------------

resource "aws_sns_topic_subscription" "auto_response" {
  topic_arn = var.alerts_topic_arn
  protocol  = "lambda"
  endpoint  = aws_lambda_function.auto_response.arn
}

resource "aws_lambda_permission" "sns_invoke" {
  statement_id  = "AllowSNSInvoke"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.auto_response.function_name
  principal     = "sns.amazonaws.com"
  source_arn    = var.alerts_topic_arn
}
