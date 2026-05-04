variable "aws_region" {
  type    = string
  default = "us-east-1"
}

variable "account_id" {
  type        = string
  description = "AWS account id (for ARN construction)."
}

variable "trading_instance_id" {
  type = string
}

variable "ingestion_instance_id" {
  type = string
}

variable "alerts_topic_arn" {
  type        = string
  description = "ARN of the kb4-alerts SNS topic. Currently console-managed; passed in from the root module via a data source."
}

variable "lambda_dlq_url" {
  type = string
}

variable "slack_webhook_secret_id" {
  type        = string
  description = "Secrets Manager secret id (e.g. kalshibot4-staging/slack_webhook)."
}

variable "slack_webhook_secret_arn" {
  type = string
}
