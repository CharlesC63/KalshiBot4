variable "name" {
  description = "Logical name (used for cluster/task/role resource names)."
  type        = string
}

variable "subnet_ids" {
  description = "Private subnet IDs to run the ECS task in."
  type        = list(string)
}

variable "security_group_ids" {
  description = "Security groups attached to the task ENI."
  type        = list(string)
}

variable "task_role_arn" {
  description = "IAM role ARN the task runs under (application-side permissions)."
  type        = string
}

variable "execution_role_arn" {
  description = "IAM role ARN the ECS agent uses to pull the image and write logs."
  type        = string
}

variable "schedule_expression" {
  description = "EventBridge cron/rate expression. Defaults to 02:00 UTC nightly."
  type        = string
  default     = "cron(0 2 * * ? *)"
}

variable "env" {
  description = "Environment variables passed to the container (REDIS_URL, S3_BUCKET, PROMETHEUS_PUSHGATEWAY, ...)."
  type        = map(string)
  default     = {}
}

variable "image" {
  description = "Container image. Wave 1 uses the upstream python slim placeholder; Wave 2 switches to our built image."
  type        = string
  default     = "public.ecr.aws/docker/library/python:3.11-slim"
}

variable "cpu" {
  description = "Task CPU units. c5.large-equivalent is 2048 (2 vCPU)."
  type        = number
  default     = 2048
}

variable "memory" {
  description = "Task memory (MiB). c5.large-equivalent is 4096."
  type        = number
  default     = 4096
}

variable "log_group_name" {
  description = "Existing CloudWatch log group to write container logs to."
  type        = string
  default     = "/kalshibot4/alpha_miner"
}

variable "aws_region" {
  description = "AWS region for awslogs-region; read from the root module."
  type        = string
  default     = "us-east-1"
}

variable "command" {
  description = "Container command. Default runs the kalshibot4-alpha-miner entrypoint."
  type        = list(string)
  default     = ["python", "-m", "kalshibot4.agents.alpha_miner.main"]
}
