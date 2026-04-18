variable "name" {
  description = "Logical agent name (e.g. 'emos_refit'). Used as the Lambda function name suffix."
  type        = string
}

variable "name_prefix" {
  description = "Project + workspace prefix so resource names are unique across envs."
  type        = string
}

variable "handler" {
  description = "Python dotted path to the handler (e.g. 'kalshibot4.agents.emos_refit.main.handler')."
  type        = string
}

variable "runtime" {
  description = "Lambda runtime. Python 3.11 matches the monorepo `requires-python`."
  type        = string
  default     = "python3.11"
}

variable "source_dir" {
  description = "Local directory to zip into the Lambda deployment package."
  type        = string
}

variable "role_arn" {
  description = "Pre-created IAM role ARN this Lambda will assume (from modules/iam)."
  type        = string
}

variable "schedule_expression" {
  description = "EventBridge schedule expression (e.g. 'rate(6 hours)', 'cron(0 2 * * ? *)')."
  type        = string
}

variable "timeout" {
  description = "Lambda timeout in seconds."
  type        = number
  default     = 600
}

variable "memory_size" {
  description = "Lambda memory (MB). Bumped past default 128 for numpy/scipy."
  type        = number
  default     = 1024
}

variable "vpc_config" {
  description = "VPC wiring for the Lambda (required when it needs Redis access)."
  type = object({
    subnet_ids         = list(string)
    security_group_ids = list(string)
  })
  default = null
}

variable "environment_variables" {
  description = "Environment variables for the Lambda (e.g. REDIS_URL, S3_BUCKET)."
  type        = map(string)
  default     = {}
}

variable "log_group_name" {
  description = "Pre-created CloudWatch log group name (from modules/observability)."
  type        = string
}

variable "tags" {
  description = "Additional tags applied to all resources in the module."
  type        = map(string)
  default     = {}
}
