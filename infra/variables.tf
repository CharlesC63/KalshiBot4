variable "aws_region" {
  description = "AWS region for all resources."
  type        = string
  default     = "us-east-1"
}

variable "enable_auto_response" {
  description = "Toggle for the auto_response Lambda + SNS subscription. Default false; set to true in tfvars after operator has reviewed the handler matrix."
  type        = bool
  default     = false
}

variable "alerts_sns_topic_arn" {
  description = "ARN of the kb4-alerts SNS topic (console-managed). Defaults to the staging value."
  type        = string
  default     = "arn:aws:sns:us-east-1:569016464204:kb4-alerts"
}

variable "lambda_dlq_url" {
  description = "URL of the shared Lambda DLQ used by the auto_response handler."
  type        = string
  default     = "https://sqs.us-east-1.amazonaws.com/569016464204/kb4-lambda-dlq"
}

variable "trading_instance_id" {
  description = "EC2 instance id of the trading agent. Passed to auto_response so it can reboot/SSM the right instance."
  type        = string
  default     = "i-0a1a161cc85220ef7"
}

variable "ingestion_instance_id" {
  description = "EC2 instance id of the ingestion agent."
  type        = string
  default     = "i-07d83e38740dcd7c0"
}

variable "dr_region" {
  description = "DR region for cross-region S3 + ECR replication. Provider alias `aws.dr` uses this region."
  type        = string
  default     = "us-west-2"
}

variable "enable_replication" {
  description = "Toggle for the s3_replication + ecr_replication modules. Default false so this PR can land without flipping replication on \u2014 set to true in tfvars to apply."
  type        = bool
  default     = false
}

variable "project" {
  description = "Project name prefix for resources (bucket, cluster, roles)."
  type        = string
  default     = "kalshibot4"
}

variable "vpc_cidr" {
  description = "CIDR block for the KB4 VPC."
  type        = string
  default     = "10.0.0.0/16"
}

variable "availability_zones" {
  description = "AZs to spread subnets across. Two is enough for staging."
  type        = list(string)
  default     = ["us-east-1a", "us-east-1b"]
}

# Redis Cloud (external managed Redis) — we no longer run ElastiCache.
# URL format: redis://default:<password>@<host>:<port>/0
variable "redis_url" {
  description = "Full REDIS_URL for the external Redis (Redis Cloud). Stored in Secrets Manager and injected into agent env vars."
  type        = string
  sensitive   = true
}

variable "s3_bucket_suffix" {
  description = "Optional suffix to disambiguate buckets across accounts (buckets are global)."
  type        = string
  default     = ""
}

variable "log_retention_days" {
  description = "CloudWatch log group retention."
  type        = number
  default     = 30
}

variable "prometheus_pushgateway_url" {
  description = "Prometheus pushgateway URL for Lambda agents (3, 5). Empty until observability module lands a hosted gateway."
  type        = string
  default     = ""
}

variable "lambda_image_tag" {
  description = "ECR tag for the shared Lambda container image. `make lambda-image-push` builds + pushes this; then `terraform apply -var='lambda_image_tag=...'` updates the Lambdas."
  type        = string
  default     = "bootstrap"
}

variable "alpha_miner_image_tag" {
  description = "ECR tag for the alpha miner container image."
  type        = string
  default     = "bootstrap"
}
