variable "account_id" {
  description = "AWS account ID hosting the ECR repositories. Both source and destination registry IDs are this account."
  type        = string
}

variable "dr_region" {
  description = "Destination region for ECR replication."
  type        = string
  default     = "us-west-2"
}

variable "repo_prefix" {
  description = "Prefix filter — only repositories whose names start with this string are replicated."
  type        = string
  default     = "kalshibot4-staging-"
}
