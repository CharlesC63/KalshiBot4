variable "source_bucket_name" {
  description = "Name of the existing source S3 bucket (in the primary region). Must already have versioning enabled."
  type        = string
}

variable "dr_region" {
  description = "AWS region for the replication destination. Provider alias `aws.dr` must be configured for this region."
  type        = string
  default     = "us-west-2"
}
