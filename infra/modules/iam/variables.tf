variable "name_prefix" {
  type = string
}

variable "s3_bucket_arn" {
  type = string
}

variable "secret_arns" {
  description = "Map of logical secret name → ARN."
  type        = map(string)
}
