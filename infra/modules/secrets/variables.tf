variable "name_prefix" {
  type = string
}

variable "redis_auth_token" {
  description = "Populated from the redis module — the only secret value TF sets."
  type        = string
  sensitive   = true
}
