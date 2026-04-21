variable "name_prefix" {
  type = string
}

variable "redis_url" {
  description = "Full Redis Cloud URL (redis://default:<pw>@<host>:<port>/<db>). Stored as /redis_url secret so ops tooling has a single source of truth."
  type        = string
  sensitive   = true
}
