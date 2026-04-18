variable "name_prefix" {
  description = "Prefix for all resources (e.g. kalshibot4-staging)."
  type        = string
}

variable "vpc_cidr" {
  type = string
}

variable "availability_zones" {
  type = list(string)
}
