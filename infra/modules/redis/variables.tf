variable "name_prefix" {
  type = string
}

variable "node_type" {
  type = string
}

variable "subnet_ids" {
  description = "Private subnets for the ElastiCache subnet group."
  type        = list(string)
}

variable "security_group_ids" {
  type = list(string)
}
