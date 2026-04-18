variable "name" {
  description = "Logical agent name (e.g. \"ingestion\", \"trading\"). Used in resource tags/IDs."
  type        = string
}

variable "name_prefix" {
  description = "Project-workspace prefix (e.g. \"kalshibot4-staging\"). Passed from root."
  type        = string
}

variable "instance_type" {
  description = "EC2 instance type (t3.small for ingestion, t3.medium for trading)."
  type        = string
}

variable "subnet_id" {
  description = "Public subnet ID. Agents need IGW egress for external APIs (Kalshi, Open-Meteo, Synoptic, NWS)."
  type        = string
}

variable "security_group_ids" {
  description = "Security group IDs to attach (typically the shared app SG from the network module)."
  type        = list(string)
}

variable "iam_instance_profile_name" {
  description = "EC2 instance-profile name from the IAM module (scoped to this agent's least-privilege role)."
  type        = string
}

variable "user_data" {
  description = "Cloud-init script for the instance. Should install the systemd unit + CloudWatch agent."
  type        = string
  default     = ""
}

variable "metrics_port" {
  description = "Port the agent's Prometheus /metrics endpoint binds to (ingestion=9101, trading=9102)."
  type        = number
}

variable "log_group_name" {
  description = "CloudWatch log group name (from the observability module) the CloudWatch agent will write to."
  type        = string
}

variable "root_volume_gb" {
  description = "Root EBS volume size in GB. 20 is plenty for Python agents + logs."
  type        = number
  default     = 20
}

variable "additional_tags" {
  description = "Extra tags merged into the instance + log stream."
  type        = map(string)
  default     = {}
}
