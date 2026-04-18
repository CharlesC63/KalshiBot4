output "log_group_names" {
  description = "CloudWatch log group names keyed by agent."
  value       = { for k, v in aws_cloudwatch_log_group.agent : k => v.name }
}

output "log_group_arns" {
  value = { for k, v in aws_cloudwatch_log_group.agent : k => v.arn }
}
