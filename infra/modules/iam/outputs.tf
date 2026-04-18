output "agent_role_arns" {
  description = "IAM role ARNs keyed by agent."
  value       = { for k, v in aws_iam_role.agent : k => v.arn }
}

output "ec2_instance_profile_names" {
  description = "Instance profile names for EC2 agents (ingestion, trading)."
  value       = { for k, v in aws_iam_instance_profile.ec2 : k => v.name }
}
