output "vpc_id" {
  description = "KB4 VPC id."
  value       = module.network.vpc_id
}

output "private_subnet_ids" {
  description = "Private subnet ids (Redis + Lambda ENIs live here)."
  value       = module.network.private_subnet_ids
}

output "public_subnet_ids" {
  description = "Public subnet ids (EC2 agents with IGW egress for Kalshi/Open-Meteo)."
  value       = module.network.public_subnet_ids
}

output "app_security_group_id" {
  description = "SG attached to EC2/Lambda agents. Allows egress to Redis + internet."
  value       = module.network.app_security_group_id
}

output "redis_primary_endpoint" {
  description = "ElastiCache primary endpoint (for REDIS_URL)."
  value       = module.redis.primary_endpoint
}

output "redis_port" {
  description = "ElastiCache port."
  value       = module.redis.port
}

output "s3_bucket_name" {
  description = "Durable-artifact bucket (emos_params, alpha_store, reports, risk_state, trade_history)."
  value       = module.s3.bucket_name
}

output "s3_bucket_arn" {
  value = module.s3.bucket_arn
}

output "secret_arns" {
  description = "Secrets Manager ARNs keyed by logical name."
  value       = module.secrets.secret_arns
}

output "agent_role_arns" {
  description = "IAM role ARNs per agent (attach to EC2 instance profile / Lambda / ECS task)."
  value       = module.iam.agent_role_arns
}

output "log_group_names" {
  description = "CloudWatch log groups per agent."
  value       = module.observability.log_group_names
}

output "ecr_lambdas_repository_url" {
  description = "ECR repo URL for the shared Lambda container image."
  value       = aws_ecr_repository.lambdas.repository_url
}

output "ecr_alpha_miner_repository_url" {
  description = "ECR repo URL for the alpha miner container image."
  value       = aws_ecr_repository.alpha_miner.repository_url
}
