output "secret_arns" {
  description = "Map of logical name → ARN."
  value = merge(
    { for k, v in aws_secretsmanager_secret.placeholders : k => v.arn },
    { redis_auth_token = aws_secretsmanager_secret.redis_auth.arn },
  )
}
