output "secret_arns" {
  description = "Map of logical name → ARN."
  value = merge(
    { for k, v in aws_secretsmanager_secret.placeholders : k => v.arn },
    { redis_url = aws_secretsmanager_secret.redis_url.arn },
  )
}
