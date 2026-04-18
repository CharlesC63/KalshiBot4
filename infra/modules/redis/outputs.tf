output "primary_endpoint" {
  description = "Primary endpoint address (no port)."
  value       = aws_elasticache_replication_group.this.primary_endpoint_address
}

output "port" {
  value = aws_elasticache_replication_group.this.port
}

output "auth_token" {
  description = "Redis AUTH token — handed to the secrets module for storage."
  value       = random_password.auth.result
  sensitive   = true
}
