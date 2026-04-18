resource "aws_elasticache_subnet_group" "this" {
  name       = "${var.name_prefix}-redis"
  subnet_ids = var.subnet_ids
}

# AUTH token — generated, stored in Secrets Manager by the secrets module.
# ElastiCache requires 16-128 printable chars and rejects most specials.
resource "random_password" "auth" {
  length  = 40
  special = false
}

resource "aws_elasticache_replication_group" "this" {
  replication_group_id       = "${var.name_prefix}-redis"
  description                = "KB4 hot state"
  engine                     = "redis"
  engine_version             = "7.1"
  node_type                  = var.node_type
  num_cache_clusters         = 1
  parameter_group_name       = "default.redis7"
  port                       = 6379
  subnet_group_name          = aws_elasticache_subnet_group.this.name
  security_group_ids         = var.security_group_ids
  transit_encryption_enabled = true
  at_rest_encryption_enabled = true
  auth_token                 = random_password.auth.result
  automatic_failover_enabled = false
  snapshot_retention_limit   = 1
  apply_immediately          = true

  tags = {
    Name = "${var.name_prefix}-redis"
  }
}
