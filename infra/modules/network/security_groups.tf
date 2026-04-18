# App SG — attached to EC2 agents, Lambdas, and ECS tasks. Allows egress
# to Redis + internet (HTTPS to Kalshi/Open-Meteo/Synoptic/NWS).
resource "aws_security_group" "app" {
  name        = "${var.name_prefix}-app"
  description = "KB4 agent SG — internet egress + Redis"
  vpc_id      = aws_vpc.this.id

  egress {
    description = "All egress (restrict per-agent later via explicit rules)"
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }

  tags = {
    Name = "${var.name_prefix}-app-sg"
  }
}

# Redis SG — only accepts 6379 from the app SG.
resource "aws_security_group" "redis" {
  name        = "${var.name_prefix}-redis"
  description = "KB4 ElastiCache SG — ingress from app SG only"
  vpc_id      = aws_vpc.this.id

  tags = {
    Name = "${var.name_prefix}-redis-sg"
  }
}

resource "aws_security_group_rule" "redis_ingress_from_app" {
  type                     = "ingress"
  from_port                = 6379
  to_port                  = 6379
  protocol                 = "tcp"
  security_group_id        = aws_security_group.redis.id
  source_security_group_id = aws_security_group.app.id
  description              = "Redis from app SG"
}

resource "aws_security_group_rule" "redis_egress_none" {
  type              = "egress"
  from_port         = 0
  to_port           = 0
  protocol          = "-1"
  security_group_id = aws_security_group.redis.id
  cidr_blocks       = ["127.0.0.1/32"]
  description       = "Redis does not initiate outbound; pinhole to loopback only"
}

# Pushgateway lives on Agent 1's box; other agents push metrics to it over
# the VPC. Allow 9091 from anything wearing the app SG to anything wearing
# the app SG (self-referential rule).
resource "aws_security_group_rule" "pushgateway_ingress_from_app" {
  type                     = "ingress"
  from_port                = 9091
  to_port                  = 9091
  protocol                 = "tcp"
  security_group_id        = aws_security_group.app.id
  source_security_group_id = aws_security_group.app.id
  description              = "Prometheus pushgateway on Agent 1 - reachable by other agents"
}
