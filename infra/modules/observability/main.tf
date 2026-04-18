locals {
  agents = ["ingestion", "trading", "emos_refit", "alpha_miner", "decay_monitor"]
}

resource "aws_cloudwatch_log_group" "agent" {
  for_each = toset(local.agents)

  name              = "/kalshibot4/${each.value}"
  retention_in_days = var.log_retention_days
}
