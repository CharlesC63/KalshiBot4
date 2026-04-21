# All secrets except the Redis AUTH token are created empty — the value is
# populated manually via the AWS console / CLI after apply so nothing
# sensitive lives in tfstate. The empty `aws_secretsmanager_secret_version`
# seeds a placeholder so that listing always returns something.

locals {
  placeholder_secrets = {
    kalshi_api_key     = "Kalshi REST/WS API key"
    kalshi_private_key = "Kalshi RSA private key (PEM, base64-encoded if binary)"
    synoptic_token     = "Synoptic Data API token (METAR/ASOS)"
    open_meteo_api_key = "Open-Meteo Pro API key"
    slack_webhook      = "Slack incoming webhook URL (alpha miner + decay alerts)"
  }
}

resource "aws_secretsmanager_secret" "placeholders" {
  for_each = local.placeholder_secrets

  name        = "${var.name_prefix}/${each.key}"
  description = each.value
}

resource "aws_secretsmanager_secret_version" "placeholders" {
  for_each = aws_secretsmanager_secret.placeholders

  secret_id     = each.value.id
  secret_string = "PLACEHOLDER_SET_VIA_CONSOLE"
}

# Redis Cloud URL — the only secret TF is authoritative for. Rotate by
# updating terraform var and re-applying.
resource "aws_secretsmanager_secret" "redis_url" {
  name        = "${var.name_prefix}/redis_url"
  description = "External Redis Cloud URL (redis://default:<pw>@<host>:<port>/<db>)"
}

resource "aws_secretsmanager_secret_version" "redis_url" {
  secret_id     = aws_secretsmanager_secret.redis_url.id
  secret_string = var.redis_url
}
