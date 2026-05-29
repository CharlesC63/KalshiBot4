# Observability alarms (P0.7) — the "silent failure that paged nobody" fix.
#
# A stalled trader + a stranded calibration once paged nobody because the
# liveness/risk signals only ever reached the self-hosted Prometheus/Grafana
# stack on the ingestion box. The paging channel is CloudWatch alarms -> SNS
# kb4-alerts. These alarms close that gap.
#
# Every alarm sets TreatMissingData=breaching (NOT notBreaching): a dead agent,
# a stalled loop, or a stranded calibration produces MISSING datapoints, and
# missing must page. The metrics are emitted by:
#   * the trading agent ops-metrics flush  -> KB4/Trading   (ops_cloudwatch.py)
#   * the ingestion agent ops-metrics flush -> KB4/Ingestion (ops_cloudwatch.py)
#   * the calibration-audit Lambda          -> KB4/Calibration (lambda_function.py)
#
# Alarm names use the short "kb4-" convention (var.alarm_prefix) so the existing
# auto_response dispatcher (infra/lambdas/auto_response/dispatcher.py) routes
# them and kb4-alerts subscribers recognise them. Each alarm's metric, threshold
# and SNS target are documented in its alarm_description.

locals {
  ns_trading     = "KB4/Trading"
  ns_ingestion   = "KB4/Ingestion"
  ns_calibration = "KB4/Calibration"
  alarm_actions  = [var.alerts_sns_topic_arn]
}

# 1. forecast_freshness — latest ensemble/forecast write older than N seconds.
resource "aws_cloudwatch_metric_alarm" "forecast_freshness" {
  alarm_name          = "${var.alarm_prefix}-forecast-freshness"
  alarm_description   = "Freshest ensemble/forecast write is older than ${var.forecast_freshness_max_age_seconds}s — a forecast blackout (ingestion stalled or upstream NWP down). Metric ${local.ns_ingestion}:ForecastFreshnessAgeSeconds > threshold. SNS: kb4-alerts."
  namespace           = local.ns_ingestion
  metric_name         = "ForecastFreshnessAgeSeconds"
  statistic           = "Maximum"
  period              = var.ops_metric_period_seconds
  evaluation_periods  = 2
  datapoints_to_alarm = 2
  threshold           = var.forecast_freshness_max_age_seconds
  comparison_operator = "GreaterThanThreshold"
  treat_missing_data  = "breaching"
  alarm_actions       = local.alarm_actions
  ok_actions          = local.alarm_actions
}

# 2. no_forecast_rate — no_forecast + uncalibrated_market rejects over threshold.
resource "aws_cloudwatch_metric_alarm" "no_forecast_rate" {
  alarm_name          = "${var.alarm_prefix}-no-forecast-rate"
  alarm_description   = "Decision-pipeline no_forecast + uncalibrated_market rejects exceeded ${var.no_forecast_reject_threshold} per ${var.ops_metric_period_seconds}s — markets cannot be priced (forecast blackout / calibration outage). Metric ${local.ns_trading}:GatingRejectCount (Sum) > threshold. SNS: kb4-alerts."
  namespace           = local.ns_trading
  metric_name         = "GatingRejectCount"
  statistic           = "Sum"
  period              = var.ops_metric_period_seconds
  evaluation_periods  = 2
  datapoints_to_alarm = 2
  threshold           = var.no_forecast_reject_threshold
  comparison_operator = "GreaterThanThreshold"
  treat_missing_data  = "breaching"
  alarm_actions       = local.alarm_actions
  ok_actions          = local.alarm_actions
}

# 3. daily_pnl_drawdown — composite: daily PnL below a floor OR equity drawdown
#    beyond X%. The two children are action-less (ActionsEnabled=false) and carry
#    TreatMissingData=breaching; the composite carries the SNS action, matching
#    the existing kb4-training-* composite pattern.
resource "aws_cloudwatch_metric_alarm" "daily_pnl_low" {
  alarm_name          = "${var.alarm_prefix}-daily-pnl-low"
  alarm_description   = "Daily PnL below ${var.daily_pnl_low_cents} cents. Child of ${var.alarm_prefix}-daily-pnl-drawdown. Metric ${local.ns_trading}:DailyPnlCents (Minimum) < threshold."
  namespace           = local.ns_trading
  metric_name         = "DailyPnlCents"
  statistic           = "Minimum"
  period              = var.ops_metric_period_seconds
  evaluation_periods  = 1
  threshold           = var.daily_pnl_low_cents
  comparison_operator = "LessThanThreshold"
  treat_missing_data  = "breaching"
  actions_enabled     = false
}

resource "aws_cloudwatch_metric_alarm" "equity_drawdown" {
  alarm_name          = "${var.alarm_prefix}-equity-drawdown"
  alarm_description   = "Equity drawdown beyond ${var.equity_drawdown_pct_threshold}%. Child of ${var.alarm_prefix}-daily-pnl-drawdown. Metric ${local.ns_trading}:EquityDrawdownPct (Maximum) > threshold."
  namespace           = local.ns_trading
  metric_name         = "EquityDrawdownPct"
  statistic           = "Maximum"
  period              = var.ops_metric_period_seconds
  evaluation_periods  = 1
  threshold           = var.equity_drawdown_pct_threshold
  comparison_operator = "GreaterThanThreshold"
  treat_missing_data  = "breaching"
  actions_enabled     = false
}

resource "aws_cloudwatch_composite_alarm" "daily_pnl_drawdown" {
  alarm_name        = "${var.alarm_prefix}-daily-pnl-drawdown"
  alarm_description = "Daily PnL below ${var.daily_pnl_low_cents}c OR equity drawdown beyond ${var.equity_drawdown_pct_threshold}%. SNS: kb4-alerts. Children (${var.alarm_prefix}-daily-pnl-low, ${var.alarm_prefix}-equity-drawdown) carry TreatMissingData=breaching."
  alarm_rule = join(" OR ", [
    "ALARM(${aws_cloudwatch_metric_alarm.daily_pnl_low.alarm_name})",
    "ALARM(${aws_cloudwatch_metric_alarm.equity_drawdown.alarm_name})",
  ])
  alarm_actions = local.alarm_actions
  ok_actions    = local.alarm_actions

  depends_on = [
    aws_cloudwatch_metric_alarm.daily_pnl_low,
    aws_cloudwatch_metric_alarm.equity_drawdown,
  ]
}

# 4. v1_fallback_rate — EMOS v1/passthrough fallbacks over threshold.
resource "aws_cloudwatch_metric_alarm" "v1_fallback_rate" {
  alarm_name          = "${var.alarm_prefix}-v1-fallback-rate"
  alarm_description   = "EMOS v1/passthrough fallbacks exceeded ${var.v1_fallback_threshold} per ${var.ops_metric_period_seconds}s — v2 calibration missing/unreadable for live stations. Metric ${local.ns_ingestion}:EmosV1FallbackCount (Sum) > threshold. SNS: kb4-alerts."
  namespace           = local.ns_ingestion
  metric_name         = "EmosV1FallbackCount"
  statistic           = "Sum"
  period              = var.ops_metric_period_seconds
  evaluation_periods  = 2
  datapoints_to_alarm = 2
  threshold           = var.v1_fallback_threshold
  comparison_operator = "GreaterThanThreshold"
  treat_missing_data  = "breaching"
  alarm_actions       = local.alarm_actions
  ok_actions          = local.alarm_actions
}

# 5. trading_heartbeat — positive liveness from the trading loop.
#    The ops flush emits TradingHeartbeat=1 each tick; a stalled/dead loop stops
#    emitting -> missing -> breaching -> page. Catches the "alive but stalled"
#    case the log-based kb4-trading-no-logs alarm cannot (a process can log WS
#    noise while its decision loop is wedged).
resource "aws_cloudwatch_metric_alarm" "trading_heartbeat" {
  alarm_name          = "${var.alarm_prefix}-trading-heartbeat"
  alarm_description   = "No positive trading-loop heartbeat for ${var.ops_metric_period_seconds * 2}s — the trading loop stalled or died. Metric ${local.ns_trading}:TradingHeartbeat (Minimum) < 1, missing=breaching. SNS: kb4-alerts."
  namespace           = local.ns_trading
  metric_name         = "TradingHeartbeat"
  statistic           = "Minimum"
  period              = var.ops_metric_period_seconds
  evaluation_periods  = 2
  datapoints_to_alarm = 2
  threshold           = 1
  comparison_operator = "LessThanThreshold"
  treat_missing_data  = "breaching"
  alarm_actions       = local.alarm_actions
  ok_actions          = local.alarm_actions
}

# 6. promotion_stalled — the #131 detector. EmosPromotionRan is 1 on a healthy
#    nightly run and 0 when the promotion step errored/no-op'd (e.g. kalshibot4
#    not importable in the Lambda). With breaching, both an errored run and a
#    missing nightly run page — so canonical can no longer silently stop
#    refreshing.
resource "aws_cloudwatch_metric_alarm" "promotion_stalled" {
  alarm_name          = "${var.alarm_prefix}-promotion-stalled"
  alarm_description   = "EMOS candidate->canonical promotion did not run cleanly (errored / no-op'd / Lambda did not run) — #131 failure mode, canonical silently stops refreshing. Metric ${local.ns_calibration}:EmosPromotionRan (Maximum) < 1, missing=breaching. SNS: kb4-alerts."
  namespace           = local.ns_calibration
  metric_name         = "EmosPromotionRan"
  statistic           = "Maximum"
  period              = var.promotion_period_seconds
  evaluation_periods  = 1
  datapoints_to_alarm = 1
  threshold           = 1
  comparison_operator = "LessThanThreshold"
  treat_missing_data  = "breaching"
  alarm_actions       = local.alarm_actions
  ok_actions          = local.alarm_actions
}

# --- Flip existing no-logs liveness alarms to breaching ---------------------
#
# The kb4-{trading,ingestion}-no-logs alarms were console-created (the
# auto_response module references them by-ARN). P0.7 brings them under IaC and
# flips them from notBreaching -> breaching: a hung agent that stops shipping
# logs now pages AND triggers the auto_response restart handler instead of
# sitting in INSUFFICIENT_DATA. They fire on AWS/Logs IncomingLogEvents == 0 for
# the agent's log group.
#
# DEPLOY INTERACTION (important): these alarm names route, via kb4-alerts ->
# auto_response dispatcher, to a `systemctl restart` of the same service
# (dispatcher.py ROUTES). With breaching, a sustained no-logs window is now a
# self-heal trigger (good for a genuine hang) but could collide with an
# intentional long outage. This is bounded on purpose:
#   * no_logs_period_seconds defaults to 900s (15m) — deliberately LONGER than
#     the deploy pipeline's ~10m SSM wait, so a normal rolling restart logs
#     again well inside one window and never trips the alarm; only an outage
#     that holds the service non-logging for a FULL window fires.
#   * auto_response.state.should_act applies a 15-min cooldown + 3/hour cap, so
#     at most one restart per window.
# For planned maintenance longer than the window, disable the alarm actions
# (or set actions_enabled=false) for the duration. See the PR / runbook.
#
# These ADOPT existing resources of the same name. Before the first apply,
# import them so Terraform adopts (rather than recreates/overwrites):
#   terraform import 'module.observability.aws_cloudwatch_metric_alarm.trading_no_logs'   kb4-trading-no-logs
#   terraform import 'module.observability.aws_cloudwatch_metric_alarm.ingestion_no_logs' kb4-ingestion-no-logs
resource "aws_cloudwatch_metric_alarm" "trading_no_logs" {
  alarm_name          = "${var.alarm_prefix}-trading-no-logs"
  alarm_description   = "No log events from the trading agent for ${var.no_logs_period_seconds}s — process hung/dead. Routed by auto_response -> restart_trading_service. Metric AWS/Logs:IncomingLogEvents (Sum) <= 0, missing=breaching. SNS: kb4-alerts."
  namespace           = "AWS/Logs"
  metric_name         = "IncomingLogEvents"
  dimensions          = { LogGroupName = aws_cloudwatch_log_group.agent["trading"].name }
  statistic           = "Sum"
  period              = var.no_logs_period_seconds
  evaluation_periods  = 1
  threshold           = 0
  comparison_operator = "LessThanOrEqualToThreshold"
  treat_missing_data  = "breaching"
  alarm_actions       = local.alarm_actions
  ok_actions          = local.alarm_actions
}

resource "aws_cloudwatch_metric_alarm" "ingestion_no_logs" {
  alarm_name          = "${var.alarm_prefix}-ingestion-no-logs"
  alarm_description   = "No log events from the ingestion agent for ${var.no_logs_period_seconds}s — process hung/dead. Routed by auto_response -> restart_ingestion_service. Metric AWS/Logs:IncomingLogEvents (Sum) <= 0, missing=breaching. SNS: kb4-alerts."
  namespace           = "AWS/Logs"
  metric_name         = "IncomingLogEvents"
  dimensions          = { LogGroupName = aws_cloudwatch_log_group.agent["ingestion"].name }
  statistic           = "Sum"
  period              = var.no_logs_period_seconds
  evaluation_periods  = 1
  threshold           = 0
  comparison_operator = "LessThanOrEqualToThreshold"
  treat_missing_data  = "breaching"
  alarm_actions       = local.alarm_actions
  ok_actions          = local.alarm_actions
}
