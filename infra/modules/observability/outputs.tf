output "log_group_names" {
  description = "CloudWatch log group names keyed by agent."
  value       = { for k, v in aws_cloudwatch_log_group.agent : k => v.name }
}

output "log_group_arns" {
  value = { for k, v in aws_cloudwatch_log_group.agent : k => v.arn }
}

output "alarm_names" {
  description = "Names of the P0.7 observability alarms (all wired to kb4-alerts, all TreatMissingData=breaching)."
  value = [
    aws_cloudwatch_metric_alarm.forecast_freshness.alarm_name,
    aws_cloudwatch_metric_alarm.no_forecast_rate.alarm_name,
    aws_cloudwatch_composite_alarm.daily_pnl_drawdown.alarm_name,
    aws_cloudwatch_metric_alarm.daily_pnl_low.alarm_name,
    aws_cloudwatch_metric_alarm.equity_drawdown.alarm_name,
    aws_cloudwatch_metric_alarm.v1_fallback_rate.alarm_name,
    aws_cloudwatch_metric_alarm.trading_heartbeat.alarm_name,
    aws_cloudwatch_metric_alarm.promotion_stalled.alarm_name,
    aws_cloudwatch_metric_alarm.trading_no_logs.alarm_name,
    aws_cloudwatch_metric_alarm.ingestion_no_logs.alarm_name,
  ]
}
