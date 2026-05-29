variable "name_prefix" {
  type = string
}

variable "log_retention_days" {
  type = number
}

# --- Observability alarms (P0.7) --------------------------------------------

variable "alerts_sns_topic_arn" {
  description = "ARN of the kb4-alerts SNS topic the alarms publish to."
  type        = string
  default     = "arn:aws:sns:us-east-1:569016464204:kb4-alerts"
}

variable "alarm_prefix" {
  description = "Short alarm-name prefix. Kept as 'kb4' so the auto_response dispatcher routes the alarms and existing subscribers recognise them."
  type        = string
  default     = "kb4"
}

variable "ops_metric_period_seconds" {
  description = "CloudWatch period (s) for the live-agent ops alarms (heartbeat, freshness, rejects, PnL/drawdown, v1 fallback). Must exceed CLOUDWATCH_OPS_FLUSH_SEC (60s) so a healthy flush lands >=1 datapoint per period."
  type        = number
  default     = 300
}

variable "forecast_freshness_max_age_seconds" {
  description = "Age (s) of the freshest forecast write above which kb4-forecast-freshness fires. Default 30 min = 6x the 5-min ingestion cycle."
  type        = number
  default     = 1800
}

variable "no_forecast_reject_threshold" {
  description = "no_forecast + uncalibrated_market rejects per ops_metric_period_seconds above which kb4-no-forecast-rate fires."
  type        = number
  default     = 100
}

variable "daily_pnl_low_cents" {
  description = "Daily PnL (cents) below which kb4-daily-pnl-low fires. Negative = a loss floor (default -$500)."
  type        = number
  default     = -50000
}

variable "equity_drawdown_pct_threshold" {
  description = "Equity drawdown percent above which kb4-equity-drawdown fires."
  type        = number
  default     = 15
}

variable "v1_fallback_threshold" {
  description = "EMOS v1/passthrough fallbacks per ops_metric_period_seconds above which kb4-v1-fallback-rate fires."
  type        = number
  default     = 20
}

variable "promotion_period_seconds" {
  description = "CloudWatch period (s) for kb4-promotion-stalled. Default 1 day to match the nightly calibration-audit Lambda cadence."
  type        = number
  default     = 86400
}

variable "no_logs_period_seconds" {
  description = "Window (s) of zero log events that trips the kb4-*-no-logs alarms."
  type        = number
  default     = 900
}
