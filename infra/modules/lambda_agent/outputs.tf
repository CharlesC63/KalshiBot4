output "function_name" {
  description = "Lambda function name."
  value       = aws_lambda_function.this.function_name
}

output "function_arn" {
  description = "Lambda function ARN."
  value       = aws_lambda_function.this.arn
}

output "function_qualified_arn" {
  description = "Lambda function qualified ARN ($LATEST version)."
  value       = aws_lambda_function.this.qualified_arn
}

output "event_rule_name" {
  description = "EventBridge rule name driving the schedule."
  value       = aws_cloudwatch_event_rule.schedule.name
}

output "event_rule_arn" {
  description = "EventBridge rule ARN."
  value       = aws_cloudwatch_event_rule.schedule.arn
}

output "log_group_name" {
  description = "CloudWatch log group the Lambda writes to."
  value       = data.aws_cloudwatch_log_group.agent.name
}
