output "cluster_arn" {
  description = "ECS cluster ARN."
  value       = aws_ecs_cluster.this.arn
}

output "cluster_name" {
  description = "ECS cluster name."
  value       = aws_ecs_cluster.this.name
}

output "task_definition_arn" {
  description = "Task definition ARN (without revision — use :* for IAM)."
  value       = aws_ecs_task_definition.this.arn
}

output "schedule_rule_arn" {
  description = "EventBridge rule ARN that fires the nightly run."
  value       = aws_cloudwatch_event_rule.schedule.arn
}

output "events_role_arn" {
  description = "IAM role EventBridge assumes to invoke ECS RunTask."
  value       = aws_iam_role.events.arn
}
