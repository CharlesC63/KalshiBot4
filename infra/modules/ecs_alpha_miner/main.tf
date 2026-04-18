# ECS + EventBridge scheduled task for Agent 4 (Alpha Miner).
#
# The miner is a nightly batch: EventBridge fires `schedule_expression`,
# the rule RunTasks on the ECS cluster, and Fargate spins up a fresh
# c5.large-equivalent container, runs `python -m kalshibot4.agents.alpha_miner.main`,
# and terminates. No always-on costs.
#
# Wiring:
#   EventBridge rule → target (ECS cluster + task def + network config)
#   EventBridge needs its own role with `ecs:RunTask` + `iam:PassRole`
#   The task itself uses `var.task_role_arn` for application-side perms
#   and `var.execution_role_arn` for ECR pull + CloudWatch Logs.

locals {
  cluster_name = "${var.name}-cluster"
  family_name  = "${var.name}-task"

  env_list = [
    for k, v in var.env : {
      name  = k
      value = v
    }
  ]
}

resource "aws_ecs_cluster" "this" {
  name = local.cluster_name

  setting {
    name  = "containerInsights"
    value = "disabled"
  }
}

resource "aws_ecs_cluster_capacity_providers" "this" {
  cluster_name       = aws_ecs_cluster.this.name
  capacity_providers = ["FARGATE"]

  default_capacity_provider_strategy {
    capacity_provider = "FARGATE"
    weight            = 1
  }
}

resource "aws_ecs_task_definition" "this" {
  family                   = local.family_name
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = var.cpu
  memory                   = var.memory

  execution_role_arn = var.execution_role_arn
  task_role_arn      = var.task_role_arn

  container_definitions = jsonencode([
    {
      name        = var.name
      image       = var.image
      essential   = true
      command     = var.command
      environment = local.env_list

      logConfiguration = {
        logDriver = "awslogs"
        options = {
          "awslogs-group"         = var.log_group_name
          "awslogs-region"        = var.aws_region
          "awslogs-stream-prefix" = var.name
          "awslogs-create-group"  = "true"
        }
      }
    }
  ])
}

# -------------------- EventBridge schedule + target --------------------

data "aws_iam_policy_document" "events_assume" {
  statement {
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["events.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "events" {
  name               = "${var.name}-events"
  assume_role_policy = data.aws_iam_policy_document.events_assume.json
}

data "aws_iam_policy_document" "events_run_task" {
  statement {
    actions   = ["ecs:RunTask"]
    resources = [replace(aws_ecs_task_definition.this.arn, "/:\\d+$/", ":*")]

    condition {
      test     = "ArnEquals"
      variable = "ecs:cluster"
      values   = [aws_ecs_cluster.this.arn]
    }
  }

  # Let EventBridge pass the task + execution roles to ECS.
  statement {
    actions   = ["iam:PassRole"]
    resources = [var.task_role_arn, var.execution_role_arn]

    condition {
      test     = "StringLike"
      variable = "iam:PassedToService"
      values   = ["ecs-tasks.amazonaws.com"]
    }
  }
}

resource "aws_iam_role_policy" "events_run_task" {
  name   = "${var.name}-events-run-task"
  role   = aws_iam_role.events.id
  policy = data.aws_iam_policy_document.events_run_task.json
}

resource "aws_cloudwatch_event_rule" "schedule" {
  name                = "${var.name}-schedule"
  description         = "Nightly trigger for KB4 alpha miner."
  schedule_expression = var.schedule_expression
}

resource "aws_cloudwatch_event_target" "ecs" {
  rule     = aws_cloudwatch_event_rule.schedule.name
  arn      = aws_ecs_cluster.this.arn
  role_arn = aws_iam_role.events.arn

  ecs_target {
    task_definition_arn = aws_ecs_task_definition.this.arn
    launch_type         = "FARGATE"
    task_count          = 1

    network_configuration {
      subnets          = var.subnet_ids
      security_groups  = var.security_group_ids
      assign_public_ip = false
    }
  }
}
