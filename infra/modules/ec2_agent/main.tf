# Reusable module for a KB4 long-running Python agent on EC2.
#
# Used for Agent 1 (ingestion, t3.small) and Agent 2 (trading, t3.medium).
# Creates:
#   * an Ubuntu 22.04 LTS EC2 instance in a public subnet (IGW egress),
#   * a CloudWatch log stream inside the agent's log group (the group
#     itself is created by the observability module — we just open a
#     per-instance stream for the CloudWatch agent to write to).

data "aws_ami" "ubuntu" {
  most_recent = true
  owners      = ["099720109477"] # Canonical's AWS account for official Ubuntu AMIs.

  filter {
    name   = "name"
    values = ["ubuntu/images/hvm-ssd/ubuntu-jammy-22.04-amd64-server-*"]
  }

  filter {
    name   = "virtualization-type"
    values = ["hvm"]
  }

  filter {
    name   = "architecture"
    values = ["x86_64"]
  }
}

locals {
  # Default user_data is a no-op placeholder. Wave 2 will replace this with
  # a real provisioning script (systemd unit + CloudWatch agent install).
  default_user_data = <<-EOT
    #!/bin/bash
    echo "KB4 ${var.name} boot"
  EOT

  effective_user_data = var.user_data != "" ? var.user_data : local.default_user_data
}

resource "aws_instance" "this" {
  ami                    = data.aws_ami.ubuntu.id
  instance_type          = var.instance_type
  subnet_id              = var.subnet_id
  vpc_security_group_ids = var.security_group_ids
  iam_instance_profile   = var.iam_instance_profile_name
  user_data              = local.effective_user_data

  root_block_device {
    volume_size           = var.root_volume_gb
    volume_type           = "gp3"
    delete_on_termination = true
    encrypted             = true
  }

  metadata_options {
    http_endpoint               = "enabled"
    http_tokens                 = "required"
    http_put_response_hop_limit = 2
  }

  tags = merge(
    {
      Name        = "${var.name_prefix}-${var.name}"
      Agent       = var.name
      MetricsPort = var.metrics_port
    },
    var.additional_tags,
  )
}

# One dedicated log stream per instance. The CloudWatch agent (installed
# via user_data in Wave 2) will tail the systemd journal / stdout into it.
resource "aws_cloudwatch_log_stream" "instance" {
  name           = "${var.name}-${aws_instance.this.id}"
  log_group_name = var.log_group_name
}
