# Packer template for the KB4 trading-agent AMI.
#
# This template bakes:
#   * Ubuntu 22.04 LTS base (Canonical official, x86_64)
#   * Python 3.11 + repo cloned at /opt/kalshibot4 + venv installed
#   * CloudWatch agent
#   * The systemd unit + wrapper script for `kb4-trading.service`, but
#     LEFT DISABLED — the unit only starts after first boot once the
#     instance role has been attached and Secrets Manager values fetched.
#
# It does NOT bake any secrets (Kalshi private key etc.). Those are pulled
# at boot from Secrets Manager via the instance role, exactly as in
# scripts/deploy/ec2_bootstrap.sh today.
#
# The image is copied to us-west-2 for cross-region DR (see failover
# runbook docs/runbooks/failover_runbook.md).
#
# Usage (planning only — do NOT run during this PR):
#
#   cd infra/packer
#   packer init kb4-trading.pkr.hcl
#   packer build -var "git_ref=$(git rev-parse HEAD)" kb4-trading.pkr.hcl
#
# Output: AMI in us-east-1 + copy in us-west-2, both tagged
# `kalshibot4-trading:<git_ref>:<timestamp>`.

packer {
  required_plugins {
    amazon = {
      version = ">= 1.3.0"
      source  = "github.com/hashicorp/amazon"
    }
  }
}

variable "git_ref" {
  type        = string
  description = "Git SHA or tag baked into the image. Used in the AMI name + tag."
  default     = "dev"
}

variable "primary_region" {
  type    = string
  default = "us-east-1"
}

variable "dr_region" {
  type    = string
  default = "us-west-2"
}

variable "instance_type" {
  type    = string
  default = "t3.medium"
}

variable "repo_url" {
  type    = string
  default = "https://github.com/CharlesC63/KalshiBot4.git"
}

locals {
  ami_name = "kalshibot4-trading-${var.git_ref}-${formatdate("YYYYMMDD-hhmm", timestamp())}"
}

source "amazon-ebs" "trading" {
  ami_name      = local.ami_name
  instance_type = var.instance_type
  region        = var.primary_region

  # Replicate to the DR region during the build itself, so we never end
  # up with a primary-only AMI.
  ami_regions = [var.dr_region]

  source_ami_filter {
    filters = {
      name                = "ubuntu/images/hvm-ssd/ubuntu-jammy-22.04-amd64-server-*"
      architecture        = "x86_64"
      virtualization-type = "hvm"
      root-device-type    = "ebs"
    }
    owners      = ["099720109477"] # Canonical
    most_recent = true
  }

  ssh_username = "ubuntu"

  # IMDSv2 required, matching the ec2_agent module.
  metadata_options {
    http_endpoint               = "enabled"
    http_tokens                 = "required"
    http_put_response_hop_limit = 2
  }

  # Encrypt the AMI snapshots (no KMS key id ⇒ uses the AWS-managed key).
  encrypt_boot = true

  launch_block_device_mappings {
    device_name           = "/dev/sda1"
    volume_size           = 30
    volume_type           = "gp3"
    delete_on_termination = true
    encrypted             = true
  }

  tags = {
    Project    = "kalshibot4"
    Agent      = "trading"
    GitRef     = var.git_ref
    BuiltBy    = "packer"
    DRPair     = "us-east-1/us-west-2"
  }

  snapshot_tags = {
    Project = "kalshibot4"
    Agent   = "trading"
    GitRef  = var.git_ref
  }
}

build {
  name    = "kb4-trading"
  sources = ["source.amazon-ebs.trading"]

  # Phase 1: install OS deps + Python 3.11 (matches ec2_bootstrap.sh).
  provisioner "shell" {
    inline = [
      "set -e",
      "sudo apt-get update -y",
      "sudo apt-get install -y software-properties-common",
      "sudo add-apt-repository -y ppa:deadsnakes/ppa",
      "sudo apt-get update -y",
      "sudo apt-get install -y python3.11 python3.11-venv python3.11-dev build-essential git jq curl awscli",
    ]
  }

  # Phase 2: install CloudWatch agent.
  provisioner "shell" {
    inline = [
      "set -e",
      "wget -q https://s3.amazonaws.com/amazoncloudwatch-agent/ubuntu/amd64/latest/amazon-cloudwatch-agent.deb -O /tmp/cwagent.deb",
      "sudo dpkg -i /tmp/cwagent.deb",
    ]
  }

  # Phase 3: clone repo + install package + venv at the baked git ref.
  provisioner "shell" {
    environment_vars = [
      "GIT_REF=${var.git_ref}",
      "REPO_URL=${var.repo_url}",
    ]
    inline = [
      "set -e",
      "sudo mkdir -p /opt/kalshibot4",
      "sudo chown ubuntu:ubuntu /opt/kalshibot4",
      "git clone $REPO_URL /opt/kalshibot4",
      "cd /opt/kalshibot4 && git fetch --depth=50 origin $GIT_REF || true",
      "cd /opt/kalshibot4 && git checkout -f $GIT_REF || git checkout -f main",
      "python3.11 -m venv /opt/kalshibot4/.venv",
      "/opt/kalshibot4/.venv/bin/pip install --upgrade pip wheel setuptools",
      "/opt/kalshibot4/.venv/bin/pip install -e /opt/kalshibot4",
    ]
  }

  # Phase 4: install systemd unit + wrapper, but DO NOT enable. First-boot
  # script (cloud-init user_data on the launching instance) is responsible
  # for fetching secrets and running `systemctl enable --now`.
  provisioner "file" {
    source      = "files/kb4-trading.service"
    destination = "/tmp/kb4-trading.service"
  }
  provisioner "file" {
    source      = "files/kb4-trading-wrapper.sh"
    destination = "/tmp/kb4-trading-wrapper.sh"
  }
  provisioner "shell" {
    inline = [
      "sudo mv /tmp/kb4-trading.service /etc/systemd/system/kb4-trading.service",
      "sudo mv /tmp/kb4-trading-wrapper.sh /opt/kalshibot4/.venv/bin/kb4-run-trading",
      "sudo chmod 0755 /opt/kalshibot4/.venv/bin/kb4-run-trading",
      "sudo systemctl daemon-reload",
      "sudo systemctl disable kb4-trading.service || true",
    ]
  }

  # Phase 5: marker file so we can verify the AMI is the right one at boot.
  provisioner "shell" {
    environment_vars = ["GIT_REF=${var.git_ref}"]
    inline = [
      "echo $GIT_REF | sudo tee /opt/kalshibot4/.baked_git_ref",
      "date -u +%Y-%m-%dT%H:%M:%SZ | sudo tee /opt/kalshibot4/.baked_at",
    ]
  }
}
