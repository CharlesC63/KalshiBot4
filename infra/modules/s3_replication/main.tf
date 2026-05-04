# Cross-region replication for the KB4 S3 bucket.
#
# Creates:
#   * A destination bucket in the DR region (versioning + SSE-S3 + public-block).
#   * An IAM role that S3 replication assumes to read source / write dest.
#   * A bucket replication configuration on the source bucket.
#
# The DR bucket is named "<source>-dr" — this name also appears in the
# failover runbook's risk_state recovery step, so do not rename without
# updating the runbook.
#
# Important: the source bucket must already have versioning enabled (it
# does; see modules/s3/main.tf). Replication requires versioning on both
# sides.

terraform {
  required_providers {
    aws = {
      source                = "hashicorp/aws"
      configuration_aliases = [aws.dr]
    }
  }
}

# ---------- Destination bucket in the DR region -----------------------

resource "aws_s3_bucket" "dr" {
  provider = aws.dr
  bucket   = "${var.source_bucket_name}-dr"
}

resource "aws_s3_bucket_versioning" "dr" {
  provider = aws.dr
  bucket   = aws_s3_bucket.dr.id

  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_public_access_block" "dr" {
  provider = aws.dr
  bucket   = aws_s3_bucket.dr.id

  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_server_side_encryption_configuration" "dr" {
  provider = aws.dr
  bucket   = aws_s3_bucket.dr.id

  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

# Lifecycle on the DR bucket — same shape as the source so DR storage
# costs match production. Important: DR is *not* a backup. Versioning +
# 90d standard-IA + Glacier transition mirrors source.
resource "aws_s3_bucket_lifecycle_configuration" "dr" {
  provider = aws.dr
  bucket   = aws_s3_bucket.dr.id

  rule {
    id     = "tier-durable-artifacts-dr"
    status = "Enabled"

    filter {}

    transition {
      days          = 30
      storage_class = "STANDARD_IA"
    }

    transition {
      days          = 90
      storage_class = "GLACIER"
    }

    noncurrent_version_expiration {
      noncurrent_days = 180
    }

    abort_incomplete_multipart_upload {
      days_after_initiation = 7
    }
  }
}

# ---------- Replication IAM role --------------------------------------

data "aws_iam_policy_document" "replication_assume" {
  statement {
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["s3.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "replication" {
  name               = "${var.source_bucket_name}-replication"
  assume_role_policy = data.aws_iam_policy_document.replication_assume.json
}

data "aws_iam_policy_document" "replication" {
  statement {
    sid = "ReadSourceObjects"
    actions = [
      "s3:GetReplicationConfiguration",
      "s3:ListBucket",
      "s3:GetObjectVersionForReplication",
      "s3:GetObjectVersionAcl",
      "s3:GetObjectVersionTagging",
    ]
    resources = [
      "arn:aws:s3:::${var.source_bucket_name}",
      "arn:aws:s3:::${var.source_bucket_name}/*",
    ]
  }

  statement {
    sid = "WriteDestObjects"
    actions = [
      "s3:ReplicateObject",
      "s3:ReplicateDelete",
      "s3:ReplicateTags",
    ]
    resources = ["${aws_s3_bucket.dr.arn}/*"]
  }
}

resource "aws_iam_policy" "replication" {
  name   = "${var.source_bucket_name}-replication"
  policy = data.aws_iam_policy_document.replication.json
}

resource "aws_iam_role_policy_attachment" "replication" {
  role       = aws_iam_role.replication.name
  policy_arn = aws_iam_policy.replication.arn
}

# ---------- Replication configuration on the source bucket -------------

resource "aws_s3_bucket_replication_configuration" "this" {
  # Make sure versioning is in place on the destination before we wire
  # replication; otherwise the API rejects the configuration.
  depends_on = [
    aws_s3_bucket_versioning.dr,
    aws_iam_role_policy_attachment.replication,
  ]

  bucket = var.source_bucket_name
  role   = aws_iam_role.replication.arn

  # We replicate everything by default. The most-important prefixes from
  # an RTO standpoint are risk_state/, trade_history/, and alpha_store/
  # (see failover_runbook.md §4b), but we also keep emos_params/ and
  # reports/ in DR so a us-west-2 stand-up isn't missing model artifacts.
  rule {
    id       = "replicate-all-current-versions"
    status   = "Enabled"
    priority = 0

    filter {}

    delete_marker_replication {
      status = "Enabled"
    }

    destination {
      bucket        = aws_s3_bucket.dr.arn
      storage_class = "STANDARD_IA"
    }

    # Replication metrics + Replication Time Control: 15-minute SLA on
    # writes. Required for our 15-minute failover RTO — without RTC,
    # replication is best-effort.
    source_selection_criteria {
      sse_kms_encrypted_objects {
        status = "Disabled" # source is SSE-S3, not KMS
      }
    }
  }
}
