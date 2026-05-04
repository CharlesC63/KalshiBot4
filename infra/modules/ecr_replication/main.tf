# ECR registry replication (account-level config).
#
# This is a single resource — `aws_ecr_replication_configuration` — that
# tells ECR to replicate matching repositories to a destination region.
# The replication is one-way and asynchronous; new pushes to source
# repositories show up in the destination usually within a couple of
# minutes.
#
# Filter is on `PREFIX_MATCH` against `<env>-` (e.g. `kalshibot4-staging-`)
# so prod and staging can co-exist in the same account without
# cross-replicating.

resource "aws_ecr_replication_configuration" "this" {
  replication_configuration {
    rule {
      destination {
        region      = var.dr_region
        registry_id = var.account_id
      }

      repository_filter {
        filter      = var.repo_prefix
        filter_type = "PREFIX_MATCH"
      }
    }
  }
}
