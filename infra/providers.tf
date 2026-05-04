provider "aws" {
  region = var.aws_region

  default_tags {
    tags = {
      Project     = "kalshibot4"
      Environment = terraform.workspace
      ManagedBy   = "terraform"
    }
  }
}

# Aliased provider for the DR region (us-west-2 by default). Used by the
# s3_replication and ecr_replication modules. Adding this provider does
# not by itself create resources in us-west-2 — only the modules that
# reference `aws.dr` provision anything there.
provider "aws" {
  alias  = "dr"
  region = var.dr_region

  default_tags {
    tags = {
      Project     = "kalshibot4"
      Environment = terraform.workspace
      ManagedBy   = "terraform"
      DR          = "true"
    }
  }
}
