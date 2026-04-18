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
