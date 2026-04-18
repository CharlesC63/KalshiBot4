# Remote state lives in S3 with a DynamoDB lock table.
#
# Bootstrap: the state bucket + lock table must exist BEFORE `terraform init`.
# They are created out-of-band (not managed by this workspace) to avoid a
# chicken-and-egg cycle where destroying infra would delete the state.
#
# Create once per account:
#
#   aws s3api create-bucket \
#     --bucket kalshibot4-tfstate \
#     --region us-east-1
#   aws s3api put-bucket-versioning \
#     --bucket kalshibot4-tfstate \
#     --versioning-configuration Status=Enabled
#   aws dynamodb create-table \
#     --table-name kalshibot4-tflock \
#     --attribute-definitions AttributeName=LockID,AttributeType=S \
#     --key-schema AttributeName=LockID,KeyType=HASH \
#     --billing-mode PAY_PER_REQUEST \
#     --region us-east-1
#
# Per-environment state keys are scoped by Terraform workspace (`staging`,
# `prod`) via the `workspace_key_prefix` setting below.

terraform {
  backend "s3" {
    bucket               = "kalshibot4-tfstate"
    key                  = "kalshibot4.tfstate"
    region               = "us-east-1"
    dynamodb_table       = "kalshibot4-tflock"
    encrypt              = true
    workspace_key_prefix = "env"
  }
}
