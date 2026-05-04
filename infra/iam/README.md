# `infra/iam/` — Design-only IAM policy artifacts

These JSON documents are **not yet wired into terraform**. They are the
target-state policies referenced from
`/home/user/workspace/kb4_iam_rotation_plan.md` (Phase D.1).

Applying any of these files is a separate, user-confirmed change. The order
of operations is described in the rotation plan; in particular, the
Identity Center permission sets cannot be created via terraform until the
operator manually enables Identity Center in the AWS console (one-time
bootstrap).

## File index

| File                                          | What it grants                                                              | Apply path                                                           |
|-----------------------------------------------|------------------------------------------------------------------------------|----------------------------------------------------------------------|
| `permission_set_kb4_admin.json`               | Full admin (break-glass).                                                    | Identity Center → permission set inline policy.                      |
| `permission_set_kb4_ops.json`                 | Day-to-day ops (terraform, secrets rotate, EC2 reboot, S3 RW, ECR push).     | Identity Center → permission set inline policy.                      |
| `role_github_oidc_trust.json`                 | Trust policy for the GitHub Actions OIDC deploy role.                        | New terraform module `infra/modules/github_oidc` (not in this PR).   |
| `role_github_oidc_permissions.json`           | Permission policy for the OIDC role: ECR push, S3 deploys/, tfstate read.    | Same module.                                                         |
| `role_<agent>_secrets.json`                   | Tightened per-role Secrets Manager access (one file per workload).           | Replace the broad `secrets-read` policy in `infra/modules/iam`.      |
| `ingestion_s3_v2.json`                        | Pre-existing scoped S3 policy for ingestion (kept as-is for reference).      | Already in use.                                                      |

## Sensitive secret mapping

| Role           | Secrets it should read (target state)                                |
|----------------|----------------------------------------------------------------------|
| trading        | `redis_url`, `kalshi_api_key`, `kalshi_private_key`, `slack_webhook` |
| ingestion      | `redis_url`, `synoptic_token`, `open_meteo_api_key`                  |
| emos_refit     | `redis_url`                                                          |
| alpha_miner    | `redis_url`, `slack_webhook`                                         |
| decay_monitor  | `redis_url`, `slack_webhook`                                         |

The current state grants every role read access to every secret. Tightening
this is a strict reduction in blast radius for a single workload compromise.
