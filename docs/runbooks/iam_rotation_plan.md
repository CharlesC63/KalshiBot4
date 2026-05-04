# KB4 IAM Rotation Plan: kb4-ops-admin → STS / Identity Center

**Status:** DESIGN — do not execute the cutover without explicit user confirmation.
**Owner:** Phase D track D.1
**Account:** 569016464204 (us-east-1)
**Last updated:** 2026-05-04 (planning pass)

---

## 1. Current state

The KB4 staging environment authenticates ops actions against AWS through **a single
long-lived IAM user**:

| Principal       | Type      | Permissions                               | Credentials              |
|-----------------|-----------|-------------------------------------------|--------------------------|
| `kb4-ops-admin` | IAM user  | Managed policy `AdministratorAccess` (*)  | One active access key (`AKIAYI7AGGNGJKHKLQG2`, created 2026-05-02) |
| `OptionsR`      | IAM user  | (separate; not in scope here)             | — |

(*) Verified via `aws iam list-attached-user-policies --user-name kb4-ops-admin`.

The same access key is currently exported on the sandbox via
`/home/user/workspace/kb4/.env.local` and is used for:

- `terraform plan/apply` against `infra/`,
- ad-hoc CLI calls during incidents,
- the `gh`/CI bridge for repository ops on the sandbox.

The EC2 workloads themselves already use **dedicated instance roles** created by
`infra/modules/iam` and attached via instance profile (`kalshibot4-staging-trading`,
`kalshibot4-staging-ingestion`, plus the Lambda/ECS roles). Those are sound and not the
rotation target — this plan is about the human/admin path.

### Risk summary

1. The ops-admin key is `AdministratorAccess` and was created from the sandbox; if it
   leaks (sandbox image, env file, terminal scrollback) the entire account is at risk.
2. There is no MFA on the user (IAM users for programmatic access cannot have CLI MFA
   enforced cleanly without `aws sts get-session-token`).
3. There is no audit trail beyond CloudTrail showing *who* used the key — only that
   `kb4-ops-admin` did. With one human operator today this is tolerable; it does not
   scale.
4. Key rotation requires ops-on-sandbox coordination because the live key is what would
   be used to *create* its own replacement.

## 2. Target state

We want a **two-tier identity model**:

### Tier 1 — humans

- Adopt **AWS IAM Identity Center** (formerly AWS SSO) as the human entry point. Even
  for a one-person account this is the right shape because it makes adding teammates
  later a 30-second operation and gives MFA-by-default + short-lived STS credentials.
- Identity Center is currently **NOT enabled** on this account
  (`aws sso-admin list-instances` returned `[]`). Enabling it is a one-time console
  bootstrap (Identity Center → Enable → choose "Identity Center directory" so we
  don't tie it to an external IdP yet).
- Two permission sets:
  - `KB4Admin` — full admin, used only for break-glass.
  - `KB4Ops` — scoped policy (see §4) covering: terraform plan/apply on the KB4
    workspaces, Secrets Manager rotate, EC2 reboot/start, S3 read+write to
    `kalshibot4-staging*`, CloudWatch read, SSM SessionManager start, ECR push.
- The sandbox uses `aws sso login --profile kb4-ops` to mint short-lived
  (8-hour) credentials. `~/.aws/config` profile shape:

  ```ini
  [profile kb4-ops]
  sso_session       = kb4
  sso_account_id    = 569016464204
  sso_role_name     = KB4Ops
  region            = us-east-1
  output            = json

  [sso-session kb4]
  sso_start_url     = https://kb4.awsapps.com/start
  sso_region        = us-east-1
  sso_registration_scopes = sso:account:access
  ```

### Tier 2 — automation (CI / scripts)

- GitHub Actions: replace any `AWS_ACCESS_KEY_ID` repo secrets with **OIDC** to a
  role `kalshibot4-staging-github-deploy` (trust policy below in §4). No long-lived
  keys live in GitHub.
- Sandbox automation that legitimately needs to run unattended (e.g. cron pulling
  metrics) gets its own scoped IAM role assumed via `aws sts assume-role-with-web-identity`
  if Perplexity provides an OIDC token; otherwise a dedicated narrow IAM user
  (`kb4-sandbox-readonly`) with `ReadOnlyAccess` + nothing else.

### Tier 3 — workloads

- **Already in good shape.** EC2 instance roles (`kalshibot4-staging-trading`,
  `kalshibot4-staging-ingestion`), Lambda exec roles, ECS task roles are all
  already scoped and managed by `infra/modules/iam`. The only enhancement is to
  tighten Secrets Manager access to *just* the secret prefixes each role actually
  reads (today they all read `values(secret_arns)` regardless of need) — see
  the per-role JSON under `infra/iam/`.

## 3. Migration runbook (manual cutover — requires user approval)

The cutover order matters: we must not break the ability to mint a new admin
credential while removing the old one. **Do not run this without confirming each step.**

### Step 0 — pre-flight (no-op, safe)

- [ ] User logs into the AWS console as the `kb4-ops-admin` user one last time and
      enables a console password (if not already set) so there is a non-key path
      available during rotation.
- [ ] Confirm CloudTrail is on (`aws cloudtrail describe-trails`); if not, enable a
      single multi-region trail before any IAM changes. Auditing the migration is
      cheap insurance.

### Step 1 — enable Identity Center

- [ ] In console: AWS Identity Center → "Enable". Choose **Identity Center directory**
      (not external IdP). This creates an Identity Center instance in us-east-1.
- [ ] Add user "ops" with the operator's email; verify the invite email and set MFA
      (TOTP or hardware key — strongly prefer hardware key for break-glass).
- [ ] Create permission set `KB4Admin`: attach managed policy
      `AdministratorAccess`. Session duration: 1 hour.
- [ ] Create permission set `KB4Ops`: attach the inline policy in
      `infra/iam/permission_set_kb4_ops.json` (this repo). Session duration: 8 hours.
- [ ] Assign both permission sets to the operator on the management account.
- [ ] On the sandbox: `aws configure sso --profile kb4-ops`, then `aws sso login`.
- [ ] Verify: `AWS_PROFILE=kb4-ops aws sts get-caller-identity` shows an assumed-role
      ARN of the form `arn:aws:sts::569016464204:assumed-role/AWSReservedSSO_KB4Ops_*`.

### Step 2 — exercise SSO path before retiring the key

- [ ] With `AWS_PROFILE=kb4-ops` only (unset `AWS_ACCESS_KEY_ID`), run
      `terraform -chdir=infra plan -var-file=staging.tfvars`. Expect zero diff. If it
      fails on a permission, fix the permission set rather than rolling back.
- [ ] Run a representative read: `aws s3 ls s3://kalshibot4-staging/`.
- [ ] Run a representative write that's safe: tag an EC2 instance with a temporary
      tag, then remove it.

### Step 3 — set up GitHub OIDC role

- [ ] Apply the new terraform module `modules/github_oidc` (designed in §4) which
      creates an OIDC provider for `https://token.actions.githubusercontent.com` and
      a role `kalshibot4-staging-github-deploy` trusted only by
      `repo:CharlesC63/KalshiBot4:ref:refs/heads/main` and
      `repo:CharlesC63/KalshiBot4:environment:staging`.
- [ ] Update `.github/workflows/build-images.yml` to use
      `aws-actions/configure-aws-credentials@v4` with `role-to-assume` instead of
      access key secrets. Verify a CI run succeeds.

### Step 4 — retire kb4-ops-admin

Run **only after** the SSO and OIDC paths are proven for at least one full ops day
(prefer one full week, including a real terraform apply and a CI release).

- [ ] `aws iam update-access-key --user-name kb4-ops-admin --access-key-id AKIAYI7AGGNGJKHKLQG2 --status Inactive`
- [ ] Wait 24h. Watch CloudTrail for any `AccessDenied` events sourced from this
      principal — those are the consumers we missed.
- [ ] If clean: `aws iam delete-access-key --user-name kb4-ops-admin --access-key-id AKIAYI7AGGNGJKHKLQG2`
- [ ] Detach `AdministratorAccess`; attach a narrow `BreakGlassRecovery` inline
      policy that only allows re-attaching admin to itself (or simply leave the user
      with no policies — the console password remains as a recovery path).
- [ ] Remove `AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY` from
      `/home/user/workspace/kb4/.env.local`. Commit a note that the env file is now
      SSO-only.

### Step 5 — tighten workload roles

Independent of human-key rotation. Apply the per-role secrets policies in
`infra/iam/role_*_secrets.json` so each EC2/Lambda role can only read the secrets
it actually needs (see §5 mapping). This is a strict reduction in blast radius
of a workload compromise.

## 4. Rollback path

| Failure                                            | Rollback                                                                                                  |
|----------------------------------------------------|-----------------------------------------------------------------------------------------------------------|
| Identity Center enable fails or wrong directory    | `aws sso-admin delete-instance` (only allowed if no permission sets/assignments exist) or just leave it unused; no impact on existing IAM user. |
| `KB4Ops` permission set denies a needed action     | Edit the permission set inline policy; re-apply. The IAM user is still active until step 4.               |
| GitHub OIDC misconfigured (CI breaks)              | Restore the old key as a repo secret temporarily; revert workflow change. The OIDC role can stay in place. |
| Step 4 inactive-key flips a real consumer          | `aws iam update-access-key --status Active` re-enables it within seconds. This is why we wait 24h.        |
| Need to undo Step 5 (tightened workload secrets)   | Re-attach the broad `secrets-read` policy by re-applying the prior terraform commit; secrets Manager itself is unchanged. |

The hard "point of no return" is **deletion** of the access key in step 4. Until
then everything is reversible by `--status Active` or `terraform apply` of the prior
revision. Do not delete the key the same day you mark it inactive.

## 5. IAM artifacts produced by this plan

These are all design artifacts — applying them is a separate, user-confirmed step.

| File                                                  | Purpose                                                       |
|-------------------------------------------------------|---------------------------------------------------------------|
| `infra/iam/permission_set_kb4_admin.json`             | Identity Center permission set (admin, break-glass).          |
| `infra/iam/permission_set_kb4_ops.json`               | Identity Center permission set (day-to-day ops).              |
| `infra/iam/role_github_oidc_trust.json`               | Trust policy for GitHub Actions OIDC role.                    |
| `infra/iam/role_github_oidc_permissions.json`         | Permission policy for GitHub Actions OIDC role (ECR push, S3 deploy artifacts, terraform state read/lock). |
| `infra/iam/role_trading_secrets.json`                 | Tightened secrets policy for trading EC2 role.                |
| `infra/iam/role_ingestion_secrets.json`               | Tightened secrets policy for ingestion EC2 role.              |
| `infra/iam/role_emos_refit_secrets.json`              | Tightened secrets policy for emos_refit Lambda role.          |
| `infra/iam/role_alpha_miner_secrets.json`             | Tightened secrets policy for alpha_miner ECS task role.       |
| `infra/iam/role_decay_monitor_secrets.json`           | Tightened secrets policy for decay_monitor Lambda role.       |

### Per-workload secret access mapping

Used in the JSON policies above. The Kalshi credentials are the most sensitive —
only `trading` should read the private key.

| Role           | Reads                                                                |
|----------------|----------------------------------------------------------------------|
| trading        | `redis_url`, `kalshi_api_key`, `kalshi_private_key`, `slack_webhook` |
| ingestion      | `redis_url`, `synoptic_token`, `open_meteo_api_key`                  |
| emos_refit     | `redis_url`                                                          |
| alpha_miner    | `redis_url`, `slack_webhook`                                         |
| decay_monitor  | `redis_url`, `slack_webhook`                                         |

(Compare to today, where every role reads every secret because of
`values(var.secret_arns)` in `modules/iam/main.tf`.)

## 6. Open questions for the operator

1. Is `kb4.awsapps.com` an acceptable Identity Center start URL, or do you want a
   custom domain / external IdP (Google Workspace, Okta) integration on day 1?
2. Hardware MFA preference: YubiKey (recommended) vs. TOTP-only?
3. Acceptable session duration for `KB4Ops` (8h default in this plan; 1h is more
   secure but more annoying for terraform sessions)?
4. Any other consumers of `kb4-ops-admin` outside this repo + sandbox? Grafana,
   monitoring, third-party tools?

## 7. Out of scope

- Rotating the Kalshi private key itself (handled in D.2 secrets migration).
- Rotating `OptionsR` user (separate; flagged for a future cleanup pass — verify
  whether it's still in use).
- Cross-account access from a separate ops/management account (deferred until a
  prod account exists).
