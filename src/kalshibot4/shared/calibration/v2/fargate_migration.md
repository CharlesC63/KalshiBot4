# Agent 3 Fargate Migration Design — Stage 4 EMOS-GB

**Status**: Design doc only. Implementation is out of scope for this workstream.

---

## Why Stage 4 Requires Fargate

Agent 3 (EMOS refit) currently runs as a lightweight Lambda function on a 6-hour
schedule.  Stage 4 (EMOS-GB with LightGBM) introduces memory, training time, and
package-size constraints that exceed Lambda's limits:

| Constraint | Lambda limit | Stage 4 requirement |
|---|---|---|
| Max memory | 10 GB | ~4–6 GB (LightGBM training on 15 stations × 2 targets) |
| Max execution time | 15 min | ~20–45 min (full GBM grid search across stations) |
| Deployment package | 250 MB unzipped | ~600 MB (LightGBM + CUDA deps) |
| Ephemeral storage | 10 GB | 2–4 GB (model artifacts + parquet cache) |

LightGBM training on 30 days × 15 stations × 2 targets with 200 estimators
takes approximately 5–10 minutes per station on a 4-vCPU instance.  Even with
parallelism, 15 stations × 2 targets = 30 fits, each taking ~2 minutes = 60
minutes total.  This exceeds Lambda's 15-minute timeout.

Cold start is also a concern: the LightGBM Docker image with all dependencies
takes ~30–60 seconds to initialise, which is acceptable for Fargate (one cold
start per 6-hour cycle) but would be unacceptable for Lambda's per-invocation
pricing model.

---

## Proposed Architecture

```
EventBridge (cron 6h)
    │
    ▼
ECS Fargate Task (Agent 3 v2)
    │
    ├── fetch training data from S3 (emos_training/{station}/{target}/*.jsonl)
    ├── run Stage 4 fit (LightGBM) per (station, target)
    ├── write EMOSParamsV2 to S3 (emos_params_v2/{station}/{target}.json)
    └── write EMOSParamsV2 to Redis (emos_params:v2:{station}:{target}, TTL 6.5h)
```

### Task definition sketch

```json
{
  "family": "kb4-emos-refit-v2",
  "cpu": "4096",
  "memory": "8192",
  "requiresCompatibilities": ["FARGATE"],
  "networkMode": "awsvpc",
  "containerDefinitions": [{
    "name": "emos-refit-v2",
    "image": "{ECR_REPO}/kb4-emos-refit-v2:latest",
    "environment": [
      {"name": "AWS_DEFAULT_REGION", "value": "us-east-1"},
      {"name": "REDIS_URL", "value": "{REDIS_ENDPOINT}"},
      {"name": "S3_BUCKET", "value": "{DATA_BUCKET}"}
    ],
    "logConfiguration": {
      "logDriver": "awslogs",
      "options": {
        "awslogs-group": "/ecs/kb4-emos-refit-v2",
        "awslogs-region": "us-east-1",
        "awslogs-stream-prefix": "emos-refit-v2"
      }
    }
  }]
}
```

### Shadow deployment

The Fargate task writes **only** to:
- S3 prefix `emos_params_v2/` (new, not read by v1 agents)
- Redis key pattern `emos_params:v2:{station}:{target}` (new)

Existing v1 agents (A1, A2, A5) continue reading `emos_params:{station}:{target}`
exclusively until a separate, explicit cutover workstream is authorised.

---

## Cutover Plan (Out of Scope)

1. Validate Stage 4 CRPS improvement on 3-month shadow deployment.
2. A/B test v1 vs v2 Redis reads in Agent 1 with 5% traffic.
3. Gradual rollout: 5% → 25% → 100% over 2 weeks.
4. Deprecate Lambda Agent 3 once v2 Fargate passes canary for 30 days.

**Note**: This document is for planning only.  No Terraform, IAM, or ECS
changes are implemented in this workstream.  See the Wave 2 Track C backlog
item for implementation.
