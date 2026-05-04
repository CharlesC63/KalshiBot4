#!/usr/bin/env bash
# Phase E.1 — bash wrapper for the weekly factory regen.
#
# Used as the ECS container command in `infra/modules/ecs_alpha_miner`
# (instantiated as module.weekly_factory_regen) and locally for ops
# regression checks. Forwards all CLI args (e.g. --dry-run) to the
# Python entry point.
set -euo pipefail

exec python -m kalshibot4.agents.alpha_miner.weekly_regen "$@"
