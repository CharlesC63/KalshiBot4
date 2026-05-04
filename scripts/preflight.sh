#!/usr/bin/env bash
# preflight.sh — local smoke gate before pushing or deploying.
#
# Performs three checks:
#   1) py_compile every .py file under src/ (catches syntax errors fast)
#   2) import-smoke for the trading agent module
#   3) md5 anchor check on three files known to define live good state
#
# Anchors are intentionally hard-coded. If a code change is intended to
# alter one of these, the anchor here must be updated in the SAME commit.
# This is a forcing function — accidental drift fails the check.
#
# Anchors captured 2026-05-04 from EC2 i-0a1a161cc85220ef7 (R0 forward-roll,
# PR #101 head). See kb4_completion_plan_v3_full.md §1.5 for provenance.
#
# Usage:
#   bash scripts/preflight.sh
# Exits non-zero on first failure. CI and `make smoke` both call this.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "==> [1/3] py_compile sweep over src/"
python -m compileall -q src/

echo "==> [2/3] import smoke: trading agent + decision pipeline"
python -c "
import importlib
mods = [
    'kalshibot4.agents.trading.decision_pipeline',
    'kalshibot4.shared.alpha.signals.emos_edge',
    'kalshibot4.shared.risk.conviction',
]
for m in mods:
    importlib.import_module(m)
    print(f'  ok: {m}')
"

echo "==> [3/3] anchor md5 check (live good state, R0 2026-05-04)"

# Function: assert md5 of $1 equals $2
check_md5() {
    local path="$1"
    local expected="$2"
    if [[ ! -f "$path" ]]; then
        echo "  FAIL: $path missing" >&2
        exit 2
    fi
    local actual
    actual=$(md5sum "$path" | awk '{print $1}')
    if [[ "$actual" != "$expected" ]]; then
        echo "  FAIL: $path md5 drift" >&2
        echo "        expected: $expected" >&2
        echo "        actual:   $actual" >&2
        echo "  If this change is intentional, update scripts/preflight.sh" >&2
        echo "  in the SAME commit with the new md5." >&2
        exit 3
    fi
    echo "  ok: $path  $actual"
}

check_md5 "src/kalshibot4/agents/trading/decision_pipeline.py"   "c448c8b0c5599b6d2e5907a93e330de4"
check_md5 "src/kalshibot4/shared/alpha/signals/emos_edge.py"     "fbce998f7b795157ff97cd034c40d76b"
check_md5 "src/kalshibot4/shared/risk/conviction.py"             "e9073e91d59f104692e67ebb75c5e698"

echo "==> preflight: PASS"
