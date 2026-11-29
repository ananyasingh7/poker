#!/bin/sh
# ABOUTME: Runs one lane of the Phase 1 SwitchingBot pilot against an already-running local Inkling server; resume-safe.
# Usage: run_phase1_chain.sh DIRECTION ARM [SEEDS]   (server: INKLING_PARALLEL=4 scripts/serve-inkling-local.sh ...)
set -u
cd "$(dirname "$0")/.."
direction=$1; arm=$2; seeds=${3:-3000001..3000003}
echo "=== $direction $arm seeds=$seeds start $(date -u +%FT%TZ)"
failed=0
for seed in $(python3 -c "import sys; a,_,b=sys.argv[1].partition('..'); print(*range(int(a), int(b or a)+1))" "$seeds"); do
    python3 experiments/inkling_learning_study.py --execute --seeds "$seed" \
        --directions "$direction" --arms "$arm" || { echo "seed $seed exited $?"; failed=1; }
done
echo "=== lane finished $(date -u +%FT%TZ) failed=$failed"
exit "$failed"
