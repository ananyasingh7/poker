#!/bin/sh
# ABOUTME: Runs the Phase 1 SwitchingBot study seed by seed (all arms/directions) so a partial run stays balanced.
set -u
cd "$(dirname "$0")/.."
for seed in 3000001 3000002 3000003 3000004 3000005 3000006 3000007 3000008; do
    echo "=== seed $seed start $(date -u +%FT%TZ)"
    python3 experiments/inkling_learning_study.py --execute --spawn-server --seeds "$seed" || echo "seed $seed exited $?"
done
echo "=== chain finished $(date -u +%FT%TZ)"
