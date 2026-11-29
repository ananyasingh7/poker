#!/bin/sh
# ABOUTME: Runs the Phase 1 SwitchingBot study direction by direction (all seeds/arms) so a partial run stays interpretable.
set -u
cd "$(dirname "$0")/.."
# launchd jobs cannot read /Volumes/FastSSD (macOS privacy), so use internal-disk copies.
LLAMA_SERVER="${LLAMA_SERVER:-$PWD/runs/llama-bin/llama-server}"
INKLING_BASE="${INKLING_BASE:-$PWD/runs/models/Inkling-2-Mini-IQ4_NL.gguf}"
export LLAMA_SERVER INKLING_BASE
for direction in station_to_overfolder sham_stationary_h40 overfolder_to_station tight_to_aggressive sham_stationary_h60 aggressive_to_tight; do
    echo "=== $direction start $(date -u +%FT%TZ)"
    python3 experiments/inkling_learning_study.py --execute --spawn-server --directions "$direction" || echo "$direction exited $?"
done
echo "=== chain finished $(date -u +%FT%TZ)"
