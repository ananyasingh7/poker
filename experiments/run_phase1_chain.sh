#!/bin/sh
# ABOUTME: Runs the Phase 1 SwitchingBot study in priority order (core contrast first, then wider arms/directions); resume-safe.
set -u
cd "$(dirname "$0")/.."
# launchd jobs cannot read /Volumes/FastSSD (macOS privacy), so use internal-disk copies.
LLAMA_SERVER="${LLAMA_SERVER:-$PWD/runs/llama-bin/llama-server}"
INKLING_BASE="${INKLING_BASE:-$PWD/runs/models/Inkling-2-Mini-IQ4_NL.gguf}"
export LLAMA_SERVER INKLING_BASE

run() { # seeds direction arms...
    seeds=$1; direction=$2; shift 2
    echo "=== $direction seeds=$seeds arms=$* start $(date -u +%FT%TZ)"
    python3 experiments/inkling_learning_study.py --execute --spawn-server \
        --seeds "$seeds" --directions "$direction" --arms "$@" || echo "exited $?"
}
# Local Inkling does ~1 hand/minute, so the full 288-session design is infeasible.
# Priority: primary contrast (fresh vs frozen vs no_memory) plus the no-switch sham.
for seed in 3000001 3000002 3000003; do
    run $seed station_to_overfolder frozen_notes_h40 fresh_obs_notes no_memory
    run $seed sham_stationary_h40 fresh_obs_notes
done
for seed in 3000001 3000002; do
    run $seed station_to_overfolder tracker_plus_notes sliding_tracker oracle_cheat_sheet
    run $seed overfolder_to_station frozen_notes_h40 fresh_obs_notes no_memory
done
echo "=== chain finished $(date -u +%FT%TZ)"
