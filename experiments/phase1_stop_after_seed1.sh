#!/bin/sh
# ABOUTME: Stops each Phase 1 lane job once its seed-3000001 session is complete and graded, so seed 2 never starts.
cd "$(dirname "$0")/.."
R=runs/switching-learning/v2
while :; do
    left=0
    for spec in fresh:station_to_overfolder/fresh_obs_notes nomem:station_to_overfolder/no_memory \
                frozen:station_to_overfolder/frozen_notes_h40 sham:sham_stationary_h40/fresh_obs_notes; do
        lane=${spec%%:*}; dir=$R/${spec#*:}/seed-3000001
        if [ -f "$dir/split.json" ]; then
            experiments/durable_job.sh status "p1-$lane" 2>/dev/null | grep -q running && experiments/durable_job.sh stop "p1-$lane"
        else
            left=$((left+1))
        fi
    done
    [ "$left" -eq 0 ] && break
    sleep 60
done
echo "all four seed-3000001 sessions graded $(date -u +%FT%TZ)"
