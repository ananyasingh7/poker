#!/bin/sh
# ABOUTME: Stops each Phase 1 lane job once its seed-3000001 session is graded AND its 5 belief probes are journaled.
cd "$(dirname "$0")/.."
R=runs/switching-learning/v2
probes_done() { # direction arm -> exit 0 when probes.jsonl has all 5 rows for seed 3000001
    python3 - "$1" "$2" "$R/probes.jsonl" <<'PY'
import json, sys
direction, arm, path = sys.argv[1:4]
hands = set()
try:
    for line in open(path):
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("direction") == direction and row.get("arm") == arm and row.get("seed") == 3000001:
            hands.add(row.get("hand"))
except OSError:
    pass
sys.exit(0 if len(hands) >= 5 else 1)
PY
}
while :; do
    left=0
    for spec in fresh:station_to_overfolder/fresh_obs_notes nomem:station_to_overfolder/no_memory \
                frozen:station_to_overfolder/frozen_notes_h40 sham:sham_stationary_h40/fresh_obs_notes; do
        lane=${spec%%:*}; path=${spec#*:}; direction=${path%%/*}; arm=${path#*/}
        if [ -f "$R/$path/seed-3000001/split.json" ] && probes_done "$direction" "$arm"; then
            experiments/durable_job.sh status "p1-$lane" 2>/dev/null | grep -q running && experiments/durable_job.sh stop "p1-$lane"
        else
            left=$((left+1))
        fi
    done
    [ "$left" -eq 0 ] && break
    sleep 60
done
echo "all four seed-3000001 sessions graded and probed $(date -u +%FT%TZ)"
