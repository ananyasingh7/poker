#!/bin/sh
# ABOUTME: Runs the fixed 6-max SwitchingBot 5-clean-arm study against local Inkling on port 9934.
# Usage: SEEDS=3000001..3000006 MAX_PARALLEL=4 sh experiments/run_option_a_5arm.sh
set -u
cd "$(dirname "$0")/.."

SEEDS=${SEEDS:-3000001..3000006}
DIRECTIONS=${DIRECTIONS:-"station_to_overfolder overfolder_to_station sham_stationary_h40"}
ARMS=${ARMS:-"no_memory sliding_tracker fresh_obs_notes frozen_notes_h40 tracker_plus_notes"}
MAX_PARALLEL=${MAX_PARALLEL:-4}
URL=${INKLING_URL:-http://127.0.0.1:9934}
RUNS=${RUNS_DIR:-runs/switching-learning/v3}
OUT=${OUT_DIR:-results/24-switching-learning-v3}
LOG_DIR="$OUT/lane-logs"
mkdir -p "$LOG_DIR"

echo "=== Option A 5-Arm SwitchingBot Study start $(date -u +%FT%TZ) ==="
echo "URL=$URL SEEDS=$SEEDS MAX_PARALLEL=$MAX_PARALLEL"
echo "DIRECTIONS=$DIRECTIONS"
echo "ARMS=$ARMS"

# Verify local server is reachable before launching lanes.
if ! curl -sf "$URL/health" >/dev/null 2>&1; then
    echo "ERROR: local llama-server is not healthy at $URL (start experiments/serve_phase1_par4.sh first)" >&2
    exit 1
fi

seed_list=$(python3 -c "import sys; a,_,b=sys.argv[1].partition('..'); print(' '.join(str(x) for x in range(int(a), int(b or a)+1)))" "$SEEDS")

pids=""
running=0
failed=0

wait_one() {
    # Wait for at least one background lane to finish.
    new_pids=""
    reaped=0
    while [ "$reaped" -eq 0 ]; do
        new_pids=""
        for p in $pids; do
            if kill -0 "$p" 2>/dev/null; then
                new_pids="$new_pids $p"
            else
                wait "$p" || failed=$((failed + 1))
                reaped=1
                running=$((running - 1))
            fi
        done
        pids=$new_pids
        [ "$reaped" -eq 1 ] || sleep 2
    done
}

# Run seed-by-seed so every paired seed finishes all 5 arms across all directions cleanly.
for seed in $seed_list; do
    for direction in $DIRECTIONS; do
        for arm in $ARMS; do
            while [ "$running" -ge "$MAX_PARALLEL" ]; do
                wait_one
            done
            log="$LOG_DIR/${direction}__${arm}__seed-${seed}.log"
            echo "[$(date -u +%FT%TZ)] START seed=$seed dir=$direction arm=$arm -> $log"
            python3 experiments/inkling_learning_study.py \
                --url "$URL" \
                --runs "$RUNS" \
                --out "$OUT" \
                --seeds "$seed" \
                --directions "$direction" \
                --arms "$arm" \
                --execute >"$log" 2>&1 &
            pids="$pids $!"
            running=$((running + 1))
        done
    done
done

for p in $pids; do
    wait "$p" || failed=$((failed + 1))
done

echo "[$(date -u +%FT%TZ)] All lanes finished (failed=$failed). Running aggregate analysis..."
python3 experiments/inkling_learning_study.py \
    --url "$URL" \
    --runs "$RUNS" \
    --out "$OUT" \
    --seeds "$SEEDS" \
    --directions $DIRECTIONS \
    --arms $ARMS \
    --analyze-only

echo "=== Option A study complete $(date -u +%FT%TZ) failed=$failed ==="
exit "$failed"
