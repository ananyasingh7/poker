#!/bin/sh
# ABOUTME: Hybrid overnight orchestrator: finishes Seed-1 locally (~1.5h, then stops GPU), while mining Stage 2B+2A on Tinker :free (23:30-05:30).
# Usage:
#   DRY_RUN=1 sh experiments/run_overnight_12_to_7.sh          # validate paths & plan (0 GPU / 0 API)
#   sh experiments/run_overnight_12_to_7.sh                    # run live (hard stop 05:25 Tinker / 06:50 local)
set -eu
cd "$(dirname "$0")/.."

# Load local .env (TINKER_API_KEY) if present without echoing secrets.
if [ -f .env ]; then
    set -a
    # shellcheck disable=SC1091
    . ./.env
    set +a
fi

URL=${INKLING_URL:-http://127.0.0.1:9934}
TEACHER_BACKEND=${TEACHER_BACKEND:-tinker-free}
TINKER_PYTHON=${TINKER_PYTHON:-runs/inkling-training-env/bin/python}
TINKER_MODEL=${TINKER_MODEL:-thinkingmachines/Inkling-2-Mini:peft:65536:free}
LOCAL_MODEL=${LOCAL_MODEL:-inkling-phase0}
RUNS=${RUNS_DIR:-runs/switching-learning/v3}
OUT_STUDY=${OUT_STUDY:-results/24-switching-learning-v3}
DATA_DIR=${DATA_DIR:-/Volumes/FastSSD/projects/poker/datasets}
LOG_DIR="$DATA_DIR/logs"
TINKER_STOP_AT=${TINKER_STOP_AT:-05:25}
TINKER_WORKERS=${TINKER_WORKERS:-8}
TINKER_ATTEMPTS=${TINKER_ATTEMPTS:-4}
TINKER_TEMP=${TINKER_TEMP:-0.6}
TINKER_EFFORT=${TINKER_EFFORT:-0.3}
RUN_LOCAL_PHASE1=${RUN_LOCAL_PHASE1:-1}
DRY_RUN=${DRY_RUN:-0}

resolve_iso() {
    python3 -c '
import datetime, re, sys
raw = sys.argv[1].strip()
if re.fullmatch(r"\d{1,2}:\d{2}", raw):
    hh, mm = (int(x) for x in raw.split(":"))
    now = datetime.datetime.now()
    t = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if t <= now:
        t += datetime.timedelta(days=1)
    print(t.isoformat(timespec="seconds"))
else:
    print(datetime.datetime.fromisoformat(raw).isoformat(timespec="seconds"))
' "$1"
}

TINKER_STOP_ISO=$(resolve_iso "$TINKER_STOP_AT")

mkdir -p "$DATA_DIR" "$LOG_DIR" "$OUT_STUDY/lane-logs"

MAIN_LOG="$LOG_DIR/overnight_hybrid_$(date +%Y%m%d_%H%M%S).log"
TINKER_LOG="$LOG_DIR/tinker_star_$(date +%Y%m%d_%H%M%S).log"
SERVER_LOG="$LOG_DIR/llama_server_par4.log"
SERVER_PID=""
TINKER_PID=""

log() {
    printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" | tee -a "$MAIN_LOG"
}

stop_local_server() {
    if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
        log "Stopping local llama-server (pid=$SERVER_PID)..."
        kill "$SERVER_PID" 2>/dev/null || true
        i=0
        while kill -0 "$SERVER_PID" 2>/dev/null && [ "$i" -lt 15 ]; do
            sleep 1
            i=$((i + 1))
        done
        if kill -0 "$SERVER_PID" 2>/dev/null; then
            kill -9 "$SERVER_PID" 2>/dev/null || true
        fi
        SERVER_PID=""
        log "Local llama-server stopped (Mac GPU idle)."
    fi
}

cleanup() {
    stop_local_server
    if [ -n "$TINKER_PID" ] && kill -0 "$TINKER_PID" 2>/dev/null; then
        log "Stopping background Tinker STaR pipeline (pid=$TINKER_PID)..."
        kill "$TINKER_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

PB_INPUT="$DATA_DIR/pokerbench-train-canonical-1200.jsonl"
STAGE2B_OUT="$DATA_DIR/stage2b-canonical-v3.jsonl"
STAGE2B_MAN="$DATA_DIR/stage2b-canonical-v3.manifest.json"
STAGE2A_OUT="$DATA_DIR/stage2a-canonical-pb.jsonl"
STAGE2A_MAN="$DATA_DIR/stage2a-canonical-pb.manifest.json"

[ -f "$PB_INPUT" ] || { echo "ERROR: missing $PB_INPUT" >&2; exit 1; }
[ -d "$RUNS" ] || { echo "ERROR: missing $RUNS (is FastSSD mounted?)" >&2; exit 1; }
if [ "$TEACHER_BACKEND" = "tinker-free" ]; then
    [ -x "$TINKER_PYTHON" ] || { echo "ERROR: missing Tinker python at $TINKER_PYTHON" >&2; exit 1; }
    [ -n "${TINKER_API_KEY:-}" ] || { echo "ERROR: TINKER_API_KEY not set (check .env)" >&2; exit 1; }
fi

log "=== Hybrid Overnight Run Plan ==="
log "RUN_LOCAL_PHASE1=$RUN_LOCAL_PHASE1 TEACHER_BACKEND=$TEACHER_BACKEND"
log "TINKER_MODEL=$TINKER_MODEL TINKER_WORKERS=$TINKER_WORKERS TINKER_ATTEMPTS=$TINKER_ATTEMPTS TINKER_STOP_ISO=$TINKER_STOP_ISO"
log "MAIN_LOG=$MAIN_LOG"
log "TINKER_LOG=$TINKER_LOG"

if [ "$DRY_RUN" = "1" ]; then
    log "DRY_RUN=1: verifying inputs, Tinker python, and CLI help (0 GPU / 0 API calls)."
    ls -lh "$PB_INPUT" "$STAGE2B_OUT" 2>/dev/null || true
    "$TINKER_PYTHON" experiments/build_fulltable_sft.py canonical-stage2b --help >/dev/null
    "$TINKER_PYTHON" experiments/build_fulltable_sft.py canonical-stage2a --help >/dev/null
    "$TINKER_PYTHON" -c "import tinker, tinker_cookbook; print('Tinker SDK OK')" | tee -a "$MAIN_LOG"
    log "DRY_RUN OK."
    exit 0
fi

# --- Cloud track: Tinker :free Stage 2B -> Stage 2A (runs inside 23:30-05:30, $0.00) ---
run_tinker_track() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Checking Tinker 23:30-05:30 training window..." >>"$TINKER_LOG"
    "$TINKER_PYTHON" experiments/training_guard.py --check-window >>"$TINKER_LOG" 2>&1

    STAGE2B_DIRS=""
    for d in \
        "$RUNS/station_to_overfolder/no_memory/seed-3000001" \
        "$RUNS/station_to_overfolder/sliding_tracker/seed-3000001" \
        "$RUNS/station_to_overfolder/fresh_obs_notes/seed-3000001" \
        "$RUNS/station_to_overfolder/frozen_notes_h40/seed-3000001" \
        "$RUNS/station_to_overfolder/tracker_plus_notes/seed-3000001" \
        "$RUNS/overfolder_to_station/no_memory/seed-3000001" \
        "$RUNS/overfolder_to_station/sliding_tracker/seed-3000001" \
        "$RUNS/overfolder_to_station/fresh_obs_notes/seed-3000001" \
        "$RUNS/overfolder_to_station/frozen_notes_h40/seed-3000001" \
        "$RUNS/overfolder_to_station/tracker_plus_notes/seed-3000001"
    do
        if [ -f "$d/seat-0.jsonl" ] && [ -f "$d/decisions.jsonl" ]; then
            STAGE2B_DIRS="$STAGE2B_DIRS $d"
        fi
    done

    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting Tinker :free Stage 2B (workers=$TINKER_WORKERS attempts=$TINKER_ATTEMPTS stop=$TINKER_STOP_ISO)" >>"$TINKER_LOG"
    # shellcheck disable=SC2086
    "$TINKER_PYTHON" experiments/build_fulltable_sft.py canonical-stage2b \
        --run-dirs $STAGE2B_DIRS \
        --out "$STAGE2B_OUT" \
        --manifest "$STAGE2B_MAN" \
        --teacher-backend tinker-free \
        --teacher-model "$TINKER_MODEL" \
        --attempts "$TINKER_ATTEMPTS" \
        --temperature "$TINKER_TEMP" \
        --max-tokens 2048 \
        --tinker-effort "$TINKER_EFFORT" \
        --sizing-rel-tol 0.15 \
        --workers "$TINKER_WORKERS" \
        --resume \
        --stop-at "$TINKER_STOP_ISO" \
        --verbose >>"$TINKER_LOG" 2>&1 || echo "[$(date '+%Y-%m-%d %H:%M:%S')] WARN: Stage 2B exited non-zero" >>"$TINKER_LOG"

    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Stage 2B stats:" >>"$TINKER_LOG"
    cat "${STAGE2B_OUT}.stats.json" >>"$TINKER_LOG" 2>/dev/null || true

    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting Tinker :free Stage 2A (workers=$TINKER_WORKERS attempts=$TINKER_ATTEMPTS stop=$TINKER_STOP_ISO)" >>"$TINKER_LOG"
    "$TINKER_PYTHON" experiments/build_fulltable_sft.py canonical-stage2a \
        --input "$PB_INPUT" \
        --out "$STAGE2A_OUT" \
        --manifest "$STAGE2A_MAN" \
        --teacher-backend tinker-free \
        --teacher-model "$TINKER_MODEL" \
        --attempts "$TINKER_ATTEMPTS" \
        --temperature "$TINKER_TEMP" \
        --max-tokens 2048 \
        --tinker-effort "$TINKER_EFFORT" \
        --sizing-rel-tol 0.10 \
        --workers "$TINKER_WORKERS" \
        --resume \
        --stop-at "$TINKER_STOP_ISO" \
        --exclude-prompts data/eval/pokerbench-test-stratified-40.jsonl \
        --verbose >>"$TINKER_LOG" 2>&1 || echo "[$(date '+%Y-%m-%d %H:%M:%S')] WARN: Stage 2A exited non-zero" >>"$TINKER_LOG"

    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Stage 2A stats:" >>"$TINKER_LOG"
    cat "${STAGE2A_OUT}.stats.json" >>"$TINKER_LOG" 2>/dev/null || true
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Tinker :free STaR pipeline finished." >>"$TINKER_LOG"
}

if [ "$TEACHER_BACKEND" = "tinker-free" ]; then
    log "Launching Tinker :free STaR pipeline in parallel -> $TINKER_LOG"
    run_tinker_track &
    TINKER_PID=$!
fi

# --- Local track: Phase 1 Seed-1 closeout (~1.5h, apples-to-apples on Inkling-2-Mini-IQ4_NL) ---
if [ "$RUN_LOCAL_PHASE1" = "1" ]; then
    if curl -sf "$URL/health" >/dev/null 2>&1; then
        log "Local llama-server already healthy at $URL."
    else
        log "Starting local 4-slot llama-server for Phase 1 -> $SERVER_LOG"
        sh experiments/serve_phase1_par4.sh >"$SERVER_LOG" 2>&1 &
        SERVER_PID=$!
        ready=0
        i=0
        while [ "$i" -lt 90 ]; do
            if curl -sf "$URL/health" >/dev/null 2>&1; then
                ready=1
                break
            fi
            if ! kill -0 "$SERVER_PID" 2>/dev/null; then
                log "ERROR: llama-server exited prematurely; check $SERVER_LOG"
                exit 1
            fi
            sleep 1
            i=$((i + 1))
        done
        if [ "$ready" -ne 1 ]; then
            log "ERROR: llama-server did not become healthy within 90s"
            exit 1
        fi
        log "Local llama-server healthy (pid=$SERVER_PID)."
    fi

    log "--- Phase 1 (Local): Closing out Seed 3000001 ---"
    python3 experiments/inkling_learning_study.py \
        --url "$URL" --runs "$RUNS" --out "$OUT_STUDY" --seeds 3000001 \
        --directions sham_stationary_h40 --arms sliding_tracker --execute \
        >"$OUT_STUDY/lane-logs/sham_stationary_h40__sliding_tracker__seed-3000001.resume.log" 2>&1 &
    p1=$!

    python3 experiments/inkling_learning_study.py \
        --url "$URL" --runs "$RUNS" --out "$OUT_STUDY" --seeds 3000001 \
        --directions sham_stationary_h40 --arms fresh_obs_notes --execute \
        >"$OUT_STUDY/lane-logs/sham_stationary_h40__fresh_obs_notes__seed-3000001.resume.log" 2>&1 &
    p2=$!

    python3 experiments/inkling_learning_study.py \
        --url "$URL" --runs "$RUNS" --out "$OUT_STUDY" --seeds 3000001 \
        --directions overfolder_to_station --arms no_memory --execute \
        >"$OUT_STUDY/lane-logs/overfolder_to_station__no_memory__seed-3000001.probes.log" 2>&1 &
    p3=$!

    p1_rc=0; p2_rc=0; p3_rc=0
    wait "$p1" || p1_rc=$?
    wait "$p2" || p2_rc=$?
    wait "$p3" || p3_rc=$?
    log "Phase 1 local lanes finished (sham_sliding=$p1_rc, sham_fresh=$p2_rc, o2s_no_mem=$p3_rc)."

    # Shut down Mac GPU IMMEDIATELY once Phase 1 finishes!
    stop_local_server

    log "Refreshing aggregate v3 SwitchingBot analysis..."
    python3 experiments/inkling_learning_study.py \
        --url "$URL" --runs "$RUNS" --out "$OUT_STUDY" --seeds 3000001 \
        --directions station_to_overfolder overfolder_to_station \
        --arms no_memory sliding_tracker fresh_obs_notes frozen_notes_h40 tracker_plus_notes \
        --analyze-only >>"$MAIN_LOG" 2>&1 || log "WARN: analyze-only returned non-zero"
fi

# Wait for Tinker cloud track to complete cleanly.
if [ -n "$TINKER_PID" ]; then
    log "Waiting for Tinker :free STaR pipeline (pid=$TINKER_PID)..."
    tinker_rc=0
    wait "$TINKER_PID" || tinker_rc=$?
    TINKER_PID=""
    log "Tinker :free STaR pipeline exited with code $tinker_rc."
fi

log "=== Hybrid Overnight Run Complete ==="
