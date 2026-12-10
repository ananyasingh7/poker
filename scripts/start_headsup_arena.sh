#!/usr/bin/env bash
# Launch the cloud-backed (Tinker :free, $0, 0% Mac GPU) Heads-Up Arena + optional cloudflared HTTPS tunnel.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

PORT="${HEADSUP_PORT:-8765}"
MODEL="${HEADSUP_MODEL:-grpo_v3}"
PASSCODE="${HEADSUP_PASSCODE:-$(python3 -c 'import secrets; print(secrets.token_hex(4).upper())')}"
LOCAL_ONLY=0
EXTRA_ARGS=()

for arg in "$@"; do
  case "$arg" in
    --local-only) LOCAL_ONLY=1 ;;
    *) EXTRA_ARGS+=("$arg") ;;
  esac
done

if [ -f .env ]; then
  set -a
  # shellcheck disable=SC1091
  . ./.env
  set +a
fi

SRV_PID=""
CF_PID=""
cleanup() {
  echo ""
  echo "[arena] Shutting down..."
  [ -n "$CF_PID" ] && kill "$CF_PID" 2>/dev/null || true
  [ -n "$SRV_PID" ] && kill "$SRV_PID" 2>/dev/null || true
  wait "$CF_PID" 2>/dev/null || true
  wait "$SRV_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "[arena] Starting Heads-Up Arena on http://127.0.0.1:${PORT} (model=${MODEL}, Tinker :free \$0)..."
runs/inkling-training-env/bin/python experiments/headsup_server.py \
  --host 127.0.0.1 \
  --port "$PORT" \
  --passcode "$PASSCODE" \
  --default-model "$MODEL" \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} &
SRV_PID=$!

for _ in $(seq 1 30); do
  if curl -sf "http://127.0.0.1:${PORT}/api/session" >/dev/null 2>&1; then
    break
  fi
  sleep 0.3
done

echo ""
echo "================================================================"
echo "  LOCAL URL:  http://127.0.0.1:${PORT}"
echo "  PASSCODE:   ${PASSCODE}"
echo "  MODEL:      ${MODEL} (Tinker :free, \$0.00, 0% Mac GPU)"
echo "================================================================"

if [ "$LOCAL_ONLY" -eq 1 ]; then
  echo "[arena] Running in local-only mode. Press Ctrl-C to stop."
  wait "$SRV_PID"
  exit 0
fi

if ! command -v cloudflared >/dev/null 2>&1; then
  echo "[arena] cloudflared not found; running locally only. Press Ctrl-C to stop."
  wait "$SRV_PID"
  exit 0
fi

echo "[arena] Opening temporary cloudflared HTTPS tunnel for your friend..."
CF_LOG="$(mktemp)"
cloudflared tunnel --url "http://127.0.0.1:${PORT}" --no-autoupdate >"$CF_LOG" 2>&1 &
CF_PID=$!

PUBLIC_URL=""
for _ in $(seq 1 40); do
  PUBLIC_URL="$(grep -Eo 'https://[a-zA-Z0-9-]+\.trycloudflare\.com' "$CF_LOG" | head -n 1 || true)"
  if [ -n "$PUBLIC_URL" ]; then
    break
  fi
  sleep 0.5
done

if [ -n "$PUBLIC_URL" ]; then
  echo ""
  echo "================================================================"
  echo "  SHAREABLE FRIEND URL:  ${PUBLIC_URL}"
  echo "  PASSCODE TO SHARE:     ${PASSCODE}"
  echo "  (Once your friend starts a match, click LOBBY -> SPECTATE on"
  echo "   your Mac, or have them click COPY SPECTATOR LINK!)"
  echo "================================================================"
  echo "Press Ctrl-C to shut down both the tunnel and the server."
else
  echo "[arena] Could not parse cloudflared URL yet — check $CF_LOG"
fi

wait "$SRV_PID"
