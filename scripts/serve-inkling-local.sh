#!/bin/sh
# Launch one local Inkling treatment. Stop with Ctrl-C.
set -eu

server=${LLAMA_SERVER:-/Volumes/FastSSD/inkling-pi-test/runtime/build/bin/llama-server}
base=${INKLING_BASE:-/Volumes/FastSSD/inkling-pi-test/models/Inkling-2-Mini-IQ4_NL.gguf}
reasoning=${INKLING_REASONING:-}
effort=${INKLING_EFFORT:-}
lora=${INKLING_LORA:-}
port=${INKLING_PORT:-9934}
ctx_size=${INKLING_CTX_SIZE:-8192}
parallel=${INKLING_PARALLEL:-1}

usage() {
    cat <<'USAGE'
Usage: serve-inkling-local.sh [--reasoning on|off] [--effort none|low|medium]
                              [--lora PATH] [--port PORT] [--ctx-size TOKENS]
Defaults are reasoning off, effort none, no adapter, port 9934, and context 8192.
Set only --reasoning on to use low effort. Set only --effort low or medium to enable reasoning.
Set INKLING_PARALLEL=N for N slots (ctx-size is shared: pass N x per-slot context).
Environment overrides: LLAMA_SERVER, INKLING_BASE, INKLING_REASONING, INKLING_EFFORT,
                       INKLING_LORA, INKLING_PORT, INKLING_CTX_SIZE.
CLI options override the corresponding environment settings.
USAGE
}

die() { printf '%s\n' "$*" >&2; exit 2; }
while [ "$#" -gt 0 ]; do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --reasoning|--effort|--lora|--port|--ctx-size)
            [ "$#" -ge 2 ] || die "Missing value for $1"
            case "$1" in
                --reasoning) reasoning=$2 ;;
                --effort) effort=$2 ;;
                --lora) lora=$2 ;;
                --port) port=$2 ;;
                --ctx-size) ctx_size=$2 ;;
            esac
            shift 2 ;;
        *) die "Unknown option: $1" ;;
    esac
done

if [ -z "$effort" ]; then
    if [ "$reasoning" = on ]; then effort=low; else effort=none; fi
fi
if [ -z "$reasoning" ]; then
    if [ "$effort" = none ]; then reasoning=off; else reasoning=on; fi
fi
case "$reasoning:$effort" in
    off:none|on:low|on:medium) ;;
    *) die "Use reasoning off with none, or reasoning on with low or medium" ;;
esac
case "$port" in ''|*[!0-9]*) die 'Port must be an integer from 1 to 65535' ;; esac
[ "$port" -ge 1 ] && [ "$port" -le 65535 ] || die 'Port must be an integer from 1 to 65535'
case "$ctx_size" in ''|*[!0-9]*) die 'Context size must be a positive integer' ;; esac
[ "$ctx_size" -gt 0 ] || die 'Context size must be a positive integer'
[ -x "$server" ] || die "llama-server is not executable: $server"
[ -f "$base" ] && [ -r "$base" ] || die "Base GGUF is not readable: $base"

# The inference process should load only the requested local files.
unset LLAMA_ARG_MODEL_URL LLAMA_ARG_HF_REPO LLAMA_ARG_HF_FILE LLAMA_ARG_HF_REPO_DRAFT
unset LLAMA_ARG_MODELS_DIR LLAMA_ARG_MODELS_PRESET
set -- -m "$base" --alias inkling-phase0 --host 127.0.0.1 --port "$port" \
    --ctx-size "$ctx_size" --parallel "$parallel" --gpu-layers all --jinja \
    --reasoning "$reasoning" --reasoning-format deepseek \
    --chat-template-kwargs "{\"reasoning_effort\":\"$effort\"}"
if [ -n "$lora" ]; then
    [ -f "$lora" ] && [ -r "$lora" ] || die "LoRA GGUF is not readable: $lora"
    case "$lora" in *,*) die 'Specify one LoRA path without commas' ;; esac
    set -- "$@" --lora "$lora"
fi
exec "$server" "$@"
