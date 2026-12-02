#!/bin/sh
# ABOUTME: Serves local Inkling (reasoning low) with 4 continuous-batching slots from the shared internal-disk copy.
M=${POKER_LOCAL_MODELS:-$HOME/poker-local-models}
cd "$(dirname "$0")/.."
LLAMA_SERVER=$M/bin/llama-server INKLING_BASE=$M/Inkling-2-Mini-IQ4_NL.gguf INKLING_PARALLEL=4 \
    exec scripts/serve-inkling-local.sh --port 9934 --ctx-size 65536 --reasoning on --effort low
