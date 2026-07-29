#!/bin/bash
# Launch a GR00T inference server.
#
# Set DECOUPLED=1 to enable the async VLM + DiT endpoints (update_vlm_cache /
# get_action_chunk_cached / reset_streaming_buffer) used by piR2's asynchronous
# fast/slow inference. The legacy get_action endpoint is always available.
#
# Env vars:
#   MODEL_PATH  (required)  path to the fine-tuned checkpoint
#   GPU=0                   CUDA device index
#   PORT=5555               server port
#   DECOUPLED=1             register the async endpoints

set -e

DECOUPLED="${DECOUPLED:-1}"
GPU="${GPU:-0}"
PORT="${PORT:-5555}"

if [ -z "$MODEL_PATH" ]; then
    echo "error: set MODEL_PATH to your fine-tuned checkpoint" >&2
    exit 1
fi

EXTRA=""
[ "$DECOUPLED" = "1" ] && EXTRA="--decoupled"

# Run from the repo root (this script lives in scripts/).
cd "$(dirname "$0")/.."
echo "[gr00t-inference] model=$MODEL_PATH  gpu=$GPU  port=$PORT  decoupled=$DECOUPLED"
CUDA_VISIBLE_DEVICES=$GPU python gr00t/eval/run_gr00t_server.py \
      --model-path "$MODEL_PATH" \
      --port "$PORT" \
      --host 0.0.0.0 \
      $EXTRA
