#!/bin/bash
# Launch a 2-GPU GR00T deployment for piR2's asynchronous inference: one server
# for the VLM (update_vlm_cache), one for the DiT (get_action_chunk_cached). On
# the client (deployment) side, --host/--port target the DiT server and
# --vlm-host/--vlm-port the VLM server (see the deployment README, --async-vlm).
#
# Env vars (defaults shown):
#   MODEL_PATH  (required)   checkpoint served by both processes
#   VLM_GPU=0   VLM_PORT=5555
#   DIT_GPU=1   DIT_PORT=5556
#
# Both processes run with DECOUPLED=1 so both endpoints are registered; each is a
# no-op for the role it is not serving. Requires tmux.

set -e

: "${MODEL_PATH:?set MODEL_PATH to your fine-tuned checkpoint}"
VLM_GPU="${VLM_GPU:-0}"
VLM_PORT="${VLM_PORT:-5555}"
DIT_GPU="${DIT_GPU:-1}"
DIT_PORT="${DIT_PORT:-5556}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

tmux kill-session -t groot-vlm 2>/dev/null || true
tmux kill-session -t groot-dit 2>/dev/null || true

tmux new-session -d -s groot-vlm \
    "MODEL_PATH='$MODEL_PATH' GPU=$VLM_GPU PORT=$VLM_PORT DECOUPLED=1 bash '$SCRIPT_DIR/gr00t_inference.sh'; bash"
tmux new-session -d -s groot-dit \
    "MODEL_PATH='$MODEL_PATH' GPU=$DIT_GPU PORT=$DIT_PORT DECOUPLED=1 bash '$SCRIPT_DIR/gr00t_inference.sh'; bash"

echo "[gr00t-2gpu] VLM server: GPU $VLM_GPU, port $VLM_PORT  (tmux: groot-vlm)"
echo "[gr00t-2gpu] DiT server: GPU $DIT_GPU, port $DIT_PORT  (tmux: groot-dit)"
echo
echo "Client (deployment side):"
echo "  python apps/run_policy.py ... \\"
echo "    --host <node-ip> --port $DIT_PORT \\"
echo "    --vlm-host <node-ip> --vlm-port $VLM_PORT \\"
echo "    --async-vlm --vlm-refresh-hz 10"
echo
echo "Attach: tmux attach -t groot-vlm  (or groot-dit)"
echo "Kill:   tmux kill-session -t groot-vlm; tmux kill-session -t groot-dit"
