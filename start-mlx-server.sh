#!/usr/bin/env bash
# Start Qwen3-Coder-Next via MLX-LM as an OpenAI-compatible server
# This serves the model locally on port 8000
#
# MLX-LM is optimized for Apple Silicon — it memory-maps weights on unified memory.
# If you're on Linux with NVIDIA GPUs, use vLLM or any OpenAI-compatible server instead.

set -euo pipefail

MODEL="${MLX_MODEL:-mlx-community/Qwen3-Coder-Next-4bit}"
PORT="${MLX_PORT:-8000}"
HOST="${MLX_HOST:-0.0.0.0}"

echo "============================================================"
echo "  MLX-LM Server: Qwen3-Coder-Next (4-bit)"
echo "  Model: ${MODEL}"
echo "  Endpoint: http://${HOST}:${PORT}/v1"
echo "============================================================"
echo ""
echo "Starting MLX-LM server..."
echo "First load may take a minute to load model weights into memory."
echo ""

python3 -m mlx_lm server \
    --model "${MODEL}" \
    --host "${HOST}" \
    --port "${PORT}"
