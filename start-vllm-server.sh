#!/usr/bin/env bash
# Start a model via vLLM as an OpenAI-compatible server (Linux / NVIDIA GPU)
# This serves the model locally on port 8000
#
# Requires: pip install vllm
# Requires: NVIDIA GPU with sufficient VRAM (24GB+ recommended)
#
# You can swap the model for any HuggingFace model that vLLM supports.
# Popular choices:
#   - Qwen/Qwen2.5-Coder-32B-Instruct-AWQ  (~18GB VRAM, AWQ 4-bit)
#   - Qwen/Qwen2.5-Coder-7B-Instruct       (~16GB VRAM, full precision)
#   - mistralai/Codestral-22B-v0.1           (~22GB VRAM, full precision)

set -euo pipefail

MODEL="${VLLM_MODEL:-Qwen/Qwen2.5-Coder-32B-Instruct-AWQ}"
PORT="${VLLM_PORT:-8000}"
HOST="${VLLM_HOST:-0.0.0.0}"

echo "============================================================"
echo "  vLLM Server"
echo "  Model: ${MODEL}"
echo "  Endpoint: http://${HOST}:${PORT}/v1"
echo "============================================================"
echo ""
echo "Starting vLLM server..."
echo "First load downloads the model and compiles kernels — this takes a few minutes."
echo ""

python3 -m vllm.entrypoints.openai.api_server \
    --model "${MODEL}" \
    --host "${HOST}" \
    --port "${PORT}" \
    --quantization awq \
    --max-model-len 8192
