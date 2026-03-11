#!/usr/bin/env bash
# Test routing decisions through vLLM Semantic Router
# Usage: ./test-routing.sh [router-port]
#
# Sends different types of requests and shows which model handles each.

set -euo pipefail

PORT="${1:-8899}"
BASE="http://localhost:${PORT}"

echo "============================================================"
echo "  vLLM Semantic Router - Routing Test Suite"
echo "  Endpoint: ${BASE}"
echo "============================================================"
echo ""

send_request() {
    local label="$1"
    local prompt="$2"
    echo "--- ${label} ---"
    echo "  Prompt: ${prompt:0:80}..."
    response=$(curl -s -w "\n%{http_code}" "${BASE}/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d "{\"model\": \"auto\", \"messages\": [{\"role\": \"user\", \"content\": \"${prompt}\"}], \"max_tokens\": 100}")
    http_code=$(echo "$response" | tail -1)
    body=$(echo "$response" | sed '$d')

    if [ "$http_code" = "200" ]; then
        model=$(echo "$body" | python3 -c "import sys,json; print(json.load(sys.stdin).get('model','unknown'))" 2>/dev/null || echo "unknown")
        echo "  Model: ${model}"
        echo "  Status: ${http_code}"
    else
        echo "  Status: ${http_code}"
        echo "  Error: $(echo "$body" | head -3)"
    fi
    echo ""
}

# Simple requests -> should route to local Qwen3 (default-route)
send_request "SIMPLE: Definition lookup" \
    "What is a Python decorator?"

send_request "SIMPLE: Translation" \
    "Translate 'hello world' to French."

# Coding requests -> should route to local Qwen3 (coding-route)
send_request "CODING: Function implementation" \
    "Implement a function that finds the longest palindromic substring."

send_request "CODING: Debug request" \
    "Debug this Python class that has a memory leak in its __init__ method."

# Reasoning requests -> should route to Gemini Pro (reasoning-route)
send_request "REASONING: Mathematical proof" \
    "Prove by induction that the sum 1+2+...+n = n(n+1)/2."

send_request "REASONING: Formal verification" \
    "Derive the time complexity of quicksort using the Master theorem and prove it."

echo "============================================================"
echo "  Test complete"
echo "============================================================"
