#!/bin/bash
# Start vLLM Sleep Router. Models auto-discovered from models.d/*.yml.
set -e
cd "$(dirname "$0")"

# Create cache dirs (idempotent)
mkdir -p cache/qwen36/torch_compile cache/qwen36/triton
mkdir -p cache/gemma/torch_compile cache/gemma/triton

# Ensure shared network exists
docker network create vllm-net 2>/dev/null || true

echo "=== Starting vLLM Sleep Router ==="
docker compose build router 2>&1 | tail -3
docker compose up -d router 2>&1 | tail -3
sleep 2

if curl -sf http://localhost:5050/status > /dev/null 2>&1; then
    echo ""
    echo "Router: http://localhost:5050 | Models start on first request."
    echo ""
    curl -s http://localhost:5050/status | python3 -m json.tool
else
    echo "Router not ready — check: docker compose logs router"
fi
