#!/bin/bash
# Stop all vLLM router services (containers kept for lazy start)
cd "$(dirname "$0")"
echo "Stopping vLLM Router stack..."
docker compose stop 2>/dev/null || true
echo "All containers stopped."
echo ""
echo "Containers preserved (use 'docker compose down' to remove)."
