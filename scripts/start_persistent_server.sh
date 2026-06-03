#!/bin/bash

if [ -d "/workspace/CONCH" ]; then
    WORKSPACE_ROOT="/workspace"
else
    WORKSPACE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fi

source "$WORKSPACE_ROOT/setup_env.sh"

cd "$WORKSPACE_ROOT/CONCH"

mkdir -p logs input/patches output/features output/logs

nohup "$WORKSPACE_ROOT/CONCH/venv/bin/python" -m uvicorn app.server:app \
  --host 0.0.0.0 \
  --port 8002 \
  --workers 1 \
  > "$WORKSPACE_ROOT/CONCH/logs/server.log" 2>&1 &

echo "CONCH server started — PID: $!"
echo "URL: https://${RUNPOD_POD_HOSTNAME}-8002.proxy.runpod.net"
echo "Logs: tail -f $WORKSPACE_ROOT/CONCH/logs/server.log"
