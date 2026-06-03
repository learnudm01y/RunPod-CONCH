#!/usr/bin/env bash
# =============================================================================
# start_server.sh
# Boot the RunPod feature-extraction HTTP server.
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "${SCRIPT_DIR}")"

if [ -d "/workspace/CONCH" ]; then
    WORKSPACE_ROOT="/workspace"
else
    WORKSPACE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fi

WORKSPACE="${WORKSPACE_DIR:-$WORKSPACE_ROOT/CONCH}"
export WORKSPACE_DIR="${WORKSPACE}"
export PYTHONPATH="${PROJECT_DIR}"
export HF_HOME="${WORKSPACE}/models/cache"
export HF_HUB_CACHE="${HF_HOME}/hub"
export TRANSFORMERS_CACHE="${HF_HOME}"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8002}"

if [ -z "${RUNPOD_API_KEY:-}" ]; then
    echo "ERROR: RUNPOD_API_KEY is not set."
    echo "       Set it to the same value as servers_names.api_key in Laravel."
    exit 1
fi

if [ -z "${RCLONE_REMOTE:-}" ]; then
    echo "WARN: RCLONE_REMOTE is not set; defaulting to 'gdrive'."
fi

if [ -f "${WORKSPACE}/rclone.conf" ]; then
    mkdir -p "${HOME:-/root}/.config/rclone"
    cp "${WORKSPACE}/rclone.conf" "${HOME:-/root}/.config/rclone/rclone.conf"
    echo "[start_server] Restored rclone config from ${WORKSPACE}/rclone.conf"
fi

bash "${PROJECT_DIR}/scripts/download_models.sh" || true

cd "${PROJECT_DIR}"

echo "================================================================"
echo "  RunPood-histo-CONCH  |  HTTP Server"
echo "  Host : ${HOST}:${PORT}"
echo "  RClone remote : ${RCLONE_REMOTE:-gdrive}"
echo "================================================================"

exec uvicorn app.server:app --host "${HOST}" --port "${PORT}" --workers 1
