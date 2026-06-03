#!/usr/bin/env bash
# =============================================================================
# run_extract.sh
# Convenience wrapper to run the full CONCH feature-extraction pipeline.
# =============================================================================

set -euo pipefail

if [ -d "/workspace/CONCH" ]; then
    WORKSPACE_ROOT="/workspace"
else
    WORKSPACE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fi

WORKSPACE="${WORKSPACE_DIR:-$WORKSPACE_ROOT/CONCH}"
export WORKSPACE_DIR="${WORKSPACE}"

# ── Resolve arguments (positional > env) ──────────────────────────────────────
SAMPLE_ID="${1:-${SAMPLE_ID:?'SAMPLE_ID not set'}}"
SLIDE_ID="${2:-${SLIDE_ID:?'SLIDE_ID not set'}}"
PATCH_SIZE="${3:-${PATCH_SIZE:-256}}"
MAGNIFICATION="${4:-${MAGNIFICATION:-20x}}"
BATCH_SIZE="${BATCH_SIZE:-32}"

GDRIVE_INPUT_PATH="${GDRIVE_INPUT_PATH:-histo-pipeline/input/patches/${SLIDE_ID}}"
GDRIVE_OUTPUT_PATH="${GDRIVE_OUTPUT_PATH:-histo-pipeline/output/features}"
RCLONE_REMOTE="${RCLONE_REMOTE:-gdrive}"
API_BASE_URL="${API_BASE_URL:-}"
API_KEY="${API_KEY:-}"

# ── Set HuggingFace cache dirs ─────────────────────────────────────────────────
export HF_HOME="${WORKSPACE}/models/cache"
export HF_HUB_CACHE="${HF_HOME}/hub"
export TRANSFORMERS_CACHE="${HF_HOME}"

echo "================================================================"
echo "  RunPood-histo-CONCH  |  Feature Extraction"
echo "  sample_id   : ${SAMPLE_ID}"
echo "  slide_id    : ${SLIDE_ID}"
echo "  patch_size  : ${PATCH_SIZE}"
echo "  magnification: ${MAGNIFICATION}"
echo "  gdrive_in   : ${GDRIVE_INPUT_PATH}"
echo "  gdrive_out  : ${GDRIVE_OUTPUT_PATH}"
echo "================================================================"

cd "${WORKSPACE}"

python3 -m app.main \
    --sample-id        "${SAMPLE_ID}" \
    --slide-id         "${SLIDE_ID}" \
    --patch-size       "${PATCH_SIZE}" \
    --magnification    "${MAGNIFICATION}" \
    --batch-size       "${BATCH_SIZE}" \
    --gdrive-input-path  "${GDRIVE_INPUT_PATH}" \
    --gdrive-output-path "${GDRIVE_OUTPUT_PATH}" \
    --rclone-remote    "${RCLONE_REMOTE}" \
    --api-base-url     "${API_BASE_URL}" \
    --api-key          "${API_KEY}"

echo "================================================================"
echo "  Extraction finished successfully."
echo "================================================================"
