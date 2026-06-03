#!/bin/bash
# Downloads CONCH weights to local cache
# Run once before starting the server

if [ -d "/workspace/CONCH" ]; then
    WORKSPACE_ROOT="/workspace"
else
    WORKSPACE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fi

source "$WORKSPACE_ROOT/setup_env.sh"

echo "Downloading CONCH from HuggingFace..."
echo "This will download ~1.2 GB"

mkdir -p "$WORKSPACE_ROOT/CONCH/models/conch"

python3 - << PYEOF
from huggingface_hub import snapshot_download
import os

snapshot_download(
    repo_id="MahmoodLab/conch",
    local_dir="${WORKSPACE_ROOT}/CONCH/models/conch",
    token=os.environ.get("HF_TOKEN")
)
print("CONCH downloaded successfully")
PYEOF
