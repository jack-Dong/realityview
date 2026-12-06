#!/usr/bin/env bash
# Pull rendered MP4s, keyframes, and metrics back from AutoDL / generic SSH GPU host.
# Usage:
#   AUTODL_HOST="connect.westb.seetacloud.com" AUTODL_PORT="12345" \
#   bash scripts/platforms/autodl/pull_results.sh [subdir_glob]
set -euo pipefail

HOST="${AUTODL_HOST:?Set AUTODL_HOST}"
PORT="${AUTODL_PORT:-22}"
USER="${AUTODL_USER:-root}"
WORK_DIR="${AUTODL_WORK_DIR:-/root/autodl-tmp/realityview}"
SUBDIR="${1:-pandaset_v16*}"
ROOT_DIR="$(cd "$(dirname "$0")/../../.." && pwd)"
LOCAL_TAR="/tmp/autodl_results.tar"

ssh -p "$PORT" "${USER}@${HOST}" bash -s <<EOF
set -euo pipefail
cd ${WORK_DIR}/outputs
tar -cf /tmp/autodl_results.tar \$(find ${SUBDIR} -type f \( -name '*.mp4' -o -name '*.jpg' -o -name '*.json' \))
ls -lh /tmp/autodl_results.tar
EOF

mkdir -p "$ROOT_DIR/outputs"
scp -P "$PORT" "${USER}@${HOST}:/tmp/autodl_results.tar" "$LOCAL_TAR"
tar -xf "$LOCAL_TAR" -C "$ROOT_DIR/outputs"
rm -f "$LOCAL_TAR"
echo "Pulled AutoDL results into $ROOT_DIR/outputs"
