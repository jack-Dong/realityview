#!/usr/bin/env bash
# Pull rendered Reality View comparison videos, keyframes, and metrics back from Colab locally.
set -euo pipefail

SESSION="${1:-rv4d}"
ROOT_DIR="$(cd "$(dirname "$0")/../../.." && pwd)"
LOCAL_TAR="/tmp/realityview_results.tar.gz"

cat << 'EOF' | colab exec -s "$SESSION" --timeout 300
import os, tarfile
base = "/content/realityview/outputs"
out_tar = "/content/realityview_results.tar.gz"
with tarfile.open(out_tar, "w:gz") as tar:
    for root, _, files in os.walk(base):
        for fn in files:
            if fn.endswith((".mp4", ".json", ".yaml")) or "keyframe" in fn or "stream_v2_" in fn:
                full = os.path.join(root, fn)
                arc = os.path.relpath(full, base)
                tar.add(full, arcname=arc)
                print("Packed:", arc)
print(f"Archive size: {os.path.getsize(out_tar)/1e6:.2f} MB")
EOF

mkdir -p "$ROOT_DIR/outputs"
colab download -s "$SESSION" /content/realityview_results.tar.gz "$LOCAL_TAR"
tar -xzf "$LOCAL_TAR" -C "$ROOT_DIR/outputs"
rm -f "$LOCAL_TAR"
echo "Pulled results into $ROOT_DIR/outputs:"
find "$ROOT_DIR/outputs" -maxdepth 3 -type f | sort
