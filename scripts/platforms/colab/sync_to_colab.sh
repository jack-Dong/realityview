#!/usr/bin/env bash
# Package local src/, configs/, and scripts/ and sync them to the active Colab session.
set -euo pipefail

SESSION="${1:-rv4d}"
ROOT_DIR="$(cd "$(dirname "$0")/../../.." && pwd)"
TMP_TAR="/tmp/realityview_code.tar.gz"

tar -czf "$TMP_TAR" -C "$ROOT_DIR" src configs scripts
colab upload -s "$SESSION" "$TMP_TAR" /content/realityview_code.tar.gz
rm -f "$TMP_TAR"

cat << 'EOF' | colab exec -s "$SESSION" --timeout 120
import subprocess, os
os.makedirs("/content/realityview", exist_ok=True)
subprocess.run(["tar", "-xzf", "/content/realityview_code.tar.gz", "-C", "/content/realityview"], check=True)
print("Synced code to /content/realityview successfully.")
EOF
