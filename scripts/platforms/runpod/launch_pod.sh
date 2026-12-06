#!/usr/bin/env bash
# Provision a budget RunPod Community Cloud GPU pod (preferring RTX A6000 / RTX 4090 / RTX 3090 / RTX 5080).
set -euo pipefail

POD_NAME="${1:-rv-pandaset-v16}"
CLOUD_TYPE="${RUNPOD_CLOUD_TYPE:-COMMUNITY}"

# (gpu_id | image_name | container_disk_gb | volume_gb)
CANDIDATES=(
  "NVIDIA RTX A6000|runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04|25|40"
  "NVIDIA GeForce RTX 4090|runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04|25|40"
  "NVIDIA GeForce RTX 3090|runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04|25|40"
  "NVIDIA RTX A5000|runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04|25|40"
  "NVIDIA GeForce RTX 5080|runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404|20|0"
)

for entry in "${CANDIDATES[@]}"; do
  IFS='|' read -r GPU IMG CDISK VDISK <<< "$entry"
  echo "=== Trying ${CLOUD_TYPE}: ${GPU} (${IMG}) ==="
  ARGS=(
    --name "$POD_NAME"
    --cloud-type "$CLOUD_TYPE"
    --gpu-id "$GPU"
    --image "$IMG"
    --container-disk-in-gb "$CDISK"
    --ssh
  )
  if [ "$VDISK" -gt 0 ]; then
    ARGS+=(--volume-in-gb "$VDISK")
  fi
  if OUT=$(runpodctl pod create "${ARGS[@]}" 2>&1); then
    echo "$OUT"
    exit 0
  else
    echo "Unavailable: $OUT"
  fi
done

echo "No budget ${CLOUD_TYPE} GPU instances available right now." >&2
exit 1
