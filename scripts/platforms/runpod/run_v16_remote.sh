#!/usr/bin/env bash
# Launch detached PandaSet v16 training on an existing bootstrapped RunPod pod.
# Usage: bash scripts/platforms/runpod/run_v16_remote.sh <pod_id> [work_dir] [train_w] [train_h]
set -euo pipefail

POD_ID="${1:?Usage: run_v16_remote.sh <pod_id> [work_dir] [train_w] [train_h]}"
WORK_DIR="${2:-/dev/shm/realityview}"
TRAIN_W="${3:-1152}"
TRAIN_H="${4:-648}"
SCENES="${SCENES:-1 2 11}"
ROOT_DIR="$(cd "$(dirname "$0")/../../.." && pwd)"

python3 "$ROOT_DIR/scripts/platforms/runpod/exec_pod.py" "$POD_ID" 60 <<EOF
set -e
cat > /tmp/run_v16.sh <<'INNER'
#!/usr/bin/env bash
set -euo pipefail
export HF_HOME=${WORK_DIR%/realityview}/hf_cache
export TORCH_EXTENSIONS_DIR=/root/.cache/torch_extensions
export PYTHONUNBUFFERED=1
cd ${WORK_DIR}
python3 -u -m scripts.run_pandaset_v16 \
  --work_dir ${WORK_DIR} \
  --scenes ${SCENES} \
  --train_w ${TRAIN_W} \
  --train_h ${TRAIN_H} \
  --warmup_frames 12 \
  --start_frame 12 \
  --num_render_frames 68 \
  --warmup_steps 1800 \
  --stream_steps 500 \
  --mid_steps 200 \
  --upsample_factor 3 \
  --version_tag v16
echo "=== V16_ALL_DONE ==="
INNER
chmod +x /tmp/run_v16.sh
nohup bash /tmp/run_v16.sh > /tmp/v16_run.log 2>&1 < /dev/null &
echo "LAUNCHED_PID=\$!"
sleep 5
tail -n 20 /tmp/v16_run.log || true
EOF
