#!/usr/bin/env bash
# Generic SSH / AutoDL platform sync & launch script.
# Usage:
#   AUTODL_HOST="connect.westb.seetacloud.com" AUTODL_PORT="12345" \
#   bash scripts/platforms/autodl/sync_and_run_v16.sh
set -euo pipefail

HOST="${AUTODL_HOST:?Set AUTODL_HOST (e.g. connect.westb.seetacloud.com)}"
PORT="${AUTODL_PORT:-22}"
USER="${AUTODL_USER:-root}"
WORK_DIR="${AUTODL_WORK_DIR:-/root/autodl-tmp/realityview}"
TRAIN_W="${TRAIN_W:-1152}"
TRAIN_H="${TRAIN_H:-648}"
SCENES="${SCENES:-1 2 11}"
HF_MIRROR="${HF_ENDPOINT:-https://hf-mirror.com}"
ROOT_DIR="$(cd "$(dirname "$0")/../../.." && pwd)"
TMP_TAR="/tmp/realityview_autodl_code.tar.gz"

COPYFILE_DISABLE=1 tar -czf "$TMP_TAR" -C "$ROOT_DIR" src scripts configs
ssh -p "$PORT" "${USER}@${HOST}" "mkdir -p ${WORK_DIR}/third_party"
scp -P "$PORT" "$TMP_TAR" "${USER}@${HOST}:/tmp/realityview_code.tar.gz"
rm -f "$TMP_TAR"

ssh -p "$PORT" "${USER}@${HOST}" bash -s <<EOF
set -euo pipefail
tar -xzf /tmp/realityview_code.tar.gz -C ${WORK_DIR}
rm -f /tmp/realityview_code.tar.gz
export HF_ENDPOINT="${HF_MIRROR}"
export HF_HOME="${WORK_DIR%/realityview}/hf_cache"
export PYTHONUNBUFFERED=1
cd ${WORK_DIR}
cat > /tmp/run_v16_autodl.sh <<'INNER'
#!/usr/bin/env bash
set -euo pipefail
export HF_ENDPOINT="${HF_MIRROR}"
export HF_HOME="${WORK_DIR%/realityview}/hf_cache"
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
chmod +x /tmp/run_v16_autodl.sh
nohup bash /tmp/run_v16_autodl.sh > ${WORK_DIR%/realityview}/v16_run.log 2>&1 < /dev/null &
echo "Launched AutoDL v16 PID=\$! | log=${WORK_DIR%/realityview}/v16_run.log"
EOF
