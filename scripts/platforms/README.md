# Platform-Isolated Launcher Scripts

All experiment entrypoints under `scripts/` (`run_pandaset_v16.py`, `run_causal_4dgs.py`, `run_offline_omnire_bench.py`, `run_stream_v2.py`) are **100% platform-agnostic** — they only take `--work_dir` and standard CLI flags.

All cloud-provider-specific provisioning, syncing, execution, and result retrieval scripts are isolated under `scripts/platforms/`:

```text
scripts/platforms/
├── colab/
│   ├── sync_to_colab.sh       # Pack & upload code to a Colab CLI session
│   └── pull_from_colab.sh     # Pack & download MP4/JPG/metrics from Colab
├── runpod/
│   ├── launch_pod.sh          # Provision budget Community Cloud GPU (RTX A6000 / 4090 / 3090 / A5000 / 5080)
│   ├── exec_pod.py            # PTY-safe SSH runner via RunPod ssh.runpod.io proxy
│   └── run_v16_remote.sh      # Detached PandaSet v16 launcher on a RunPod pod
└── autodl/
    ├── sync_and_run_v16.sh    # Generic SSH / AutoDL sync + HF mirror + detached v16 launcher
    └── pull_results.sh        # Pull MP4/JPG/metrics back via scp
```

## Quick Usage

### RunPod (Community Cloud budget GPU)
```bash
# 1. Provision a budget Community Cloud GPU pod
bash scripts/platforms/runpod/launch_pod.sh rv-pandaset-v16

# 2. Execute any command on the pod via ssh.runpod.io
python3 scripts/platforms/runpod/exec_pod.py <POD_ID> 60 <<< "nvidia-smi"

# 3. Launch detached PandaSet v16 training
bash scripts/platforms/runpod/run_v16_remote.sh <POD_ID> /dev/shm/realityview 1152 648

# 4. Terminate pod when finished to stop billing
runpodctl pod delete <POD_ID>
```

### Google Colab
```bash
bash scripts/platforms/colab/sync_to_colab.sh <SESSION>
bash scripts/platforms/colab/pull_from_colab.sh <SESSION>
```
