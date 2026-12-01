# Tesla FSD v15 Reality View — End-to-End 4DGS Reproduction & Comparison

An end-to-end reproduction of **Tesla FSD v15 Reality View** on multi-view autonomous driving clips (**nuScenes `v1.0-mini`, 6V @ 10Hz**), comparing two state-of-the-art **end-to-end 4D Gaussian Splatting (4DGS)** reconstruction paradigms under an identical metric third-person drone chase camera, followed by **depth-aware 3D navigation, FSD trajectory, and ego-vehicle projection rendering**:

1. **DGGT (Feed-Forward Streaming 4DGS)** — Xiaomi EV / Tsinghua AIR ([`xiaomi-research/dggt`](https://github.com/xiaomi-research/dggt)):
   - Pose-free, single-pass feed-forward 4DGS executed in streaming sliding windows over multi-view sequences.
   - Aligned to nuScenes metric coordinates via closed-form Umeyama Sim(3) for exact 3D overlay projection.
   - Evaluated both **raw** and with **1-Step Difix Diffusion Refinement** (`model_difix.pkl`).
2. **OmniRe / DriveStudio (6V End-to-End 4DGS Optimization)** — ([`ziyc/drivestudio`](https://github.com/ziyc/drivestudio)):
   - Multi-representation 4D scene graph (`Static Background 3DGS` + `RigidNodes` for vehicles + `DeformableNodes` for pedestrians/cyclists + `EnvLight Sky` + `Affine`).
   - Trained across all 6 surround cameras (`CAM_FRONT`, `CAM_FRONT_LEFT`, `CAM_FRONT_RIGHT`, `CAM_BACK_LEFT`, `CAM_BACK_RIGHT`, `CAM_BACK`).
3. **Depth-Aware 3D Reality View Compositor (`src/render/nav_overlay.py`)**:
   - Projects a 3D Ego Vehicle, animated glowing blue FSD future trajectory ribbon, 3D ground-projected navigation turn arrows, surrounding vehicle ground footprints, and a minimalist Tesla FSD v15 HUD onto the reconstructed chase views using the 4DGS rendered Z-buffer (`chase_depth`) for true 3D occlusion.

## Project Structure

```text
realityview/
├── configs/
│   ├── scenes.yaml                  # Scene selection, chase camera & overlay config
│   └── omnire_nuscenes_6v.yaml      # DriveStudio 6V 4DGS config (Colab GPU optimized)
├── src/
│   ├── compat/torch_shims.py        # Pure-PyTorch shims for pytorch3d / nvdiffrast on CUDA 13
│   ├── data/prepare_nuscenes.py     # nuScenes v1.0-mini 10Hz prep + HF SegFormer-B5 masks + ego metadata
│   ├── recon/run_dggt.py            # Streaming DGGT 4DGS + Sim(3) alignment + Difix + chase RGB/Depth
│   ├── recon/run_omnire.py          # OmniRe 6V 4DGS training + chase RGB/Depth rendering
│   └── render/
│       ├── chase_camera.py          # Damped third-person drone chase camera & Umeyama Sim(3)
│       ├── nav_overlay.py           # Depth-occluded 3D ego, FSD trajectory, nav arrows & HUD
│       └── compare_videos.py        # 2x2 1080p comparison video & keyframe generator
├── scripts/
│   ├── run_all.py                   # Full end-to-end orchestrator (Colab GPU)
│   ├── sync_to_colab.sh             # Sync local code -> Colab VM
│   └── pull_from_colab.sh           # Pull videos, keyframes & metrics <- Colab VM
└── outputs/                         # Pulled results for local visual inspection
```

## Quick Run via `colab` CLI

```bash
# 1. Sync local codebase to active Colab GPU session
./scripts/sync_to_colab.sh rv4d

# 2. Run full pipeline (prepare -> DGGT + Difix -> OmniRe 6V -> 3D Nav Overlay -> 2x2 Comparison)
colab exec -s rv4d --timeout 3600 << 'EOF'
!cd /content/realityview && PYTHONPATH=. python3 scripts/run_all.py --scenes 0 1 --max_frames 60
EOF

# 3. Pull rendered videos, keyframes, and metrics back locally
./scripts/pull_from_colab.sh rv4d
```
