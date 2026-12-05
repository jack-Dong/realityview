"""Plan A (v8) End-to-End Runner: Causal Online Sliding-Window 4DGS Reality View.

Pipeline per scene (100% strictly causal — ZERO future frames ever used):
  1. Prepare nuScenes v1.0-mini 6V + SegFormer-B5 masks + 154-159 Hz SE(3) & deskewed LiDAR
  2. Run Causal Online Sliding-Window 4DGS (6V @ 960x540 + 360° LiDAR + spatially-aligned DGGT
     seeding + canonical moving-actor 4DGS + 360° SkyDome + alpha-confidence-masked hole fill)
  3. Apply Depth-Aware 3D Tesla Reality View Overlay (Ego + FSD Ribbon + Nav Arrows + HUD)
  4. Build 2x2 1440p 30 FPS Showcase (6V Input | Pure Optical 4DGS | Metric Depth | Masked 4DGS)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import List

import cv2
import imageio.v2 as imageio
import numpy as np
from tqdm import tqdm

from src.data.prepare_nuscenes import (
    download_nuscenes_mini,
    export_realityview_metadata,
    extract_segformer_masks,
    run_drivestudio_preprocess,
)
from src.recon.run_causal_online_4dgs import run_causal_online_4dgs_scene
from src.recon.run_dggt import ensure_dggt_checkpoints
from src.render.chase_camera import ChaseCameraConfig
from src.render.compare_videos import make_6v_mosaic
from src.render.nav_overlay import compose_reality_view
from scripts.run_stream_v2 import colorize_metric_depth

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def build_causal_4dgs_showcase(
    scene_dir: Path,
    v8_dir: Path,
    out_dir: Path,
    start_frame: int,
    num_frames: int,
    num_10hz_frames: int = 80,
    upsample_factor: int = 3,
    panel_w: int = 1280,
    panel_h: int = 720,
) -> Path:
    """Stream-encode 2x2 1440p 30 FPS showcase without holding all 1440p frames in RAM."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sid = scene_dir.name
    p_raw_rv = v8_dir / "realityview_chase_rgb"
    p_difix_rv = v8_dir / "realityview_chase_difix_rgb"
    p_depth = v8_dir / "chase_depth"
    out_fps = 10 * max(1, int(upsample_factor))

    tl_p = v8_dir / "timeline_meta.npz"
    hi_to_10hz = np.load(tl_p)["hi_to_10hz_idx"] if tl_p.exists() else None

    out_mp4 = out_dir / f"scene_{sid}_causal_4dgs_showcase_2x2.mp4"
    keyframe_targets = {min(num_frames - 1, int(num_frames * frac)): tag for frac, tag in [(0.15, "early"), (0.50, "mid"), (0.85, "late"), (0.995, "end")]}

    cached_10hz_idx = -1
    cached_tl = None
    writer = imageio.get_writer(str(out_mp4), fps=out_fps, codec="libx264", quality=8)
    try:
        for t in tqdm(range(num_frames), desc=f"Showcase-v8[{sid}]"):
            idx_10hz = int(hi_to_10hz[t]) if hi_to_10hz is not None else (start_frame + min(num_10hz_frames - 1, t // upsample_factor))
            if idx_10hz != cached_10hz_idx:
                cached_tl = make_6v_mosaic(scene_dir, idx_10hz, panel_w, panel_h)
                if cached_tl.shape[1] != panel_w or cached_tl.shape[0] != panel_h:
                    cached_tl = cv2.resize(cached_tl, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
                cached_10hz_idx = idx_10hz
            tl = cached_tl
            tr = imageio.imread(p_raw_rv / f"{t:03d}.png")[:, :, :3]
            bl = colorize_metric_depth(np.load(p_depth / f"{t:03d}.npy"), panel_w, panel_h)
            br = imageio.imread(p_difix_rv / f"{t:03d}.png")[:, :, :3]

            top = np.concatenate([tl, tr], axis=1)
            bot = np.concatenate([bl, br], axis=1)
            grid = np.concatenate([top, bot], axis=0)
            cv2.line(grid, (panel_w, 0), (panel_w, panel_h * 2), (60, 80, 105), 2)
            cv2.line(grid, (0, panel_h), (panel_w * 2, panel_h), (60, 80, 105), 2)
            writer.append_data(grid)

            if t in keyframe_targets:
                imageio.imwrite(out_dir / f"scene_{sid}_causal_4dgs_{keyframe_targets[t]}.png", grid)
    finally:
        writer.close()

    logger.info("Saved Plan A (v8) showcase -> %s (%d frames @ %d fps)", out_mp4, num_frames, out_fps)
    return out_mp4


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Plan A (v11): 30k-Step GPU-Prefetched Causal Online 4DGS.")
    parser.add_argument("--work_dir", type=Path, default=Path("/content/realityview"))
    parser.add_argument("--scenes", type=int, nargs="+", default=[0, 1, 5])
    parser.add_argument("--window_size", type=int, default=6)
    parser.add_argument("--window_stride", type=int, default=3)
    parser.add_argument("--start_frame", type=int, default=25)
    parser.add_argument("--num_render_frames", type=int, default=80)
    parser.add_argument("--warmup_frames", type=int, default=25)
    parser.add_argument("--train_w", type=int, default=960)
    parser.add_argument("--train_h", type=int, default=540)
    parser.add_argument("--obs_window_frames", type=int, default=20)
    parser.add_argument("--warmup_steps", type=int, default=2000)
    parser.add_argument("--stream_steps", type=int, default=650)
    parser.add_argument("--mid_steps", type=int, default=240)
    parser.add_argument("--upsample_factor", type=int, default=3)
    parser.add_argument("--version_tag", type=str, default="v11")
    parser.add_argument("--skip_prepare", action="store_true")
    parser.add_argument("--no_masked_difix", action="store_true")
    args = parser.parse_args()

    w = args.work_dir
    raw_dir = w / "data" / "nuscenes" / "raw"
    proc_base = w / "data" / "nuscenes"
    proc_mini = proc_base / "processed_10Hz" / "mini"
    dggt_root = w / "third_party" / "dggt"
    difix3d_root = w / "third_party" / "difix3d"
    ds_root = w / "third_party" / "drivestudio"
    pretrained_dir = w / "pretrained"
    vtag = args.version_tag
    out_v8_root = w / "outputs" / f"causal_4dgs_{vtag}"
    showcase_dir = w / "outputs" / f"causal_4dgs_{vtag}_showcase"

    if not args.skip_prepare:
        import torch
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 8.0
        seg_bs = 16 if vram_gb >= 75.0 else (8 if vram_gb >= 35.0 else 4)
        download_nuscenes_mini(raw_dir)
        run_drivestudio_preprocess(
            drivestudio_root=ds_root,
            raw_dir=raw_dir,
            processed_base=proc_base,
            scene_indices=args.scenes,
            interpolate_n=4,
            workers=min(12, max(4, (os.cpu_count() or 4))),
        )
        extract_segformer_masks(proc_mini, args.scenes, batch_size=seg_bs, device="cuda")
        export_realityview_metadata(raw_dir, proc_mini, args.scenes, interpolate_n=4)

    ckpt_path, _ = ensure_dggt_checkpoints(pretrained_dir, use_difix=False)
    chase_cfg = ChaseCameraConfig()
    all_metrics = []

    for s in args.scenes:
        sid = f"{s:03d}"
        scene_dir = proc_mini / sid
        v8_dir = out_v8_root / sid

        m = run_causal_online_4dgs_scene(
            scene_dir=scene_dir,
            output_dir=v8_dir,
            dggt_root=dggt_root,
            ckpt_path=ckpt_path,
            difix3d_root=difix3d_root,
            use_masked_difix=not args.no_masked_difix,
            window_size=args.window_size,
            window_stride=args.window_stride,
            start_frame=args.start_frame,
            num_render_frames=args.num_render_frames,
            warmup_frames=args.warmup_frames,
            train_w=args.train_w,
            train_h=args.train_h,
            obs_window_frames=args.obs_window_frames,
            warmup_steps=args.warmup_steps,
            stream_steps=args.stream_steps,
            mid_steps=args.mid_steps,
            upsample_factor=args.upsample_factor,
            chase_cfg=chase_cfg,
        )
        all_metrics.append(m)

        # Overlay 1: 100% Pure Optical Causal Online 4DGS (AbsGS + 30k-Step + Age-Damped Lock + Ground Completion)
        compose_reality_view(
            scene_dir=scene_dir,
            recon_dir=v8_dir,
            rgb_subdir="chase_rgb",
            method_label=f"Causal Online 4DGS {vtag} (Pure Optical {m['output_fps']}fps 720p)",
            start_frame=m["start_frame"],
            max_frames=m["num_frames"],
            upsample_factor=m["upsample_factor"],
            chase_cfg=chase_cfg,
        )
        # Overlay 2: 10Hz Keyframe-Anchored Hybrid Causal Online 4DGS + Difix-Ref
        compose_reality_view(
            scene_dir=scene_dir,
            recon_dir=v8_dir,
            rgb_subdir="chase_difix_rgb",
            method_label=f"Causal Online 4DGS {vtag} + 10Hz Keyframe Hybrid ({m['output_fps']}fps 720p)",
            start_frame=m["start_frame"],
            max_frames=m["num_frames"],
            upsample_factor=m["upsample_factor"],
            chase_cfg=chase_cfg,
        )

        build_causal_4dgs_showcase(
            scene_dir=scene_dir,
            v8_dir=v8_dir,
            out_dir=showcase_dir,
            start_frame=m["start_frame"],
            num_frames=m["num_frames"],
            num_10hz_frames=m["num_10hz_frames"],
            upsample_factor=m["upsample_factor"],
            panel_w=chase_cfg.width,
            panel_h=chase_cfg.height,
        )

    showcase_dir.mkdir(parents=True, exist_ok=True)
    metrics_p = showcase_dir / f"causal_4dgs_{vtag}_metrics.json"
    with open(metrics_p, "w") as f:
        json.dump(all_metrics, f, indent=2)
    logger.info("PLAN A CAUSAL ONLINE 4DGS %s COMPLETED! Metrics -> %s", vtag, metrics_p)


if __name__ == "__main__":
    main()
