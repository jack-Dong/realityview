"""Route B End-to-End Streaming 4DGS v2 Runner (Blackwell / A100 / L4).

Pipeline per scene (100% feed-forward, ZERO per-scene optimization):
  1. Prepare nuScenes v1.0-mini 6V @ 10Hz + SegFormer-B5 masks + metric ego metadata
  2. Run Stream-4DGS v2 (Long-window DGGT + Exact Calibrated Unprojection +
     Persistent Causal World Gaussian Cache + 3D Depth-Guided Temporal Difix)
  3. Apply Depth-Aware 3D Tesla Reality View Overlay (Ego + FSD Ribbon + Nav Arrows + HUD)
  4. Build 2x2 Showcase Comparison Video (6V Input | Causal Stream-4DGS | Metric Depth | Temporal Difix Reality View)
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
from src.recon.run_dggt import ensure_dggt_checkpoints
from src.recon.run_dggt_stream_v2 import run_dggt_stream_v2_scene
from src.render.chase_camera import ChaseCameraConfig
from src.render.compare_videos import make_6v_mosaic
from src.render.nav_overlay import compose_reality_view

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def colorize_metric_depth(depth_m: np.ndarray, width: int, height: int) -> np.ndarray:
    """Colorize metric depth map (meters) cleanly with turbo colormap & legend."""
    d = np.clip(depth_m, 1.0, 75.0)
    # Inverse depth visualization highlights near/mid road & cars crisply
    inv = (1.0 / d - 1.0 / 75.0) / (1.0 / 1.5 - 1.0 / 75.0)
    inv_u8 = np.clip(inv * 255.0, 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(inv_u8, cv2.COLORMAP_TURBO)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    # Darken sky/far plane (> 150m)
    sky = depth_m > 150.0
    rgb[sky] = (20, 26, 36)
    if rgb.shape[1] != width or rgb.shape[0] != height:
        rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
    cv2.rectangle(rgb, (0, height - 28), (340, height), (15, 20, 28), -1)
    cv2.putText(
        rgb,
        "Causal 4DGS Metric Depth (Z-Buffer)",
        (10, height - 9),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (235, 245, 255),
        1,
        cv2.LINE_AA,
    )
    return rgb


def build_v2_showcase_video(
    scene_dir: Path,
    v2_dir: Path,
    out_dir: Path,
    start_frame: int,
    num_frames: int,
    num_10hz_frames: int = 80,
    upsample_factor: int = 3,
    panel_w: int = 1280,
    panel_h: int = 720,
) -> Path:
    """Create 2x2 HD showcase at exact 30 FPS: 6V Input | Carved 4DGS | Metric Depth | Difix-Ref Reality View."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sid = scene_dir.name
    p_raw_rv = v2_dir / "realityview_chase_rgb"
    p_difix_rv = v2_dir / "realityview_chase_difix_rgb"
    p_depth = v2_dir / "chase_depth"
    upsample_factor = max(1, int(upsample_factor))
    out_fps = 10 * upsample_factor

    tl_p = v2_dir / "timeline_meta.npz"
    hi_to_10hz = np.load(tl_p)["hi_to_10hz_idx"] if tl_p.exists() else None

    frames: List[np.ndarray] = []
    cached_10hz_idx = -1
    cached_tl = None
    for t in tqdm(range(num_frames), desc=f"Showcase-v6[{sid}]"):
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
        frames.append(grid)

    out_mp4 = out_dir / f"scene_{sid}_stream_v2_showcase_2x2.mp4"
    imageio.mimwrite(str(out_mp4), frames, fps=out_fps, codec="libx264", quality=8)

    for frac, tag in [(0.15, "early"), (0.50, "mid"), (0.85, "late"), (0.995, "end")]:
        idx = min(num_frames - 1, int(num_frames * frac))
        imageio.imwrite(out_dir / f"scene_{sid}_stream_v2_{tag}.png", frames[idx])

    logger.info("Saved Route B showcase -> %s (%d frames @ %d fps)", out_mp4, len(frames), out_fps)
    return out_mp4


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Route B: Streaming Feed-Forward 4DGS v2.")
    parser.add_argument("--work_dir", type=Path, default=Path("/content/realityview"))
    parser.add_argument("--scenes", type=int, nargs="+", default=[0, 1, 5])
    parser.add_argument("--window_size", type=int, default=6)
    parser.add_argument("--window_stride", type=int, default=3)
    parser.add_argument("--start_frame", type=int, default=20)
    parser.add_argument("--num_render_frames", type=int, default=80)
    parser.add_argument("--warmup_frames", type=int, default=25)
    parser.add_argument("--history_frames", type=int, default=36)
    parser.add_argument("--upsample_factor", type=int, default=3)
    parser.add_argument("--skip_prepare", action="store_true")
    parser.add_argument("--no_difix_ref", action="store_true")
    args = parser.parse_args()

    w = args.work_dir
    raw_dir = w / "data" / "nuscenes" / "raw"
    proc_base = w / "data" / "nuscenes"
    proc_mini = proc_base / "processed_10Hz" / "mini"
    dggt_root = w / "third_party" / "dggt"
    difix3d_root = w / "third_party" / "difix3d"
    ds_root = w / "third_party" / "drivestudio"
    pretrained_dir = w / "pretrained"
    out_v2_root = w / "outputs" / "dggt_v2"
    showcase_dir = w / "outputs" / "stream_v2_showcase"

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

    ckpt_path, difix_ckpt = ensure_dggt_checkpoints(pretrained_dir, use_difix=True)
    chase_cfg = ChaseCameraConfig()
    all_metrics = []

    for s in args.scenes:
        sid = f"{s:03d}"
        scene_dir = proc_mini / sid
        v2_dir = out_v2_root / sid

        m = run_dggt_stream_v2_scene(
            scene_dir=scene_dir,
            output_dir=v2_dir,
            dggt_root=dggt_root,
            ckpt_path=ckpt_path,
            difix_ckpt=difix_ckpt,
            difix3d_root=difix3d_root,
            use_difix_ref=not args.no_difix_ref,
            input_views=3,
            window_size=args.window_size,
            window_stride=args.window_stride,
            start_frame=args.start_frame,
            num_render_frames=args.num_render_frames,
            warmup_frames=args.warmup_frames,
            history_frames=args.history_frames,
            upsample_factor=args.upsample_factor,
            chase_cfg=chase_cfg,
        )
        all_metrics.append(m)

        # Depth-aware 3D Reality View overlay at matching smooth FPS!
        compose_reality_view(
            scene_dir=scene_dir,
            recon_dir=v2_dir,
            rgb_subdir="chase_rgb",
            method_label=f"Stream-4DGS v7 ({m['output_fps']}fps 720p 3-Tier)",
            start_frame=m["start_frame"],
            max_frames=m["num_frames"],
            upsample_factor=m["upsample_factor"],
            chase_cfg=chase_cfg,
        )
        compose_reality_view(
            scene_dir=scene_dir,
            recon_dir=v2_dir,
            rgb_subdir="chase_difix_rgb",
            method_label=f"Stream-4DGS v7 + Difix-Ref ({m['output_fps']}fps 720p)",
            start_frame=m["start_frame"],
            max_frames=m["num_frames"],
            upsample_factor=m["upsample_factor"],
            chase_cfg=chase_cfg,
        )

        build_v2_showcase_video(
            scene_dir=scene_dir,
            v2_dir=v2_dir,
            out_dir=showcase_dir,
            start_frame=m["start_frame"],
            num_frames=m["num_frames"],
            num_10hz_frames=m["num_10hz_frames"],
            upsample_factor=m["upsample_factor"],
            panel_w=chase_cfg.width,
            panel_h=chase_cfg.height,
        )

    with open(showcase_dir / "stream_v2_metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2)
    logger.info("ROUTE B STREAM-4DGS v2 COMPLETED! Metrics saved to %s", showcase_dir / "stream_v2_metrics.json")


if __name__ == "__main__":
    main()
