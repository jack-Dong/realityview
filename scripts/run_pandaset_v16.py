"""v16 End-to-End Runner: PandaSet 1080p HD + Gentle Chase + 3D Ego + Closed SkyDome + Ghost-Free Causal Online 4DGS.

Runs strictly causal online 4DGS (ZERO future frames ever used) on PandaSet clips (default: 001, 002, 011):
  1. Prepare PandaSet 1080p 6V + 64-beam/solid-state LiDAR + SegFormer-B5 masks + road-grounded ego metadata
  2. Run Ghost-Free Causal Online 4DGS v16:
       - 1280x720 HD 6V training (native 720p matching output 1:1)
       - Gentle Reality View chase cam (back=5.40m, height=2.55m, look_ahead=22m, fov=70°)
       - 128x512 circular-wrap closed SkyDome with data-driven sky/asphalt init & zenith continuity
       - Periodic soft Opacity Reset + 3D moving-actor box static carving + gentle age-damped locking
       - Track 1 (`chase_rgb`): 100% Pure Optical ZERO-TAA 4DGS (zero ghost trails!)
       - Track 2 (`chase_difix_rgb`): Hole-only fill + ultra-light Static-Only 3D-AA (0% dynamic blend!)
  3. Composite 2x-SSAA sculpted 3D Tesla Model 3 (covering under-chassis blind spot) + depth-occluded FSD ribbon + HUD
  4. Build 2x2 1440p 30fps Showcase & H.264 yuv420p web-ready MP4s + JPG keyframes
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
from pathlib import Path
from typing import List

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from tqdm import tqdm

from scripts.run_stream_v2 import colorize_metric_depth
from src.data.prepare_pandaset import export_pandaset_metadata, prepare_pandaset_scene
from src.recon.run_causal_online_4dgs import run_causal_online_4dgs_scene
from src.recon.run_dggt import ensure_dggt_checkpoints
from src.render.chase_camera import ChaseCameraConfig
from src.render.compare_videos import make_6v_mosaic
from src.render.nav_overlay import compose_reality_view

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _transcode_h264_yuv420p(mp4_path: Path, crf: int = 17) -> None:
    if not mp4_path.exists():
        return
    tmp = mp4_path.with_suffix(".tmp.mp4")
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(mp4_path),
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", "-crf", str(crf),
            str(tmp),
        ],
        check=True,
    )
    tmp.replace(mp4_path)


def build_pandaset_v16_showcase(
    scene_dir: Path,
    v16_dir: Path,
    out_dir: Path,
    start_frame: int,
    num_frames: int,
    num_10hz_frames: int = 68,
    upsample_factor: int = 3,
    panel_w: int = 1280,
    panel_h: int = 720,
) -> Path:
    """Stream-encode 2x2 1440p 30 FPS showcase + save clean JPG keyframes for instant inspection."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sid = scene_dir.name
    p_raw_rv = v16_dir / "realityview_chase_rgb"
    p_aa_rv = v16_dir / "realityview_chase_difix_rgb"
    p_depth = v16_dir / "chase_depth"
    out_fps = 10 * max(1, int(upsample_factor))

    tl_p = v16_dir / "timeline_meta.npz"
    hi_to_10hz = np.load(tl_p)["hi_to_10hz_idx"] if tl_p.exists() else None

    out_mp4 = out_dir / f"pandaset_{sid}_v16_showcase_2x2.mp4"
    keyframe_targets = {
        min(num_frames - 1, int(num_frames * frac)): tag
        for frac, tag in [(0.15, "early"), (0.50, "mid"), (0.85, "late"), (0.98, "end")]
    }

    cached_10hz_idx = -1
    cached_tl = None
    writer = imageio.get_writer(str(out_mp4), fps=out_fps, codec="libx264", quality=8)
    try:
        for t in tqdm(range(num_frames), desc=f"Showcase-v16[PandaSet-{sid}]"):
            idx_10hz = int(hi_to_10hz[t]) if hi_to_10hz is not None else (start_frame + min(num_10hz_frames - 1, t // upsample_factor))
            if idx_10hz != cached_10hz_idx:
                cached_tl = make_6v_mosaic(scene_dir, idx_10hz, panel_w, panel_h, dataset_label=f"PandaSet {sid} 1080p 6V")
                if cached_tl.shape[1] != panel_w or cached_tl.shape[0] != panel_h:
                    cached_tl = cv2.resize(cached_tl, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
                cached_10hz_idx = idx_10hz
            tl = cached_tl
            tr = imageio.imread(p_raw_rv / f"{t:03d}.png")[:, :, :3]
            bl = colorize_metric_depth(np.load(p_depth / f"{t:03d}.npy"), panel_w, panel_h)
            br = imageio.imread(p_aa_rv / f"{t:03d}.png")[:, :, :3]

            top = np.concatenate([tl, tr], axis=1)
            bot = np.concatenate([bl, br], axis=1)
            grid = np.concatenate([top, bot], axis=0)
            cv2.line(grid, (panel_w, 0), (panel_w, panel_h * 2), (60, 80, 105), 2)
            cv2.line(grid, (0, panel_h), (panel_w * 2, panel_h), (60, 80, 105), 2)
            writer.append_data(grid)

            if t in keyframe_targets:
                tag = keyframe_targets[t]
                imageio.imwrite(out_dir / f"pandaset_{sid}_v16_2x2_{tag}.jpg", grid, quality=90)
                imageio.imwrite(out_dir / f"pandaset_{sid}_v16_pure_rv_{tag}.jpg", tr, quality=92)
                imageio.imwrite(out_dir / f"pandaset_{sid}_v16_static_aa_rv_{tag}.jpg", br, quality=92)
    finally:
        writer.close()

    _transcode_h264_yuv420p(out_mp4, crf=18)
    logger.info("Saved PandaSet v16 2x2 showcase -> %s (%d frames @ %d fps)", out_mp4, num_frames, out_fps)
    return out_mp4


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v16 PandaSet HD Ghost-Free Causal Online 4DGS Reality View.")
    parser.add_argument("--work_dir", type=Path, default=Path("/workspace/realityview"))
    parser.add_argument("--scenes", type=int, nargs="+", default=[1, 2, 11])
    parser.add_argument("--window_size", type=int, default=6)
    parser.add_argument("--window_stride", type=int, default=3)
    parser.add_argument("--warmup_frames", type=int, default=12)
    parser.add_argument("--start_frame", type=int, default=12)
    parser.add_argument("--num_render_frames", type=int, default=68)
    parser.add_argument("--train_w", type=int, default=1280)
    parser.add_argument("--train_h", type=int, default=720)
    parser.add_argument("--obs_window_frames", type=int, default=0, help="0 = auto by VRAM (18 on >=36GB, 14 on 24GB)")
    parser.add_argument("--warmup_steps", type=int, default=1800)
    parser.add_argument("--stream_steps", type=int, default=500)
    parser.add_argument("--mid_steps", type=int, default=200)
    parser.add_argument("--upsample_factor", type=int, default=3)
    parser.add_argument("--version_tag", type=str, default="v16")
    parser.add_argument("--force", action="store_true", help="Re-run scenes even if metrics.json already exists")
    args = parser.parse_args()

    w = args.work_dir
    ds_root = w / "third_party" / "drivestudio"
    dggt_root = w / "third_party" / "dggt"
    pretrained_dir = w / "pretrained"
    raw_dir = w / "data" / "pandaset" / "raw"
    proc_dir = w / "data" / "pandaset" / "processed"
    vtag = args.version_tag
    out_root = w / "outputs" / f"pandaset_{vtag}"
    showcase_dir = w / "outputs" / f"pandaset_{vtag}_showcase"

    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 16.0
    obs_win = args.obs_window_frames if args.obs_window_frames > 0 else (18 if vram_gb >= 36.0 else 14)

    for s in args.scenes:
        prepare_pandaset_scene(w, ds_root, scene_id=s)
    export_pandaset_metadata(raw_dir=raw_dir, proc_dir=proc_dir, scene_indices=args.scenes, overwrite=False)

    ckpt_path, _ = ensure_dggt_checkpoints(pretrained_dir, use_difix=False)
    chase_cfg = ChaseCameraConfig.gentle_reality_view()
    all_metrics: List[dict] = []

    for s in args.scenes:
        sid = f"{s:03d}"
        scene_dir = proc_dir / sid
        v16_dir = out_root / sid
        metrics_p = v16_dir / "metrics.json"
        showcase_mp4 = showcase_dir / f"pandaset_{sid}_{vtag}_showcase_2x2.mp4"

        if not args.force and metrics_p.exists() and showcase_mp4.exists():
            logger.info("Reusing completed PandaSet %s %s result from %s", sid, vtag, v16_dir)
            all_metrics.append(json.loads(metrics_p.read_text()))
            continue

        m = run_causal_online_4dgs_scene(
            scene_dir=scene_dir,
            output_dir=v16_dir,
            dggt_root=dggt_root,
            ckpt_path=ckpt_path,
            difix3d_root=None,
            use_masked_difix=False,
            window_size=args.window_size,
            window_stride=args.window_stride,
            start_frame=args.start_frame,
            num_render_frames=args.num_render_frames,
            warmup_frames=args.warmup_frames,
            train_w=args.train_w,
            train_h=args.train_h,
            obs_window_frames=obs_win,
            warmup_steps=args.warmup_steps,
            stream_steps=args.stream_steps,
            mid_steps=args.mid_steps,
            upsample_factor=args.upsample_factor,
            chase_cfg=chase_cfg,
            v16_ghost_free=True,
            taa_mode="zero",
        )
        all_metrics.append(m)

        # Overlay 1: 100% Pure Optical ZERO-TAA Ghost-Free Causal 4DGS + 3D Tesla Model 3 + FSD Ribbon
        rv_pure = compose_reality_view(
            scene_dir=scene_dir,
            recon_dir=v16_dir,
            rgb_subdir="chase_rgb",
            output_video=v16_dir / "realityview_pure_zero_taa.mp4",
            method_label=f"Causal 4DGS {vtag} (Pure Optical Zero-TAA {m['output_fps']}fps 720p)",
            start_frame=m["start_frame"],
            max_frames=m["num_frames"],
            upsample_factor=m["upsample_factor"],
            chase_cfg=chase_cfg,
        )
        # Overlay 2: Static-Only Light AA (0% Dynamic Blend) + 3D Tesla Model 3 + FSD Ribbon
        rv_aa = compose_reality_view(
            scene_dir=scene_dir,
            recon_dir=v16_dir,
            rgb_subdir="chase_difix_rgb",
            output_video=v16_dir / "realityview_static_aa.mp4",
            method_label=f"Causal 4DGS {vtag} (Static-AA Zero-Dyn-TAA {m['output_fps']}fps 720p)",
            start_frame=m["start_frame"],
            max_frames=m["num_frames"],
            upsample_factor=m["upsample_factor"],
            chase_cfg=chase_cfg,
        )

        # Ensure H.264 yuv420p compatibility on every single output video
        for vp in (
            v16_dir / "front_cam.mp4",
            v16_dir / "chase_raw.mp4",
            v16_dir / "chase_difix.mp4",
            rv_pure,
            rv_aa,
        ):
            _transcode_h264_yuv420p(vp, crf=17)

        build_pandaset_v16_showcase(
            scene_dir=scene_dir,
            v16_dir=v16_dir,
            out_dir=showcase_dir,
            start_frame=m["start_frame"],
            num_frames=m["num_frames"],
            num_10hz_frames=m["num_10hz_frames"],
            upsample_factor=m["upsample_factor"],
            panel_w=chase_cfg.width,
            panel_h=chase_cfg.height,
        )

    showcase_dir.mkdir(parents=True, exist_ok=True)
    agg_p = showcase_dir / f"pandaset_{vtag}_metrics.json"
    agg_p.write_text(json.dumps(all_metrics, indent=2))
    logger.info("PANDASET %s ALL %d CLIPS COMPLETED! Metrics -> %s", vtag.upper(), len(all_metrics), agg_p)


if __name__ == "__main__":
    main()
