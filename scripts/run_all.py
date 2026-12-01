"""Unified end-to-end orchestrator running on Colab GPU:
1. Prepare nuScenes v1.0-mini 6V @ 10Hz + SegFormer sky/dynamic masks + metric ego metadata
2. Run DGGT (Feed-Forward Streaming 4DGS + Difix refinement) -> metric chase RGB + Depth
3. Run OmniRe (6V End-to-End 4DGS optimization) -> metric chase RGB + Depth
4. Apply Depth-Aware 3D Tesla Reality View Overlay (Ego car + FSD trajectory + 3D nav arrows + HUD)
5. Build 2x2 side-by-side comparison videos & keyframes
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import List

from src.data.prepare_nuscenes import (
    download_nuscenes_mini,
    export_realityview_metadata,
    extract_segformer_masks,
    inspect_mini_scenes,
    run_drivestudio_preprocess,
)
from src.recon.run_dggt import ensure_dggt_checkpoints, run_dggt_scene
from src.recon.run_omnire import run_omnire_scene
from src.render.chase_camera import ChaseCameraConfig
from src.render.compare_videos import build_scene_comparison
from src.render.nav_overlay import compose_reality_view

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Reality View 4DGS pipeline (DGGT + OmniRe + 3D Nav Overlay).")
    parser.add_argument("--work_dir", type=Path, default=Path("/content/realityview"))
    parser.add_argument("--scenes", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--max_frames", type=int, default=60)
    parser.add_argument("--dggt_views", type=int, default=3)
    parser.add_argument("--dggt_window", type=int, default=4)
    parser.add_argument("--omnire_iters", type=int, default=6000)
    parser.add_argument("--omnire_downscale", type=int, default=3)
    parser.add_argument("--skip_prepare", action="store_true")
    parser.add_argument("--skip_dggt", action="store_true")
    parser.add_argument("--skip_omnire", action="store_true")
    parser.add_argument("--no_difix", action="store_true")
    args = parser.parse_args()

    work = args.work_dir
    raw_dir = work / "data" / "nuscenes" / "raw"
    processed_base = work / "data" / "nuscenes"
    processed_mini = processed_base / "processed_10Hz" / "mini"
    drivestudio_root = work / "third_party" / "drivestudio"
    dggt_root = work / "third_party" / "dggt"
    pretrained_dir = work / "pretrained"
    config_file = work / "configs" / "omnire_nuscenes_6v.yaml"

    chase_cfg = ChaseCameraConfig()

    # Step 1: Data preparation
    if not args.skip_prepare:
        download_nuscenes_mini(raw_dir)
        summaries = inspect_mini_scenes(raw_dir)
        for s in summaries:
            logger.info("  [%03d] %s | dist=%.1fm | %s", s["scene_idx"], s["name"], s["ego_travel_m"], s["description"])
        run_drivestudio_preprocess(
            drivestudio_root=drivestudio_root,
            raw_dir=raw_dir,
            processed_base=processed_base,
            scene_indices=args.scenes,
            interpolate_n=4,
            workers=2,
        )
        extract_segformer_masks(processed_mini, args.scenes, batch_size=4, device="cuda")
        export_realityview_metadata(raw_dir, processed_mini, args.scenes, interpolate_n=4)

    all_metrics: List[dict] = []

    # Step 2: DGGT Feed-Forward Streaming 4DGS + Difix
    if not args.skip_dggt:
        ckpt_path, difix_ckpt = ensure_dggt_checkpoints(pretrained_dir, use_difix=not args.no_difix)
        for s in args.scenes:
            scene_dir = processed_mini / f"{s:03d}"
            dggt_out = work / "outputs" / "dggt" / f"{s:03d}"
            m = run_dggt_scene(
                scene_dir=scene_dir,
                output_dir=dggt_out,
                dggt_root=dggt_root,
                ckpt_path=ckpt_path,
                difix_ckpt=difix_ckpt,
                input_views=args.dggt_views,
                window_size=args.dggt_window,
                max_frames=args.max_frames,
                chase_cfg=chase_cfg,
            )
            all_metrics.append(m)
            # Apply depth-aware 3D Reality View overlay to raw DGGT + Difix DGGT
            compose_reality_view(
                scene_dir=scene_dir,
                recon_dir=dggt_out,
                rgb_subdir="chase_rgb",
                method_label="DGGT Stream-4DGS",
                max_frames=args.max_frames,
                chase_cfg=chase_cfg,
            )
            if (dggt_out / "chase_difix_rgb").exists():
                compose_reality_view(
                    scene_dir=scene_dir,
                    recon_dir=dggt_out,
                    rgb_subdir="chase_difix_rgb",
                    method_label="DGGT + 1-Step Difix",
                    max_frames=args.max_frames,
                    chase_cfg=chase_cfg,
                )

    # Step 3: OmniRe 6V End-to-End 4DGS Optimization
    if not args.skip_omnire:
        for s in args.scenes:
            scene_dir = processed_mini / f"{s:03d}"
            omnire_out = work / "outputs" / "omnire" / f"{s:03d}"
            m = run_omnire_scene(
                scene_idx=s,
                processed_dir=processed_mini,
                drivestudio_root=drivestudio_root,
                config_file=config_file,
                output_dir=omnire_out,
                num_iters=args.omnire_iters,
                downscale=args.omnire_downscale,
                max_frames=args.max_frames,
                chase_cfg=chase_cfg,
            )
            all_metrics.append(m)
            compose_reality_view(
                scene_dir=scene_dir,
                recon_dir=omnire_out,
                rgb_subdir="chase_rgb",
                method_label="OmniRe 6V 4DGS",
                max_frames=args.max_frames,
                chase_cfg=chase_cfg,
            )

    # Step 4: Side-by-side 2x2 comparison videos + keyframes
    comp_dir = work / "outputs" / "comparison"
    for s in args.scenes:
        sid = f"{s:03d}"
        build_scene_comparison(
            scene_dir=processed_mini / sid,
            dggt_dir=work / "outputs" / "dggt" / sid,
            omnire_dir=work / "outputs" / "omnire" / sid,
            out_dir=comp_dir,
            max_frames=args.max_frames,
        )

    with open(comp_dir / "all_metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2)
    logger.info("FULL PIPELINE COMPLETED! Outputs ready at %s", comp_dir)


if __name__ == "__main__":
    main()
