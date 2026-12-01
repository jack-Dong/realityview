"""Subprocess-isolated orchestrator for Colab T4 (12.7 GB CPU RAM / 15.6 GB VRAM).

Runs each heavy model (DGGT VGGT, Difix SD-Turbo, OmniRe 6V 4DGS) in a fresh OS
subprocess per scene so 100% of CPU & GPU memory is reclaimed between stages.
"""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def run_step(cmd: list[str], cwd: Path) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(cwd)
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    logger.info(">>> %s", " ".join(cmd))
    p = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert p.stdout is not None
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"Step failed (rc={rc}): {' '.join(cmd)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Subprocess-isolated Stage 2 + 3 + 4 runner.")
    parser.add_argument("--work_dir", type=Path, default=Path("/content/realityview"))
    parser.add_argument("--scenes", type=int, nargs="+", default=[0, 1, 5])
    parser.add_argument("--max_frames", type=int, default=60)
    parser.add_argument("--omnire_iters", type=int, default=6000)
    parser.add_argument("--omnire_downscale", type=int, default=3)
    parser.add_argument("--skip_dggt", action="store_true")
    parser.add_argument("--skip_omnire", action="store_true")
    args = parser.parse_args()

    w = args.work_dir
    proc_dir = w / "data" / "nuscenes" / "processed_10Hz" / "mini"

    # Stage 2: DGGT (raw 4DGS in isolated proc, then Difix in isolated proc, then 3D overlay)
    if not args.skip_dggt:
        for s in args.scenes:
            # 2a) Raw DGGT feed-forward 4DGS (skips automatically if already on disk)
            run_step(
                [
                    sys.executable, "-m", "src.recon.run_dggt",
                    "--processed_dir", str(proc_dir),
                    "--dggt_root", str(w / "third_party" / "dggt"),
                    "--pretrained_dir", str(w / "pretrained"),
                    "--output_root", str(w / "outputs" / "dggt"),
                    "--scenes", str(s),
                    "--input_views", "3",
                    "--window_size", "3",
                    "--max_frames", str(args.max_frames),
                    "--no_difix",
                ],
                cwd=w,
            )
            # 2b) 1-Step Difix refinement in a clean subprocess (reuses raw frames from 2a!)
            run_step(
                [
                    sys.executable, "-m", "src.recon.run_dggt",
                    "--processed_dir", str(proc_dir),
                    "--dggt_root", str(w / "third_party" / "dggt"),
                    "--pretrained_dir", str(w / "pretrained"),
                    "--output_root", str(w / "outputs" / "dggt"),
                    "--scenes", str(s),
                    "--input_views", "3",
                    "--window_size", "3",
                    "--max_frames", str(args.max_frames),
                ],
                cwd=w,
            )
            # 2c) Depth-aware 3D Reality View overlay for both raw DGGT and DGGT + Difix
            sid = f"{s:03d}"
            run_step(
                [
                    sys.executable, "-m", "src.render.nav_overlay",
                    "--scene_dir", str(proc_dir / sid),
                    "--recon_dir", str(w / "outputs" / "dggt" / sid),
                    "--rgb_subdir", "chase_rgb",
                    "--method_label", "DGGT Stream-4DGS",
                    "--max_frames", str(args.max_frames),
                ],
                cwd=w,
            )
            run_step(
                [
                    sys.executable, "-m", "src.render.nav_overlay",
                    "--scene_dir", str(proc_dir / sid),
                    "--recon_dir", str(w / "outputs" / "dggt" / sid),
                    "--rgb_subdir", "chase_difix_rgb",
                    "--method_label", "DGGT + 1-Step Difix",
                    "--max_frames", str(args.max_frames),
                ],
                cwd=w,
            )

    # Stage 3: OmniRe 6V 4DGS optimization (isolated subprocess per scene) + 3D overlay
    if not args.skip_omnire:
        for s in args.scenes:
            sid = f"{s:03d}"
            run_step(
                [
                    sys.executable, "-m", "src.recon.run_omnire",
                    "--processed_dir", str(proc_dir),
                    "--drivestudio_root", str(w / "third_party" / "drivestudio"),
                    "--config_file", str(w / "configs" / "omnire_nuscenes_6v.yaml"),
                    "--output_root", str(w / "outputs" / "omnire"),
                    "--scenes", str(s),
                    "--num_iters", str(args.omnire_iters),
                    "--downscale", str(args.omnire_downscale),
                    "--max_frames", str(args.max_frames),
                ],
                cwd=w,
            )
            run_step(
                [
                    sys.executable, "-m", "src.render.nav_overlay",
                    "--scene_dir", str(proc_dir / sid),
                    "--recon_dir", str(w / "outputs" / "omnire" / sid),
                    "--rgb_subdir", "chase_rgb",
                    "--method_label", "OmniRe 6V 4DGS",
                    "--max_frames", str(args.max_frames),
                ],
                cwd=w,
            )

    # Stage 4: Build 2x2 1080p side-by-side comparison videos & keyframes
    run_step(
        [
            sys.executable, "-m", "src.render.compare_videos",
            "--processed_dir", str(proc_dir),
            "--dggt_root", str(w / "outputs" / "dggt"),
            "--omnire_root", str(w / "outputs" / "omnire"),
            "--out_dir", str(w / "outputs" / "comparison"),
            "--scenes", *[str(s) for s in args.scenes],
            "--max_frames", str(args.max_frames),
        ],
        cwd=w,
    )
    logger.info("ALL STAGES COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
