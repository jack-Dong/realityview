"""Build 2x2 side-by-side comparison videos & visual inspection grids across 4DGS methods.

Panels (960x540 each -> 1920x1080 2x2 grid):
  Top-Left:     Original nuScenes 6V Surround Cameras (2x3 mosaic)
  Top-Right:    DGGT Feed-Forward Streaming 4DGS + Reality View Overlay
  Bottom-Left:  DGGT + 1-Step Difix Refinement + Reality View Overlay
  Bottom-Right: OmniRe 6V End-to-End 4DGS Optimization + Reality View Overlay
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import List, Optional

import cv2
import imageio.v2 as imageio
import numpy as np
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def make_6v_mosaic(
    scene_dir: Path,
    frame_idx: int,
    width: int = 960,
    height: int = 540,
    dataset_label: Optional[str] = None,
) -> np.ndarray:
    """Create a 2x3 6-camera surround mosaic (Front row on top, Rear/Side row on bottom)."""
    is_pandaset = "pandaset" in str(scene_dir).lower() or (scene_dir / "ego_pose").exists()
    # Camera order: top=[FL(1), F(0), FR(2)], bottom=[L/BL(3), B(5), R/BR(4)]
    grid_ids = [[1, 0, 2], [3, 5, 4]]
    if is_pandaset:
        cam_names = {0: "FRONT", 1: "FRONT_L", 2: "FRONT_R", 3: "LEFT", 4: "RIGHT", 5: "BACK"}
        banner = dataset_label or "PandaSet 1080p 6V Input"
    else:
        cam_names = {0: "FRONT", 1: "FRONT_L", 2: "FRONT_R", 3: "BACK_L", 4: "BACK_R", 5: "BACK"}
        banner = dataset_label or "nuScenes 6V Input Cameras"
    cw, ch = width // 3, height // 2
    rows = []
    for row_ids in grid_ids:
        tiles = []
        for cid in row_ids:
            p = scene_dir / "images" / f"{frame_idx:03d}_{cid}.jpg"
            img = imageio.imread(p)[:, :, :3]
            tile = cv2.resize(img, (cw, ch), interpolation=cv2.INTER_AREA)
            cv2.rectangle(tile, (4, 4), (92, 24), (15, 20, 28), -1)
            cv2.putText(tile, cam_names[cid], (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 240, 255), 1, cv2.LINE_AA)
            tiles.append(tile)
        rows.append(np.concatenate(tiles, axis=1))
    mosaic = np.concatenate(rows, axis=0)
    # Banner label
    cv2.rectangle(mosaic, (0, height - 28), (300, height), (15, 20, 28), -1)
    cv2.putText(
        mosaic,
        banner,
        (10, height - 9),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return mosaic


def load_frame_or_placeholder(folder: Optional[Path], frame_idx: int, width: int, height: int, title: str) -> np.ndarray:
    if folder is not None and (folder / f"{frame_idx:03d}.png").exists():
        img = imageio.imread(folder / f"{frame_idx:03d}.png")[:, :, :3]
        if img.shape[1] != width or img.shape[0] != height:
            img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
        return img
    blank = np.full((height, width, 3), 24, dtype=np.uint8)
    cv2.putText(blank, f"{title} (N/A)", (width // 4, height // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (180, 180, 190), 2, cv2.LINE_AA)
    return blank


def build_scene_comparison(
    scene_dir: Path,
    dggt_dir: Path,
    omnire_dir: Path,
    out_dir: Path,
    panel_w: int = 960,
    panel_h: int = 540,
    max_frames: int = 80,
) -> Path:
    """Build 2x2 1080p comparison video + keyframe comparison PNGs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    scene_id = scene_dir.name

    p_dggt = dggt_dir / "realityview_chase_rgb"
    p_difix = dggt_dir / "realityview_chase_difix_rgb"
    p_omnire = omnire_dir / "realityview_chase_rgb"

    counts = [
        len(list(p.glob("*.png")))
        for p in [p_dggt, p_difix, p_omnire]
        if p.exists() and len(list(p.glob("*.png"))) > 0
    ]
    total_frames = min(max_frames, min(counts)) if counts else 0
    assert total_frames > 0, f"No Reality View frames found for scene {scene_id}"

    frames: List[np.ndarray] = []
    for t in tqdm(range(total_frames), desc=f"Compare[{scene_id}]"):
        tl = make_6v_mosaic(scene_dir, t, panel_w, panel_h)
        tr = load_frame_or_placeholder(p_dggt, t, panel_w, panel_h, "DGGT Stream-4DGS")
        bl = load_frame_or_placeholder(p_difix, t, panel_w, panel_h, "DGGT + Difix")
        br = load_frame_or_placeholder(p_omnire, t, panel_w, panel_h, "OmniRe 6V 4DGS")

        top = np.concatenate([tl, tr], axis=1)
        bot = np.concatenate([bl, br], axis=1)
        grid = np.concatenate([top, bot], axis=0)
        # Thin divider lines
        cv2.line(grid, (panel_w, 0), (panel_w, panel_h * 2), (60, 80, 105), 2)
        cv2.line(grid, (0, panel_h), (panel_w * 2, panel_h), (60, 80, 105), 2)
        frames.append(grid)

    out_mp4 = out_dir / f"scene_{scene_id}_comparison_2x2.mp4"
    imageio.mimwrite(str(out_mp4), frames, fps=10, codec="libx264", quality=8)

    # Save 3 keyframes (start / middle / late) for instant local visual inspection
    for frac, tag in [(0.15, "early"), (0.50, "mid"), (0.85, "late")]:
        idx = min(total_frames - 1, int(total_frames * frac))
        imageio.imwrite(out_dir / f"scene_{scene_id}_keyframe_{tag}.png", frames[idx])

    # Aggregate metrics JSON
    summary = {"scene": scene_id, "num_frames": total_frames}
    for name, mpath in [("dggt", dggt_dir / "metrics.json"), ("omnire", omnire_dir / "metrics.json")]:
        if mpath.exists():
            with open(mpath) as f:
                summary[name] = json.load(f)
    with open(out_dir / f"scene_{scene_id}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    logger.info("Saved comparison video -> %s", out_mp4)
    return out_mp4


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 2x2 Reality View comparison video.")
    parser.add_argument("--processed_dir", type=Path, default=Path("data/nuscenes/processed_10Hz/mini"))
    parser.add_argument("--dggt_root", type=Path, default=Path("outputs/dggt"))
    parser.add_argument("--omnire_root", type=Path, default=Path("outputs/omnire"))
    parser.add_argument("--out_dir", type=Path, default=Path("outputs/comparison"))
    parser.add_argument("--scenes", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--max_frames", type=int, default=80)
    args = parser.parse_args()

    for s in args.scenes:
        sid = f"{s:03d}"
        build_scene_comparison(
            scene_dir=args.processed_dir / sid,
            dggt_dir=args.dggt_root / sid,
            omnire_dir=args.omnire_root / sid,
            out_dir=args.out_dir,
            max_frames=args.max_frames,
        )


if __name__ == "__main__":
    main()
