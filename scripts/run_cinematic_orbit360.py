"""Cinematic Tesla Reality View 360-Degree Step-Orbit Demo (PandaSet).

User-specified camera choreography over the full 8.0s normal driving trajectory:
  1. Start in ego front-view (real windshield POV looking straight ahead)
  2. Smoothly pull back & rise up to elevated overhead bird's-eye view ("俯视")
  3. Pause briefly at 0 deg overhead while ego car continues driving normally
  4. Smoothly rotate +90 deg clockwise (around ego center) -> pause at 90 deg
  5. Smoothly rotate +90 deg -> pause at 180 deg
  6. Smoothly rotate +90 deg -> pause at 270 deg
  7. Smoothly rotate +90 deg -> arrive at 360 deg (= 0 deg) and settle cleanly at video end!

Dual-track rendering pipeline (100% 360-deg geometry + photorealistic video diffusion):
  - Stage 1 (`--stage 4dgs`):
      * Download & preprocess PandaSet scene (6x 1080p surround cameras + 64-beam LiDAR + SegFormer masks)
      * Strip ego-vehicle LiDAR roof/hood returns (eliminates ghost car under 3D Tesla!)
      * Train Official 6-Camera Offline OmniRe 4DGS (full 360-deg dense geometry + moving RigidNodes + SkyDome)
      * Render Track 1: Pure 6-Cam OmniRe 4DGS + Upgraded 3D PBR Tesla Model 3 (1280x720 @ 24fps, 193 frames)
      * Export 81-frame 800x464 dense 4DGS control video + 6-cam angle-matched photographic reference video
  - Stage 2 (`--stage spvc`, clean separate Python process):
      * Run SPVC (Wan2.2-Fun-A14B-Control + High/Low LoRA, FP8 CPU offload) across 4 overlapping 25-frame
        windows ([0:25], [19:44], [38:63], [56:81]) with cosine crossfade -> 81 frames
      * Bidirectional DIS optical-flow 2x frame synthesis -> 161 frames @ 20fps (8.05s)
      * Upscale world cleanly to 1280x720 + composite full-720p 2x-SSAA PBR 3D Tesla Model 3
      * Export Track 2 (`cinematic_spvc_rv.mp4`), side-by-side comparison (`cinematic_sbs.mp4`),
        and 6-beat storyboard contact sheet (`cinematic_storyboard.jpg`)!
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from omegaconf import OmegaConf
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, Slerp
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.compat.torch_shims import install_shims_if_missing
from src.data.prepare_pandaset import export_pandaset_metadata, prepare_pandaset_scene
from src.render.chase_camera import build_intrinsics, look_at_opencv
from src.render.ego_car_3d import build_tesla_model3_mesh, rasterize_tesla_ego_car

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

PANDASET_CAMS_6 = [
    "front_camera",
    "front_left_camera",
    "front_right_camera",
    "left_camera",
    "right_camera",
    "back_camera",
]

DEFAULT_PROMPT = (
    "Transform a low-quality autonomous driving video into a high-quality, "
    "realistic driving video with clear details, crisp lane markings, natural sunlight, and consistent motion."
)
DEFAULT_NEGATIVE_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，"
    "整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，"
    "画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，"
    "静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)

SPVC_W, SPVC_H = 800, 464
HD_W, HD_H = 1280, 720
FOV_X_DEG = 76.0
N_SPVC = 81        # 4 overlapping 25-frame windows: [0:25], [19:44], [38:63], [56:81]
WIN_LEN = 25
WIN_STARTS = [0, 19, 38, 56]
N_HD_4DGS = 193    # 8.04s @ 24fps
FPS_4DGS = 24
FPS_SPVC_BASE = 10
FPS_SPVC_OUT = 20  # 81 -> 161 frames via bidirectional DIS optical flow (8.05s)


def smootherstep(x: float) -> float:
    """C2-continuous quintic ease (zero velocity & zero acceleration at endpoints)."""
    t = max(0.0, min(1.0, float(x)))
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def eval_choreography(u: float) -> Tuple[np.ndarray, np.ndarray, float, float, str]:
    """Evaluate camera local pose (ego frame) at normalized video progress u in [0, 1].

    Ego canonical frame: +X forward, +Y left, +Z up, Z=0 asphalt, car body X in [-0.96, 3.74].
    Returns:
      cam_local  : [3] camera position in ego frame
      look_local : [3] look-at target in ego frame
      theta_deg  : current orbital angle in [0, 360] (0=rear, 90=right, 180=front, 270=left, 360=rear)
      car_alpha  : smooth opacity in [0, 1] for 3D ego Tesla (0 in front-view -> 1 when pulled back)
      phase_tag  : human-readable phase label
    """
    u = max(0.0, min(1.0, float(u)))

    # Front-view windshield POV & elevated overhead ("俯视") orbit parameters
    p_front = np.array([2.05, 0.0, 1.68], dtype=np.float64)
    l_front = np.array([24.0, 0.0, 1.35], dtype=np.float64)

    ego_center = np.array([1.35, 0.0, 0.95], dtype=np.float64)
    orbit_r = 6.50
    orbit_h = 4.25  # pitch = atan((4.25 - 0.95) / 6.50) = 26.9 deg overhead bird's-eye!

    p_over0 = np.array([ego_center[0] - orbit_r, 0.0, orbit_h], dtype=np.float64)

    def _orbit_cam(deg: float) -> np.ndarray:
        rad = math.radians(deg)
        return np.array(
            [
                ego_center[0] - orbit_r * math.cos(rad),
                -orbit_r * math.sin(rad),  # +deg swings around to right (-Y) side of car!
                orbit_h,
            ],
            dtype=np.float64,
        )

    # 11-Beat Timeline:
    # 0.00-0.06: Front-view intro
    # 0.06-0.19: Smooth pull-back & rise to overhead (0 deg)
    # 0.19-0.26: Pause 1 at 0 deg overhead
    # 0.26-0.35: Right turn 0 -> 90 deg
    # 0.35-0.42: Pause 2 at 90 deg
    # 0.42-0.51: Right turn 90 -> 180 deg
    # 0.51-0.58: Pause 3 at 180 deg
    # 0.58-0.67: Right turn 180 -> 270 deg
    # 0.67-0.74: Pause 4 at 270 deg
    # 0.74-0.86: Right turn 270 -> 360 deg
    # 0.86-1.00: Final settle at 360 deg (= 0 deg overhead)
    if u < 0.06:
        return p_front, l_front, 0.0, 0.0, "Front View"
    if u < 0.19:
        s = smootherstep((u - 0.06) / 0.13)
        cam = (1.0 - s) * p_front + s * p_over0
        # Slight upward arc during crane-up so camera cleanly clears the roof
        cam[2] += 0.45 * math.sin(math.pi * s)
        # Non-linear look target ease so horizon tilts down smoothly into bird's-eye
        s_l = smootherstep(min(1.0, ((u - 0.06) / 0.13) * 1.05))
        look = (1.0 - s_l) * l_front + s_l * ego_center
        # Smoothly emerge 3D ego Tesla once camera pulls back behind roof (s > 0.25)
        car_a = smootherstep((s - 0.22) / 0.35)
        return cam, look, 0.0, car_a, "Rising to Overhead"
    if u < 0.26:
        return _orbit_cam(0.0), ego_center, 0.0, 1.0, "0 deg Overhead Hold"
    if u < 0.35:
        deg = 90.0 * smootherstep((u - 0.26) / 0.09)
        return _orbit_cam(deg), ego_center, deg, 1.0, "Turning 0->90 deg"
    if u < 0.42:
        return _orbit_cam(90.0), ego_center, 90.0, 1.0, "90 deg Right Hold"
    if u < 0.51:
        deg = 90.0 + 90.0 * smootherstep((u - 0.42) / 0.09)
        return _orbit_cam(deg), ego_center, deg, 1.0, "Turning 90->180 deg"
    if u < 0.58:
        return _orbit_cam(180.0), ego_center, 180.0, 1.0, "180 deg Front Hold"
    if u < 0.67:
        deg = 180.0 + 90.0 * smootherstep((u - 0.58) / 0.09)
        return _orbit_cam(deg), ego_center, deg, 1.0, "Turning 180->270 deg"
    if u < 0.74:
        return _orbit_cam(270.0), ego_center, 270.0, 1.0, "270 deg Left Hold"
    if u < 0.86:
        deg = 270.0 + 90.0 * smootherstep((u - 0.74) / 0.12)
        return _orbit_cam(deg), ego_center, deg, 1.0, "Turning 270->360 deg"
    return _orbit_cam(360.0), ego_center, 360.0, 1.0, "360 deg Complete"


def interpolate_se3(poses: np.ndarray, n_out: int) -> Tuple[np.ndarray, np.ndarray]:
    """Smoothly resample [T, 4, 4] SE(3) poses across [0, T-1] into n_out uniform samples."""
    T = poses.shape[0]
    ts = np.arange(T, dtype=np.float64)
    ts_q = np.linspace(0.0, float(T - 1), n_out)
    cs = CubicSpline(ts, poses[:, :3, 3], axis=0, bc_type="natural")
    slerp = Slerp(ts, Rotation.from_matrix(poses[:, :3, :3]))
    out = np.zeros((n_out, 4, 4), dtype=np.float64)
    out[:, :3, :3] = slerp(ts_q).as_matrix()
    out[:, :3, 3] = cs(ts_q)
    out[:, 3, 3] = 1.0
    normed_t = ts_q / max(float(T - 1), 1.0)
    return out, normed_t


def build_cinematic_trajectory(
    ego_to_wds_raw: np.ndarray,
    n_frames: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Build synchronized (ego_to_wds, cam_c2w_wds, normed_times, thetas_deg, car_alphas, phase_tags)."""
    ego_interp, normed_t = interpolate_se3(ego_to_wds_raw, n_frames)
    c2w_wds = np.zeros((n_frames, 4, 4), dtype=np.float64)
    thetas = np.zeros(n_frames, dtype=np.float64)
    car_alphas = np.zeros(n_frames, dtype=np.float64)
    tags: List[str] = []

    for i in range(n_frames):
        u = i / max(float(n_frames - 1), 1.0)
        cam_l, look_l, deg, ca, tag = eval_choreography(u)
        Te = ego_interp[i]
        cam_w = (Te[:3, :3] @ cam_l) + Te[:3, 3]
        look_w = (Te[:3, :3] @ look_l) + Te[:3, 3]
        up_w = Te[:3, 2]
        c2w_wds[i] = look_at_opencv(cam_w, look_w, up_w)
        thetas[i] = deg
        car_alphas[i] = ca
        tags.append(tag)

    return ego_interp, c2w_wds, normed_t, thetas, car_alphas, tags


def strip_ego_lidar_returns(proc_scene: Path, meta_p: Path) -> None:
    """Erase LiDAR points lying inside the acquisition car body so OmniRe never builds a ghost roof."""
    flag_p = proc_scene / ".ego_lidar_stripped_v1"
    if flag_p.exists():
        return
    meta = np.load(meta_p)
    ego_to_wds = meta["ego_to_wds"]
    lidar_to_wds = meta["lidar_to_wds"]
    T = ego_to_wds.shape[0]
    removed_total, kept_total = 0, 0
    for f in range(T):
        lp = proc_scene / "lidar" / f"{f:03d}.bin"
        if not lp.exists():
            continue
        raw = np.fromfile(str(lp), dtype=np.float32)
        cols = 5 if raw.size % 5 == 0 else (4 if raw.size % 4 == 0 else 3)
        arr = raw.reshape(-1, cols)
        pts_l = arr[:, :3].astype(np.float64)
        # Map lidar-local -> canonical ego frame (+X fwd, +Y left, +Z up, Z=0 asphalt)
        T_l2e = np.linalg.inv(ego_to_wds[f]) @ lidar_to_wds[f]
        pts_e = (pts_l @ T_l2e[:3, :3].T) + T_l2e[:3, 3]
        # Ego body footprint: keep ground (z < 0.20m) intact, erase car body & roof rack (0.20 <= z <= 2.45m)
        in_ego = (
            (pts_e[:, 0] > -1.35) & (pts_e[:, 0] < 4.10)
            & (np.abs(pts_e[:, 1]) < 1.15)
            & (pts_e[:, 2] >= 0.20) & (pts_e[:, 2] <= 2.45)
        )
        keep = ~in_ego
        removed_total += int(in_ego.sum())
        kept_total += int(keep.sum())
        arr[keep].astype(np.float32).tofile(str(lp))
    flag_p.write_text(f"removed={removed_total} kept={kept_total}\n")
    logger.info("Stripped %d ego-car LiDAR points across %d frames (kept %d).", removed_total, T, kept_total)


def render_surround_ref_from_processed(
    proc_scene: Path,
    frame_idx: int,
    cam_to_wds_f: np.ndarray,     # [6, 4, 4]
    cam_Ks: List[np.ndarray],     # 6 x [3, 3]
    orbit_c2w_wds: np.ndarray,    # [4, 4]
    K_orbit: np.ndarray,          # [3, 3]
    up_wds: np.ndarray,           # [3]
    W: int = SPVC_W,
    H: int = SPVC_H,
    fallback_rgb: np.ndarray | None = None,
    pitch_blend: float = 0.65,
) -> np.ndarray:
    """Project all 6 real 1080p surround cameras along a pitch-matched orbit viewing direction.

    Using `pitch_blend=0.65` aligns the real photographic reference toward the overhead camera's
    downward pitch (preventing horizon-level sky/tall-building lift at 90/270 deg), while filling
    any extreme lower-edge real-camera void cleanly from the dense 6-Cam 4DGS `fallback_rgb`.
    """
    fwd_orb = orbit_c2w_wds[:3, 2].copy()
    fwd_orb /= max(float(np.linalg.norm(fwd_orb)), 1e-6)
    up_w = up_wds / max(float(np.linalg.norm(up_wds)), 1e-6)
    fwd_h = fwd_orb - float(np.dot(fwd_orb, up_w)) * up_w
    if np.linalg.norm(fwd_h) < 1e-4:
        fwd_h = cam_to_wds_f[0, :3, 2]
    fwd_h /= np.linalg.norm(fwd_h)

    # Blend between horizon-level forward and actual downward-pitched orbit forward
    fwd_ref = (1.0 - pitch_blend) * fwd_h + pitch_blend * fwd_orb
    fwd_ref /= max(float(np.linalg.norm(fwd_ref)), 1e-6)
    right_ref = np.cross(fwd_ref, up_w)
    right_ref /= max(float(np.linalg.norm(right_ref)), 1e-6)
    down_ref = np.cross(fwd_ref, right_ref)
    down_ref /= max(float(np.linalg.norm(down_ref)), 1e-6)
    R_ref = np.stack([right_ref, down_ref, fwd_ref], axis=1)

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    K_inv = np.linalg.inv(K_orbit)
    rays_c = np.stack([xx, yy, np.ones_like(xx)], axis=-1) @ K_inv.T
    rays_c /= np.linalg.norm(rays_c, axis=-1, keepdims=True)
    rays_w = rays_c @ R_ref.T

    acc = np.zeros((H, W, 3), dtype=np.float32)
    wsum = np.zeros((H, W, 1), dtype=np.float32)

    for c in range(6):
        img_p = proc_scene / "images" / f"{frame_idx:03d}_{c}.jpg"
        if not img_p.exists():
            continue
        bgr = cv2.imread(str(img_p))
        if bgr is None:
            continue
        rgb = bgr[:, :, ::-1].astype(np.float32)
        H_i, W_i = rgb.shape[:2]
        R_w2c = cam_to_wds_f[c, :3, :3].T
        rc = rays_w @ R_w2c.T
        z = rc[..., 2]
        uv = rc @ cam_Ks[c].T
        u = (uv[..., 0] / np.clip(z, 1e-4, None)).astype(np.float32)
        v = (uv[..., 1] / np.clip(z, 1e-4, None)).astype(np.float32)
        valid = (z > 0.05) & (u >= 0) & (u <= W_i - 1) & (v >= 0) & (v <= H_i - 1)
        if not valid.any():
            continue
        sampled = cv2.remap(rgb, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        dx = np.minimum(u / max(W_i, 1), (W_i - 1 - u) / max(W_i, 1))
        dy = np.minimum(v / max(H_i, 1), (H_i - 1 - v) / max(H_i, 1))
        w = np.clip(np.minimum(dx, dy) * 8.0, 0.0, 1.0) * valid.astype(np.float32)
        acc += sampled * w[..., None]
        wsum += w[..., None]

    if fallback_rgb is not None:
        fb = fallback_rgb.astype(np.float32)
        real_cov = np.clip(wsum / 0.15, 0.0, 1.0)
        real_col = acc / np.maximum(wsum, 1e-4)
        out = real_cov * real_col + (1.0 - real_cov) * fb
    else:
        out = np.where(wsum > 1e-4, acc / np.maximum(wsum, 1e-4), 70.0)
    return np.clip(out, 0, 255).round().astype(np.uint8)


def write_h264(path: Path, frames: List[np.ndarray], fps: int, crf: int = 18) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.mp4")
    w = imageio.get_writer(str(tmp), fps=fps, codec="libx264", quality=8)
    for fr in frames:
        w.append_data(fr)
    w.close()
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(tmp),
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", "-crf", str(crf),
            str(path),
        ],
        check=True,
    )
    tmp.unlink(missing_ok=True)


def read_rgb_video(path: Path, size: Tuple[int, int] | None = None) -> List[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    frs = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        if size is not None and (rgb.shape[1], rgb.shape[0]) != size:
            interp = cv2.INTER_LANCZOS4 if size[0] > rgb.shape[1] else cv2.INTER_AREA
            rgb = cv2.resize(rgb, size, interpolation=interp)
        frs.append(rgb)
    cap.release()
    return frs


def add_banner(img: np.ndarray, text: str, bg=(15, 23, 42)) -> np.ndarray:
    out = img.copy()
    H, W = out.shape[:2]
    bh = max(32, int(H * 0.055))
    cv2.rectangle(out, (0, 0), (W, bh), bg, -1)
    scale = 0.62 * (W / 800.0)
    thick = max(1, int(round(1.8 * (W / 800.0))))
    cv2.putText(out, text, (14, int(bh * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, scale, (248, 250, 252), thick, cv2.LINE_AA)
    return out


def interpolate_dis_2x(frames: List[np.ndarray]) -> List[np.ndarray]:
    """Bidirectional DIS optical-flow 2x frame synthesis: N frames -> 2*N - 1 silky frames."""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    H, W = frames[0].shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    out: List[np.ndarray] = [frames[0]]
    for i in range(len(frames) - 1):
        f0, f1 = frames[i], frames[i + 1]
        g0 = cv2.cvtColor(f0, cv2.COLOR_RGB2GRAY)
        g1 = cv2.cvtColor(f1, cv2.COLOR_RGB2GRAY)
        flow_01 = dis.calc(g0, g1, None)
        flow_10 = dis.calc(g1, g0, None)
        map0_x = grid_x - 0.5 * flow_01[..., 0]
        map0_y = grid_y - 0.5 * flow_01[..., 1]
        map1_x = grid_x - 0.5 * flow_10[..., 0]
        map1_y = grid_y - 0.5 * flow_10[..., 1]
        w0 = cv2.remap(f0.astype(np.float32), map0_x, map0_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        w1 = cv2.remap(f1.astype(np.float32), map1_x, map1_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        mid = np.clip(0.5 * (w0 + w1), 0, 255).round().astype(np.uint8)
        out.append(mid)
        out.append(f1)
    return out


def save_6beat_storyboard(frames: List[np.ndarray], tags: List[str], out_jpg: Path, title_prefix: str) -> None:
    """Save a crisp 2x3 storyboard of the 6 iconic choreography stages."""
    n = len(frames)
    # Pick representative progress u for: Front, Rising, 0 deg Hold, 90 deg Hold, 180 deg Hold, 270 deg Hold
    beats = [
        (0.02, "1. Front View (Start)"),
        (0.13, "2. Rising to Overhead"),
        (0.23, "3. 0 deg Overhead Hold"),
        (0.39, "4. 90 deg Right Hold"),
        (0.55, "5. 180 deg Front Hold"),
        (0.71, "6. 270 deg Left Hold"),
    ]
    panels = []
    pw, ph = 640, 360
    for u_b, lbl in beats:
        idx = min(n - 1, int(round(u_b * (n - 1))))
        fr = cv2.resize(frames[idx], (pw, ph), interpolation=cv2.INTER_AREA)
        panels.append(add_banner(fr, f"{title_prefix} | {lbl}"))
    row1 = np.concatenate(panels[:3], axis=1)
    row2 = np.concatenate(panels[3:], axis=1)
    grid = np.concatenate([row1, row2], axis=0)
    cv2.imwrite(str(out_jpg), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])


def run_stage_4dgs(scene_id: int, work_dir: Path, out_root: Path, num_iters: int, downscale: int = 2) -> None:
    sid = f"{scene_id:03d}"
    sdir = out_root / sid
    sdir.mkdir(parents=True, exist_ok=True)

    drivestudio_root = work_dir / "third_party" / "drivestudio"
    install_shims_if_missing()
    if str(drivestudio_root) not in sys.path:
        sys.path.insert(0, str(drivestudio_root))

    # 1) Prepare PandaSet scene (6x1080p + 64-beam LiDAR + SegFormer masks + canonical road-grounded meta)
    proc_dir = prepare_pandaset_scene(work_dir, drivestudio_root, scene_id=scene_id)
    raw_dir = work_dir / "data" / "pandaset" / "raw"
    export_pandaset_metadata(raw_dir, proc_dir, [scene_id], overwrite=False)
    proc_scene = proc_dir / sid
    meta_p = proc_scene / "realityview_meta.npz"

    # Strip acquisition vehicle's own roof/hood LiDAR points before OmniRe trains!
    strip_ego_lidar_returns(proc_scene, meta_p)

    # 2) Train (or resume) Official 6-Cam Offline OmniRe 4DGS across ALL 80 frames!
    from datasets.base.pixel_source import get_rays
    from datasets.base.scene_dataset import ModelType
    from datasets.driving_dataset import DrivingDataset
    from datasets.pandaset import pandaset_sourceloader as ps_loader
    from utils.misc import import_str

    for ped_cls in list(ps_loader.SMPLNODE_CLASSES):
        ps_loader.OBJECT_CLASS_NODE_MAPPING[ped_cls] = ModelType.DeformableNodes

    base_cfg_file = drivestudio_root / "configs" / "omnire.yaml"
    cfg = OmegaConf.load(str(base_cfg_file))
    ds_cfg = OmegaConf.load(str(drivestudio_root / "configs" / "datasets" / "pandaset" / "6cams.yaml"))
    cfg.pop("dataset", None)
    cfg = OmegaConf.merge(cfg, ds_cfg)

    cfg.data.data_root = str(proc_dir)
    cfg.data.scene_idx = scene_id
    cfg.data.start_timestep = 0
    cfg.data.end_timestep = -1
    cfg.data.pixel_source.load_smpl = False
    cfg.data.pixel_source.downscale_when_loading = [downscale] * 6
    cfg.trainer.optim.num_iters = num_iters
    cfg.trainer.render.antialiased = True
    cfg.trainer.gaussian_ctrl_general_cfg.stop_split_at = int(num_iters * 0.65)
    cfg.model.RigidNodes.ctrl.stop_split_at = int(num_iters * 0.70)
    cfg.model.DeformableNodes.ctrl.stop_split_at = int(num_iters * 0.70)
    cfg.model.Background.init.from_lidar.num_samples = 700_000 if downscale == 1 else 450_000
    omnire_dir = sdir / "omnire_model"
    cfg.log_dir = str(omnire_dir / "train_logs")
    os.makedirs(cfg.log_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = DrivingDataset(data_cfg=cfg.data)
    if not hasattr(dataset.pixel_source, "smpl_human_all"):
        dataset.pixel_source.smpl_human_all = {}
    num_ts = dataset.num_img_timesteps

    trainer = import_str(cfg.trainer.type)(
        **cfg.trainer,
        num_timesteps=num_ts,
        model_config=cfg.model,
        num_train_images=len(dataset.train_image_set),
        num_full_images=len(dataset.full_image_set),
        test_set_indices=dataset.test_timesteps,
        scene_aabb=dataset.get_aabb().reshape(2, 3),
        device=device,
    )

    ckpt_p = omnire_dir / "checkpoint_final.pth"
    t0 = time.time()
    if ckpt_p.exists():
        logger.info("Resuming OmniRe checkpoint %s", ckpt_p)
        trainer.resume_from_checkpoint(ckpt_path=str(ckpt_p), load_only_model=True)
        train_sec = 0.0
    else:
        logger.info("Training 6-Cam Offline OmniRe 4DGS on PandaSet %s (%d frames, %d iters)...", sid, num_ts, num_iters)
        trainer.init_gaussians_from_dataset(dataset=dataset)
        trainer.initialize_optimizer()
        pbar = tqdm(range(1, num_iters + 1), desc=f"OmniRe-PandaSet[{sid}]", mininterval=5.0)
        for step in pbar:
            trainer.set_train()
            trainer.preprocess_per_train_step(step=step)
            trainer.optimizer_zero_grad()
            image_infos, cam_infos = dataset.train_image_set.next(trainer._get_downscale_factor())
            for k, v in image_infos.items():
                if isinstance(v, torch.Tensor):
                    image_infos[k] = v.to(device, non_blocking=True)
            for k, v in cam_infos.items():
                if isinstance(v, torch.Tensor):
                    cam_infos[k] = v.to(device, non_blocking=True)
            outputs = trainer(image_infos, cam_infos)
            trainer.update_visibility_filter()
            loss_dict = trainer.compute_losses(outputs=outputs, image_infos=image_infos, cam_infos=cam_infos)
            trainer.backward(loss_dict)
            trainer.postprocess_per_train_step(step=step)
            if step % 2500 == 0 or step == 1:
                tot_l = sum(loss_dict.values()).item()
                logger.info("OmniRe[%s] step %d/%d | loss=%.4f", sid, step, num_iters, tot_l)
        train_sec = time.time() - t0
        trainer.save_checkpoint(log_dir=str(omnire_dir), save_only_model=True, is_final=True)
        logger.info("Finished OmniRe 4DGS training on PandaSet %s in %.1fs!", sid, train_sec)

    # 3) Exact coordinate bridge: wds (anchored to cam0_start) -> ds (anchored to ego_pose/000.txt)
    meta = np.load(meta_p)
    ego_to_wds_raw = meta["ego_to_wds"][:num_ts]
    cam_to_wds_raw = meta["cam_to_wds"][:num_ts]
    cam0_start = meta["cam0_start"]
    ego0_global = np.loadtxt(proc_scene / "ego_pose" / "000.txt").astype(np.float64)
    M_wds_to_ds = np.linalg.inv(ego0_global) @ cam0_start

    # Mathematically verify alignment against DriveStudio's own cam0[0]!
    ds_cam0_0 = dataset.pixel_source.camera_data[0].cam_to_worlds[0].cpu().numpy()
    check_cam0_0 = M_wds_to_ds @ cam_to_wds_raw[0, 0]
    err_align = float(np.max(np.abs(ds_cam0_0 - check_cam0_0)))
    logger.info("Coordinate bridge wds->ds verification max_abs_err = %.6f", err_align)
    assert err_align < 1e-3, f"Coordinate mismatch wds->ds! err={err_align}"

    def _render_4dgs_seq(c2w_wds_seq: np.ndarray, nt_seq: np.ndarray, W: int, H: int, desc: str) -> List[np.ndarray]:
        K_mat = build_intrinsics(W, H, fov_deg=FOV_X_DEG)
        K_t = torch.from_numpy(K_mat).float().to(device)
        x, y = torch.meshgrid(torch.arange(W, device=device), torch.arange(H, device=device), indexing="xy")
        pixel_coords = torch.stack([y.float() / H, x.float() / W], dim=-1)
        xf, yf = x.flatten(), y.flatten()

        rgbs: List[np.ndarray] = []
        trainer.set_eval()
        orig_near = getattr(getattr(trainer, "render_cfg", None), "near_plane", None)
        if orig_near is not None:
            trainer.render_cfg.near_plane = 0.85
        with torch.no_grad():
            for i in tqdm(range(c2w_wds_seq.shape[0]), desc=desc):
                c2w_ds = M_wds_to_ds @ c2w_wds_seq[i]
                c2w_t = torch.from_numpy(c2w_ds).float().to(device)
                origins, viewdirs, direction_norm = get_rays(xf, yf, c2w_t, K_t)
                nt = float(np.clip(nt_seq[i], 0.0, 1.0))
                t_near = int(np.clip(round(nt * max(num_ts - 1, 1)), 0, max(num_ts - 1, 0)))
                cam_infos = {
                    "camera_to_world": c2w_t,
                    "intrinsics": K_t,
                    "height": torch.tensor([H], dtype=torch.long, device=device),
                    "width": torch.tensor([W], dtype=torch.long, device=device),
                }
                image_infos = {
                    "origins": origins.reshape(H, W, 3),
                    "viewdirs": viewdirs.reshape(H, W, 3),
                    "direction_norm": direction_norm.reshape(H, W, 1),
                    "img_idx": torch.full((H, W), t_near * 6, dtype=torch.long, device=device),
                    "frame_idx": torch.full((H, W), t_near, dtype=torch.long, device=device),
                    "normed_time": torch.full((H, W), nt, dtype=torch.float32, device=device),
                    "pixel_coords": pixel_coords,
                }
                out = trainer(image_infos=image_infos, camera_infos=cam_infos, novel_view=True)
                rgbs.append((out["rgb"].clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8))
        if orig_near is not None:
            trainer.render_cfg.near_plane = orig_near
        return rgbs

    # 4) Render Track 1: Pure 6-Cam OmniRe 4DGS (1280x720 @ 24fps, 193 frames = 8.04s)
    ego_hd, c2w_hd, nt_hd, deg_hd, ca_hd, tags_hd = build_cinematic_trajectory(ego_to_wds_raw, N_HD_4DGS)
    world_hd = _render_4dgs_seq(c2w_hd, nt_hd, HD_W, HD_H, f"4DGS-HD24fps[{sid}]")
    write_h264(sdir / f"pandaset_{sid}_cinematic_4dgs_world.mp4", world_hd, fps=FPS_4DGS, crf=18)

    # Composite upgraded bug-fixed 3D PBR Tesla Model 3 at full 720p!
    tesla_mesh = build_tesla_model3_mesh()
    K_hd = build_intrinsics(HD_W, HD_H, fov_deg=FOV_X_DEG)
    rv_hd: List[np.ndarray] = []
    for i in tqdm(range(N_HD_4DGS), desc=f"PBR-Tesla-HD[{sid}]"):
        fr = world_hd[i].copy()
        w2c_wds = np.linalg.inv(c2w_hd[i])
        rasterize_tesla_ego_car(fr, ego_hd[i], w2c_wds, K_hd, tesla_mesh, ssaa=2, alpha_scale=float(ca_hd[i]))
        rv_hd.append(fr)

    write_h264(sdir / f"pandaset_{sid}_cinematic_4dgs_rv.mp4", rv_hd, fps=FPS_4DGS, crf=17)
    save_6beat_storyboard(rv_hd, tags_hd, out_root / f"pandaset_{sid}_cinematic_4dgs_storyboard.jpg", f"6-Cam 4DGS | {sid}")

    # 5) Render SPVC control video (81 frames @ 800x464) + angle-matched 6-cam photographic reference video!
    ego_sp, c2w_sp, nt_sp, deg_sp, ca_sp, tags_sp = build_cinematic_trajectory(ego_to_wds_raw, N_SPVC)
    ctrl_sp = _render_4dgs_seq(c2w_sp, nt_sp, SPVC_W, SPVC_H, f"4DGS-SPVC-Ctrl[{sid}]")

    # Load 6 camera intrinsics for angle-matched surround photographic reference projection
    cam_Ks = []
    for c in range(6):
        iv = np.loadtxt(proc_scene / "intrinsics" / f"{c}.txt")
        cam_Ks.append(np.array([[iv[0], 0.0, iv[2]], [0.0, iv[1], iv[3]], [0.0, 0.0, 1.0]], dtype=np.float64))
    K_sp = build_intrinsics(SPVC_W, SPVC_H, fov_deg=FOV_X_DEG)
    ref_sp: List[np.ndarray] = []
    for i in tqdm(range(N_SPVC), desc=f"SurroundRef[{sid}]"):
        t_near = int(np.clip(round(nt_sp[i] * (num_ts - 1)), 0, num_ts - 1))
        rf = render_surround_ref_from_processed(
            proc_scene, t_near, cam_to_wds_raw[t_near], cam_Ks, c2w_sp[i], K_sp, ego_sp[i, :3, 2], SPVC_W, SPVC_H,
            fallback_rgb=ctrl_sp[i], pitch_blend=0.65,
        )
        ref_sp.append(rf)

    write_h264(sdir / "spvc_ctrl_81.mp4", ctrl_sp, fps=FPS_SPVC_BASE, crf=16)
    write_h264(sdir / "spvc_ref_81.mp4", ref_sp, fps=FPS_SPVC_BASE, crf=16)
    for w_idx, st in enumerate(WIN_STARTS):
        write_h264(sdir / f"win{w_idx}_ctrl.mp4", ctrl_sp[st : st + WIN_LEN], fps=FPS_SPVC_BASE, crf=16)
        write_h264(sdir / f"win{w_idx}_ref.mp4", ref_sp[st : st + WIN_LEN], fps=FPS_SPVC_BASE, crf=16)

    # Save exact ego/cam trajectories for 161-frame 20fps SPVC post-compositing!
    ego_sp2x, c2w_sp2x, nt_sp2x, deg_sp2x, ca_sp2x, tags_sp2x = build_cinematic_trajectory(ego_to_wds_raw, 2 * N_SPVC - 1)
    np.savez(
        sdir / "cinematic_meta.npz",
        ego_hd=ego_hd,
        c2w_hd=c2w_hd,
        deg_hd=deg_hd,
        ca_hd=ca_hd,
        ego_sp2x=ego_sp2x,
        c2w_sp2x=c2w_sp2x,
        deg_sp2x=deg_sp2x,
        ca_sp2x=ca_sp2x,
        train_sec=np.float64(train_sec),
    )
    (sdir / "stage_4dgs_done.json").write_text(json.dumps({"scene": sid, "train_sec": round(train_sec, 1), "num_ts": num_ts}, indent=2))
    logger.info("=== STAGE 4DGS COMPLETE FOR PANDASET %s ===", sid)


def run_stage_spvc_batch(scene_ids: List[int], out_root: Path, steps: int = 25) -> None:
    os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = "/workspace/models"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    sys.path.insert(0, "/workspace/SPVC")

    from diffsynth.core.loader.config import ModelConfig
    from diffsynth.pipelines.wan_video import WanVideoPipeline
    from diffsynth.utils.data import VideoData, save_video

    for scene_id in scene_ids:
        sdir = out_root / f"{scene_id:03d}"
        assert (sdir / "cinematic_meta.npz").exists(), f"Missing Stage 4DGS outputs in {sdir}"

    t_load = time.time()
    logger.info("Loading SPVC Wan2.2-Fun-A14B-Control ONCE for scenes %s with FP8 CPU offload...", scene_ids)
    vram_fp8 = {
        "offload_dtype": torch.float8_e4m3fn,
        "offload_device": "cpu",
        "onload_dtype": torch.float8_e4m3fn,
        "onload_device": "cpu",
        "preparing_dtype": torch.bfloat16,
        "preparing_device": "cuda",
        "computation_dtype": torch.bfloat16,
        "computation_device": "cuda",
    }
    vram_bf16 = {
        "offload_dtype": torch.bfloat16,
        "offload_device": "cpu",
        "onload_dtype": torch.bfloat16,
        "onload_device": "cpu",
        "preparing_dtype": torch.bfloat16,
        "preparing_device": "cuda",
        "computation_dtype": torch.bfloat16,
        "computation_device": "cuda",
    }
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device="cuda",
        model_configs=[
            ModelConfig(
                model_id="alibaba-pai/Wan2.2-Fun-A14B-Control",
                origin_file_pattern="high_noise_model/diffusion_pytorch_model*.safetensors",
                **vram_fp8,
            ),
            ModelConfig(
                model_id="alibaba-pai/Wan2.2-Fun-A14B-Control",
                origin_file_pattern="low_noise_model/diffusion_pytorch_model*.safetensors",
                **vram_fp8,
            ),
            ModelConfig(
                model_id="alibaba-pai/Wan2.2-Fun-A14B-Control",
                origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth",
                **vram_fp8,
            ),
            ModelConfig(
                model_id="alibaba-pai/Wan2.2-Fun-A14B-Control",
                origin_file_pattern="Wan2.1_VAE.pth",
                **vram_bf16,
            ),
        ],
        vram_limit=40,
    )
    pipe.load_lora(pipe.dit, "/workspace/spvc_ckpts/spvc_high_noise.safetensors", alpha=1.0)
    pipe.load_lora(pipe.dit2, "/workspace/spvc_ckpts/spvc_low_noise.safetensors", alpha=1.0)
    gc.collect()
    torch.cuda.empty_cache()
    logger.info("SPVC READY in %.1fs", time.time() - t_load)

    tesla_mesh = build_tesla_model3_mesh()
    K_hd = build_intrinsics(HD_W, HD_H, fov_deg=FOV_X_DEG)

    for s_idx, scene_id in enumerate(scene_ids, 1):
        sid = f"{scene_id:03d}"
        sdir = out_root / sid
        for w_idx, st in enumerate(WIN_STARTS):
            w_out = sdir / f"win{w_idx}_spvc.mp4"
            if w_out.exists():
                logger.info("[%s Win %d/4] Already exists, skipping.", sid, w_idx + 1)
                continue
            t0 = time.time()
            logger.info("[Scene %s (%d/%d) | Win %d/4] Running SPVC frames [%d..%d]...", sid, s_idx, len(scene_ids), w_idx + 1, st, st + WIN_LEN - 1)
            ctrl_pil = [VideoData(str(sdir / f"win{w_idx}_ctrl.mp4"), height=SPVC_H, width=SPVC_W)[i] for i in range(WIN_LEN)]
            ref_pil = [VideoData(str(sdir / f"win{w_idx}_ref.mp4"), height=SPVC_H, width=SPVC_W)[i] for i in range(WIN_LEN)]
            with torch.inference_mode():
                vid = pipe(
                    prompt=DEFAULT_PROMPT,
                    negative_prompt=DEFAULT_NEGATIVE_PROMPT,
                    control_video=ctrl_pil,
                    reference_video=ref_pil,
                    height=SPVC_H,
                    width=SPVC_W,
                    num_frames=WIN_LEN,
                    cfg_scale=5.0,
                    switch_DiT_boundary=0.875,
                    num_inference_steps=steps,
                    sigma_shift=5.0,
                    seed=1,
                    tiled=True,
                    tile_size=(30, 52),
                    tile_stride=(15, 26),
                )
            save_video(vid, str(w_out), fps=FPS_SPVC_BASE, quality=8)
            gc.collect()
            torch.cuda.empty_cache()
            logger.info("  DONE %s Win %d/4 in %.1fs", sid, w_idx + 1, time.time() - t0)

        # Stitch 4 overlapping 25-frame windows with smooth cosine crossfade!
        wins = [read_rgb_video(sdir / f"win{w_idx}_spvc.mp4", (SPVC_W, SPVC_H)) for w_idx in range(len(WIN_STARTS))]
        accum = np.zeros((N_SPVC, SPVC_H, SPVC_W, 3), dtype=np.float32)
        wsum = np.zeros((N_SPVC, 1, 1, 1), dtype=np.float32)
        for w_idx, st in enumerate(WIN_STARTS):
            for j in range(WIN_LEN):
                g_idx = st + j
                wt = 1.0
                if w_idx > 0 and j < 6:
                    wt = min(wt, 0.5 * (1.0 - math.cos(math.pi * (j + 0.5) / 6.0)))
                if w_idx < len(WIN_STARTS) - 1 and j >= WIN_LEN - 6:
                    rem = WIN_LEN - 1 - j
                    wt = min(wt, 0.5 * (1.0 - math.cos(math.pi * (rem + 0.5) / 6.0)))
                accum[g_idx] += wins[w_idx][j].astype(np.float32) * wt
                wsum[g_idx] += wt
        stitched_81 = [np.clip(accum[i] / np.maximum(wsum[i], 1e-5), 0, 255).round().astype(np.uint8) for i in range(N_SPVC)]
        write_h264(sdir / f"pandaset_{sid}_cinematic_spvc_world_10fps.mp4", stitched_81, fps=FPS_SPVC_BASE, crf=18)

        logger.info("[%s] Running bidirectional DIS optical-flow 2x frame synthesis (81 -> 161 frames @ 20fps)...", sid)
        spvc_161_lo = interpolate_dis_2x(stitched_81)
        assert len(spvc_161_lo) == 2 * N_SPVC - 1

        meta = np.load(sdir / "cinematic_meta.npz")
        ego_sp2x = meta["ego_sp2x"]
        c2w_sp2x = meta["c2w_sp2x"]
        ca_sp2x = meta["ca_sp2x"]

        spvc_161_hd_world: List[np.ndarray] = []
        spvc_161_hd_rv: List[np.ndarray] = []
        for i in tqdm(range(len(spvc_161_lo)), desc=f"PBR-Tesla-SPVC[{sid}]"):
            w_hd = cv2.resize(spvc_161_lo[i], (HD_W, HD_H), interpolation=cv2.INTER_LANCZOS4)
            spvc_161_hd_world.append(w_hd)
            c = w_hd.copy()
            w2c_wds = np.linalg.inv(c2w_sp2x[i])
            rasterize_tesla_ego_car(c, ego_sp2x[i], w2c_wds, K_hd, tesla_mesh, ssaa=2, alpha_scale=float(ca_sp2x[i]))
            spvc_161_hd_rv.append(c)

        write_h264(sdir / f"pandaset_{sid}_cinematic_spvc_world.mp4", spvc_161_hd_world, fps=FPS_SPVC_OUT, crf=18)
        write_h264(sdir / f"pandaset_{sid}_cinematic_spvc_rv.mp4", spvc_161_hd_rv, fps=FPS_SPVC_OUT, crf=17)
        save_6beat_storyboard(spvc_161_hd_rv, [], out_root / f"pandaset_{sid}_cinematic_spvc_storyboard.jpg", f"4DGS+SPVC | {sid}")

        d4_frames = read_rgb_video(sdir / f"pandaset_{sid}_cinematic_4dgs_rv.mp4", (800, 450))
        n_sp = len(spvc_161_hd_rv)
        sbs: List[np.ndarray] = []
        for i in range(n_sp):
            u = i / max(float(n_sp - 1), 1.0)
            j4 = min(len(d4_frames) - 1, int(round(u * (len(d4_frames) - 1))))
            _, _, deg, _, tag = eval_choreography(u)
            left = add_banner(d4_frames[j4], f"Track 1: 6-Cam OmniRe 4DGS | {tag} ({int(round(deg)):3d} deg)")
            right = add_banner(
                cv2.resize(spvc_161_hd_rv[i], (800, 450), interpolation=cv2.INTER_AREA),
                f"Track 2: 6-Cam 4DGS + SPVC | {tag} ({int(round(deg)):3d} deg)",
            )
            sbs.append(np.concatenate([left, right], axis=1))
        write_h264(out_root / f"pandaset_{sid}_cinematic_sbs.mp4", sbs, fps=FPS_SPVC_OUT, crf=18)
        logger.info("=== ALL_CINEMATIC_ORBIT360_COMPLETE FOR PANDASET %s ===", sid)

    del pipe
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, nargs="+", default=[1])
    ap.add_argument("--stage", choices=["all", "4dgs", "spvc"], default="all")
    ap.add_argument("--iters", type=int, default=6500)
    ap.add_argument("--downscale", type=int, default=2)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--work-dir", type=Path, default=Path("/workspace/realityview"))
    ap.add_argument("--out-dir", type=Path, default=Path("/workspace/exp_out/cinematic_orbit360"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.stage in ("all", "4dgs"):
        for sid in args.scenes:
            run_stage_4dgs(sid, args.work_dir, args.out_dir, args.iters, args.downscale)
            gc.collect()
            torch.cuda.empty_cache()
    if args.stage in ("all", "spvc"):
        run_stage_spvc_batch(args.scenes, args.out_dir, args.steps)


if __name__ == "__main__":
    main()
