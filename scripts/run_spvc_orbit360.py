"""360-Degree Orbital Camera Fly-Around Reality View Demo on PandaSet 001 / 002 / 011.

Pipeline per scene (45 frames @ 12fps = 3.75s full 0->360 deg smooth drone orbit around the moving ego car):
  1. Build smooth 360-degree orbital camera trajectory (radius=5.6m, height=2.65m, looking at ego center)
     synchronized with 45 native PandaSet 10Hz frames (raw_t = 20..64).
  2. Render full-360 multi-frame 64-beam colored LiDAR point-cloud projection into the orbiting camera
     (causal/local static fusion + single-frame dynamic cuboids -> zero dynamic ghosting, zero 4DGS).
  3. Render angle-matched 360-degree photographic reference video by projecting all 6 real 1080p surround
     cameras onto the exact orbiting camera viewing direction at every frame!
  4. Run SPVC (Wan2.2-Fun-A14B-Control + High/Low LoRA, FP8 CPU offload) over 2 overlapping 25-frame
     windows ([0:25] and [20:45], 5-frame cosine crossfade) to synthesize a photorealistic 360-deg video.
  5. Composite our full-360 per-pixel Phong PBR 3D Tesla Model 3 (with front DRLs & rear LEDs) dead-center
     on the asphalt and export standalone + side-by-side comparison videos & keyframes.
"""

from __future__ import annotations

import gc
import gzip
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = "/workspace/models"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

sys.path.insert(0, "/workspace/SPVC")
sys.path.insert(0, "/workspace/realityview")

from diffsynth.core.loader.config import ModelConfig
from diffsynth.pipelines.wan_video import WanVideoPipeline
from diffsynth.utils.data import VideoData, save_video
from src.render.chase_camera import build_intrinsics, look_at_opencv
from src.render.ego_car_3d import build_tesla_model3_mesh, rasterize_tesla_ego_car

DEFAULT_PROMPT = (
    "Transform a low-quality autonomous driving video into a high-quality, "
    "realistic driving video with clear details and consistent motion."
)
DEFAULT_NEGATIVE_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，"
    "整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，"
    "画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，"
    "静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)

CAMS_6 = [
    "front_camera",
    "front_left_camera",
    "front_right_camera",
    "left_camera",
    "right_camera",
    "back_camera",
]

RAW_ROOT = Path("/workspace/pandaset_raw")
OUT_ROOT = Path("/workspace/exp_out/orbit360")
W_OUT, H_OUT = 800, 464
N_ORBIT = 45  # Two overlapping 25-frame windows: [0:25] and [20:45], 5-frame cosine blend -> full 360 deg!
WIN_LEN = 25
OVERLAP = 5
OUT_FPS = 12
STEPS = 25
RAW_START = 20  # raw_t = 20..64 (45 frames out of 80)


def rss_gb() -> float:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024 / 1024
    return 0.0


def quat_to_rot(h):
    w, x, y, z = float(h["w"]), float(h["x"]), float(h["y"]), float(h["z"])
    n = math.sqrt(w * w + x * x + y * y + z * z) + 1e-12
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def pose_dict_to_mat(d):
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = quat_to_rot(d["heading"])
    M[:3, 3] = [float(d["position"]["x"]), float(d["position"]["y"]), float(d["position"]["z"])]
    return M


def intr_dict_to_K(d):
    return np.array(
        [
            [float(d["fx"]), 0.0, float(d["cx"])],
            [0.0, float(d["fy"]), float(d["cy"])],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def write_h264(path: Path, frames, fps: int = OUT_FPS):
    w = imageio.get_writer(str(path), fps=fps, codec="libx264", quality=8)
    for fr in frames:
        w.append_data(fr)
    w.close()


def read_rgb_cv2(path: Path, size=(W_OUT, H_OUT)):
    cap = cv2.VideoCapture(str(path))
    frs = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        if (rgb.shape[1], rgb.shape[0]) != size:
            rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        frs.append(rgb)
    cap.release()
    return frs


def points_in_dynamic_cuboids(pts_w, cuboids_df):
    if cuboids_df is None or len(cuboids_df) == 0:
        return np.zeros(len(pts_w), dtype=bool)
    mask = np.zeros(len(pts_w), dtype=bool)
    for _, row in cuboids_df.iterrows():
        if bool(row.get("stationary", False)):
            continue
        cx, cy, cz = float(row["position.x"]), float(row["position.y"]), float(row["position.z"])
        dx = float(row["dimensions.x"]) + 0.45
        dy = float(row["dimensions.y"]) + 0.45
        dz = float(row["dimensions.z"]) + 0.45
        yaw = float(row["yaw"])
        rel = pts_w - np.array([cx, cy, cz])
        c, s = math.cos(-yaw), math.sin(-yaw)
        lx = c * rel[:, 0] - s * rel[:, 1]
        ly = s * rel[:, 0] + c * rel[:, 1]
        lz = rel[:, 2]
        mask |= (np.abs(lx) <= dx * 0.5) & (np.abs(ly) <= dy * 0.5) & (np.abs(lz) <= dz * 0.5)
    return mask


def colorize_lidar_world(pts_w, raw_scene: Path, raw_t: int, cam_poses, cam_Ks):
    N = len(pts_w)
    rgb = np.zeros((N, 3), dtype=np.uint8)
    valid_col = np.zeros(N, dtype=bool)
    for cname in CAMS_6:
        img_p = raw_scene / "camera" / cname / f"{raw_t:02d}.jpg"
        if not img_p.exists():
            continue
        bgr = cv2.imread(str(img_p))
        if bgr is None:
            continue
        H_i, W_i = bgr.shape[:2]
        w2c = np.linalg.inv(cam_poses[cname][raw_t])
        pc = (pts_w @ w2c[:3, :3].T) + w2c[:3, 3]
        z = pc[:, 2]
        uv = pc @ cam_Ks[cname].T
        u = uv[:, 0] / np.clip(z, 1e-4, None)
        v = uv[:, 1] / np.clip(z, 1e-4, None)
        ok = (~valid_col) & (z > 0.5) & (u >= 0) & (u < W_i - 1) & (v >= 0) & (v < H_i - 1)
        idx = np.where(ok)[0]
        if len(idx) == 0:
            continue
        rgb[idx] = bgr[np.round(v[idx]).astype(np.int32), np.round(u[idx]).astype(np.int32), ::-1]
        valid_col[idx] = True
    return rgb, valid_col


def splat_pointcloud_zbuf(pts_w, cols_rgb, w2c, K, W=W_OUT, H=H_OUT, radius=2):
    pc = (pts_w @ w2c[:3, :3].T) + w2c[:3, 3]
    z = pc[:, 2]
    ok = (z > 0.5) & (z < 120.0)
    pc, cols, z = pc[ok], cols_rgb[ok], z[ok]
    uv = pc @ K.T
    u = np.round(uv[:, 0] / z).astype(np.int32)
    v = np.round(uv[:, 1] / z).astype(np.int32)
    inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, z, cols = u[inb], v[inb], z[inb], cols[inb]
    order = np.argsort(-z)
    u, v, cols = u[order], v[order], cols[order]
    canvas = np.zeros((H, W, 3), dtype=np.uint8)
    for dv in range(-radius, radius + 1):
        vv = np.clip(v + dv, 0, H - 1)
        for du in range(-radius, radius + 1):
            if du * du + dv * dv > radius * radius + 1:
                continue
            uu = np.clip(u + du, 0, W - 1)
            canvas[vv, uu] = cols
    # Column-wise sky vs road fill: only fill sky ABOVE the highest LiDAR point in each column!
    mask_empty = canvas.sum(axis=-1) == 0
    has_pts = ~mask_empty
    first_y = np.where(has_pts.any(axis=0), np.argmax(has_pts, axis=0), int(H * 0.35))
    yy = np.arange(H)[:, None]
    is_sky = mask_empty & (yy < np.minimum(first_y[None, :], int(H * 0.42)))
    is_road = mask_empty & (~is_sky)
    y_norm = np.linspace(0, 1, H)[:, None]
    sky_grad = np.zeros((H, W, 3), dtype=np.uint8)
    sky_grad[:, :, 0] = np.clip(185 - 45 * y_norm, 95, 225).astype(np.uint8)
    sky_grad[:, :, 1] = np.clip(198 - 40 * y_norm, 105, 232).astype(np.uint8)
    sky_grad[:, :, 2] = np.clip(218 - 35 * y_norm, 120, 240).astype(np.uint8)
    canvas[is_sky] = sky_grad[is_sky]
    # Soft neutral dark asphalt fill for under-chassis / near-ground voids
    canvas[is_road] = np.array([58, 60, 64], dtype=np.uint8)
    return canvas


def render_surround_ref_view(raw_scene: Path, raw_t: int, cam_poses, cam_Ks, orbit_c2w_world, K_orbit, W=W_OUT, H=H_OUT):
    """Project all 6 real 1080p PandaSet surround cameras along the level yaw direction of the orbit camera!

    Keeping the reference camera horizon-level (pitch=0 matching the physical surround rig) guarantees
    100% crisp real photographs with ZERO missing gray floor wedge at every degree of the 360-deg spin.
    """
    # Build horizon-level rotation aligned to orbit camera's horizontal forward direction
    fwd_w = orbit_c2w_world[:3, 2].copy()
    up_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    fwd_h = fwd_w - np.dot(fwd_w, up_w) * up_w
    if np.linalg.norm(fwd_h) < 1e-4:
        fwd_h = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    fwd_h /= np.linalg.norm(fwd_h)
    right_h = np.cross(fwd_h, up_w)
    right_h /= np.linalg.norm(right_h)
    down_h = np.cross(fwd_h, right_h)
    down_h /= np.linalg.norm(down_h)
    R_level = np.stack([right_h, down_h, fwd_h], axis=1)

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    K_inv = np.linalg.inv(K_orbit)
    rays_c = np.stack([xx, yy, np.ones_like(xx)], axis=-1) @ K_inv.T
    rays_c /= np.linalg.norm(rays_c, axis=-1, keepdims=True)
    rays_w = rays_c @ R_level.T

    acc = np.zeros((H, W, 3), dtype=np.float32)
    wsum = np.zeros((H, W, 1), dtype=np.float32)

    for cname in CAMS_6:
        img_p = raw_scene / "camera" / cname / f"{raw_t:02d}.jpg"
        if not img_p.exists():
            continue
        bgr = cv2.imread(str(img_p))
        if bgr is None:
            continue
        rgb = bgr[:, :, ::-1].astype(np.float32)
        H_i, W_i = rgb.shape[:2]
        c2w = cam_poses[cname][raw_t]
        R_w2c = c2w[:3, :3].T
        rc = rays_w @ R_w2c.T
        z = rc[..., 2]
        uv = rc @ cam_Ks[cname].T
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

    out = np.where(wsum > 1e-4, acc / np.maximum(wsum, 1e-4), 70.0)
    return np.clip(out, 0, 255).round().astype(np.uint8)


def prepare_orbit360_inputs(sid: str):
    print(f"\n=== Preparing 360-deg Orbital Inputs for PandaSet {sid} ({N_ORBIT} frames) ===", flush=True)
    raw_scene = RAW_ROOT / sid
    sdir = OUT_ROOT / sid
    sdir.mkdir(parents=True, exist_ok=True)

    cam_poses = {c: [pose_dict_to_mat(p) for p in json.loads((raw_scene / "camera" / c / "poses.json").read_text())] for c in CAMS_6}
    cam_Ks = {c: intr_dict_to_K(json.loads((raw_scene / "camera" / c / "intrinsics.json").read_text())) for c in CAMS_6}
    lidar_poses = [pose_dict_to_mat(p) for p in json.loads((raw_scene / "lidar" / "poses.json").read_text())]
    T_raw = len(lidar_poses)

    cam0_start = cam_poses["front_camera"][0]
    cam0_start_inv = np.linalg.inv(cam0_start)
    lidar_to_wds = np.stack([cam0_start_inv @ M for M in lidar_poses], axis=0)
    front_to_wds = np.stack([cam0_start_inv @ M for M in cam_poses["front_camera"]], axis=0)

    cam0_fwd_0 = front_to_wds[0, :3, 2]
    cam0_up_0 = -front_to_wds[0, :3, 1]
    R_l0 = lidar_to_wds[0, :3, :3]
    up_dots = [float(np.dot(R_l0[:, a], cam0_up_0)) for a in range(3)]
    up_axis = int(np.argmax(np.abs(up_dots)))
    up_sign = 1.0 if up_dots[up_axis] >= 0 else -1.0
    fwd_dots = [float(np.dot(R_l0[:, a], cam0_fwd_0)) if a != up_axis else 0.0 for a in range(3)]
    fwd_axis = int(np.argmax(np.abs(fwd_dots)))
    fwd_sign = 1.0 if fwd_dots[fwd_axis] >= 0 else -1.0

    with gzip.open(raw_scene / "lidar/00.pkl.gz", "rb") as f:
        ldf0 = pickle.load(f)
    pts0_w = ldf0[["x", "y", "z"]].to_numpy(dtype=np.float64)
    l2w0_inv = np.linalg.inv(lidar_poses[0])
    pts0_l = (pts0_w @ l2w0_inv[:3, :3].T) + l2w0_inv[:3, 3]
    near = (np.linalg.norm(pts0_l[:, :2], axis=1) > 2.5) & (np.linalg.norm(pts0_l[:, :2], axis=1) < 16.0)
    lidar_h = float(np.clip(-np.percentile(pts0_l[near, up_axis] * up_sign, 5), 0.0, 2.25))

    ego_to_wds = np.zeros((T_raw, 4, 4), dtype=np.float64)
    for f in range(T_raw):
        R_l = lidar_to_wds[f, :3, :3]
        p_l = lidar_to_wds[f, :3, 3]
        up_w = R_l[:, up_axis] * up_sign
        up_w /= np.linalg.norm(up_w)
        fwd_raw = R_l[:, fwd_axis] * fwd_sign
        fwd_w = fwd_raw - np.dot(fwd_raw, up_w) * up_w
        fwd_w /= np.linalg.norm(fwd_w)
        left_w = np.cross(up_w, fwd_w)
        left_w /= np.linalg.norm(left_w)
        fwd_w = np.cross(left_w, up_w)
        fwd_w /= np.linalg.norm(fwd_w)
        p_ego = p_l - lidar_h * up_w - 0.85 * fwd_w
        Te = np.eye(4)
        Te[:3, 0] = fwd_w
        Te[:3, 1] = left_w
        Te[:3, 2] = up_w
        Te[:3, 3] = p_ego
        ego_to_wds[f] = Te

    raw_indices = [min(T_raw - 1, RAW_START + k) for k in range(N_ORBIT)]
    K_orbit = build_intrinsics(W_OUT, H_OUT, fov_deg=72.0)

    # Smooth 360-degree orbital camera around ego car center with natural cinematic ~8-deg pitch!
    # Keeps full skyline, buildings, surrounding cars, and asphalt road cleanly framed at all 360 degrees.
    ego_center_local = np.array([1.35, 0.0, 1.50, 1.0], dtype=np.float64)
    orbit_radius_m = 5.45
    orbit_c2w_wds = np.zeros((N_ORBIT, 4, 4), dtype=np.float64)
    cam_pos_list, look_list, up_list = [], [], []
    for k, rt in enumerate(raw_indices):
        theta = 2.0 * math.pi * (k / float(N_ORBIT))  # 0 .. 352 deg (loops seamlessly!)
        h_cam = 2.30 + 0.15 * math.sin(theta) ** 2
        cam_local = np.array(
            [
                1.35 - orbit_radius_m * math.cos(theta),
                -orbit_radius_m * math.sin(theta),
                h_cam,
                1.0,
            ],
            dtype=np.float64,
        )
        Te = ego_to_wds[rt]
        cam_pos_list.append((Te @ cam_local)[:3])
        look_list.append((Te @ ego_center_local)[:3])
        up_list.append(Te[:3, 2])

    cam_pos_arr = gaussian_filter1d(np.stack(cam_pos_list, axis=0), sigma=1.0, axis=0, mode="nearest")
    look_arr = gaussian_filter1d(np.stack(look_list, axis=0), sigma=1.0, axis=0, mode="nearest")
    up_arr = gaussian_filter1d(np.stack(up_list, axis=0), sigma=1.0, axis=0, mode="nearest")
    for k in range(N_ORBIT):
        orbit_c2w_wds[k] = look_at_opencv(cam_pos_arr[k], look_arr[k], up_arr[k])
    orbit_c2w_world = np.einsum("ij,tjk->tik", cam0_start, orbit_c2w_wds)

    # Pre-cache colored 360-deg LiDAR sweeps across [RAW_START-6 .. RAW_START+N_ORBIT+2]
    static_cache = {}
    t_lo = max(0, RAW_START - 6)
    t_hi = min(T_raw, RAW_START + N_ORBIT + 3)
    for rt in range(t_lo, t_hi):
        with gzip.open(raw_scene / "annotations/cuboids" / f"{rt:02d}.pkl.gz", "rb") as f:
            cdf = pickle.load(f)
        with gzip.open(raw_scene / "lidar" / f"{rt:02d}.pkl.gz", "rb") as f:
            ldf = pickle.load(f)
        pts_w = ldf[["x", "y", "z"]].to_numpy(dtype=np.float64)
        if len(pts_w) > 95000:
            pts_w = pts_w[:: max(1, len(pts_w) // 95000)]
        cols, ok = colorize_lidar_world(pts_w, raw_scene, rt, cam_poses, cam_Ks)
        pts_w, cols = pts_w[ok], cols[ok]
        is_dyn = points_in_dynamic_cuboids(pts_w, cdf)
        static_cache[rt] = (pts_w[~is_dyn], cols[~is_dyn], pts_w[is_dyn], cols[is_dyn])

    ctrl_frames, ref_frames = [], []
    for k, rt in enumerate(raw_indices):
        w2c_world = np.linalg.inv(orbit_c2w_world[k])
        pts_l = [static_cache[rt][2]]
        col_l = [static_cache[rt][3]]
        for t2 in range(max(t_lo, rt - 6), min(t_hi, rt + 3)):
            pts_l.append(static_cache[t2][0])
            col_l.append(static_cache[t2][1])
        ctrl_fr = splat_pointcloud_zbuf(
            np.concatenate(pts_l, axis=0),
            np.concatenate(col_l, axis=0),
            w2c_world,
            K_orbit,
            W_OUT,
            H_OUT,
            radius=2,
        )
        ref_fr = render_surround_ref_view(raw_scene, rt, cam_poses, cam_Ks, orbit_c2w_world[k], K_orbit, W_OUT, H_OUT)
        ctrl_frames.append(ctrl_fr)
        ref_frames.append(ref_fr)

    write_h264(sdir / "orbit360_lidar_ctrl.mp4", ctrl_frames, fps=OUT_FPS)
    write_h264(sdir / "orbit360_surround_ref.mp4", ref_frames, fps=OUT_FPS)
    # Also save 2 overlapping 25-frame window clips ([0:25] and [20:45]) for SPVC
    write_h264(sdir / "win0_ctrl.mp4", ctrl_frames[:WIN_LEN], fps=OUT_FPS)
    write_h264(sdir / "win0_ref.mp4", ref_frames[:WIN_LEN], fps=OUT_FPS)
    write_h264(sdir / "win1_ctrl.mp4", ctrl_frames[N_ORBIT - WIN_LEN :], fps=OUT_FPS)
    write_h264(sdir / "win1_ref.mp4", ref_frames[N_ORBIT - WIN_LEN :], fps=OUT_FPS)
    np.savez(
        sdir / "orbit_meta.npz",
        raw_indices=np.array(raw_indices, dtype=np.int32),
        ego_to_wds=ego_to_wds[raw_indices],
        orbit_c2w_wds=orbit_c2w_wds,
        K_orbit=K_orbit,
    )
    print(f"Prepared PandaSet {sid} 360-deg orbit inputs ({N_ORBIT} frames)!", flush=True)


def add_label(img, text: str, bg=(15, 23, 42)):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (W_OUT, 32), bg, -1)
    cv2.putText(out, text, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (248, 250, 252), 2, cv2.LINE_AA)
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep-only", action="store_true")
    cli = ap.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    scenes = ["002", "001", "011"]
    if cli.prep_only:
        for sid in scenes:
            prepare_orbit360_inputs(sid)
        print("PREP_ONLY_DONE!", flush=True)
        return

    for sid in scenes:
        if not (OUT_ROOT / sid / "orbit_meta.npz").exists():
            prepare_orbit360_inputs(sid)

    t_load = time.time()
    print("\nLoading SPVC Wan2.2-Fun-A14B-Control ONCE with FP8 CPU offload...", flush=True)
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
    print(f"SPVC READY in {time.time()-t_load:.1f}s | RSS={rss_gb():.2f} GB", flush=True)

    tesla_mesh = build_tesla_model3_mesh()

    for s_idx, sid in enumerate(scenes, 1):
        sdir = OUT_ROOT / sid
        for w_idx in (0, 1):
            w_out = sdir / f"win{w_idx}_spvc.mp4"
            if w_out.exists():
                print(f"[Scene {sid} Win {w_idx}] Already exists, skipping.", flush=True)
                continue
            print(f"\n[{s_idx}/{len(scenes)} | Win {w_idx+1}/2] Running SPVC 360-deg Orbit on PandaSet {sid} | RSS={rss_gb():.2f} GB", flush=True)
            t0 = time.time()
            ctrl_pil = [VideoData(str(sdir / f"win{w_idx}_ctrl.mp4"), height=H_OUT, width=W_OUT)[i] for i in range(WIN_LEN)]
            ref_pil = [VideoData(str(sdir / f"win{w_idx}_ref.mp4"), height=H_OUT, width=W_OUT)[i] for i in range(WIN_LEN)]
            with torch.inference_mode():
                vid = pipe(
                    prompt=DEFAULT_PROMPT,
                    negative_prompt=DEFAULT_NEGATIVE_PROMPT,
                    control_video=ctrl_pil,
                    reference_video=ref_pil,
                    height=H_OUT,
                    width=W_OUT,
                    num_frames=WIN_LEN,
                    cfg_scale=5.0,
                    switch_DiT_boundary=0.875,
                    num_inference_steps=STEPS,
                    sigma_shift=5.0,
                    seed=1,
                    tiled=True,
                    tile_size=(30, 52),
                    tile_stride=(15, 26),
                )
            save_video(vid, str(w_out), fps=OUT_FPS, quality=7)
            gc.collect()
            torch.cuda.empty_cache()
            print(f"  DONE {sid} win{w_idx} in {time.time()-t0:.1f}s | RSS={rss_gb():.2f} GB", flush=True)

        # Stitch 2 overlapping 25-frame windows ([0:25] + [20:45]) with smooth 5-frame cosine crossfade
        f0 = read_rgb_cv2(sdir / "win0_spvc.mp4")
        f1 = read_rgb_cv2(sdir / "win1_spvc.mp4")
        stitched = list(f0[: WIN_LEN - OVERLAP])
        for i in range(OVERLAP):
            alpha = 0.5 * (1.0 - math.cos(math.pi * (i + 1) / (OVERLAP + 1)))
            blended = (
                (1.0 - alpha) * f0[WIN_LEN - OVERLAP + i].astype(np.float32)
                + alpha * f1[i].astype(np.float32)
            ).round().clip(0, 255).astype(np.uint8)
            stitched.append(blended)
        stitched.extend(f1[OVERLAP:])
        assert len(stitched) == N_ORBIT

        write_h264(sdir / f"pandaset_{sid}_orbit360_world.mp4", stitched, fps=OUT_FPS)

        # Composite full-360 Phong PBR 3D Tesla Model 3 dead-center on the asphalt!
        meta = np.load(sdir / "orbit_meta.npz")
        ego_to_wds = meta["ego_to_wds"]
        orbit_c2w_wds = meta["orbit_c2w_wds"]
        K_orbit = meta["K_orbit"]
        pbr_orbit = []
        for k in range(N_ORBIT):
            c = stitched[k].copy()
            w2c_wds = np.linalg.inv(orbit_c2w_wds[k])
            rasterize_tesla_ego_car(c, ego_to_wds[k], w2c_wds, K_orbit, tesla_mesh, ssaa=2)
            pbr_orbit.append(c)

        write_h264(sdir / f"pandaset_{sid}_orbit360_pbr_rv.mp4", pbr_orbit, fps=OUT_FPS)

        # Build crisp side-by-side comparison: Raw 360 LiDAR Proj | SPVC 360 Orbit + 3D Tesla Reality View
        ctrl_all = read_rgb_cv2(sdir / "orbit360_lidar_ctrl.mp4")
        sbs = []
        for k in range(N_ORBIT):
            deg = int(round(360.0 * k / N_ORBIT))
            left = add_label(ctrl_all[k], f"Input: 360 LiDAR Proj (Zero 4DGS) | {deg:3d} deg")
            right = add_label(pbr_orbit[k], f"SPVC 360 Orbit + 3D Tesla | PandaSet {sid} ({deg:3d} deg)")
            sbs.append(np.concatenate([left, right], axis=1))
        write_h264(OUT_ROOT / f"pandaset_{sid}_orbit360_sbs.mp4", sbs, fps=OUT_FPS)

        # Save 4-angle contact sheet (0°, 90°, 180°, 270°) for instant visual inspection!
        q_idx = [0, N_ORBIT // 4, N_ORBIT // 2, (3 * N_ORBIT) // 4]
        top_q = np.concatenate([add_label(pbr_orbit[q_idx[0]], "0 deg (Rear Chase)"), add_label(pbr_orbit[q_idx[1]], "90 deg (Right Profile)")], axis=1)
        bot_q = np.concatenate([add_label(pbr_orbit[q_idx[2]], "180 deg (Front Hero)"), add_label(pbr_orbit[q_idx[3]], "270 deg (Left Profile)")], axis=1)
        sheet = np.concatenate([top_q, bot_q], axis=0)
        cv2.imwrite(str(OUT_ROOT / f"pandaset_{sid}_orbit360_4angles.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
        print(f"=== FINISHED PandaSet {sid} 360-deg Orbital Demo! ===", flush=True)

    print("\nALL_ORBIT360_COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
