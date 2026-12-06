"""Virtual Tesla Reality View drone chase camera & C2 smooth 30 FPS trajectory generator.

Constructs:
  1. Smooth C2 CubicSpline + Slerp continuous ego poses (eliminates 12Hz->10Hz
     nearest-neighbor beat stutter and enables silky 30 FPS temporal upsampling).
  2. Smooth damped third-person drone chase camera extrinsics (OpenCV convention:
     +X right, +Y down, +Z forward) in DriveStudio metric world coordinates (W_ds).
  3. Closed-form Umeyama Sim(3) alignment helper.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp


@dataclass
class ChaseCameraConfig:
    back_offset_m: float = 8.40
    side_offset_m: float = 0.0
    height_m: float = 4.25
    look_ahead_m: float = 16.0
    look_height_m: float = 0.65
    fov_deg: float = 68.0
    width: int = 1280
    height: int = 720
    smooth_sigma: float = 1.6

    @classmethod
    def gentle_reality_view(cls) -> "ChaseCameraConfig":
        """Tesla Reality View low-extrapolation gentle follow-cam (2.55m height, 5.40m back).

        Stays close to roof sensor height (~1.8m) to eliminate roof/zenith tearing while framing
        the sculpted 3D ego car cleanly over the under-chassis blind spot.
        """
        return cls(
            back_offset_m=5.40,
            side_offset_m=0.0,
            height_m=2.55,
            look_ahead_m=22.0,
            look_height_m=0.95,
            fov_deg=70.0,
            width=1280,
            height=720,
            smooth_sigma=1.6,
        )


def build_intrinsics(width: int, height: int, fov_deg: float = 68.0) -> np.ndarray:
    """Build pinhole camera intrinsic matrix K (3x3) from horizontal FOV."""
    fx = (width / 2.0) / np.tan(np.deg2rad(fov_deg) / 2.0)
    fy = fx
    cx = width / 2.0
    cy = height / 2.0
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def look_at_opencv(cam_pos: np.ndarray, target_pos: np.ndarray, world_up: np.ndarray) -> np.ndarray:
    """Construct 4x4 cam_to_world matrix in OpenCV camera coordinates (+X right, +Y down, +Z forward)."""
    z_axis = target_pos - cam_pos
    z_norm = np.linalg.norm(z_axis)
    if z_norm < 1e-6:
        z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        z_axis = z_axis / z_norm

    up = world_up / max(np.linalg.norm(world_up), 1e-6)
    x_axis = np.cross(z_axis, up)
    x_norm = np.linalg.norm(x_axis)
    if x_norm < 1e-6:
        x_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        x_axis = x_axis / x_norm

    # OpenCV +Y points DOWN
    y_axis = np.cross(z_axis, x_axis)
    y_axis = y_axis / max(np.linalg.norm(y_axis), 1e-6)

    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, 0] = x_axis
    c2w[:3, 1] = y_axis
    c2w[:3, 2] = z_axis
    c2w[:3, 3] = cam_pos
    return c2w


def smooth_and_upsample_ego_poses(
    ego_to_wds_10hz: np.ndarray,
    upsample_factor: int = 3,
    ego_pos_sigma_10hz: float = 1.4,
    ego_rot_sigma_10hz: float = 1.4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Eliminate 12Hz->10Hz nearest-neighbor beat stutter and upsample ego poses to smooth 30Hz.

    Args:
        ego_to_wds_10hz: [T, 4, 4] raw 10Hz ego poses.
        upsample_factor: 3 -> 30 FPS output from 10 Hz input.

    Returns:
        ego_smooth_hi: [T_hi, 4, 4] C2-smooth ego poses at (10 * upsample_factor) Hz.
        speeds_hi:     [T_hi] smooth ego speed in m/s.
    """
    T = ego_to_wds_10hz.shape[0]
    t_orig = np.arange(T, dtype=np.float64)

    # 1) Smooth positions gently at 10Hz to kill the 12Hz/10Hz 83ms-vs-167ms beat jitter
    pos = ego_to_wds_10hz[:, :3, 3].copy()
    if ego_pos_sigma_10hz > 0 and T >= 7:
        pos = gaussian_filter1d(pos, sigma=ego_pos_sigma_10hz, axis=0, mode="nearest")

    # 2) Smooth rotations in quaternion space (hemisphere-aligned) before Slerp
    rots = Rotation.from_matrix(ego_to_wds_10hz[:, :3, :3])
    quats = rots.as_quat()  # [T, 4] xyzw
    for i in range(1, T):
        if np.dot(quats[i], quats[i - 1]) < 0:
            quats[i] = -quats[i]
    if ego_rot_sigma_10hz > 0 and T >= 7:
        quats = gaussian_filter1d(quats, sigma=ego_rot_sigma_10hz, axis=0, mode="nearest")
        quats /= np.linalg.norm(quats, axis=-1, keepdims=True).clip(min=1e-8)
    rots_smooth = Rotation.from_quat(quats)

    # 3) Evaluate C2 CubicSpline + Slerp on exact uniform high-FPS timeline
    if upsample_factor <= 1:
        t_hi = t_orig
    else:
        num_hi = (T - 1) * upsample_factor + 1
        t_hi = np.linspace(0.0, float(T - 1), num_hi)

    cs_pos = CubicSpline(t_orig, pos, axis=0, bc_type="natural")
    pos_hi = cs_pos(t_hi)
    slerp = Slerp(t_orig, rots_smooth)
    rot_hi = slerp(t_hi).as_matrix()

    ego_hi = np.zeros((len(t_hi), 4, 4), dtype=np.float64)
    ego_hi[:, :3, :3] = rot_hi
    ego_hi[:, :3, 3] = pos_hi
    ego_hi[:, 3, 3] = 1.0

    # Smooth physical speed (m/s), since 1 step in t_orig = 0.1s
    dt_sec = 0.1 / max(upsample_factor, 1)
    vel_hi = np.gradient(pos_hi, dt_sec, axis=0)
    speeds_hi = np.linalg.norm(vel_hi, axis=1)
    return ego_hi, speeds_hi


def sample_uniform_fps_ego_trajectory(
    meta: np.lib.npyio.NpzFile,
    start_frame: int,
    end_frame: int,
    output_fps: float = 30.0,
    gentle_sigma_sec: float = 0.04,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Sample strictly uniform physical-time 30.000 Hz SE(3) ego trajectory from high-rate raw ego poses.

    Completely eliminates the 12Hz->10Hz fore-aft surging ('前后耸动') by interpolating
    in TRUE PHYSICAL TIME (seconds) from ~80-100 Hz nuScenes ego_pose sweeps rather than
    assuming uniform integer frame spacing.

    Returns:
        ego_full_hi:    [N_full, 4, 4] strictly uniform output_fps SE(3) ego poses over full scene
        speeds_full_hi: [N_full] exact physical speed (m/s)
        t_full_hi:      [N_full] exact physical timestamps (seconds, step = 1/output_fps)
        clip_start_idx: start index in ego_full_hi corresponding to t_master[start_frame]
        clip_end_idx:   exclusive end index in ego_full_hi corresponding to t_master[end_frame - 1]
    """
    t_master = np.asarray(
        meta["t_master_sec"] if "t_master_sec" in meta else meta["timestamps_sec"],
        dtype=np.float64,
    )
    if "ego_raw_ts_sec" in meta and "ego_raw_poses_wds" in meta:
        raw_ts = np.asarray(meta["ego_raw_ts_sec"], dtype=np.float64)
        raw_poses = np.asarray(meta["ego_raw_poses_wds"], dtype=np.float64)
    else:
        raw_ts = t_master
        raw_poses = np.asarray(meta["ego_to_wds"], dtype=np.float64)

    # Deduplicate strictly ascending timestamps
    order = np.argsort(raw_ts)
    raw_ts = raw_ts[order]
    raw_poses = raw_poses[order]
    keep = np.concatenate([[True], np.diff(raw_ts) > 1e-5])
    raw_ts = raw_ts[keep]
    raw_poses = raw_poses[keep]

    pos_raw = raw_poses[:, :3, 3].copy()
    rots_raw = Rotation.from_matrix(raw_poses[:, :3, :3])
    quats_raw = rots_raw.as_quat()
    for i in range(1, len(quats_raw)):
        if np.dot(quats_raw[i], quats_raw[i - 1]) < 0.0:
            quats_raw[i] = -quats_raw[i]
    quats_raw /= np.linalg.norm(quats_raw, axis=-1, keepdims=True).clip(min=1e-8)

    # Strictly uniform physical-time 30.000 Hz grid across the full scene
    dt_hi = 1.0 / float(output_fps)
    t0_all = float(max(raw_ts[0], t_master[0]))
    t1_all = float(min(raw_ts[-1], t_master[-1]))
    t_full_hi = np.arange(t0_all, t1_all + 1e-6, dt_hi, dtype=np.float64)
    t_query = np.clip(t_full_hi, raw_ts[0], raw_ts[-1])

    cs_pos = CubicSpline(raw_ts, pos_raw, axis=0, bc_type="natural")
    pos_hi = cs_pos(t_query)
    slerp = Slerp(raw_ts, Rotation.from_quat(quats_raw))
    quats_hi = slerp(t_query).as_quat()
    for i in range(1, len(quats_hi)):
        if np.dot(quats_hi[i], quats_hi[i - 1]) < 0.0:
            quats_hi[i] = -quats_hi[i]

    # Tiny physical-time Gaussian filter (40ms = ~1.2 frames @ 30fps) only removes high-freq IMU micro-buzz
    sigma_frames = gentle_sigma_sec * float(output_fps)
    if sigma_frames > 0.2 and len(t_full_hi) >= 7:
        pos_hi = gaussian_filter1d(pos_hi, sigma=sigma_frames, axis=0, mode="nearest")
        quats_hi = gaussian_filter1d(quats_hi, sigma=sigma_frames, axis=0, mode="nearest")
        quats_hi /= np.linalg.norm(quats_hi, axis=-1, keepdims=True).clip(min=1e-8)

    rot_hi = Rotation.from_quat(quats_hi).as_matrix()
    ego_full_hi = np.zeros((len(t_full_hi), 4, 4), dtype=np.float64)
    ego_full_hi[:, :3, :3] = rot_hi
    ego_full_hi[:, :3, 3] = pos_hi
    ego_full_hi[:, 3, 3] = 1.0

    vel_hi = np.gradient(pos_hi, dt_hi, axis=0)
    speeds_full_hi = np.linalg.norm(vel_hi, axis=1)

    t_clip_start = float(t_master[max(0, min(start_frame, len(t_master) - 1))])
    t_clip_end = float(t_master[max(0, min(end_frame - 1, len(t_master) - 1))])
    clip_start_idx = int(np.searchsorted(t_full_hi, t_clip_start))
    clip_end_idx = int(np.searchsorted(t_full_hi, t_clip_end, side="right"))
    clip_start_idx = max(0, min(clip_start_idx, len(t_full_hi) - 2))
    clip_end_idx = max(clip_start_idx + 2, min(clip_end_idx, len(t_full_hi)))
    return ego_full_hi, speeds_full_hi, t_full_hi, clip_start_idx, clip_end_idx


def generate_chase_camera_trajectory(
    ego_to_wds: np.ndarray,
    cfg: ChaseCameraConfig,
    fps_scale: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate smooth drone chase camera poses aligned with ego_to_wds.

    Args:
        ego_to_wds: [T, 4, 4] ego-to-world matrices (ego frame: +X fwd, +Y left, +Z up).
        cfg: Chase camera parameters.
        fps_scale: Multiply smooth_sigma by fps_scale (e.g. 3.0 for 30 FPS).

    Returns:
        cam_to_wds: [T, 4, 4] OpenCV camera-to-world matrices.
        wds_to_cam: [T, 4, 4] OpenCV world-to-camera view matrices.
        K: [3, 3] camera intrinsic matrix.
    """
    num_frames = ego_to_wds.shape[0]
    p_cam_ego = np.array([-cfg.back_offset_m, cfg.side_offset_m, cfg.height_m, 1.0], dtype=np.float64)
    p_look_ego = np.array([cfg.look_ahead_m, 0.0, cfg.look_height_m, 1.0], dtype=np.float64)

    cam_positions = np.einsum("tij,j->ti", ego_to_wds, p_cam_ego)[:, :3]
    look_targets = np.einsum("tij,j->ti", ego_to_wds, p_look_ego)[:, :3]
    up_vectors = ego_to_wds[:, :3, 2].copy()  # ego +Z is up

    eff_sigma = cfg.smooth_sigma * fps_scale
    if eff_sigma > 0.0 and num_frames >= 5:
        cam_positions = gaussian_filter1d(cam_positions, sigma=eff_sigma, axis=0, mode="nearest")
        look_targets = gaussian_filter1d(look_targets, sigma=eff_sigma, axis=0, mode="nearest")
        up_vectors = gaussian_filter1d(up_vectors, sigma=eff_sigma, axis=0, mode="nearest")

    cam_to_wds = np.zeros((num_frames, 4, 4), dtype=np.float64)
    wds_to_cam = np.zeros((num_frames, 4, 4), dtype=np.float64)
    for t in range(num_frames):
        c2w = look_at_opencv(cam_positions[t], look_targets[t], up_vectors[t])
        cam_to_wds[t] = c2w
        wds_to_cam[t] = np.linalg.inv(c2w)

    K = build_intrinsics(cfg.width, cfg.height, cfg.fov_deg)
    return cam_to_wds, wds_to_cam, K


def umeyama_sim3(src: np.ndarray, dst: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """Closed-form Umeyama Sim(3) alignment: dst ~= scale * (R @ src) + t."""
    assert src.shape == dst.shape and src.shape[1] == 3
    n = src.shape[0]
    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst

    var_src = float(np.sum(src_c ** 2) / n)
    if var_src < 1e-8:
        return 1.0, np.eye(3, dtype=np.float64), mu_dst - mu_src

    cov = (dst_c.T @ src_c) / n
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    scale = float(np.trace(np.diag(D) @ S) / var_src)
    t = mu_dst - scale * (R @ mu_src)
    return scale, R, t
