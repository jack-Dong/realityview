"""Offline Full-Sequence 4DGS Benchmark (Official DriveStudio / OmniRe) on PandaSet + nuScenes.

Controlled apples-to-apples benchmark against Causal Online 4DGS v15:
  1. PandaSet scene 001 (1920x1080 6V + 64-beam Pandar64 + solid-state PandarGT LiDAR, Waymo-grade!)
  2. nuScenes v1.0-mini scenes 000, 001, 005 (exact same 3 demos as v15!)

For every scene, trains Official DriveStudio / OmniRe Offline Full-Sequence 4DGS
(SH=3, absgrad=True, reset_alpha_interval=3000, sharp_shape_reg, Background + RigidNodes +
DeformableNodes + EnvLight(1024) + Affine + CamPose, full native resolution, ZERO heavy 2D TAA!)
and renders 3 viewpoints at 720p:
  - front_cam.mp4      : Original front camera viewpoint (what OmniRe / Waymo papers showcase!)
  - gentle_chase.mp4   : Moderate novel follow-cam (back=5.0m, height=2.5m)
  - elevated_chase.mp4 : Exact v15 drone chase cam (back=8.40m, height=4.25m, 30fps)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from tqdm import tqdm

from src.compat.torch_shims import install_shims_if_missing
from src.data.prepare_nuscenes import (
    download_nuscenes_mini,
    export_realityview_metadata,
    extract_segformer_masks,
    run_drivestudio_preprocess,
)
from src.render.chase_camera import (
    ChaseCameraConfig,
    generate_chase_camera_trajectory,
    sample_uniform_fps_ego_trajectory,
)
from src.render.temporal_difix import warp_prev_frame_3d

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def build_chase_from_front_c2ws(
    front_c2ws: np.ndarray,
    back_m: float = 8.40,
    extra_height_m: float = 2.65,
    look_ahead_m: float = 16.0,
    look_down_m: float = 0.85,
    width: int = 1280,
    height: int = 720,
    fov_x_deg: float = 76.0,
    fps_scale: float = 3.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate smooth OpenCV-convention chase camera poses directly from front-camera c2ws.

    Works identically across ANY DriveStudio dataset (PandaSet, Waymo, nuScenes) because
    `camera_data[0].cam_to_worlds` is already in OpenCV world coordinates (+X right, +Y down, +Z fwd).
    """
    n = front_c2ws.shape[0]
    raw_pos = front_c2ws[:, :3, 3].astype(np.float64)
    raw_fwd = front_c2ws[:, :3, 2].astype(np.float64)
    # Global "down" axis in OpenCV world space is approximately +Y (average of cam down vectors)
    world_down = np.mean(front_c2ws[:, :3, 1], axis=0)
    world_down = world_down / max(np.linalg.norm(world_down), 1e-6)
    world_up = -world_down

    # Project forward vector horizontally onto road plane
    fwd_h = raw_fwd - np.sum(raw_fwd * world_up[None, :], axis=-1, keepdims=True) * world_up[None, :]
    fwd_h /= np.maximum(np.linalg.norm(fwd_h, axis=-1, keepdims=True), 1e-6)

    sig_p = 2.2 * fps_scale
    sig_f = 3.0 * fps_scale
    if n > 5:
        pos_s = gaussian_filter1d(raw_pos, sigma=sig_p, axis=0, mode="nearest")
        fwd_s = gaussian_filter1d(fwd_h, sigma=sig_f, axis=0, mode="nearest")
        fwd_s /= np.maximum(np.linalg.norm(fwd_s, axis=-1, keepdims=True), 1e-6)
    else:
        pos_s, fwd_s = raw_pos, fwd_h

    c2ws = np.zeros((n, 4, 4), dtype=np.float64)
    w2cs = np.zeros((n, 4, 4), dtype=np.float64)
    for t in range(n):
        p_cam = pos_s[t] - back_m * fwd_s[t] + extra_height_m * world_up
        p_tgt = pos_s[t] + look_ahead_m * fwd_s[t] - look_down_m * world_up
        z_ax = p_tgt - p_cam
        z_ax /= max(np.linalg.norm(z_ax), 1e-6)
        x_ax = np.cross(world_down, z_ax)
        if np.linalg.norm(x_ax) < 1e-5:
            x_ax = front_c2ws[t, :3, 0]
        x_ax /= max(np.linalg.norm(x_ax), 1e-6)
        y_ax = np.cross(z_ax, x_ax)
        y_ax /= max(np.linalg.norm(y_ax), 1e-6)
        # Ensure +Y points downward (consistent with world_down)
        if np.dot(y_ax, world_down) < 0:
            x_ax = -x_ax
            y_ax = -y_ax

        c2w = np.eye(4, dtype=np.float64)
        c2w[:3, 0] = x_ax
        c2w[:3, 1] = y_ax
        c2w[:3, 2] = z_ax
        c2w[:3, 3] = p_cam
        c2ws[t] = c2w
        w2cs[t] = np.linalg.inv(c2w)

    fx = 0.5 * width / np.tan(np.deg2rad(fov_x_deg * 0.5))
    K = np.array([[fx, 0.0, width * 0.5], [0.0, fx, height * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    return c2ws, w2cs, K


def upsample_c2ws_se3(c2ws: np.ndarray, factor: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    """Smoothly upsample [N, 4, 4] camera poses by `factor` via CubicSpline + Slerp.

    Returns (c2ws_hi [M, 4, 4], normed_times_hi [M] in [0, 1]).
    """
    n = c2ws.shape[0]
    if factor <= 1 or n < 3:
        return c2ws.copy(), np.linspace(0.0, 1.0, n, dtype=np.float64)
    ts = np.arange(n, dtype=np.float64)
    n_hi = (n - 1) * factor + 1
    ts_hi = np.linspace(0.0, float(n - 1), n_hi)
    cs_t = CubicSpline(ts, c2ws[:, :3, 3], axis=0, bc_type="natural")
    rots = Rotation.from_matrix(c2ws[:, :3, :3])
    slerp = Slerp(ts, rots)
    out = np.zeros((n_hi, 4, 4), dtype=np.float64)
    out[:, :3, :3] = slerp(ts_hi).as_matrix()
    out[:, :3, 3] = cs_t(ts_hi)
    out[:, 3, 3] = 1.0
    return out, ts_hi / float(n - 1)


def render_custom_trajectory(
    trainer,
    c2ws: np.ndarray,
    K: np.ndarray,
    normed_times: np.ndarray,
    width: int,
    height: int,
    device: torch.device,
    num_ts: int,
    num_cams: int = 6,
    desc: str = "Render",
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """Render arbitrary SE(3) camera trajectory through DriveStudio MultiTrainer."""
    from datasets.base.pixel_source import get_rays

    K_t = torch.from_numpy(K).float().to(device)
    x, y = torch.meshgrid(torch.arange(width, device=device), torch.arange(height, device=device), indexing="xy")
    pixel_coords = torch.stack([y.float() / height, x.float() / width], dim=-1)
    xf, yf = x.flatten(), y.flatten()

    rgbs, depths, alphas = [], [], []
    trainer.set_eval()
    with torch.no_grad():
        for i in tqdm(range(c2ws.shape[0]), desc=desc):
            c2w = torch.from_numpy(c2ws[i]).float().to(device)
            origins, viewdirs, direction_norm = get_rays(xf, yf, c2w, K_t)
            nt = float(np.clip(normed_times[i], 0.0, 1.0))
            t_near = int(np.clip(round(nt * max(num_ts - 1, 1)), 0, max(num_ts - 1, 0)))
            front_img_idx = t_near * num_cams  # consistent CAM_FRONT Affine exposure, zero cross-cam flicker
            cam_infos = {
                "camera_to_world": c2w,
                "intrinsics": K_t,
                "height": torch.tensor([height], dtype=torch.long, device=device),
                "width": torch.tensor([width], dtype=torch.long, device=device),
            }
            image_infos = {
                "origins": origins.reshape(height, width, 3),
                "viewdirs": viewdirs.reshape(height, width, 3),
                "direction_norm": direction_norm.reshape(height, width, 1),
                "img_idx": torch.full((height, width), front_img_idx, dtype=torch.long, device=device),
                "frame_idx": torch.full((height, width), t_near, dtype=torch.long, device=device),
                "normed_time": torch.full((height, width), nt, dtype=torch.float32, device=device),
                "pixel_coords": pixel_coords,
            }
            out = trainer(image_infos=image_infos, camera_infos=cam_infos, novel_view=True)
            rgb_u8 = (out["rgb"].clamp(0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)
            alp = out["opacity"].squeeze(-1).cpu().numpy().astype(np.float32)
            dep = out["depth"].squeeze(-1).cpu().numpy().astype(np.float32)
            dep = np.where(alp > 0.25, dep, 200.0).astype(np.float32)
            rgbs.append(rgb_u8)
            depths.append(dep)
            alphas.append(alp)
    return rgbs, depths, alphas


def prepare_pandaset_scene(work_dir: Path, drivestudio_root: Path, scene_id: int = 1) -> Path:
    """Download & preprocess 1 PandaSet scene (1080p 6V + 64-beam LiDAR) via HTTP Range from georghess/pandaset."""
    from concurrent.futures import ThreadPoolExecutor

    sid = f"{scene_id:03d}"
    ps_base = work_dir / "data" / "pandaset"
    raw_dir = ps_base / "raw"
    proc_dir = ps_base / "processed"
    proc_scene = proc_dir / sid

    if (
        (proc_scene / "images").exists()
        and (proc_scene / "sky_masks").exists()
        and (proc_scene / "lidar").exists()
        and (proc_scene / "instances" / "instances_info.json").exists()
    ):
        logger.info("PandaSet scene %s already prepared at %s", sid, proc_scene)
        return proc_dir

    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    # Extract ONLY scene `sid` (~400 MB) via multi-threaded HTTP Range (remotezip) from georghess/pandaset
    if not (raw_dir / sid / "camera").exists():
        logger.info("Extracting ONLY PandaSet scene %s via 8-thread HTTP Range (remotezip)...", sid)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "remotezip"], check=True)
        from remotezip import RemoteZip
        url_full = "https://huggingface.co/datasets/georghess/pandaset/resolve/main/pandaset.zip"
        with RemoteZip(url_full) as rz:
            names = [
                n for n in rz.namelist()
                if (n.startswith(f"{sid}/") or n.startswith(f"pandaset/{sid}/")) and not n.endswith("/")
            ]
            if not names:
                sample_top = sorted({n.split("/")[0] for n in rz.namelist()[:200]})
                raise RuntimeError(f"PandaSet scene {sid} not found in archive! Top dirs sample: {sample_top}")
        logger.info("Found %d files for PandaSet %s in remote archive; downloading with 8 threads...", len(names), sid)

        n_workers = 8
        shards = [names[i::n_workers] for i in range(n_workers) if names[i::n_workers]]

        def _extract_shard(shard_names: List[str]) -> int:
            cnt = 0
            with RemoteZip(url_full) as rz_w:
                for name in shard_names:
                    rel = name[len("pandaset/"):] if name.startswith("pandaset/") else name
                    dst = raw_dir / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    if dst.exists() and dst.stat().st_size > 0:
                        cnt += 1
                        continue
                    with rz_w.open(name) as src_f, open(dst, "wb") as dst_f:
                        shutil.copyfileobj(src_f, dst_f)
                    cnt += 1
            return cnt

        t_dl = time.time()
        with ThreadPoolExecutor(max_workers=len(shards)) as ex:
            total_ok = sum(ex.map(_extract_shard, shards))
        logger.info("Extracted %d/%d files for PandaSet %s in %.1fs", total_ok, len(names), sid, time.time() - t_dl)

    # Preprocess raw -> DriveStudio processed (images, lidar, calib, pose, dynamic_masks, instances)
    if not (proc_scene / "instances" / "instances_info.json").exists():
        ps_dk = work_dir / "third_party" / "pandaset-devkit"
        if not ps_dk.exists():
            subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ziyc/pandaset-devkit.git", str(ps_dk)], check=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transforms3d", "pandas", "pyarrow"], check=True)

        # Invoke PandaSetProcessor via `python -c` with pandaset-devkit/python FIRST on PYTHONPATH:
        # 1) Avoids `drivestudio/datasets/pandaset/` namespace directory shadowing `pandaset`
        # 2) Patches `_load_data_structure` to accept BOTH `.pkl.gz` (HuggingFace georghess/pandaset) and `.pkl`
        # 3) Shims `np.math = math` (removed in NumPy 2.x) and legacy Pandas 1.x Int64Index pickles
        # 4) Runs `p.convert_one(sid)` directly in-process (1 scene -> clean patch & full traceback)
        env = os.environ.copy()
        ps_py = str(ps_dk / "python")
        env["PYTHONPATH"] = f"{ps_py}:{drivestudio_root}"
        code = f"""
import glob, math, sys, types
import numpy as np
import pandas as pd

if not hasattr(np, "math"):
    np.math = math
if "pandas.core.indexes.numeric" not in sys.modules:
    m = types.ModuleType("pandas.core.indexes.numeric")
    m.Int64Index = pd.Index
    m.UInt64Index = pd.Index
    m.Float64Index = pd.Index
    m.NumericIndex = pd.Index
    sys.modules["pandas.core.indexes.numeric"] = m

import pandaset
from pandaset import DataSet, geometry
from pandaset.sensors import Sensor
from pandaset.annotations import Annotation

def _flex_load_data_structure(self):
    ext = self._data_file_extension
    files = sorted(glob.glob(f"{{self._directory}}/*.{{ext}}"))
    if not files and ext == "pkl":
        files = sorted(glob.glob(f"{{self._directory}}/*.pkl.gz"))
    elif not files and ext == "pkl.gz":
        files = sorted(glob.glob(f"{{self._directory}}/*.pkl"))
    self._data_structure = files

Sensor._load_data_structure = _flex_load_data_structure
Annotation._load_data_structure = _flex_load_data_structure

print("PANDASET_PKG_OK:", pandaset.__file__, flush=True)
from datasets.pandaset.pandaset_preprocess import PandaSetProcessor
p = PandaSetProcessor(
    load_dir={str(raw_dir)!r},
    save_dir={str(proc_dir)!r},
    process_keys=["images", "lidar", "calib", "pose", "dynamic_masks", "objects"],
    process_id_list=[{sid!r}],
    workers=1,
)
p.convert_one({sid!r})
print("PANDASET_PREPROCESS_OK:", {sid!r}, flush=True)
"""
        logger.info("Running DriveStudio PandaSetProcessor for scene %s...", sid)
        subprocess.run([sys.executable, "-c", code], check=True, env=env, cwd=str(drivestudio_root))

    # Extract sky_masks & fine_dynamic_masks via SegFormer-B5 if missing
    if not (proc_scene / "sky_masks").exists() or not any((proc_scene / "sky_masks").glob("*.png")):
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 16.0
        seg_bs = 12 if vram_gb >= 75.0 else 6
        extract_segformer_masks(proc_dir, [scene_id], batch_size=seg_bs, device="cuda")

    return proc_dir


def compute_chase_metrics(
    rgbs: List[np.ndarray],
    depths: List[np.ndarray],
    alphas: List[np.ndarray],
    c2ws: np.ndarray,
    w2cs: np.ndarray,
    K: np.ndarray,
) -> Dict[str, float]:
    H, W = depths[0].shape
    ground_alphas, hole_fracs = [], []
    for alp in alphas:
        ground_alphas.append(float(alp[int(0.45 * H):, :].mean()))
        has_opaque_above = np.maximum.accumulate(alp > 0.70, axis=0)
        below_horizon = np.zeros((H, W), dtype=bool)
        below_horizon[int(0.47 * H):, :] = True
        non_sky = has_opaque_above | below_horizon
        hw = np.clip((0.72 - alp) / 0.47, 0.0, 1.0) * non_sky.astype(np.float32)
        hw = cv2.GaussianBlur(hw, (7, 7), 1.8)
        hole_fracs.append(float((hw > 0.15).mean()))

    warp_errs = []
    for i in range(1, len(rgbs)):
        pf = rgbs[i - 1].astype(np.float32) / 255.0
        cf = rgbs[i].astype(np.float32) / 255.0
        wp, gm = warp_prev_frame_3d(pf, depths[i - 1], depths[i], c2ws[i], w2cs[i - 1], K)
        valid = gm > 0.5
        if valid.sum() > 200:
            warp_errs.append(float(np.abs(cf - wp)[valid].mean()))

    return {
        "chase_ground_alpha": round(float(np.mean(ground_alphas)), 4),
        "mean_masked_hole_pct": round(float(np.mean(hole_fracs)) * 100.0, 2),
        "temporal_warp_l1_raw": round(float(np.mean(warp_errs)), 5) if warp_errs else -1.0,
    }


def save_video_and_keyframes(
    frames: List[np.ndarray],
    out_mp4: Path,
    kf_dir: Path,
    kf_prefix: str,
    fps: int = 30,
) -> None:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    kf_dir.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(str(out_mp4), frames, fps=fps, codec="libx264", quality=8)
    n = len(frames)
    for frac, tag in [(0.18, "early"), (0.50, "mid"), (0.85, "late")]:
        idx = min(n - 1, int(n * frac))
        Image.fromarray(frames[idx]).save(kf_dir / f"{kf_prefix}_{tag}.jpg", quality=93)


def run_offline_omnire_scene(
    dataset_name: str,
    scene_idx: int,
    processed_dir: Path,
    drivestudio_root: Path,
    base_cfg_file: Path,
    output_dir: Path,
    num_iters: int = 20000,
    downscale: int = 1,
    start_timestep: int = 0,
    end_timestep: int = -1,
    eval_start_offset: int = 0,
) -> Dict:
    """Train full-sequence Offline OmniRe 4DGS and render Front + Gentle Chase + Elevated Chase."""
    install_shims_if_missing()
    if str(drivestudio_root) not in sys.path:
        sys.path.insert(0, str(drivestudio_root))

    from datasets.driving_dataset import DrivingDataset
    from utils.misc import import_str
    from datasets.base.scene_dataset import ModelType

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_p = output_dir / "metrics.json"
    if metrics_p.exists() and (output_dir / "elevated_chase.mp4").exists() and (output_dir / "front_cam.mp4").exists():
        logger.info("Scene %s/%03d already complete at %s -> reusing cached outputs!", dataset_name, scene_idx, output_dir)
        return json.loads(metrics_p.read_text())

    kf_dir = output_dir / "keyframes"
    kf_dir.mkdir(exist_ok=True)

    # Load DriveStudio dataset config + OmniRe config
    cfg = OmegaConf.load(str(base_cfg_file))
    ds_yaml = drivestudio_root / "configs" / "datasets" / dataset_name / "6cams.yaml"
    ds_cfg = OmegaConf.load(str(ds_yaml))
    cfg.pop("dataset", None)
    cfg = OmegaConf.merge(cfg, ds_cfg)

    cfg.data.data_root = str(processed_dir)
    cfg.data.scene_idx = scene_idx
    cfg.data.start_timestep = start_timestep
    cfg.data.end_timestep = end_timestep
    cfg.data.pixel_source.load_smpl = False
    cfg.data.pixel_source.downscale_when_loading = [downscale] * 6
    cfg.trainer.optim.num_iters = num_iters
    cfg.trainer.render.antialiased = True
    cfg.trainer.gaussian_ctrl_general_cfg.stop_split_at = int(num_iters * 0.65)
    cfg.model.RigidNodes.ctrl.stop_split_at = int(num_iters * 0.70)
    cfg.model.DeformableNodes.ctrl.stop_split_at = int(num_iters * 0.70)
    cfg.model.Background.init.from_lidar.num_samples = (
        800_000 if downscale == 1 else (350_000 if dataset_name == "nuscenes" else 500_000)
    )
    cfg.log_dir = str(output_dir / "train_logs")
    os.makedirs(cfg.log_dir, exist_ok=True)

    # Remap SMPLNodes -> DeformableNodes cleanly when SMPL is disabled
    if dataset_name == "nuscenes":
        from datasets.nuscenes import nuscenes_sourceloader as loader_mod
    else:
        from datasets.pandaset import pandaset_sourceloader as loader_mod
    for ped_cls in list(loader_mod.SMPLNODE_CLASSES):
        loader_mod.OBJECT_CLASS_NODE_MAPPING[ped_cls] = ModelType.DeformableNodes

    logger.info(
        "=== Offline OmniRe [%s/%03d] | iters=%d, downscale=%d, t=[%d..%d] ===",
        dataset_name, scene_idx, num_iters, downscale, start_timestep, end_timestep,
    )
    dataset = DrivingDataset(data_cfg=cfg.data)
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

    ckpt_p = output_dir / "checkpoint_final.pth"
    t0 = time.time()
    if ckpt_p.exists():
        logger.info("Resuming %s", ckpt_p)
        trainer.resume_from_checkpoint(ckpt_path=str(ckpt_p), load_only_model=True)
        train_sec = 0.0
    else:
        trainer.init_gaussians_from_dataset(dataset=dataset)
        trainer.initialize_optimizer()
        pbar = tqdm(range(1, num_iters + 1), desc=f"OmniRe-{dataset_name}[{scene_idx:03d}]", mininterval=5.0)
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
            if step % 2000 == 0 or step == 1:
                tot_l = sum(loss_dict.values()).item()
                logger.info("OmniRe-%s[%03d] step %d/%d | loss=%.4f", dataset_name, scene_idx, step, num_iters, tot_l)
        train_sec = time.time() - t0
        trainer.save_checkpoint(log_dir=str(output_dir), save_only_model=True, is_final=True)

    # 1) Evaluate & Render Original CAM_FRONT (what OmniRe / Waymo papers showcase!)
    trainer.set_eval()
    front_psnrs, front_ssims = [], []
    front_frames_720p: List[np.ndarray] = []
    gt_front_720p: List[np.ndarray] = []
    eval_t0 = min(eval_start_offset, max(0, num_ts - 10))
    with torch.no_grad():
        for t in tqdm(range(eval_t0, num_ts), desc=f"EvalFront-{dataset_name}[{scene_idx:03d}]"):
            img_idx = t * 6 + 0
            image_infos, cam_infos = dataset.full_image_set.get_image(img_idx, camera_downscale=1)
            for k, v in image_infos.items():
                if isinstance(v, torch.Tensor):
                    image_infos[k] = v.to(device, non_blocking=True)
            for k, v in cam_infos.items():
                if isinstance(v, torch.Tensor):
                    cam_infos[k] = v.to(device, non_blocking=True)
            out = trainer(image_infos, cam_infos)
            pred = out["rgb"].clamp(0, 1).cpu().numpy()
            gt = image_infos["pixels"].clamp(0, 1).cpu().numpy()
            front_psnrs.append(float(peak_signal_noise_ratio(gt, pred, data_range=1.0)))
            front_ssims.append(float(structural_similarity(gt, pred, channel_axis=2, data_range=1.0)))
            p_u8 = cv2.resize((pred * 255.0).astype(np.uint8), (1280, 720), interpolation=cv2.INTER_AREA)
            g_u8 = cv2.resize((gt * 255.0).astype(np.uint8), (1280, 720), interpolation=cv2.INTER_AREA)
            front_frames_720p.append(p_u8)
            gt_front_720p.append(g_u8)

    # Save Front Cam GT | Pred side-by-side + standalone Front Cam
    save_video_and_keyframes(front_frames_720p, output_dir / "front_cam.mp4", kf_dir, "front_cam", fps=10)
    sbs_front = [np.concatenate([g, p], axis=1) for g, p in zip(gt_front_720p, front_frames_720p)]
    save_video_and_keyframes(sbs_front, output_dir / "front_gt_vs_pred.mp4", kf_dir, "front_gt_vs_pred", fps=10)

    # 2) Build Gentle Chase (5.0m back / 2.5m high) AND Exact v15 Elevated Chase (8.40m back / 4.25m high) @ 30fps!
    chase_cfg = ChaseCameraConfig()
    if dataset_name == "nuscenes":
        scene_dir = processed_dir / f"{scene_idx:03d}"
        meta = np.load(scene_dir / "realityview_meta.npz")
        ev_start = start_timestep + eval_t0
        ev_end = start_timestep + num_ts
        ego_hi, _, t_full_hi, c0, c1 = sample_uniform_fps_ego_trajectory(meta, ev_start, ev_end, 30.0)
        elev_c2w, elev_w2c, K_ch = generate_chase_camera_trajectory(ego_hi[c0:c1], chase_cfg, fps_scale=3.0)
        gentle_cfg = ChaseCameraConfig(back_offset_m=5.0, height_m=2.55, look_ahead_m=18.0, look_height_m=0.85)
        gent_c2w, gent_w2c, K_ge = generate_chase_camera_trajectory(ego_hi[c0:c1], gentle_cfg, fps_scale=3.0)
        t_master = np.asarray(meta["t_master_sec"] if "t_master_sec" in meta else meta["timestamps_sec"], dtype=np.float64)
        t0_all, t1_all = float(t_master[start_timestep]), float(t_master[ev_end - 1])
        nt_hi = np.clip((t_full_hi[c0:c1] - t0_all) / max(t1_all - t0_all, 1e-5), 0.0, 1.0)
    else:
        # Derive smoothly from DriveStudio's own normalized front_camera c2ws!
        cam0_c2w_all = dataset.pixel_source.camera_data[0].cam_to_worlds.cpu().numpy()
        cam0_eval = cam0_c2w_all[eval_t0:num_ts]
        cam0_hi, nt_sub = upsample_c2ws_se3(cam0_eval, factor=3)
        nt_hi = (eval_t0 + nt_sub * (num_ts - 1 - eval_t0)) / max(float(num_ts - 1), 1.0)
        gent_c2w, gent_w2c, K_ge = build_chase_from_front_c2ws(
            cam0_hi, back_m=5.0, extra_height_m=1.0, look_ahead_m=18.0, look_down_m=0.65, width=1280, height=720, fps_scale=3.0
        )
        elev_c2w, elev_w2c, K_ch = build_chase_from_front_c2ws(
            cam0_hi, back_m=8.40, extra_height_m=2.65, look_ahead_m=16.0, look_down_m=0.95, width=1280, height=720, fps_scale=3.0
        )

    gent_rgbs, gent_deps, gent_alps = render_custom_trajectory(
        trainer, gent_c2w, K_ge, nt_hi, 1280, 720, device, num_ts=num_ts, desc=f"GentleChase-{dataset_name}[{scene_idx:03d}]"
    )
    save_video_and_keyframes(gent_rgbs, output_dir / "gentle_chase.mp4", kf_dir, "gentle_chase", fps=30)

    orig_near = getattr(getattr(trainer, "render_cfg", None), "near_plane", None)
    if orig_near is not None:
        trainer.render_cfg.near_plane = 2.6
    elev_rgbs, elev_deps, elev_alps = render_custom_trajectory(
        trainer, elev_c2w, K_ch, nt_hi, 1280, 720, device, num_ts=num_ts, desc=f"ElevatedChase-{dataset_name}[{scene_idx:03d}]"
    )
    if orig_near is not None:
        trainer.render_cfg.near_plane = orig_near
    save_video_and_keyframes(elev_rgbs, output_dir / "elevated_chase.mp4", kf_dir, "elevated_chase", fps=30)

    elev_m = compute_chase_metrics(elev_rgbs, elev_deps, elev_alps, elev_c2w, elev_w2c, K_ch)
    gent_m = compute_chase_metrics(gent_rgbs, gent_deps, gent_alps, gent_c2w, gent_w2c, K_ge)

    metrics = {
        "method": f"Official DriveStudio / OmniRe Offline 4DGS (SH=3, AbsGS, OpacityReset, downscale={downscale}, {num_iters} iters, ZERO TAA)",
        "dataset": dataset_name,
        "scene": f"{scene_idx:03d}",
        "num_train_frames": num_ts,
        "num_eval_10hz_frames": num_ts - eval_t0,
        "num_render_30fps_frames": len(elev_rgbs),
        "num_iters": num_iters,
        "downscale": downscale,
        "train_time_sec": round(train_sec, 1),
        "front_psnr": round(float(np.mean(front_psnrs)), 3),
        "front_ssim": round(float(np.mean(front_ssims)), 4),
        "elevated_chase": elev_m,
        "gentle_chase": gent_m,
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    logger.info("FINISHED Offline OmniRe %s/%03d: %s", dataset_name, scene_idx, json.dumps(metrics))

    del trainer, dataset
    torch.cuda.empty_cache()
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_dir", type=Path, default=Path("/content/realityview"))
    ap.add_argument("--pandaset_scenes", type=int, nargs="+", default=[1, 2, 11])
    ap.add_argument("--nuscenes_scenes", type=int, nargs="+", default=[0, 1, 5])
    ap.add_argument("--num_iters", type=int, default=20000)
    ap.add_argument("--downscale", type=int, default=1)
    ap.add_argument("--skip_pandaset", action="store_true")
    ap.add_argument("--skip_nuscenes", action="store_true")
    args = ap.parse_args()

    w = args.work_dir
    ds_root = w / "third_party" / "drivestudio"
    base_cfg = w / "configs" / "omnire_nuscenes_6v.yaml"
    out_root = w / "outputs" / "offline_omnire_bench"
    out_root.mkdir(parents=True, exist_ok=True)
    all_metrics = []

    if not args.skip_pandaset:
        for ps_id in args.pandaset_scenes:
            ps_proc = prepare_pandaset_scene(w, ds_root, scene_id=ps_id)
            m_ps = run_offline_omnire_scene(
                dataset_name="pandaset",
                scene_idx=ps_id,
                processed_dir=ps_proc,
                drivestudio_root=ds_root,
                base_cfg_file=base_cfg,
                output_dir=out_root / f"pandaset_{ps_id:03d}",
                num_iters=args.num_iters,
                downscale=args.downscale,
                start_timestep=0,
                end_timestep=-1,
                eval_start_offset=0,
            )
            all_metrics.append(m_ps)

    if not args.skip_nuscenes:
        raw_dir = w / "data" / "nuscenes" / "raw"
        proc_base = w / "data" / "nuscenes"
        proc_mini = proc_base / "processed_10Hz" / "mini"
        if not all((proc_mini / f"{s:03d}" / "realityview_meta.npz").exists() for s in args.nuscenes_scenes):
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 16.0
            seg_bs = 16 if vram_gb >= 75.0 else (8 if vram_gb >= 35.0 else 4)
            download_nuscenes_mini(raw_dir)
            run_drivestudio_preprocess(
                drivestudio_root=ds_root,
                raw_dir=raw_dir,
                processed_base=proc_base,
                scene_indices=args.nuscenes_scenes,
                interpolate_n=4,
                workers=min(12, max(4, (os.cpu_count() or 4))),
            )
            extract_segformer_masks(proc_mini, args.nuscenes_scenes, batch_size=seg_bs, device="cuda")
            export_realityview_metadata(raw_dir, proc_mini, args.nuscenes_scenes, interpolate_n=4)

        for s in args.nuscenes_scenes:
            m_ns = run_offline_omnire_scene(
                dataset_name="nuscenes",
                scene_idx=s,
                processed_dir=proc_mini,
                drivestudio_root=ds_root,
                base_cfg_file=base_cfg,
                output_dir=out_root / f"nuscenes_{s:03d}",
                num_iters=args.num_iters,
                downscale=args.downscale,
                start_timestep=0,
                end_timestep=105,
                eval_start_offset=25,
            )
            all_metrics.append(m_ns)

    (out_root / "offline_omnire_bench_metrics.json").write_text(json.dumps(all_metrics, indent=2))
    logger.info("OFFLINE OMNIRE BENCHMARK COMPLETE! -> %s", out_root / "offline_omnire_bench_metrics.json")


if __name__ == "__main__":
    main()
