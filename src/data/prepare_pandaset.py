"""PandaSet (1080p 6V + 64-beam/solid-state LiDAR + 10Hz 3D boxes) download, preprocess & RealityView metadata export.

Produces the unified DriveStudio / RealityView directory layout:
    data/pandaset/processed/{scene_idx:03d}/
        images/              {t:03d}_{cam_id}.jpg   (1920x1080, 6 cameras: 0..5)
        extrinsics/          {t:03d}_{cam_id}.txt   (cam_to_global 4x4, OpenCV convention)
        intrinsics/          {cam_id}.txt
        lidar/               {t:03d}.bin            (5-col float32 in lidar/ego_pose frame)
        ego_pose/            {t:03d}.txt            (lidar_to_global 4x4)
        sky_masks/           {t:03d}_{cam_id}.png   (255 = sky)
        dynamic_masks/       {all,human,vehicle}/{t:03d}_{cam_id}.png
        fine_dynamic_masks/  {all,human,vehicle}/{t:03d}_{cam_id}.png
        instances/           instances_info.json, frame_instances.json
        realityview_meta.npz dataset="pandaset", scene_name="PandaSet 001",
                             ego_to_wds [T,4,4] (+X fwd, +Y left, +Z up, Z=0 road, X=0 rear axle),
                             cam_to_wds [T,6,4,4], lidar_to_wds [T,4,4], cam0_start [4,4],
                             t_master_sec [T], t_cam_sec [T,6], ego_raw_ts_sec [T],
                             ego_raw_poses_wds [T,4,4], speeds_mps [T], orig_w, orig_h, lidar_height_m
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Sequence

import cv2
import numpy as np
import torch

from src.data.prepare_nuscenes import extract_segformer_masks

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

PANDASET_CAM_LIST = [
    "front_camera",        # 0
    "front_left_camera",   # 1
    "front_right_camera",  # 2
    "left_camera",         # 3
    "right_camera",        # 4
    "back_camera",         # 5
]


def prepare_pandaset_scene(work_dir: Path, drivestudio_root: Path, scene_id: int = 1) -> Path:
    """Download & preprocess 1 PandaSet scene (1080p 6V + 64-beam LiDAR) via HTTP Range from georghess/pandaset."""
    sid = f"{scene_id:03d}"
    ps_base = work_dir / "data" / "pandaset"
    raw_dir = ps_base / "raw"
    proc_dir = ps_base / "processed"
    proc_scene = proc_dir / sid

    if (
        (proc_scene / "images").exists()
        and (proc_scene / "sky_masks").exists()
        and any((proc_scene / "sky_masks").glob("*.png"))
        and (proc_scene / "fine_dynamic_masks" / "all").exists()
        and any((proc_scene / "fine_dynamic_masks" / "all").glob("*.png"))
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
    if (
        not (proc_scene / "sky_masks").exists()
        or not any((proc_scene / "sky_masks").glob("*.png"))
        or not (proc_scene / "fine_dynamic_masks" / "all").exists()
        or not any((proc_scene / "fine_dynamic_masks" / "all").glob("*.png"))
    ):
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 16.0
        seg_bs = 12 if vram_gb >= 45.0 else (6 if vram_gb >= 20.0 else 4)
        extract_segformer_masks(proc_dir, [scene_id], batch_size=seg_bs, device="cuda")

    return proc_dir


def _estimate_lidar_height_above_ground(proc_scene: Path, num_frames: int, up_axis_idx: int, up_sign: float) -> float:
    """Measure exact height of PandaSet ego_pose/lidar origin above asphalt road from 64-beam ground returns.

    In PandaSet, `ego_pose` sits near wheel-hub/axle height (~0.20-0.30m above asphalt, while roof
    cameras sit at z ~= +1.81m above `ego_pose`). Scanning `z_up in (-2.6, +0.3)` handles both
    axle-level and roof-level lidar origins automatically!
    """
    heights: List[float] = []
    step = max(1, num_frames // 16)
    other_axes = [a for a in (0, 1, 2) if a != up_axis_idx]
    for f in range(0, num_frames, step):
        lp = proc_scene / "lidar" / f"{f:03d}.bin"
        if not lp.exists():
            continue
        raw = np.fromfile(str(lp), dtype=np.float32)
        cols = 5 if raw.size % 5 == 0 else (4 if raw.size % 4 == 0 else 3)
        pts = raw.reshape(-1, cols)[:, :3]
        r_xy = np.hypot(pts[:, other_axes[0]], pts[:, other_axes[1]])
        z_up = pts[:, up_axis_idx] * up_sign
        near_gnd = (r_xy > 2.8) & (r_xy < 11.0) & (z_up > -2.6) & (z_up < 0.25)
        if near_gnd.sum() >= 50:
            z_road = float(np.percentile(z_up[near_gnd], 12))
            heights.append(-z_road)
    if not heights:
        return 0.25
    h_med = float(np.median(heights))
    return float(np.clip(h_med, 0.0, 2.25))


def export_pandaset_metadata(
    raw_dir: Path,
    proc_dir: Path,
    scene_indices: Sequence[int],
    overwrite: bool = False,
) -> None:
    """Export canonical road-grounded `realityview_meta.npz` for PandaSet scenes.

    World coordinate system `W_ds`:
      Anchored to `cam0_start = extrinsics/000_0.txt` (OpenCV convention: +X right, +Y down, +Z fwd),
      identical to `prepare_nuscenes.export_realityview_metadata` so SkyDome, flat road surfels,
      ChaseCamera, and 3D Ego Car renderer all share one exact metric convention!

    Canonical Ego coordinate system (`ego_to_wds`):
      +X forward, +Y left, +Z up, Z=0 on asphalt road, rear axle at X=0 (vehicle body X in [-0.96, 3.74],
      center X=+1.35m aligned directly beneath the roof LiDAR & camera rig so the sculpted 3D Tesla
      Model 3 sits flush on the asphalt and cleanly covers the under-chassis camera blind spot!).
    """
    for scene_id in scene_indices:
        sid = f"{scene_id:03d}"
        proc_scene = proc_dir / sid
        meta_p = proc_scene / "realityview_meta.npz"
        if meta_p.exists() and not overwrite:
            logger.info("PandaSet metadata already exists at %s", meta_p)
            continue

        ego_files = sorted((proc_scene / "ego_pose").glob("*.txt"))
        num_frames = len(ego_files)
        assert num_frames > 0, f"No ego_pose/*.txt found in {proc_scene}"

        sample_bgr = cv2.imread(str(proc_scene / "images" / "000_0.jpg"))
        orig_h, orig_w = (sample_bgr.shape[:2] if sample_bgr is not None else (1080, 1920))

        cam0_start = np.loadtxt(proc_scene / "extrinsics" / "000_0.txt").astype(np.float64)
        cam0_start_inv = np.linalg.inv(cam0_start)

        # Load real 10Hz timestamps from raw PandaSet if present
        ts_p = raw_dir / sid / "meta" / "timestamps.json"
        if ts_p.exists():
            raw_ts = np.asarray(json.loads(ts_p.read_text()), dtype=np.float64)[:num_frames]
            t_master_sec = raw_ts - raw_ts[0]
        else:
            t_master_sec = np.arange(num_frames, dtype=np.float64) * 0.1

        t_cam_sec = np.repeat(t_master_sec[:, None], 6, axis=1)
        for c_idx, cam_name in enumerate(PANDASET_CAM_LIST):
            cts_p = raw_dir / sid / "camera" / cam_name / "timestamps.json"
            if cts_p.exists():
                c_ts = np.asarray(json.loads(cts_p.read_text()), dtype=np.float64)[:num_frames]
                if len(c_ts) == num_frames:
                    t0_ref = raw_ts[0] if ts_p.exists() else c_ts[0]
                    t_cam_sec[:, c_idx] = c_ts - t0_ref

        cam_to_wds = np.zeros((num_frames, 6, 4, 4), dtype=np.float64)
        lidar_to_wds = np.zeros((num_frames, 4, 4), dtype=np.float64)
        for f in range(num_frames):
            l2g = np.loadtxt(proc_scene / "ego_pose" / f"{f:03d}.txt").astype(np.float64)
            lidar_to_wds[f] = cam0_start_inv @ l2g
            for c in range(6):
                c2g = np.loadtxt(proc_scene / "extrinsics" / f"{f:03d}_{c}.txt").astype(np.float64)
                cam_to_wds[f, c] = cam0_start_inv @ c2g

        # Auto-determine which axis of `lidar_to_wds` is UP and which is FORWARD (zero convention guesswork!)
        cam0_fwd_0 = cam_to_wds[0, 0, :3, 2]
        cam0_up_0 = -cam_to_wds[0, 0, :3, 1]
        R_l0 = lidar_to_wds[0, :3, :3]

        up_dots = [float(np.dot(R_l0[:, a], cam0_up_0)) for a in range(3)]
        up_axis = int(np.argmax(np.abs(up_dots)))
        up_sign = 1.0 if up_dots[up_axis] >= 0 else -1.0

        fwd_dots = [float(np.dot(R_l0[:, a], cam0_fwd_0)) if a != up_axis else 0.0 for a in range(3)]
        fwd_axis = int(np.argmax(np.abs(fwd_dots)))
        fwd_sign = 1.0 if fwd_dots[fwd_axis] >= 0 else -1.0

        lidar_height_m = _estimate_lidar_height_above_ground(proc_scene, num_frames, up_axis, up_sign)
        logger.info(
            "PandaSet %s axes: up=%s%d, fwd=%s%d | measured lidar_height=%.3fm | T=%d | %dx%d",
            sid, "+" if up_sign > 0 else "-", up_axis, "+" if fwd_sign > 0 else "-", fwd_axis,
            lidar_height_m, num_frames, orig_w, orig_h,
        )

        # Build canonical road-grounded ego_to_wds (+X fwd, +Y left, +Z up, Z=0 asphalt, X=0 rear axle)
        ego_to_wds = np.zeros((num_frames, 4, 4), dtype=np.float64)
        for f in range(num_frames):
            R_l = lidar_to_wds[f, :3, :3]
            p_l = lidar_to_wds[f, :3, 3]
            up_w = R_l[:, up_axis] * up_sign
            up_w /= max(np.linalg.norm(up_w), 1e-6)
            fwd_raw = R_l[:, fwd_axis] * fwd_sign
            fwd_w = fwd_raw - float(np.dot(fwd_raw, up_w)) * up_w
            fwd_w /= max(np.linalg.norm(fwd_w), 1e-6)
            left_w = np.cross(up_w, fwd_w)
            left_w /= max(np.linalg.norm(left_w), 1e-6)
            fwd_w = np.cross(left_w, up_w)
            fwd_w /= max(np.linalg.norm(fwd_w), 1e-6)

            # PandaSet roof front camera sits ~0.55m ahead of ego_pose; place Model 3 rear axle
            # 0.85m behind ego_pose so roof center (x=+1.40m) aligns directly beneath the camera rig!
            p_ego = p_l - lidar_height_m * up_w - 0.85 * fwd_w

            T_e = np.eye(4, dtype=np.float64)
            T_e[:3, 0] = fwd_w
            T_e[:3, 1] = left_w
            T_e[:3, 2] = up_w
            T_e[:3, 3] = p_ego
            ego_to_wds[f] = T_e

        pos = ego_to_wds[:, :3, 3]
        dt = np.maximum(np.gradient(t_master_sec), 1e-3)
        vel = np.gradient(pos, axis=0) / dt[:, None]
        speeds_mps = np.linalg.norm(vel, axis=1)

        np.savez(
            meta_p,
            dataset="pandaset",
            scene_name=f"PandaSet {sid}",
            ego_to_wds=ego_to_wds,
            cam_to_wds=cam_to_wds,
            lidar_to_wds=lidar_to_wds,
            cam0_start=cam0_start,
            timestamps_sec=t_master_sec,
            t_master_sec=t_master_sec,
            t_cam_sec=t_cam_sec,
            ego_raw_ts_sec=t_master_sec,
            ego_raw_poses_wds=ego_to_wds,
            speeds_mps=speeds_mps,
            orig_w=np.int32(orig_w),
            orig_h=np.int32(orig_h),
            lidar_height_m=np.float32(lidar_height_m),
        )
        logger.info("Exported PandaSet metadata -> %s (mean speed=%.1f km/h)", meta_p, float(speeds_mps.mean() * 3.6))
