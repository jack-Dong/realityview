"""NuScenes v1.0-mini download, 10Hz preprocessing, SegFormer masks, and metric ego metadata export.

Produces the shared directory layout consumed by BOTH DriveStudio (OmniRe) and DGGT:
    data/nuscenes/processed_10Hz/mini/{scene_idx:03d}/
        images/              {t:03d}_{cam_id}.jpg   (6 cameras: 0..5)
        extrinsics/          {t:03d}_{cam_id}.txt   (cam_to_global 4x4)
        intrinsics/          {cam_id}.txt
        lidar/               {t:03d}.bin
        lidar_pose/          {t:03d}.txt
        sky_masks/           {t:03d}_{cam_id}.png   (255 = sky)
        dynamic_masks/       {all,human,vehicle}/{t:03d}_{cam_id}.png
        fine_dynamic_masks/  {all,human,vehicle}/{t:03d}_{cam_id}.png
        instances/           instances_info.json, frame_instances.json
        realityview_meta.npz ego_to_wds [T,4,4], cam0_start [4,4], timestamps_sec [T],
                             cam_to_wds [T,6,4,4], speeds_mps [T], yaw_rates [T]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tarfile
import urllib.request
from glob import glob
from pathlib import Path
from typing import Dict, List, Sequence

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pyquaternion import Quaternion
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, Slerp
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

NUSCENES_MINI_URL = "https://www.nuscenes.org/data/v1.0-mini.tgz"
CITYSCAPES_SKY_ID = 10
CITYSCAPES_HUMAN_IDS = [11, 12, 17, 18]  # person, rider, motorcycle, bicycle
CITYSCAPES_VEHICLE_IDS = [13, 14, 15]    # car, truck, bus


def download_nuscenes_mini(raw_dir: Path, url: str = NUSCENES_MINI_URL) -> None:
    """Download and extract nuScenes v1.0-mini if not already present."""
    marker = raw_dir / "v1.0-mini" / "scene.json"
    if marker.exists():
        logger.info("nuScenes v1.0-mini already extracted at %s", raw_dir)
        return

    raw_dir.mkdir(parents=True, exist_ok=True)
    tgz_path = raw_dir / "v1.0-mini.tgz"
    if not tgz_path.exists():
        logger.info("Downloading %s -> %s ...", url, tgz_path)
        ret = os.system(f'curl -L --fail --retry 3 -C - "{url}" -o "{tgz_path}"')
        if ret != 0:
            urllib.request.urlretrieve(url, tgz_path)
    logger.info("Extracting %s ...", tgz_path)
    with tarfile.open(tgz_path, "r:gz") as tar:
        tar.extractall(path=raw_dir)
    assert marker.exists(), f"Extraction completed but {marker} not found"
    logger.info("Extracted nuScenes v1.0-mini successfully.")


def inspect_mini_scenes(raw_dir: Path) -> List[Dict]:
    """Summarize all 10 scenes in nuScenes v1.0-mini."""
    from nuscenes.nuscenes import NuScenes

    nusc = NuScenes(version="v1.0-mini", dataroot=str(raw_dir), verbose=False)
    summaries = []
    for idx, sc in enumerate(nusc.scene):
        tok = sc["first_sample_token"]
        positions = []
        n_ann = 0
        while tok:
            sample = nusc.get("sample", tok)
            sd = nusc.get("sample_data", sample["data"]["CAM_FRONT"])
            ep = nusc.get("ego_pose", sd["ego_pose_token"])
            positions.append(ep["translation"])
            n_ann += len(sample["anns"])
            tok = sample["next"]
        pos = np.array(positions)
        dist = float(np.linalg.norm(np.diff(pos, axis=0), axis=1).sum())
        summaries.append({
            "scene_idx": idx,
            "name": sc["name"],
            "description": sc["description"],
            "num_keyframes": len(positions),
            "ego_travel_m": round(dist, 1),
            "avg_annotations": round(n_ann / max(len(positions), 1), 1),
        })
    return summaries


def run_drivestudio_preprocess(
    drivestudio_root: Path,
    raw_dir: Path,
    processed_base: Path,
    scene_indices: Sequence[int],
    interpolate_n: int = 4,
    workers: int = 4,
) -> Path:
    """Run DriveStudio's official NuScenesProcessor for selected scenes."""
    if str(drivestudio_root) not in sys.path:
        sys.path.insert(0, str(drivestudio_root))

    from datasets.nuscenes.nuscenes_preprocess import NuScenesProcessor

    target_dir = processed_base / "processed"
    save_mini = processed_base / "processed_10Hz" / "mini"
    missing_scenes = []
    for s in scene_indices:
        sdir = save_mini / f"{s:03d}"
        if not ((sdir / "images").exists() and (sdir / "lidar").exists() and (sdir / "instances" / "instances_info.json").exists()):
            missing_scenes.append(s)
    if not missing_scenes:
        logger.info("DriveStudio processed scenes %s already exist, skipping.", list(scene_indices))
        return save_mini

    processor = NuScenesProcessor(
        load_dir=str(raw_dir),
        save_dir=str(target_dir),
        split="v1.0-mini",
        interpolate_N=interpolate_n,
        process_keys=["images", "lidar", "calib", "dynamic_masks", "objects"],
        process_id_list=missing_scenes,
        workers=workers,
    )
    processor.convert()
    return Path(processor.save_dir)


@torch.no_grad()
def extract_segformer_masks(
    processed_mini_dir: Path,
    scene_indices: Sequence[int],
    batch_size: int = 6,
    device: str = "cuda",
) -> None:
    """Generate Cityscapes sky_masks and fine_dynamic_masks using HF SegFormer-B5 (PyTorch 2.x native)."""
    from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

    model_id = "nvidia/segformer-b5-finetuned-cityscapes-1024-1024"
    logger.info("Loading HuggingFace %s on %s ...", model_id, device)
    processor = SegformerImageProcessor.from_pretrained(model_id)
    model = SegformerForSemanticSegmentation.from_pretrained(model_id).to(device).eval()

    for scene_idx in scene_indices:
        scene_dir = processed_mini_dir / f"{scene_idx:03d}"
        img_paths = sorted(glob(str(scene_dir / "images" / "*.jpg")))
        sky_dir = scene_dir / "sky_masks"
        fine_all = scene_dir / "fine_dynamic_masks" / "all"
        fine_hum = scene_dir / "fine_dynamic_masks" / "human"
        fine_veh = scene_dir / "fine_dynamic_masks" / "vehicle"
        for d in [sky_dir, fine_all, fine_hum, fine_veh]:
            d.mkdir(parents=True, exist_ok=True)

        # Skip if already completely generated
        if len(list(sky_dir.glob("*.png"))) >= len(img_paths) and len(list(fine_all.glob("*.png"))) >= len(img_paths):
            logger.info("Scene %03d masks already exist (%d frames), skipping.", scene_idx, len(img_paths))
            continue

        logger.info("Extracting SegFormer masks for scene %03d (%d images)...", scene_idx, len(img_paths))
        for start in tqdm(range(0, len(img_paths), batch_size), desc=f"SegFormer[{scene_idx:03d}]"):
            batch_paths = img_paths[start : start + batch_size]
            pil_imgs = [Image.open(p).convert("RGB") for p in batch_paths]
            orig_h, orig_w = pil_imgs[0].height, pil_imgs[0].width

            inputs = processor(images=pil_imgs, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.startswith("cuda"))):
                logits = model(**inputs).logits  # [B, 19, h, w]
            up = F.interpolate(logits.float(), size=(orig_h, orig_w), mode="bilinear", align_corners=False)
            preds = up.argmax(dim=1).cpu().numpy().astype(np.uint8)

            for fpath, seg in zip(batch_paths, preds):
                fbase = Path(fpath).stem
                sky_mask = (seg == CITYSCAPES_SKY_ID).astype(np.uint8) * 255
                imageio.imwrite(sky_dir / f"{fbase}.png", sky_mask)

                rough_hum_p = scene_dir / "dynamic_masks" / "human" / f"{fbase}.png"
                rough_veh_p = scene_dir / "dynamic_masks" / "vehicle" / f"{fbase}.png"
                rough_hum = (imageio.imread(rough_hum_p) > 0) if rough_hum_p.exists() else np.ones_like(seg, dtype=bool)
                rough_veh = (imageio.imread(rough_veh_p) > 0) if rough_veh_p.exists() else np.ones_like(seg, dtype=bool)

                hum_mask = np.isin(seg, CITYSCAPES_HUMAN_IDS) & rough_hum
                veh_mask = np.isin(seg, CITYSCAPES_VEHICLE_IDS) & rough_veh
                all_mask = hum_mask | veh_mask

                imageio.imwrite(fine_hum / f"{fbase}.png", hum_mask.astype(np.uint8) * 255)
                imageio.imwrite(fine_veh / f"{fbase}.png", veh_mask.astype(np.uint8) * 255)
                imageio.imwrite(fine_all / f"{fbase}.png", all_mask.astype(np.uint8) * 255)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


NUSCENES_CAM_CHANNELS = [
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
]
NUSCENES_ALL_POSE_CHANNELS = NUSCENES_CAM_CHANNELS + [
    "LIDAR_TOP",
    "RADAR_FRONT",
    "RADAR_FRONT_LEFT",
    "RADAR_FRONT_RIGHT",
    "RADAR_BACK_LEFT",
    "RADAR_BACK_RIGHT",
]


class ContinuousSE3Trajectory:
    """High-rate continuous physical-time SE(3) ego pose interpolator (CubicSpline + Slerp)."""

    def __init__(self, ts_sec: np.ndarray, translations: np.ndarray, quats_xyzw: np.ndarray) -> None:
        order = np.argsort(ts_sec)
        ts_sec = ts_sec[order]
        translations = translations[order]
        quats_xyzw = quats_xyzw[order]

        # Keep strictly increasing unique timestamps (avoid duplicate-t spline singularity)
        keep = np.concatenate([[True], np.diff(ts_sec) > 1e-6])
        self.ts = ts_sec[keep].astype(np.float64)
        self.trans = translations[keep].astype(np.float64)
        q = quats_xyzw[keep].astype(np.float64)
        for i in range(1, len(q)):
            if np.dot(q[i], q[i - 1]) < 0.0:
                q[i] = -q[i]
        q /= np.linalg.norm(q, axis=-1, keepdims=True).clip(min=1e-8)
        self.rots = Rotation.from_quat(q)
        self.cs_trans = CubicSpline(self.ts, self.trans, axis=0, bc_type="natural")
        self.slerp = Slerp(self.ts, self.rots)

    def evaluate(self, query_ts_sec: np.ndarray) -> np.ndarray:
        """Evaluate exact SE(3) [N, 4, 4] matrices at arbitrary physical timestamps."""
        scalar = np.ndim(query_ts_sec) == 0
        q = np.atleast_1d(np.asarray(query_ts_sec, dtype=np.float64))
        q_clamped = np.clip(q, self.ts[0], self.ts[-1])
        t_out = self.cs_trans(q_clamped)
        r_out = self.slerp(q_clamped).as_matrix()
        mats = np.zeros((len(q_clamped), 4, 4), dtype=np.float64)
        mats[:, :3, :3] = r_out
        mats[:, :3, 3] = t_out
        mats[:, 3, 3] = 1.0
        return mats[0] if scalar else mats


def _collect_channel_sample_data(nusc, first_sample_rec: Dict, channel: str):
    """Collect all sample_data records and microsecond timestamps for one nuScenes sensor channel."""
    sd = nusc.get("sample_data", first_sample_rec["data"][channel])
    ts_list, sd_list = [], []
    while True:
        ts_list.append(sd["timestamp"])
        sd_list.append(sd)
        if sd["next"] == "":
            break
        sd = nusc.get("sample_data", sd["next"])
    return np.array(ts_list, dtype=np.int64), sd_list


def _sensor_to_ego_matrix(nusc, calibrated_sensor_token: str) -> np.ndarray:
    cs = nusc.get("calibrated_sensor", calibrated_sensor_token)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = Quaternion(cs["rotation"]).rotation_matrix
    mat[:3, 3] = np.array(cs["translation"], dtype=np.float64)
    return mat


def export_realityview_metadata(
    raw_dir: Path,
    processed_mini_dir: Path,
    scene_indices: Sequence[int],
    interpolate_n: int = 4,
) -> None:
    """Export camera-master SE(3)-interpolated poses, high-rate raw ego trajectory, and motion-compensated LiDAR.

    Key physical synchronization guarantees (ZERO nearest-neighbor argmin pose snapping):
      1. Builds a continuous ~80-100 Hz SE(3) ego trajectory (CubicSpline + Slerp) from ALL
         sensor ego_pose sweeps in the scene.
      2. Uses CAM_FRONT actual capture timestamps (`t_master_sec`) as the master timeline.
      3. Interpolates ego poses and every camera's extrinsics at each camera's EXACT shutter timestamp.
      4. Performs per-point azimuth-timestamp LiDAR motion deskewing & compensates every LiDAR
         point cloud cleanly into the master CAM_FRONT ego frame (`lidar_comp/{f:03d}.bin`).
    """
    from nuscenes.nuscenes import NuScenes

    nusc = NuScenes(version="v1.0-mini", dataroot=str(raw_dir), verbose=False)

    for scene_idx in scene_indices:
        scene_dir = processed_mini_dir / f"{scene_idx:03d}"
        scene = nusc.scene[scene_idx]
        scene_data = nusc.get("scene", scene["token"])

        # 1) Replicate DriveStudio's target timestamps to locate the exact saved sample_data files
        kf_timestamps = []
        tok = scene_data["first_sample_token"]
        while True:
            rec = nusc.get("sample", tok)
            kf_timestamps.append(rec["timestamp"])
            if rec["next"] == "" or rec["token"] == scene_data["last_sample_token"]:
                break
            tok = rec["next"]

        interp_ts = []
        for i in range(len(kf_timestamps) - 1):
            t0, t1 = kf_timestamps[i], kf_timestamps[i + 1]
            step = (t1 - t0) / (interpolate_n + 1)
            interp_ts.append(t0)
            for j in range(1, interpolate_n + 1):
                interp_ts.append(int(t0 + j * step))
        interp_ts.append(kf_timestamps[-1])
        interp_ts = np.array(interp_ts, dtype=np.int64)
        num_frames = len(interp_ts)

        first_rec = nusc.get("sample", scene_data["first_sample_token"])

        # 2) Gather ALL high-rate ego_pose records across all 12 sensors (~80-100 Hz!)
        all_ep_ts: List[int] = []
        all_ep_trans: List[np.ndarray] = []
        all_ep_qxyzw: List[np.ndarray] = []
        seen_ep_ts: set[int] = set()
        channel_ts: Dict[str, np.ndarray] = {}
        channel_sd: Dict[str, List[Dict]] = {}

        for ch in NUSCENES_ALL_POSE_CHANNELS:
            if ch not in first_rec["data"]:
                continue
            ts_arr, sd_list = _collect_channel_sample_data(nusc, first_rec, ch)
            channel_ts[ch] = ts_arr
            channel_sd[ch] = sd_list
            for sd in sd_list:
                ep = nusc.get("ego_pose", sd["ego_pose_token"])
                ts_ep = int(ep["timestamp"])
                if ts_ep in seen_ep_ts:
                    continue
                seen_ep_ts.add(ts_ep)
                all_ep_ts.append(ts_ep)
                all_ep_trans.append(np.array(ep["translation"], dtype=np.float64))
                # nuScenes stores [w, x, y, z]; scipy Rotation expects [x, y, z, w]
                qw, qx, qy, qz = ep["rotation"]
                all_ep_qxyzw.append(np.array([qx, qy, qz, qw], dtype=np.float64))

        # Reference origin time = exact first CAM_FRONT capture timestamp
        cam0_ts_arr = channel_ts["CAM_FRONT"]
        first_cam0_idx = int(np.argmin(np.abs(cam0_ts_arr - interp_ts[0])))
        t0_us = int(cam0_ts_arr[first_cam0_idx])

        raw_ts_sec = (np.array(all_ep_ts, dtype=np.int64) - t0_us) * 1e-6
        ego_traj = ContinuousSE3Trajectory(
            raw_ts_sec,
            np.stack(all_ep_trans, axis=0),
            np.stack(all_ep_qxyzw, axis=0),
        )

        # Calibrated sensor-to-ego rigid transforms (constant per scene)
        cam_to_ego = [
            _sensor_to_ego_matrix(nusc, channel_sd[ch][0]["calibrated_sensor_token"])
            for ch in NUSCENES_CAM_CHANNELS
        ]
        lidar_to_ego = _sensor_to_ego_matrix(nusc, channel_sd["LIDAR_TOP"][0]["calibrated_sensor_token"])

        # World origin = DriveStudio's camera_front_start (extrinsics/000_0.txt)
        cam0_start = np.loadtxt(scene_dir / "extrinsics" / "000_0.txt")
        cam0_start_inv = np.linalg.inv(cam0_start)

        # 3) Exact physical capture timestamps + SE(3)-interpolated ego & camera poses
        t_master_sec = np.zeros(num_frames, dtype=np.float64)
        t_cam_sec = np.zeros((num_frames, 6), dtype=np.float64)
        t_lidar_sec = np.zeros(num_frames, dtype=np.float64)
        ego_to_wds = np.zeros((num_frames, 4, 4), dtype=np.float64)
        cam_to_wds = np.zeros((num_frames, 6, 4, 4), dtype=np.float64)

        lidar_comp_dir = scene_dir / "lidar_comp"
        lidar_comp_dir.mkdir(exist_ok=True)
        lidar_ts_arr = channel_ts["LIDAR_TOP"]

        for f in range(num_frames):
            # Exact physical shutter timestamp of saved CAM_FRONT image {f:03d}_0.jpg
            idx_c0 = int(np.argmin(np.abs(cam0_ts_arr - interp_ts[f])))
            t_m = float((int(cam0_ts_arr[idx_c0]) - t0_us) * 1e-6)
            t_master_sec[f] = t_m

            # Interpolate ego pose at EXACT CAM_FRONT shutter timestamp
            ego_g_master = ego_traj.evaluate(t_m)
            ego_to_wds[f] = cam0_start_inv @ ego_g_master

            # Interpolate each camera's extrinsics at its OWN exact shutter timestamp
            for c, ch in enumerate(NUSCENES_CAM_CHANNELS):
                idx_c = int(np.argmin(np.abs(channel_ts[ch] - interp_ts[f])))
                t_c = float((int(channel_ts[ch][idx_c]) - t0_us) * 1e-6)
                t_cam_sec[f, c] = t_c
                ego_g_c = ego_traj.evaluate(t_c)
                cam_to_wds[f, c] = cam0_start_inv @ (ego_g_c @ cam_to_ego[c])

            # 4) Azimuth-deskewed LiDAR point cloud motion-compensated to EXACT CAM_FRONT master time!
            idx_l = int(np.argmin(np.abs(lidar_ts_arr - interp_ts[f])))
            t_l_end = float((int(lidar_ts_arr[idx_l]) - t0_us) * 1e-6)
            t_lidar_sec[f] = t_l_end

            lidar_p = scene_dir / "lidar" / f"{f:03d}.bin"
            if lidar_p.exists():
                raw_bin = np.fromfile(str(lidar_p), dtype=np.float32)
                if raw_bin.size % 4 == 0:
                    pts_l = raw_bin.reshape(-1, 4)[:, :3].astype(np.float64)
                elif raw_bin.size % 5 == 0:
                    pts_l = raw_bin.reshape(-1, 5)[:, :3].astype(np.float64)
                else:
                    pts_l = np.empty((0, 3), dtype=np.float64)

                if pts_l.shape[0] > 0:
                    # Per-point spin azimuth -> exact physical capture time within 50ms (20Hz) sweep
                    az = np.arctan2(pts_l[:, 1], pts_l[:, 0])  # [-pi, pi]
                    frac_before_end = (np.pi - az) / (2.0 * np.pi)  # [0, 1]
                    pts_ts = t_l_end - 0.05 * frac_before_end

                    # Transform lidar -> ego_at_ti -> global -> ego_at_t_master (exact motion compensation!)
                    pts_ego_ti = (lidar_to_ego[:3, :3] @ pts_l.T).T + lidar_to_ego[:3, 3]
                    T_ego_ti = ego_traj.evaluate(pts_ts)  # [N, 4, 4]
                    pts_global = np.einsum("nij,nj->ni", T_ego_ti[:, :3, :3], pts_ego_ti) + T_ego_ti[:, :3, 3]

                    T_global_to_ego_master = np.linalg.inv(ego_g_master)
                    pts_comp_ego = (
                        (T_global_to_ego_master[:3, :3] @ pts_global.T).T + T_global_to_ego_master[:3, 3]
                    ).astype(np.float32)
                    pts_comp_ego.tofile(str(lidar_comp_dir / f"{f:03d}.bin"))

        # Export high-rate raw SE(3) ego trajectory in W_ds (~80-100 Hz) for strictly uniform 30 FPS sampling!
        ego_raw_ts_sec = ego_traj.ts.copy()
        ego_raw_g = ego_traj.evaluate(ego_raw_ts_sec)
        ego_raw_poses_wds = np.einsum("ij,njk->nik", cam0_start_inv, ego_raw_g)

        # Compute physical speed (m/s) and yaw rate (rad/s) from exact master timestamps
        dt = np.gradient(t_master_sec)
        dt = np.clip(dt, 1e-3, None)
        ego_pos = ego_to_wds[:, :3, 3]
        vel = np.gradient(ego_pos, axis=0) / dt[:, None]
        speeds_mps = np.linalg.norm(vel, axis=1)

        fwd = ego_to_wds[:, :3, 0]
        yaw_rates = np.zeros(num_frames, dtype=np.float64)
        for f in range(1, num_frames - 1):
            f_prev, f_next = fwd[f - 1], fwd[f + 1]
            up = ego_to_wds[f, :3, 2]
            sin_ang = float(np.dot(np.cross(f_prev, f_next), up))
            cos_ang = float(np.clip(np.dot(f_prev, f_next), -1.0, 1.0))
            yaw_rates[f] = np.arctan2(sin_ang, cos_ang) / max(t_master_sec[f + 1] - t_master_sec[f - 1], 1e-3)
        yaw_rates[0] = yaw_rates[1]
        yaw_rates[-1] = yaw_rates[-2]

        ego_dir = scene_dir / "ego_pose"
        ego_dir.mkdir(exist_ok=True)
        for f in range(num_frames):
            np.savetxt(ego_dir / f"{f:03d}.txt", ego_to_wds[f])

        np.savez(
            scene_dir / "realityview_meta.npz",
            ego_to_wds=ego_to_wds,
            cam_to_wds=cam_to_wds,
            cam0_start=cam0_start,
            timestamps_sec=t_master_sec,
            t_master_sec=t_master_sec,
            t_cam_sec=t_cam_sec,
            t_lidar_sec=t_lidar_sec,
            ego_raw_ts_sec=ego_raw_ts_sec,
            ego_raw_poses_wds=ego_raw_poses_wds,
            speeds_mps=speeds_mps,
            yaw_rates=yaw_rates,
            scene_name=scene["name"],
            scene_description=scene["description"],
        )
        logger.info(
            "Exported camera-master SE(3)-interpolated metadata + deskewed LiDAR for scene %03d (%s): "
            "%d frames, %.2fs, high-rate ego=%d samples (%.0f Hz), mean speed %.1f m/s",
            scene_idx,
            scene["name"],
            num_frames,
            t_master_sec[-1],
            len(ego_raw_ts_sec),
            len(ego_raw_ts_sec) / max(ego_raw_ts_sec[-1] - ego_raw_ts_sec[0], 1e-3),
            float(speeds_mps.mean()),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare nuScenes v1.0-mini for DGGT + OmniRe + Reality View.")
    parser.add_argument("--data_root", type=Path, default=Path("data/nuscenes"))
    parser.add_argument("--drivestudio_root", type=Path, default=Path("third_party/drivestudio"))
    parser.add_argument("--scenes", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--interpolate_n", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--skip_masks", action="store_true")
    parser.add_argument("--inspect_only", action="store_true")
    args = parser.parse_args()

    raw_dir = args.data_root / "raw"
    download_nuscenes_mini(raw_dir)

    summaries = inspect_mini_scenes(raw_dir)
    logger.info("Available nuScenes v1.0-mini scenes:")
    for s in summaries:
        logger.info(
            "  [%03d] %s | kf=%d | dist=%.1fm | objs=%.1f/f | %s",
            s["scene_idx"],
            s["name"],
            s["num_keyframes"],
            s["ego_travel_m"],
            s["avg_annotations"],
            s["description"],
        )

    if args.inspect_only:
        return

    processed_mini_dir = run_drivestudio_preprocess(
        drivestudio_root=args.drivestudio_root,
        raw_dir=raw_dir,
        processed_base=args.data_root,
        scene_indices=args.scenes,
        interpolate_n=args.interpolate_n,
        workers=args.workers,
    )

    if not args.skip_masks:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        extract_segformer_masks(processed_mini_dir, args.scenes, device=device)

    export_realityview_metadata(raw_dir, processed_mini_dir, args.scenes, interpolate_n=args.interpolate_n)
    logger.info("All nuScenes data preparation completed at %s", processed_mini_dir)


if __name__ == "__main__":
    main()
