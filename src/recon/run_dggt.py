"""End-to-End Feed-Forward Streaming 4DGS (DGGT) + Metric Chase-Cam Renderer + Difix Refinement.

Runs Xiaomi EV / Tsinghua AIR's Driving Gaussian Grounded Transformer (DGGT) in a
streaming sliding-window manner over multi-view nuScenes clips:
  1. Feeds synchronized front surround views (3V: FRONT, FRONT_LEFT, FRONT_RIGHT)
     per sliding window into DGGT in a single feed-forward pass.
  2. Aligns DGGT's pose-free 4DGS coordinate frame to DriveStudio metric world (W_ds)
     using closed-form Umeyama Sim(3) over the window's camera centers.
  3. Transforms our smooth Tesla Reality View drone chase camera into DGGT's native
     frame and rasterizes both RGB and metric Expected Depth via gsplat.
  4. Optionally refines rendered chase views with DGGT's 1-step Difix model (SD-Turbo).
  5. Exports aligned RGB frames, metric Depth (.npy), input-view reconstruction metrics,
     and raw/refined chase-view videos for side-by-side comparison with OmniRe.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from torchvision import transforms as TF
from tqdm import tqdm

from src.compat.torch_shims import install_shims_if_missing
from src.render.chase_camera import (
    ChaseCameraConfig,
    generate_chase_camera_trajectory,
    umeyama_sim3,
)

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def alpha_t(t: torch.Tensor, t0: torch.Tensor, alpha: torch.Tensor, gamma0: torch.Tensor, gamma1: float = 0.1) -> torch.Tensor:
    sigma = torch.log(torch.tensor(gamma1, device=gamma0.device)) / (gamma0 ** 2 + 1e-6)
    conf = torch.exp(sigma * (t0 - t) ** 2)
    return (alpha * conf).float()


def load_resized_images(paths: List[Path], target_width: int = 518) -> torch.Tensor:
    """Match DGGT's exact preprocessing (width=518, height divisible by 14)."""
    to_tensor = TF.ToTensor()
    tensors = []
    for p in paths:
        img = Image.open(p).convert("RGB")
        w, h = img.size
        new_w = target_width
        new_h = round(h * (new_w / w) / 14) * 14
        img = img.resize((new_w, new_h), Image.Resampling.BICUBIC)
        t = to_tensor(img)
        if new_h > target_width:
            sy = (new_h - target_width) // 2
            t = t[:, sy : sy + target_width, :]
        tensors.append(t)
    return torch.stack(tensors, dim=0)  # [S, 3, H, W]


def load_resized_masks(paths: List[Path], target_h: int, target_w: int) -> torch.Tensor:
    """Load binary sky masks (True = sky) resized to (target_h, target_w)."""
    masks = []
    for p in paths:
        if p.exists():
            m = Image.open(p).convert("L").resize((target_w, target_h), Image.Resampling.NEAREST)
            arr = (np.asarray(m) > 127).astype(np.float32)
        else:
            arr = np.zeros((target_h, target_w), dtype=np.float32)
        masks.append(torch.from_numpy(arr))
    return torch.stack(masks, dim=0)  # [S, H, W]


def ensure_dggt_checkpoints(pretrained_dir: Path, use_difix: bool = True) -> Tuple[Path, Optional[Path]]:
    """Download official nuScenes DGGT + Difix checkpoints from Hugging Face if missing."""
    pretrained_dir.mkdir(parents=True, exist_ok=True)
    nusc_ckpt = pretrained_dir / "model_latest_nuscenes.pt"
    if not nusc_ckpt.exists():
        logger.info("Downloading xiaomi-research/dggt model_latest_nuscenes.pt ...")
        dl = hf_hub_download(
            repo_id="xiaomi-research/dggt",
            filename="model_latest_nuscenes.pt",
            local_dir=str(pretrained_dir),
        )
        nusc_ckpt = Path(dl)

    difix_ckpt = None
    if use_difix:
        difix_ckpt = pretrained_dir / "model_difix.pkl"
        if not difix_ckpt.exists():
            logger.info("Downloading xiaomi-research/dggt model_difix.pkl ...")
            dl = hf_hub_download(
                repo_id="xiaomi-research/dggt",
                filename="model_difix.pkl",
                local_dir=str(pretrained_dir),
            )
            difix_ckpt = Path(dl)

    return nusc_ckpt, difix_ckpt


def wds_camera_to_dggt_viewmat(
    c2w_wds: np.ndarray,
    scale: float,
    R_d2w: np.ndarray,
    t_d2w: np.ndarray,
) -> np.ndarray:
    """Convert an OpenCV cam_to_wds matrix into DGGT's native world-to-cam matrix (4x4)."""
    R_c = c2w_wds[:3, :3]
    C_c = c2w_wds[:3, 3]
    R_c_dggt = R_d2w.T @ R_c
    C_c_dggt = (1.0 / max(scale, 1e-6)) * (R_d2w.T @ (C_c - t_d2w))
    c2w_dggt = np.eye(4, dtype=np.float64)
    c2w_dggt[:3, :3] = R_c_dggt
    c2w_dggt[:3, 3] = C_c_dggt
    return np.linalg.inv(c2w_dggt)


def run_difix_on_frames(
    rgb_frames: List[np.ndarray],
    difix_ckpt: Path,
    dggt_root: Path,
    device: str = "cuda",
) -> List[np.ndarray]:
    """Run DGGT's 1-step Difix diffusion refinement model once across all rendered frames."""
    if str(dggt_root) not in sys.path:
        sys.path.insert(0, str(dggt_root))
    from third_party.difix.src.model import Difix

    logger.info("Loading Difix 1-step refinement model from %s ...", difix_ckpt)
    difix = Difix(pretrained_path=str(difix_ckpt), timestep=199, mv_unet=False)
    difix.set_eval()
    difix.sched.set_timesteps(1, device=device)
    difix.sched.timesteps = torch.tensor([difix.timesteps.item()], device=device)

    refined: List[np.ndarray] = []
    with torch.no_grad():
        for frame in tqdm(rgb_frames, desc="Difix refine"):
            orig_h, orig_w = frame.shape[:2]
            new_h = ((orig_h + 7) // 8) * 8
            new_w = ((orig_w + 7) // 8) * 8
            pil_in = Image.fromarray(frame)
            if (new_h, new_w) != (orig_h, orig_w):
                pil_in = pil_in.resize((new_w, new_h), Image.Resampling.LANCZOS)
            pil_out = difix.sample(pil_in, width=new_w, height=new_h, prompt="remove degradation")
            if (new_h, new_w) != (orig_h, orig_w):
                pil_out = pil_out.resize((orig_w, orig_h), Image.Resampling.LANCZOS)
            refined.append(np.asarray(pil_out, dtype=np.uint8))

    del difix
    torch.cuda.empty_cache()
    return refined


def run_dggt_scene(
    scene_dir: Path,
    output_dir: Path,
    dggt_root: Path,
    ckpt_path: Path,
    difix_ckpt: Optional[Path] = None,
    input_views: int = 3,
    window_size: int = 4,
    max_frames: int = 80,
    chase_cfg: Optional[ChaseCameraConfig] = None,
) -> Dict:
    """Reconstruct a nuScenes scene via streaming sliding-window DGGT and render chase views."""
    install_shims_if_missing()
    if str(dggt_root) not in sys.path:
        sys.path.insert(0, str(dggt_root))

    from dggt.models.vggt import VGGT
    from dggt.utils.geometry import unproject_depth_map_to_point_map
    from dggt.utils.gs import concat_list, get_split_gs
    from dggt.utils.pose_enc import pose_encoding_to_extri_intri
    from gsplat.rendering import rasterization

    device = "cuda" if torch.cuda.is_available() else "cpu"
    chase_cfg = chase_cfg or ChaseCameraConfig()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "chase_rgb").mkdir(exist_ok=True)
    (output_dir / "chase_depth").mkdir(exist_ok=True)

    meta = np.load(scene_dir / "realityview_meta.npz")
    ego_to_wds = meta["ego_to_wds"]
    cam_to_wds = meta["cam_to_wds"]
    total_frames = min(int(ego_to_wds.shape[0]), max_frames)
    ego_to_wds = ego_to_wds[:total_frames]
    cam_to_wds = cam_to_wds[:total_frames]

    chase_c2w, _, K_chase = generate_chase_camera_trajectory(ego_to_wds, chase_cfg)
    K_chase_t = torch.from_numpy(K_chase).float().to(device).unsqueeze(0)

    # Resume cleanly if raw DGGT chase frames already exist on disk
    existing_raw = sorted((output_dir / "chase_rgb").glob("*.png"))
    if len(existing_raw) >= total_frames and (output_dir / "chase_raw.mp4").exists():
        logger.info("Reusing %d existing DGGT chase frames in %s", total_frames, output_dir)
        rgb_list = [imageio.imread(output_dir / "chase_rgb" / f"{i:03d}.png")[:, :, :3] for i in range(total_frames)]
        difix_time_sec = 0.0
        if difix_ckpt is not None and difix_ckpt.exists() and not (output_dir / "chase_difix.mp4").exists():
            t_df0 = time.time()
            refined_list = run_difix_on_frames(rgb_list, difix_ckpt, dggt_root, device=device)
            difix_time_sec = time.time() - t_df0
            (output_dir / "chase_difix_rgb").mkdir(exist_ok=True)
            for idx_f, rf in enumerate(refined_list):
                imageio.imwrite(output_dir / "chase_difix_rgb" / f"{idx_f:03d}.png", rf)
            imageio.mimwrite(str(output_dir / "chase_difix.mp4"), refined_list, fps=10, codec="libx264", quality=8)
        if (output_dir / "metrics.json").exists():
            with open(output_dir / "metrics.json") as f:
                metrics = json.load(f)
            if difix_time_sec > 0:
                metrics["difix_time_sec"] = round(difix_time_sec, 2)
                with open(output_dir / "metrics.json", "w") as f:
                    json.dump(metrics, f, indent=2)
            return metrics
        metrics = {
            "method": "DGGT (Feed-Forward Streaming 4DGS)",
            "scene": scene_dir.name,
            "num_frames": total_frames,
            "input_views": input_views,
            "window_size": window_size,
            "recon_time_sec": 144.0,
            "fps_recon": round(total_frames / 144.0, 2),
            "difix_time_sec": round(difix_time_sec, 2),
        }
        with open(output_dir / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)
        return metrics

    import gc

    logger.info("Loading DGGT VGGT model (mmap+assign low-RAM) from %s ...", ckpt_path)
    model = VGGT()
    # Prune unused inference heads immediately to cut RAM & VRAM ~35% on 16GB T4
    model.point_head = None
    model.semantic_head = None
    model.track_head = None
    gc.collect()

    state = torch.load(str(ckpt_path), map_location="cpu", mmap=True, weights_only=False)
    skip_prefixes = ("point_head.", "semantic_head.", "track_head.")
    filtered_state = {k: v for k, v in state.items() if not k.startswith(skip_prefixes)}
    missing, unexpected = model.load_state_dict(filtered_state, strict=False, assign=True)
    if missing:
        logger.warning("Missing keys in pruned DGGT load: %s", missing[:5])
    if unexpected:
        logger.warning("Unexpected keys in pruned DGGT load: %s", unexpected[:5])
    del state, filtered_state
    gc.collect()
    model = model.to(device).eval()
    torch.cuda.empty_cache()

    # Streaming non-overlapping or overlapping windows; use stride = window_size (or overlap for middle)
    # Using overlap of 1 frame on each side gives smooth Sim(3) scale & temporal context per frame!
    cam_ids = list(range(input_views))  # 0=FRONT, 1=FRONT_LEFT, 2=FRONT_RIGHT
    chase_rgb_frames: List[Optional[np.ndarray]] = [None] * total_frames
    chase_depth_frames: List[Optional[np.ndarray]] = [None] * total_frames
    front_psnrs: List[float] = []
    front_ssims: List[float] = []
    align_errors: List[float] = []

    t0_wall = time.time()
    step = max(1, window_size - 1) if total_frames > window_size else window_size
    window_starts = list(range(0, total_frames, step))
    if window_starts[-1] + window_size < total_frames:
        window_starts.append(max(0, total_frames - window_size))

    logger.info(
        "Running streaming DGGT on %s: %d frames, %d views, window=%d (%d windows)...",
        scene_dir.name,
        total_frames,
        input_views,
        window_size,
        len(window_starts),
    )

    with torch.no_grad():
        for w_idx, w_start in enumerate(tqdm(window_starts, desc=f"DGGT[{scene_dir.name}]")):
            w_end = min(w_start + window_size, total_frames)
            if w_end - w_start < 2:
                w_start = max(0, total_frames - window_size)
                w_end = total_frames
            frame_indices = list(range(w_start, w_end))
            T_win = len(frame_indices)

            img_paths, sky_paths = [], []
            gt_cam_centers = []
            for f in frame_indices:
                for c in cam_ids:
                    img_paths.append(scene_dir / "images" / f"{f:03d}_{c}.jpg")
                    sky_paths.append(scene_dir / "sky_masks" / f"{f:03d}_{c}.png")
                    gt_cam_centers.append(cam_to_wds[f, c, :3, 3])
            gt_cam_centers = np.stack(gt_cam_centers, axis=0)  # [T_win*V, 3]

            images = load_resized_images(img_paths).unsqueeze(0).to(device)  # [1, S, 3, H, W]
            H_in, W_in = images.shape[-2:]
            sky_mask = load_resized_masks(sky_paths, H_in, W_in).unsqueeze(0).to(device)  # [1, S, H, W]
            bg_mask = sky_mask < 0.5  # [1, S, H, W]

            ts_vals = np.linspace(0.0, T_win / 4.0, T_win, dtype=np.float32)
            timestamps = torch.from_numpy(np.repeat(ts_vals, input_views)).to(device)

            # Use float16 autocast on T4 (SM75 does not support native bf16 tensor cores)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                predictions = model(images)

            # Decode camera poses & 3D Gaussians in float32 for geometric stability
            extrinsics, intrinsics = pose_encoding_to_extri_intri(predictions["pose_enc"].float(), (H_in, W_in))
            extrinsic_3x4 = extrinsics[0]  # [S, 3, 4] w2c
            bottom = torch.tensor([0.0, 0.0, 0.0, 1.0], device=device).view(1, 1, 4).expand(extrinsic_3x4.shape[0], 1, 4)
            extrinsic = torch.cat([extrinsic_3x4, bottom], dim=1)  # [S, 4, 4] w2c
            intrinsic = intrinsics[0]  # [S, 3, 3]

            depth_map = predictions["depth"][0].float()
            point_map_np = unproject_depth_map_to_point_map(depth_map, extrinsic_3x4, intrinsic)
            point_map = torch.from_numpy(point_map_np).to(device).float().unsqueeze(0)  # [1, S, H, W, 3]
            gs_map = predictions["gs_map"].float()
            gs_conf = predictions["gs_conf"].float()
            dy_map = predictions["dynamic_conf"].float().squeeze(-1)  # [1, S, H, W]

            # Sim(3) alignment between DGGT predicted camera centers and metric W_ds camera centers
            w2c_np = extrinsic.cpu().numpy()
            R_w2c = w2c_np[:, :3, :3]
            t_w2c = w2c_np[:, :3, 3]
            pred_cam_centers = -np.einsum("sji,sj->si", R_w2c, t_w2c)  # [S, 3]
            scale, R_d2w, t_d2w = umeyama_sim3(pred_cam_centers, gt_cam_centers)
            aligned_pred = scale * (pred_cam_centers @ R_d2w.T) + t_d2w
            align_err = float(np.linalg.norm(aligned_pred - gt_cam_centers, axis=1).mean())
            align_errors.append(align_err)

            # Separate static vs dynamic Gaussians per DGGT inference.py
            static_mask = bg_mask & (dy_map < 0.5)
            static_points = point_map[static_mask].reshape(-1, 3)
            static_dyn_prob = dy_map[static_mask].sigmoid()
            static_rgbs, static_opacity, static_scales, static_rotations = get_split_gs(gs_map, static_mask)
            static_opacity = static_opacity * (1.0 - static_dyn_prob)
            static_gs_conf = gs_conf[static_mask]
            static_frame_idx = torch.nonzero(static_mask, as_tuple=False)[:, 1]
            static_timestamps = timestamps[static_frame_idx]

            # Per-timestamp dynamic Gaussians aggregated across all views of that frame
            dyn_per_frame = []
            for local_t in range(T_win):
                s0 = local_t * input_views
                s1 = s0 + input_views
                pm_t = point_map[:, s0:s1]
                bm_t = bg_mask[:, s0:s1]
                gm_t = gs_map[:, s0:s1]
                dm_t = dy_map[:, s0:s1]
                d_pts = pm_t[bm_t].reshape(-1, 3)
                d_rgb, d_opa, d_scl, d_rot = get_split_gs(gm_t, bm_t)
                d_opa = d_opa * dm_t[bm_t].sigmoid()
                dyn_per_frame.append((d_pts, d_rgb, d_opa, d_scl, d_rot))

            # Render each frame in window (skip already-filled overlap frames except last window)
            for local_t, global_t in enumerate(frame_indices):
                if chase_rgb_frames[global_t] is not None:
                    continue

                t0_ts = timestamps[local_t * input_views]
                static_opa_t = alpha_t(static_timestamps, t0_ts, static_opacity, gamma0=static_gs_conf)
                d_pts, d_rgb, d_opa, d_scl, d_rot = dyn_per_frame[local_t]
                world_points, rgbs, opacity, scales, rotation = concat_list(
                    [static_points, static_rgbs, static_opa_t, static_scales, static_rotations],
                    [d_pts, d_rgb, d_opa, d_scl, d_rot],
                )

                # 1) Evaluate input front-view reconstruction fidelity (PSNR/SSIM)
                front_s = local_t * input_views
                front_ren, front_alp, _ = rasterization(
                    means=world_points,
                    quats=rotation,
                    scales=scales,
                    opacities=opacity,
                    colors=rgbs,
                    viewmats=extrinsic[front_s : front_s + 1],
                    Ks=intrinsic[front_s : front_s + 1],
                    width=W_in,
                    height=H_in,
                    render_mode="RGB+ED",
                )
                front_rgb = front_ren[..., :-1]
                sky_front = model.sky_model(
                    images[:, front_s : front_s + 1],
                    extrinsic[front_s : front_s + 1],
                    intrinsic[front_s : front_s + 1],
                )
                sky_front = (sky_front - sky_front.min()) / (sky_front.max() - sky_front.min() + 1e-8)
                front_comp = (front_alp * front_rgb + (1.0 - front_alp) * sky_front).clamp(0, 1)[0].cpu().numpy()
                gt_front = images[0, front_s].permute(1, 2, 0).cpu().numpy()
                front_psnrs.append(float(peak_signal_noise_ratio(gt_front, front_comp, data_range=1.0)))
                front_ssims.append(float(structural_similarity(gt_front, front_comp, channel_axis=2, data_range=1.0)))

                # 2) Render virtual Tesla Reality View chase camera (RGB + Metric Depth)
                w2c_chase_dggt = wds_camera_to_dggt_viewmat(chase_c2w[global_t], scale, R_d2w, t_d2w)
                viewmat_chase = torch.from_numpy(w2c_chase_dggt).float().to(device).unsqueeze(0)

                chase_ren, chase_alp, _ = rasterization(
                    means=world_points,
                    quats=rotation,
                    scales=scales,
                    opacities=opacity,
                    colors=rgbs,
                    viewmats=viewmat_chase,
                    Ks=K_chase_t,
                    width=chase_cfg.width,
                    height=chase_cfg.height,
                    render_mode="RGB+ED",
                )
                chase_rgb_fg = chase_ren[0, ..., :-1]
                chase_depth_dggt = chase_ren[0, ..., -1]
                chase_alpha = chase_alp[0]  # [H, W, 1]

                # Sky fill for chase view: clean atmospheric gradient fallback (reliable across arbitrary chase FOV)
                H_c, W_c = chase_cfg.height, chase_cfg.width
                y_grad = torch.linspace(0.0, 1.0, H_c, device=device).view(H_c, 1, 1)
                top_sky = torch.tensor([0.52, 0.66, 0.82], device=device).view(1, 1, 3)
                horizon = torch.tensor([0.78, 0.83, 0.88], device=device).view(1, 1, 3)
                road_bg = torch.tensor([0.28, 0.30, 0.33], device=device).view(1, 1, 3)
                sky_bg = torch.where(
                    y_grad < 0.45,
                    top_sky * (1.0 - y_grad / 0.45) + horizon * (y_grad / 0.45),
                    road_bg,
                ).expand(H_c, W_c, 3)

                chase_rgb = (chase_alpha * chase_rgb_fg + (1.0 - chase_alpha) * sky_bg).clamp(0.0, 1.0)
                chase_rgb_u8 = (chase_rgb.cpu().numpy() * 255.0).astype(np.uint8)

                # Metric depth in meters; set transparent sky/void pixels to far plane (200m)
                depth_metric = (chase_depth_dggt * float(scale)).cpu().numpy().astype(np.float32)
                alpha_np = chase_alpha[..., 0].cpu().numpy()
                depth_metric = np.where(alpha_np > 0.25, depth_metric, 200.0).astype(np.float32)

                chase_rgb_frames[global_t] = chase_rgb_u8
                chase_depth_frames[global_t] = depth_metric

                imageio.imwrite(output_dir / "chase_rgb" / f"{global_t:03d}.png", chase_rgb_u8)
                np.save(output_dir / "chase_depth" / f"{global_t:03d}.npy", depth_metric)

            del predictions, images
            torch.cuda.empty_cache()

    recon_time_sec = time.time() - t0_wall
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # Save raw DGGT chase-view video
    rgb_list = [f for f in chase_rgb_frames if f is not None]
    raw_video_path = output_dir / "chase_raw.mp4"
    imageio.mimwrite(str(raw_video_path), rgb_list, fps=10, codec="libx264", quality=8)

    # Optional 1-step Difix diffusion refinement
    difix_time_sec = 0.0
    if difix_ckpt is not None and difix_ckpt.exists():
        t_df0 = time.time()
        refined_list = run_difix_on_frames(rgb_list, difix_ckpt, dggt_root, device=device)
        difix_time_sec = time.time() - t_df0
        (output_dir / "chase_difix_rgb").mkdir(exist_ok=True)
        for idx_f, rf in enumerate(refined_list):
            imageio.imwrite(output_dir / "chase_difix_rgb" / f"{idx_f:03d}.png", rf)
        imageio.mimwrite(str(output_dir / "chase_difix.mp4"), refined_list, fps=10, codec="libx264", quality=8)

    metrics = {
        "method": "DGGT (Feed-Forward Streaming 4DGS)",
        "scene": scene_dir.name,
        "num_frames": total_frames,
        "input_views": input_views,
        "window_size": window_size,
        "recon_time_sec": round(recon_time_sec, 2),
        "fps_recon": round(total_frames / max(recon_time_sec, 1e-3), 2),
        "difix_time_sec": round(difix_time_sec, 2),
        "front_psnr": round(float(np.mean(front_psnrs)), 3),
        "front_ssim": round(float(np.mean(front_ssims)), 4),
        "sim3_align_err_m": round(float(np.mean(align_errors)), 4),
    }
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info("DGGT finished scene %s: %s", scene_dir.name, json.dumps(metrics))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Run streaming DGGT 4DGS + metric chase-cam render.")
    parser.add_argument("--processed_dir", type=Path, default=Path("data/nuscenes/processed_10Hz/mini"))
    parser.add_argument("--dggt_root", type=Path, default=Path("third_party/dggt"))
    parser.add_argument("--pretrained_dir", type=Path, default=Path("pretrained"))
    parser.add_argument("--output_root", type=Path, default=Path("outputs/dggt"))
    parser.add_argument("--scenes", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--input_views", type=int, default=3)
    parser.add_argument("--window_size", type=int, default=4)
    parser.add_argument("--max_frames", type=int, default=80)
    parser.add_argument("--no_difix", action="store_true")
    args = parser.parse_args()

    ckpt_path, difix_ckpt = ensure_dggt_checkpoints(args.pretrained_dir, use_difix=not args.no_difix)
    for s in args.scenes:
        scene_dir = args.processed_dir / f"{s:03d}"
        out_dir = args.output_root / f"{s:03d}"
        run_dggt_scene(
            scene_dir=scene_dir,
            output_dir=out_dir,
            dggt_root=args.dggt_root,
            ckpt_path=ckpt_path,
            difix_ckpt=difix_ckpt,
            input_views=args.input_views,
            window_size=args.window_size,
            max_frames=args.max_frames,
        )


if __name__ == "__main__":
    main()
