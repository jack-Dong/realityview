"""End-to-End 6V Optimization 4DGS (DriveStudio / OmniRe) + Metric Chase-Cam Renderer.

Trains DriveStudio's MultiTrainer (Static Background 3DGS + RigidNodes for vehicles +
DeformableNodes for pedestrians/cyclists + Sky + Affine + CamPose) on all 6 surround
cameras of a nuScenes clip, then renders our exact Tesla Reality View virtual drone
chase camera trajectory (RGB + metric Depth) for direct comparison against DGGT.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import imageio.v2 as imageio
import numpy as np
import torch
from omegaconf import OmegaConf
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from tqdm import tqdm

from src.compat.torch_shims import install_shims_if_missing
from src.render.chase_camera import ChaseCameraConfig, generate_chase_camera_trajectory

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def build_chase_render_inputs(
    cam_to_wds: np.ndarray,
    K: np.ndarray,
    width: int,
    height: int,
    device: torch.device,
) -> List[Dict]:
    """Construct DriveStudio-compatible camera_infos and image_infos for custom chase camera."""
    from datasets.base.pixel_source import get_rays

    num_frames = cam_to_wds.shape[0]
    normed_times = torch.linspace(0.0, 1.0, num_frames, device=device)
    K_t = torch.from_numpy(K).float().to(device)

    x, y = torch.meshgrid(
        torch.arange(width, device=device),
        torch.arange(height, device=device),
        indexing="xy",
    )
    pixel_coords = torch.stack([y.float() / height, x.float() / width], dim=-1)
    xf, yf = x.flatten(), y.flatten()

    frames_data: List[Dict] = []
    for i in range(num_frames):
        c2w = torch.from_numpy(cam_to_wds[i]).float().to(device)
        origins, viewdirs, direction_norm = get_rays(xf, yf, c2w, K_t)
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
            "img_idx": torch.full((height, width), i, dtype=torch.long, device=device),
            "frame_idx": torch.full((height, width), i, dtype=torch.long, device=device),
            "normed_time": torch.full((height, width), float(normed_times[i]), dtype=torch.float32, device=device),
            "pixel_coords": pixel_coords,
        }
        frames_data.append({"cam_infos": cam_infos, "image_infos": image_infos})
    return frames_data


def run_omnire_scene(
    scene_idx: int,
    processed_dir: Path,
    drivestudio_root: Path,
    config_file: Path,
    output_dir: Path,
    num_iters: int = 8000,
    downscale: int = 3,
    max_frames: int = 80,
    chase_cfg: Optional[ChaseCameraConfig] = None,
) -> Dict:
    """Train 6V OmniRe 4DGS on a single nuScenes scene and render chase camera RGB + Depth."""
    install_shims_if_missing()
    if str(drivestudio_root) not in sys.path:
        sys.path.insert(0, str(drivestudio_root))

    from datasets.driving_dataset import DrivingDataset
    from utils.misc import import_str

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    chase_cfg = chase_cfg or ChaseCameraConfig()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "chase_rgb").mkdir(exist_ok=True)
    (output_dir / "chase_depth").mkdir(exist_ok=True)

    scene_dir = processed_dir / f"{scene_idx:03d}"
    meta = np.load(scene_dir / "realityview_meta.npz")
    ego_to_wds = meta["ego_to_wds"]
    total_frames = min(int(ego_to_wds.shape[0]), max_frames)
    ego_to_wds = ego_to_wds[:total_frames]

    # Merge config with DriveStudio's nuScenes 6-camera dataset config
    cfg = OmegaConf.load(str(config_file))
    ds_cfg_path = drivestudio_root / "configs" / "datasets" / "nuscenes" / "6cams.yaml"
    ds_cfg = OmegaConf.load(str(ds_cfg_path))
    cfg.pop("dataset", None)
    cfg = OmegaConf.merge(cfg, ds_cfg)

    cfg.data.data_root = str(processed_dir)
    cfg.data.scene_idx = scene_idx
    cfg.data.start_timestep = 0
    cfg.data.end_timestep = total_frames - 1
    cfg.data.pixel_source.load_smpl = False
    cfg.data.pixel_source.downscale_when_loading = [downscale] * 6
    cfg.trainer.optim.num_iters = num_iters
    cfg.log_dir = str(output_dir / "train_logs")
    os.makedirs(cfg.log_dir, exist_ok=True)

    # Adapt LiDAR initialization count cleanly for 16GB T4 vs 40GB+ A100
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 16.0
    if vram_gb < 20.0:
        cfg.model.Background.init.from_lidar.num_samples = 350_000
        cfg.model.Background.init.near_randoms = 50_000
        cfg.model.Background.init.far_randoms = 50_000
        cfg.trainer.gaussian_ctrl_general_cfg.stop_split_at = int(num_iters * 0.65)
        cfg.model.RigidNodes.ctrl.stop_split_at = int(num_iters * 0.7)
        cfg.model.DeformableNodes.ctrl.stop_split_at = int(num_iters * 0.7)

    # Save resolved config
    OmegaConf.save(cfg, str(output_dir / "resolved_config.yaml"))

    # Remap pedestrian SMPLNodes -> DeformableNodes cleanly when SMPL is disabled
    from datasets.nuscenes import nuscenes_sourceloader as ns_loader
    from datasets.base.scene_dataset import ModelType

    for ped_cls in list(ns_loader.SMPLNODE_CLASSES):
        ns_loader.OBJECT_CLASS_NODE_MAPPING[ped_cls] = ModelType.DeformableNodes

    logger.info(
        "Building DriveStudio 6V dataset for scene %03d (%d frames, downscale=%d, iters=%d)...",
        scene_idx,
        total_frames,
        downscale,
        num_iters,
    )
    dataset = DrivingDataset(data_cfg=cfg.data)

    trainer = import_str(cfg.trainer.type)(
        **cfg.trainer,
        num_timesteps=dataset.num_img_timesteps,
        model_config=cfg.model,
        num_train_images=len(dataset.train_image_set),
        num_full_images=len(dataset.full_image_set),
        test_set_indices=dataset.test_timesteps,
        scene_aabb=dataset.get_aabb().reshape(2, 3),
        device=device,
    )

    ckpt_path = output_dir / "checkpoint_final.pth"
    t0_wall = time.time()
    if ckpt_path.exists():
        logger.info("Resuming existing OmniRe checkpoint %s ...", ckpt_path)
        trainer.resume_from_checkpoint(ckpt_path=str(ckpt_path), load_only_model=True)
        train_time_sec = 0.0
    else:
        trainer.init_gaussians_from_dataset(dataset=dataset)
        trainer.initialize_optimizer()
        pbar = tqdm(range(1, num_iters + 1), desc=f"OmniRe[{scene_idx:03d}]", mininterval=5.0)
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
            total_loss = sum(loss_dict.values())
            trainer.backward(loss_dict)
            trainer.postprocess_per_train_step(step=step)

            if step % 500 == 0 or step == 1:
                pbar.set_postfix(loss=f"{total_loss.item():.4f}")
                logger.info(
                    "OmniRe[%03d] step %d/%d | loss=%.4f",
                    scene_idx,
                    step,
                    num_iters,
                    total_loss.item(),
                )
        train_time_sec = time.time() - t0_wall
        trainer.save_checkpoint(log_dir=str(output_dir), save_only_model=True, is_final=True)
        logger.info("Saved OmniRe checkpoint to %s (train_time=%.1fs)", ckpt_path, train_time_sec)

    # Evaluate front-camera reconstruction quality (PSNR / SSIM) on the same frames as DGGT
    trainer.set_eval()
    front_psnrs, front_ssims = [], []
    with torch.no_grad():
        for t in range(total_frames):
            img_idx = t * 6 + 0  # cam 0 = CAM_FRONT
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

    # Render virtual Tesla Reality View drone chase camera (RGB + Metric Depth)
    chase_c2w, _, K_chase = generate_chase_camera_trajectory(ego_to_wds, chase_cfg)
    chase_inputs = build_chase_render_inputs(
        chase_c2w, K_chase, chase_cfg.width, chase_cfg.height, device=device
    )

    t_render0 = time.time()
    chase_rgb_list: List[np.ndarray] = []
    with torch.no_grad():
        for t, frame_data in enumerate(tqdm(chase_inputs, desc=f"OmniRe Chase[{scene_idx:03d}]")):
            outputs = trainer(
                image_infos=frame_data["image_infos"],
                camera_infos=frame_data["cam_infos"],
                novel_view=True,
            )
            rgb = outputs["rgb"].clamp(0.0, 1.0).cpu().numpy()
            rgb_u8 = (rgb * 255.0).astype(np.uint8)
            depth = outputs["depth"].squeeze(-1).cpu().numpy().astype(np.float32)
            opacity = outputs["opacity"].squeeze(-1).cpu().numpy().astype(np.float32)
            depth = np.where(opacity > 0.25, depth, 200.0).astype(np.float32)

            chase_rgb_list.append(rgb_u8)
            imageio.imwrite(output_dir / "chase_rgb" / f"{t:03d}.png", rgb_u8)
            np.save(output_dir / "chase_depth" / f"{t:03d}.npy", depth)

    render_time_sec = time.time() - t_render0
    imageio.mimwrite(str(output_dir / "chase_raw.mp4"), chase_rgb_list, fps=10, codec="libx264", quality=8)

    metrics = {
        "method": "OmniRe (6V End-to-End 4DGS Optimization)",
        "scene": f"{scene_idx:03d}",
        "num_frames": total_frames,
        "num_iters": num_iters,
        "downscale": downscale,
        "train_time_sec": round(train_time_sec, 2),
        "render_time_sec": round(render_time_sec, 2),
        "fps_render": round(total_frames / max(render_time_sec, 1e-3), 2),
        "front_psnr": round(float(np.mean(front_psnrs)), 3),
        "front_ssim": round(float(np.mean(front_ssims)), 4),
    }
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    logger.info("OmniRe finished scene %03d: %s", scene_idx, json.dumps(metrics))

    del trainer, dataset
    torch.cuda.empty_cache()
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train OmniRe 6V 4DGS and render chase views.")
    parser.add_argument("--processed_dir", type=Path, default=Path("data/nuscenes/processed_10Hz/mini"))
    parser.add_argument("--drivestudio_root", type=Path, default=Path("third_party/drivestudio"))
    parser.add_argument("--config_file", type=Path, default=Path("configs/omnire_nuscenes_6v.yaml"))
    parser.add_argument("--output_root", type=Path, default=Path("outputs/omnire"))
    parser.add_argument("--scenes", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--num_iters", type=int, default=8000)
    parser.add_argument("--downscale", type=int, default=3)
    parser.add_argument("--max_frames", type=int, default=80)
    args = parser.parse_args()

    for s in args.scenes:
        run_omnire_scene(
            scene_idx=s,
            processed_dir=args.processed_dir,
            drivestudio_root=args.drivestudio_root,
            config_file=args.config_file,
            output_dir=args.output_root / f"{s:03d}",
            num_iters=args.num_iters,
            downscale=args.downscale,
            max_frames=args.max_frames,
        )


if __name__ == "__main__":
    main()
