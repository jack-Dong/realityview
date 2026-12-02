"""Temporally Consistent 1-Step Difix Refinement using 3D Depth-Guided Reprojection.

Eliminates per-frame 2D diffusion "boiling / flickering" by combining:
  1. Deterministic fixed latent seed across frames.
  2. Exact 3D geometric reprojection (warping frame t-1 -> frame t using known
     metric chase-camera poses and 4DGS metric depth maps).
  3. Disocclusion + photometric consistency masking (so moving cars and newly
     revealed edges NEVER ghost, while static roads/buildings/trees lock smoothly).
  4. Tesla-inspired Warm-Start pre-blend before 1-step Difix + light post-Difix
     temporal consistency EMA on strictly consistent static pixels.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def warp_prev_frame_3d(
    prev_rgb: np.ndarray,
    prev_depth: np.ndarray,
    curr_depth: np.ndarray,
    c2w_curr: np.ndarray,
    w2c_prev: np.ndarray,
    K: np.ndarray,
    depth_tol_m: float = 0.85,
) -> Tuple[np.ndarray, np.ndarray]:
    """Warp `prev_rgb` into current frame's pixel grid via exact 3D depth reprojection.

    Args:
        prev_rgb:   [H, W, 3] float32 in [0, 1]
        prev_depth: [H, W] float32 metric depth (m) at frame t-1
        curr_depth: [H, W] float32 metric depth (m) at frame t
        c2w_curr:   [4, 4] OpenCV cam_to_world at frame t
        w2c_prev:   [4, 4] OpenCV world_to_cam at frame t-1
        K:          [3, 3] pinhole intrinsics

    Returns:
        warped_rgb: [H, W, 3] float32 in [0, 1]
        valid_mask: [H, W] float32 in [0, 1] (1 = geometrically consistent static pixel)
    """
    H, W = curr_depth.shape
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

    # Back-project current frame pixels to 3D in current camera coordinates
    u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    z = curr_depth.astype(np.float32)
    is_sky = z >= 140.0
    valid_z = (z > 0.4) & (~is_sky)

    # For finite geometry use metric depth z; for infinite sky use pure rotational warp (z_eff=1, t=0)
    z_eff = np.where(is_sky, 1.0, z)
    x_c = (u + 0.5 - cx) * z_eff / fx
    y_c = (v + 0.5 - cy) * z_eff / fy

    # Relative transform: current cam -> previous cam
    T_curr_to_prev = (w2c_prev @ c2w_curr).astype(np.float32)
    R = T_curr_to_prev[:3, :3]
    t = T_curr_to_prev[:3, 3]
    t_scale = np.where(is_sky, 0.0, 1.0).astype(np.float32)

    x_p = R[0, 0] * x_c + R[0, 1] * y_c + R[0, 2] * z_eff + t[0] * t_scale
    y_p = R[1, 0] * x_c + R[1, 1] * y_c + R[1, 2] * z_eff + t[1] * t_scale
    z_p = R[2, 0] * x_c + R[2, 1] * y_c + R[2, 2] * z_eff + t[2] * t_scale

    z_p_safe = np.where(z_p > 0.2, z_p, 0.2)
    map_x = (fx * (x_p / z_p_safe) + cx - 0.5).astype(np.float32)
    map_y = (fy * (y_p / z_p_safe) + cy - 0.5).astype(np.float32)

    in_img = (
        (z_p > 0.2)
        & (map_x >= 1.0)
        & (map_x <= W - 2.0)
        & (map_y >= 1.0)
        & (map_y <= H - 2.0)
    )
    in_bounds = valid_z & (z_p > 0.3) & in_img

    warped_rgb = cv2.remap(
        prev_rgb.astype(np.float32),
        map_x,
        map_y,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    warped_rgb = np.clip(warped_rgb, 0.0, 1.0)
    warped_prev_depth = cv2.remap(
        prev_depth.astype(np.float32),
        map_x,
        map_y,
        interpolation=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=200.0,
    )

    # Geometric depth consistency check (finite scene) + infinite-distance rotational sky consistency
    depth_diff = np.abs(z_p - warped_prev_depth)
    rel_tol = np.maximum(depth_tol_m, 0.06 * z_p)
    geo_valid = (in_bounds & (depth_diff < rel_tol)) | (is_sky & in_img & (warped_prev_depth >= 140.0))
    return warped_rgb, geo_valid.astype(np.float32)


def run_temporal_difix(
    raw_rgb_frames: List[np.ndarray],
    depth_frames: List[np.ndarray],
    chase_c2w: np.ndarray,
    chase_w2c: np.ndarray,
    K_chase: np.ndarray,
    difix_ckpt: Path,
    dggt_root: Path,
    pre_warm_alpha: float = 0.22,
    post_ema_alpha: float = 0.38,
    color_sigma: float = 0.09,
    device: str = "cuda",
) -> List[np.ndarray]:
    """Run temporally consistent 1-step Difix refinement across a chase-camera sequence."""
    if str(dggt_root) not in sys.path:
        sys.path.insert(0, str(dggt_root))
    from third_party.difix.src.model import Difix

    logger.info("Loading Temporal Difix (1-step SD-Turbo) from %s ...", difix_ckpt)
    difix = Difix(pretrained_path=str(difix_ckpt), timestep=199, mv_unet=False)
    difix.set_eval()
    difix.sched.set_timesteps(1, device=device)
    difix.sched.timesteps = torch.tensor([difix.timesteps.item()], device=device)

    refined_frames: List[np.ndarray] = []
    prev_out_f32: np.ndarray | None = None
    prev_raw_f32: np.ndarray | None = None
    prev_depth: np.ndarray | None = None

    with torch.no_grad():
        for t in tqdm(range(len(raw_rgb_frames)), desc="Temporal Difix"):
            raw_f32 = raw_rgb_frames[t].astype(np.float32) / 255.0
            curr_depth = depth_frames[t]
            orig_h, orig_w = raw_f32.shape[:2]

            # 1) 3D geometric reprojection from t-1 -> t
            if t > 0 and prev_out_f32 is not None and prev_raw_f32 is not None and prev_depth is not None:
                warped_out, geo_mask = warp_prev_frame_3d(
                    prev_out_f32, prev_depth, curr_depth, chase_c2w[t], chase_w2c[t - 1], K_chase
                )
                warped_raw, _ = warp_prev_frame_3d(
                    prev_raw_f32, prev_depth, curr_depth, chase_c2w[t], chase_w2c[t - 1], K_chase
                )
                # Photometric consistency weight: drops smoothly to 0 on moving vehicles / disocclusions
                raw_diff = np.abs(raw_f32 - warped_raw).mean(axis=-1)
                photo_w = np.exp(-((raw_diff / color_sigma) ** 2))
                cons_w = geo_mask * photo_w
                # Soft spatial feathering to avoid hard mask seams
                cons_w = cv2.GaussianBlur(cons_w.astype(np.float32), (5, 5), 1.0)
                cons_w3 = cons_w[..., None]

                # Warm-start pre-blend into Difix input on consistent static background pixels
                difix_in_f32 = np.clip(
                    raw_f32 * (1.0 - pre_warm_alpha * cons_w3) + warped_out * (pre_warm_alpha * cons_w3),
                    0.0,
                    1.0,
                )
            else:
                warped_out = None
                cons_w3 = None
                difix_in_f32 = raw_f32

            # 2) Deterministic 1-step Difix inference
            torch.manual_seed(42)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(42)

            new_h = ((orig_h + 7) // 8) * 8
            new_w = ((orig_w + 7) // 8) * 8
            pil_in = Image.fromarray((difix_in_f32 * 255.0).astype(np.uint8))
            if (new_h, new_w) != (orig_h, orig_w):
                pil_in = pil_in.resize((new_w, new_h), Image.Resampling.LANCZOS)

            pil_out = difix.sample(pil_in, width=new_w, height=new_h, prompt="remove degradation")
            if (new_h, new_w) != (orig_h, orig_w):
                pil_out = pil_out.resize((orig_w, orig_h), Image.Resampling.LANCZOS)
            difix_out_f32 = np.asarray(pil_out, dtype=np.float32) / 255.0

            # 3) Post-Difix disocclusion-aware temporal EMA on strictly consistent pixels
            if warped_out is not None and cons_w3 is not None:
                # Re-check photometric agreement after Difix so moving objects never smear
                post_diff = np.abs(difix_out_f32 - warped_out).mean(axis=-1, keepdims=True)
                post_gate = np.exp(-((post_diff / (color_sigma * 1.4)) ** 2))
                ema_w = post_ema_alpha * cons_w3 * post_gate
                final_f32 = np.clip(difix_out_f32 * (1.0 - ema_w) + warped_out * ema_w, 0.0, 1.0)
            else:
                final_f32 = difix_out_f32

            final_u8 = (final_f32 * 255.0).astype(np.uint8)
            refined_frames.append(final_u8)

            prev_out_f32 = final_f32
            prev_raw_f32 = raw_f32
            prev_depth = curr_depth

    del difix
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return refined_frames


def run_temporal_difix_ref(
    raw_rgb_frames: List[np.ndarray],
    ref_front_frames: List[np.ndarray],
    depth_frames: List[np.ndarray],
    chase_c2w: np.ndarray,
    chase_w2c: np.ndarray,
    K_chase: np.ndarray,
    difix3d_root: Path,
    model_id: str = "nvidia/difix_ref",
    ref_refresh_stride: int = 1,
    pre_warm_alpha: float = 0.24,
    post_ema_alpha: float = 0.34,
    color_sigma: float = 0.095,
    far_sharpen_strength: float = 0.42,
    device: str = "cuda",
) -> List[np.ndarray]:
    """High-definition 720p reference-conditioned NVIDIA Difix3D+ (`nvidia/difix_ref`) with zero-blur bicubic 3D warp.

    Always conditions MV-UNet on the crisp real 1600x900 FRONT camera photo so distant
    buildings, traffic, and road markings stay razor-sharp without recursive blur accumulation,
    while bicubic 3D depth+rotational-sky reprojection warm-start & disocclusion-gated EMA
    maintain rock-solid 30 FPS temporal stability.
    """
    from src.compat.torch_shims import install_difix_ref_shims

    install_difix_ref_shims()
    src_dir = str(difix3d_root / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from pipeline_difix import DifixPipeline

    logger.info("Loading NVIDIA reference-conditioned Difix3D+ (%s) ...", model_id)
    pipe = DifixPipeline.from_pretrained(model_id, trust_remote_code=True)
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    refined_frames: List[np.ndarray] = []
    prev_out_f32: np.ndarray | None = None
    prev_raw_f32: np.ndarray | None = None
    prev_depth: np.ndarray | None = None

    with torch.no_grad():
        for t in tqdm(range(len(raw_rgb_frames)), desc="Temporal Difix-Ref"):
            raw_f32 = raw_rgb_frames[t].astype(np.float32) / 255.0
            curr_depth = depth_frames[t]
            orig_h, orig_w = raw_f32.shape[:2]

            # 1) 3D geometric reprojection from t-1 -> t
            if t > 0 and prev_out_f32 is not None and prev_raw_f32 is not None and prev_depth is not None:
                warped_out, geo_mask = warp_prev_frame_3d(
                    prev_out_f32, prev_depth, curr_depth, chase_c2w[t], chase_w2c[t - 1], K_chase
                )
                warped_raw, _ = warp_prev_frame_3d(
                    prev_raw_f32, prev_depth, curr_depth, chase_c2w[t], chase_w2c[t - 1], K_chase
                )
                raw_diff = np.abs(raw_f32 - warped_raw).mean(axis=-1)
                photo_w = np.exp(-((raw_diff / color_sigma) ** 2))
                cons_w = geo_mask * photo_w
                cons_w = cv2.GaussianBlur(cons_w.astype(np.float32), (5, 5), 1.0)
                cons_w3 = cons_w[..., None]

                difix_in_f32 = np.clip(
                    raw_f32 * (1.0 - pre_warm_alpha * cons_w3) + warped_out * (pre_warm_alpha * cons_w3),
                    0.0,
                    1.0,
                )
            else:
                warped_out = None
                cons_w3 = None
                difix_in_f32 = raw_f32

            # 2) Sharp 1-step NVIDIA Difix-Ref always grounded on crisp real FRONT camera photo
            new_h = ((orig_h + 7) // 8) * 8
            new_w = ((orig_w + 7) // 8) * 8
            pil_in = Image.fromarray((difix_in_f32 * 255.0).astype(np.uint8))
            pil_ref = Image.fromarray(ref_front_frames[t])
            if pil_in.size != (new_w, new_h):
                pil_in = pil_in.resize((new_w, new_h), Image.Resampling.LANCZOS)
            if pil_ref.size != (new_w, new_h):
                pil_ref = pil_ref.resize((new_w, new_h), Image.Resampling.LANCZOS)

            gen = torch.Generator(device).manual_seed(42)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device == "cuda")):
                pil_out = pipe(
                    prompt="remove degradation",
                    image=pil_in,
                    ref_image=pil_ref,
                    num_inference_steps=1,
                    timesteps=[199],
                    guidance_scale=0.0,
                    generator=gen,
                ).images[0]

            if pil_out.size != (orig_w, orig_h):
                pil_out = pil_out.resize((orig_w, orig_h), Image.Resampling.LANCZOS)
            difix_out_f32 = np.asarray(pil_out, dtype=np.float32) / 255.0

            # 3) Post-Difix disocclusion-aware bicubic temporal EMA (moderate weight prevents blur!)
            if warped_out is not None and cons_w3 is not None:
                post_diff = np.abs(difix_out_f32 - warped_out).mean(axis=-1, keepdims=True)
                post_gate = np.exp(-((post_diff / (color_sigma * 1.45)) ** 2))
                ema_w = post_ema_alpha * cons_w3 * post_gate
                final_f32 = np.clip(difix_out_f32 * (1.0 - ema_w) + warped_out * ema_w, 0.0, 1.0)
            else:
                final_f32 = difix_out_f32

            # 4) Depth-aware far-field micro-detail restoration (crisp buildings/cars/trees at z > 18m!)
            if far_sharpen_strength > 0.0:
                far_w = np.clip((curr_depth.astype(np.float32) - 16.0) / 36.0, 0.0, 1.0)
                far_w = np.where(curr_depth < 180.0, far_w, 0.25)[..., None]
                blur_f32 = cv2.GaussianBlur(final_f32, (0, 0), sigmaX=1.15)
                detail = final_f32 - blur_f32
                final_f32 = np.clip(final_f32 + (far_sharpen_strength * far_w) * detail, 0.0, 1.0)

            final_u8 = (final_f32 * 255.0).astype(np.uint8)
            refined_frames.append(final_u8)

            prev_out_f32 = final_f32
            prev_raw_f32 = raw_f32
            prev_depth = curr_depth

    del pipe
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return refined_frames
