"""Route A vs Route B Generative Reality View Refiner Benchmark on PandaSet v16 (001 / 002 / 011).

Apples-to-apples comparison on identical clean v16 4DGS chase renders (`chase_raw.mp4`, 1280x720 30fps):
  - Baseline: v16 Pure Optical Zero-TAA Causal 4DGS
  - Route B : NVIDIA Difix3D+ (`nvidia/difix_ref`, 1-step 3DGS Image Fixer conditioned on real `front_cam.mp4`)
              + Upgraded Per-Pixel Phong PBR 3D Tesla Model 3 (live scene-adaptive IBL reflections)
  - Route A : Wan2.1-1.3B (`Wan-AI/Wan2.1-T2V-1.3B-Diffusers`, 3D Causal VAE + 3D Full-Temporal-Attention DiT)
              Video-to-Video Flow-Matching SDEdit across overlapping 61-frame chunks + DIS optical-flow 30fps
              + Upgraded PBR 3D Tesla Model 3 (both post-composited and end-to-end diffusion-fused on scene 001!)

Produces per-scene H.264 yuv420p videos, 2x2 synchronized comparison grids, JPG keyframes, and
objective temporal-silkiness / faithfulness metrics (`flow_warp_l1`, `hf_flicker`, `sharpness`, `ssim_vs_4dgs`).
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from tqdm import tqdm

from src.compat.torch_shims import install_difix_ref_shims
from src.render.chase_camera import ChaseCameraConfig, build_intrinsics, look_at_opencv
from src.render.ego_car_3d import build_tesla_model3_mesh, rasterize_tesla_ego_car

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


WAN_PROMPT = (
    "Photorealistic autonomous driving video in San Francisco daytime, crisp asphalt street "
    "with clean sharp lane markings, sleek realistic cars, detailed buildings and green trees, "
    "clear blue sky, natural California sunlight, ultra smooth cinematic camera motion, high detail"
)
WAN_NEG_PROMPT = (
    "blurry, gaussian splatting artifacts, floating blobs, spiky needles, jagged edges, "
    "distorted text, painterly, oil painting, flickering, jitter, noisy, low quality, cartoon"
)


def _transcode_h264(mp4_path: Path, crf: int = 17) -> None:
    if not mp4_path.exists():
        return
    tmp = mp4_path.with_suffix(".tmp.mp4")
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(mp4_path),
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", "-crf", str(crf),
            str(tmp),
        ],
        check=True,
    )
    tmp.replace(mp4_path)


def _read_video_rgb(path: Path) -> List[np.ndarray]:
    reader = imageio.get_reader(str(path))
    frames = [np.asarray(f)[:, :, :3].copy() for f in reader]
    reader.close()
    return frames


def _write_video_h264(path: Path, frames: List[np.ndarray], fps: int = 30, crf: int = 17) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(str(path), frames, fps=fps, codec="libx264", quality=8)
    _transcode_h264(path, crf=crf)


def _put_banner(img: np.ndarray, text: str, accent: Tuple[int, int, int] = (90, 210, 255)) -> np.ndarray:
    out = img.copy()
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
    x1, y1, x2, y2 = 14, 14, min(out.shape[1] - 14, 14 + tw + 26), 14 + th + 20
    sub = out[y1:y2, x1:x2].astype(np.float32)
    out[y1:y2, x1:x2] = np.clip(sub * 0.30 + np.array([14, 18, 26], dtype=np.float32) * 0.70, 0, 255).astype(np.uint8)
    cv2.rectangle(out, (x1, y1), (x2, y2), accent, 1, cv2.LINE_AA)
    cv2.putText(out, text, (x1 + 12, y2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (245, 250, 255), 2, cv2.LINE_AA)
    return out


def composite_pbr_ego_stream(
    frames: List[np.ndarray],
    chase_cfg: Optional[ChaseCameraConfig] = None,
    back_m: Optional[float] = None,
    height_m: Optional[float] = None,
) -> List[np.ndarray]:
    """Composite upgraded per-pixel Phong PBR 3D Tesla Model 3 (with live scene-adaptive IBL) onto chase frames."""
    cfg = chase_cfg or ChaseCameraConfig.gentle_reality_view()
    H, W = frames[0].shape[:2]
    b_m = back_m if back_m is not None else cfg.back_offset_m
    h_m = height_m if height_m is not None else cfg.height_m
    ego_to_wds = np.eye(4, dtype=np.float64)
    p_cam = np.array([-b_m, cfg.side_offset_m, h_m], dtype=np.float64)
    p_look = np.array([cfg.look_ahead_m, 0.0, cfg.look_height_m], dtype=np.float64)
    c2w = look_at_opencv(p_cam, p_look, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    w2c = np.linalg.inv(c2w)
    K = build_intrinsics(W, H, cfg.fov_deg)
    mesh = build_tesla_model3_mesh()

    out_frames: List[np.ndarray] = []
    for f in tqdm(frames, desc="PBR-Ego-Car", leave=False):
        canvas = f.copy()
        rasterize_tesla_ego_car(canvas, ego_to_wds, w2c, K, mesh, ssaa=2)
        out_frames.append(canvas)
    return out_frames


def interpolate_15fps_to_30fps_dis_flow(frames_15: List[np.ndarray], target_len: int) -> List[np.ndarray]:
    """Smoothly synthesize 30fps intermediate frames from 15fps Wan2.1 output using bidirectional DIS optical flow."""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    H, W = frames_15[0].shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    out: List[np.ndarray] = []
    for i in range(len(frames_15) - 1):
        f0 = frames_15[i]
        f1 = frames_15[i + 1]
        out.append(f0)
        g0 = cv2.cvtColor(f0, cv2.COLOR_RGB2GRAY)
        g1 = cv2.cvtColor(f1, cv2.COLOR_RGB2GRAY)
        flow_01 = dis.calc(g0, g1, None)
        flow_10 = dis.calc(g1, g0, None)
        # Warp both frames to exact midpoint t=0.5 and blend cleanly
        w0 = cv2.remap(f0.astype(np.float32), xx - 0.5 * flow_01[..., 0], yy - 0.5 * flow_01[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        w1 = cv2.remap(f1.astype(np.float32), xx - 0.5 * flow_10[..., 0], yy - 0.5 * flow_10[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        mid = np.clip(0.5 * (w0 + w1), 0, 255).astype(np.uint8)
        out.append(mid)
    out.append(frames_15[-1])
    if len(out) > target_len:
        out = out[:target_len]
    while len(out) < target_len:
        out.append(out[-1].copy())
    return out


def compute_video_quality_metrics(
    frames: List[np.ndarray],
    baseline_4dgs: List[np.ndarray],
) -> Dict[str, float]:
    """Compute objective temporal silkiness (optical-flow warp L1 + HF flicker) and 4DGS faithfulness."""
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    H, W = frames[0].shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    warp_errs, hf_flicks, sharp_vals, psnrs, ssims = [], [], [], [], []
    n = min(len(frames), len(baseline_4dgs))
    # Evaluate on every 2nd frame for fast accurate statistics across full 201-frame sequence
    for i in range(0, n, 2):
        f_cur = frames[i]
        b_cur = baseline_4dgs[i]
        if b_cur.shape != f_cur.shape:
            b_cur = cv2.resize(b_cur, (W, H), interpolation=cv2.INTER_AREA)
        f_f32 = f_cur.astype(np.float32) / 255.0
        b_f32 = b_cur.astype(np.float32) / 255.0
        psnrs.append(float(peak_signal_noise_ratio(b_f32, f_f32, data_range=1.0)))
        ssims.append(float(structural_similarity(b_f32, f_f32, channel_axis=2, data_range=1.0)))

        gray = cv2.cvtColor(f_cur, cv2.COLOR_RGB2GRAY)
        sharp_vals.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))

        if i >= 1:
            f_prev = frames[i - 1]
            g_prev = cv2.cvtColor(f_prev, cv2.COLOR_RGB2GRAY)
            # Backward flow: curr -> prev so we warp prev onto curr
            flow_cp = dis.calc(gray, g_prev, None)
            wx = xx + flow_cp[..., 0]
            wy = yy + flow_cp[..., 1]
            valid = (wx >= 2) & (wx < W - 3) & (wy >= 2) & (wy < H - 3)
            warped_prev = cv2.remap(
                f_prev.astype(np.float32) / 255.0, wx, wy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
            diff = np.abs(f_f32 - warped_prev)
            if valid.sum() > 1000:
                warp_errs.append(float(diff[valid].mean()))
                # High-frequency residual flicker (band-pass diff) captures boiling/shimmering!
                diff_blur = cv2.GaussianBlur(diff, (5, 5), 1.2)
                hf = np.abs(diff - diff_blur)
                hf_flicks.append(float(hf[valid].mean()))

    return {
        "flow_warp_l1": round(float(np.mean(warp_errs)), 5),
        "hf_boiling_l1": round(float(np.mean(hf_flicks)), 5),
        "laplacian_sharpness": round(float(np.mean(sharp_vals)), 2),
        "psnr_vs_4dgs": round(float(np.mean(psnrs)), 3),
        "ssim_vs_4dgs": round(float(np.mean(ssims)), 4),
    }


def run_route_b_difix(
    chase_frames: List[np.ndarray],
    front_frames: List[np.ndarray],
    difix3d_root: Path,
    proc_w: int = 1024,
    proc_h: int = 576,
    device: str = "cuda",
) -> Tuple[List[np.ndarray], float]:
    """Route B: Full-strength 1-step NVIDIA Difix3D+ (`nvidia/difix_ref`) on clean PandaSet v16 renders."""
    install_difix_ref_shims()
    src_dir = str(difix3d_root / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from pipeline_difix import DifixPipeline

    logger.info("Loading Route B: nvidia/difix_ref (1-step 3DGS Image Fixer @ %dx%d)...", proc_w, proc_h)
    pipe = DifixPipeline.from_pretrained("nvidia/difix_ref", trust_remote_code=True).to(device)
    pipe.set_progress_bar_config(disable=True)
    amp_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16

    orig_h, orig_w = chase_frames[0].shape[:2]
    n_c = len(chase_frames)
    n_f = len(front_frames)
    out_frames: List[np.ndarray] = []

    t0 = time.time()
    with torch.no_grad():
        for i, fr in enumerate(tqdm(chase_frames, desc="RouteB-Difix3D+")):
            fi = min(n_f - 1, int(round(i * (n_f - 1) / max(n_c - 1, 1))))
            pil_in = Image.fromarray(fr).resize((proc_w, proc_h), Image.Resampling.LANCZOS)
            pil_ref = Image.fromarray(front_frames[fi]).resize((proc_w, proc_h), Image.Resampling.LANCZOS)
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
            out_frames.append(np.asarray(pil_out, dtype=np.uint8)[:, :, :3])
    dt = time.time() - t0

    del pipe
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_frames, dt


class Wan21VideoRefiner:
    """Route A: True 3D Temporal-Attention Video Diffusion V2V Refiner (Wan2.1-T2V-1.3B Flow-Matching SDEdit)."""

    def __init__(self, model_id: str = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", device: str = "cuda") -> None:
        from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanPipeline

        self.device = device
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 16.0
        logger.info("Loading Route A: %s on %s (VRAM=%.1f GB)...", model_id, device, vram_gb)

        vae = AutoencoderKLWan.from_pretrained(model_id, subfolder="vae", torch_dtype=torch.float32)
        pipe = WanPipeline.from_pretrained(model_id, vae=vae, torch_dtype=torch.bfloat16)
        pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=3.0)
        if vram_gb < 34.0:
            pipe.enable_model_cpu_offload()
            logger.info("Enabled model CPU offload for Wan2.1-1.3B (VRAM=%.1f GB)", vram_gb)
        else:
            pipe.to(device)
        pipe.set_progress_bar_config(disable=False)
        self.pipe = pipe

        # Pre-encode fixed driving prompt & negative prompt once (reused across all chunks & scenes!)
        with torch.no_grad():
            self.prompt_embeds, self.neg_embeds = self.pipe.encode_prompt(
                prompt=WAN_PROMPT,
                negative_prompt=WAN_NEG_PROMPT,
                do_classifier_free_guidance=True,
                device=device,
                dtype=torch.bfloat16,
            )

    @torch.no_grad()
    def _denoise_chunk(
        self,
        chunk_rgb: List[np.ndarray],
        width: int = 832,
        height: int = 480,
        strength: float = 0.34,
        num_inference_steps: int = 28,
        guidance_scale: float = 5.0,
        seed: int = 42,
    ) -> List[np.ndarray]:
        """Encode video chunk with WanVAE -> Flow-Matching SDEdit from `strength` -> decode silky 3D-coherent video."""
        pipe = self.pipe
        device = self.device
        # Resize to exact Wan2.1 grid (multiples of 16)
        arr = np.stack(
            [cv2.resize(f, (width, height), interpolation=cv2.INTER_AREA) for f in chunk_rgb],
            axis=0,
        )  # [F, H, W, 3] uint8
        vid_t = torch.from_numpy(arr).permute(3, 0, 1, 2).unsqueeze(0).float() / 127.5 - 1.0  # [1, 3, F, H, W] in [-1, 1]

        # 1) Encode with 3D Causal WanVAE (float32 for crisp colors!)
        vae = pipe.vae
        vae.to(device)
        vid_t = vid_t.to(device=device, dtype=torch.float32)
        latents = vae.encode(vid_t).latent_dist.mode()
        latents_mean = torch.tensor(vae.config.latents_mean, device=device, dtype=torch.float32).view(1, vae.config.z_dim, 1, 1, 1)
        latents_std = 1.0 / torch.tensor(vae.config.latents_std, device=device, dtype=torch.float32).view(1, vae.config.z_dim, 1, 1, 1)
        z0 = (latents - latents_mean) * latents_std
        z0 = z0.to(dtype=torch.bfloat16)
        del vid_t, latents
        if torch.cuda.get_device_properties(0).total_memory / 1e9 < 34.0:
            vae.to("cpu")
            torch.cuda.empty_cache()

        # 2) Flow-Matching SDEdit initialization at t = strength
        pipe.scheduler.set_timesteps(num_inference_steps, device=device)
        timesteps = pipe.scheduler.timesteps
        init_idx = max(0, min(len(timesteps) - 2, int(round((1.0 - strength) * len(timesteps)))))
        t_start = timesteps[init_idx]
        sigma_start = float(t_start.item()) / float(pipe.scheduler.config.num_train_timesteps)
        run_timesteps = timesteps[init_idx:]

        gen = torch.Generator(device=device).manual_seed(seed)
        noise = torch.randn(z0.shape, generator=gen, device=device, dtype=torch.float32).to(torch.bfloat16)
        z = (1.0 - sigma_start) * z0 + sigma_start * noise

        # Sync scheduler step index to init_idx so UniPC steps cleanly from `t_start` -> 0
        if hasattr(pipe.scheduler, "_step_index"):
            pipe.scheduler._step_index = init_idx
        pipe.scheduler.model_outputs = [None] * pipe.scheduler.config.solver_order
        pipe.scheduler.timestep_list = [None] * pipe.scheduler.config.solver_order
        pipe.scheduler.lower_order_nums = 0
        pipe.scheduler.last_sample = None

        # 3) 3D Full-Temporal-Attention DiT denoising loop
        transformer = pipe.transformer
        transformer.to(device)
        p_emb = self.prompt_embeds.to(device)
        n_emb = self.neg_embeds.to(device)

        for t_step in tqdm(run_timesteps, desc=f"Wan2.1-SDEdit(s={strength:.2f})", leave=False):
            ts_in = t_step.expand(z.shape[0])
            noise_cond = transformer(
                hidden_states=z,
                timestep=ts_in,
                encoder_hidden_states=p_emb,
                return_dict=False,
            )[0]
            noise_uncond = transformer(
                hidden_states=z,
                timestep=ts_in,
                encoder_hidden_states=n_emb,
                return_dict=False,
            )[0]
            pred = noise_uncond + guidance_scale * (noise_cond - noise_uncond)
            z = pipe.scheduler.step(pred.float(), t_step, z.float(), return_dict=False)[0].to(torch.bfloat16)

        if torch.cuda.get_device_properties(0).total_memory / 1e9 < 34.0:
            transformer.to("cpu")
            torch.cuda.empty_cache()

        # 4) Decode with 3D Causal WanVAE
        vae.to(device)
        z_dec = z.float() / latents_std + latents_mean
        dec = vae.decode(z_dec, return_dict=False)[0]  # [1, 3, F, H, W] in [-1, 1]
        dec_u8 = ((dec[0].clamp(-1.0, 1.0) + 1.0) * 127.5).permute(1, 2, 3, 0).cpu().numpy().astype(np.uint8)
        del z_dec, dec, z, z0
        if torch.cuda.get_device_properties(0).total_memory / 1e9 < 34.0:
            vae.to("cpu")
            torch.cuda.empty_cache()
        return [dec_u8[i] for i in range(dec_u8.shape[0])]

    def refine_video(
        self,
        frames_30fps: List[np.ndarray],
        width: int = 832,
        height: int = 480,
        chunk_len: int = 61,
        chunk_stride: int = 40,
        strength: float = 0.34,
        num_inference_steps: int = 28,
        guidance_scale: float = 5.0,
    ) -> Tuple[List[np.ndarray], float]:
        """Process 201-frame 30fps video via 15fps overlapping 61-frame Wan2.1 chunks + DIS optical-flow 30fps."""
        t0 = time.time()
        orig_h, orig_w = frames_30fps[0].shape[:2]
        n_orig = len(frames_30fps)

        # Subsample 30fps -> 15fps (exact 101 frames from 201 frames)
        frames_15 = frames_30fps[::2]
        n15 = len(frames_15)

        # Build overlapping chunks of length `chunk_len` (4k+1 required by WanVAE!)
        starts = list(range(0, max(1, n15 - chunk_len + 1), chunk_stride))
        if starts[-1] + chunk_len < n15:
            starts.append(max(0, n15 - chunk_len))

        acc = np.zeros((n15, height, width, 3), dtype=np.float32)
        wsum = np.zeros((n15, 1, 1, 1), dtype=np.float32)

        for ci, s in enumerate(starts):
            e = min(n15, s + chunk_len)
            sub = list(frames_15[s:e])
            # Pad to 4k+1 if ever needed
            orig_sub_len = len(sub)
            while (len(sub) - 1) % 4 != 0:
                sub.append(sub[-1])
            logger.info("Wan2.1 chunk %d/%d: frames_15[%d..%d] (len=%d)", ci + 1, len(starts), s, e - 1, len(sub))
            den = self._denoise_chunk(
                sub,
                width=width,
                height=height,
                strength=strength,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                seed=42,
            )[:orig_sub_len]
            # Smooth raised-cosine temporal crossfade weight on overlap boundaries -> ZERO chunk seam!
            L = orig_sub_len
            wt = np.ones(L, dtype=np.float32)
            ov = max(1, chunk_len - chunk_stride)
            if ci > 0:
                k = min(ov, L)
                wt[:k] = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, k, dtype=np.float32)))
            if ci < len(starts) - 1:
                k = min(ov, L)
                wt[-k:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, k, dtype=np.float32)))
            wt = np.maximum(wt, 1e-3)
            for j in range(L):
                acc[s + j] += den[j].astype(np.float32) * wt[j]
                wsum[s + j] += wt[j]

        merged_15 = [
            cv2.resize(np.clip(acc[i] / wsum[i], 0, 255).astype(np.uint8), (orig_w, orig_h), interpolation=cv2.INTER_LANCZOS4)
            for i in range(n15)
        ]
        # Smooth DIS bidirectional optical-flow upsampling 15fps -> 30fps!
        out_30 = interpolate_15fps_to_30fps_dis_flow(merged_15, target_len=n_orig)
        return out_30, time.time() - t0


def build_2x2_ab_comparison(
    out_mp4: Path,
    out_kf_dir: Path,
    sid: str,
    base_frames: List[np.ndarray],
    route_b_frames: List[np.ndarray],
    route_a_frames: List[np.ndarray],
    route_a_rv_frames: List[np.ndarray],
    fps: int = 30,
) -> None:
    """Build synchronized 2x2 1440p comparison: v16 4DGS | Route B Difix3D+ | Route A Wan2.1 | Route A + PBR Ego."""
    out_kf_dir.mkdir(parents=True, exist_ok=True)
    H, W = base_frames[0].shape[:2]
    n = min(len(base_frames), len(route_b_frames), len(route_a_frames), len(route_a_rv_frames))
    kf_map = {min(n - 1, int(n * f)): tag for f, tag in [(0.15, "early"), (0.50, "mid"), (0.85, "late")]}

    writer = imageio.get_writer(str(out_mp4), fps=fps, codec="libx264", quality=8)
    try:
        for i in tqdm(range(n), desc=f"Build-2x2[{sid}]"):
            tl = _put_banner(base_frames[i], f"Baseline: v16 Pure 4DGS (Zero-TAA) | PandaSet {sid}", (150, 175, 200))
            tr = _put_banner(route_b_frames[i], "Route B: NVIDIA Difix3D+ (1-Step Image Fixer)", (255, 190, 90))
            bl = _put_banner(route_a_frames[i], "Route A: Wan2.1-1.3B (3D Video Diffusion World)", (90, 235, 165))
            br = _put_banner(route_a_rv_frames[i], "Route A + Per-Pixel Phong PBR Tesla Reality View", (80, 195, 255))
            grid = np.concatenate([np.concatenate([tl, tr], axis=1), np.concatenate([bl, br], axis=1)], axis=0)
            cv2.line(grid, (W, 0), (W, H * 2), (60, 80, 105), 2)
            cv2.line(grid, (0, H), (W * 2, H), (60, 80, 105), 2)
            writer.append_data(grid)
            if i in kf_map:
                tag = kf_map[i]
                imageio.imwrite(out_kf_dir / f"pandaset_{sid}_ab_2x2_{tag}.jpg", grid, quality=91)
                imageio.imwrite(out_kf_dir / f"pandaset_{sid}_route_a_wan21_world_{tag}.jpg", route_a_frames[i], quality=93)
                imageio.imwrite(out_kf_dir / f"pandaset_{sid}_route_b_difix_world_{tag}.jpg", route_b_frames[i], quality=93)
                imageio.imwrite(out_kf_dir / f"pandaset_{sid}_route_a_pbr_rv_{tag}.jpg", route_a_rv_frames[i], quality=93)
    finally:
        writer.close()
    _transcode_h264(out_mp4, crf=18)


def main() -> None:
    parser = argparse.ArgumentParser(description="Route A (Wan2.1 Video Diffusion) vs Route B (Difix3D+) Benchmark.")
    parser.add_argument("--work_dir", type=Path, default=Path("/dev/shm/realityview"))
    parser.add_argument("--scenes", type=str, nargs="+", default=["001", "002", "011"])
    parser.add_argument("--wan_strength", type=float, default=0.34)
    parser.add_argument("--wan_steps", type=int, default=28)
    parser.add_argument("--wan_w", type=int, default=832)
    parser.add_argument("--wan_h", type=int, default=480)
    parser.add_argument("--run_fused_car_scene", type=str, default="001")
    args = parser.parse_args()

    w = args.work_dir
    v16_root = w / "outputs" / "pandaset_v16"
    out_root = w / "outputs" / "gen_refiner_ab"
    out_root.mkdir(parents=True, exist_ok=True)
    difix_root = w / "third_party" / "difix3d"
    if not (difix_root / "src" / "pipeline_difix.py").exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/nv-tlabs/Difix3D.git", str(difix_root)], check=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    chase_cfg = ChaseCameraConfig.gentle_reality_view()

    # Load all clip frames into RAM (only ~1 GB for 3 clips)
    scene_base: Dict[str, List[np.ndarray]] = {}
    scene_front: Dict[str, List[np.ndarray]] = {}
    for sid in args.scenes:
        scene_base[sid] = _read_video_rgb(v16_root / sid / "chase_raw.mp4")
        scene_front[sid] = _read_video_rgb(v16_root / sid / "front_cam.mp4")
        logger.info("Loaded PandaSet %s: chase=%d frames (%dx%d), front=%d frames", sid, len(scene_base[sid]), scene_base[sid][0].shape[1], scene_base[sid][0].shape[0], len(scene_front[sid]))

    # =========================================================================
    # STAGE 1: Route B — NVIDIA Difix3D+ (`nvidia/difix_ref`) across all scenes
    # =========================================================================
    route_b_results: Dict[str, Tuple[List[np.ndarray], float]] = {}
    for sid in args.scenes:
        s_out = out_root / sid
        s_out.mkdir(parents=True, exist_ok=True)
        rb_frames, rb_time = run_route_b_difix(scene_base[sid], scene_front[sid], difix_root, device=device)
        route_b_results[sid] = (rb_frames, rb_time)
        _write_video_h264(s_out / "route_b_difix_world.mp4", rb_frames, fps=30)
        rb_pbr = composite_pbr_ego_stream(rb_frames, chase_cfg=chase_cfg)
        _write_video_h264(s_out / "route_b_difix_pbr_rv.mp4", rb_pbr, fps=30)
        imageio.imwrite(s_out / "route_b_difix_pbr_rv_mid.jpg", rb_pbr[len(rb_pbr) // 2], quality=93)

    # =========================================================================
    # STAGE 2: Route A — Wan2.1-1.3B 3D Video Diffusion across all scenes
    # =========================================================================
    wan = Wan21VideoRefiner(model_id="Wan-AI/Wan2.1-T2V-1.3B-Diffusers", device=device)
    all_metrics: List[Dict] = []

    for sid in args.scenes:
        s_out = out_root / sid
        base_f = scene_base[sid]
        rb_f, rb_time = route_b_results[sid]

        ra_f, ra_time = wan.refine_video(
            base_f,
            width=args.wan_w,
            height=args.wan_h,
            chunk_len=61,
            chunk_stride=40,
            strength=args.wan_strength,
            num_inference_steps=args.wan_steps,
            guidance_scale=5.0,
        )
        _write_video_h264(s_out / "route_a_wan21_world.mp4", ra_f, fps=30)

        # Upgraded Per-Pixel Phong PBR 3D Tesla Model 3 composited onto silky Wan2.1 world!
        ra_pbr = composite_pbr_ego_stream(ra_f, chase_cfg=chase_cfg)
        _write_video_h264(s_out / "route_a_wan21_pbr_rv.mp4", ra_pbr, fps=30)

        # Bonus Tesla FSD v15 Style Test on `run_fused_car_scene`: run Wan2.1 jointly on PBR Car + World!
        fused_metrics = None
        if sid == args.run_fused_car_scene:
            logger.info("Running Tesla-style End-to-End Fused-Car Video Diffusion bonus test on scene %s...", sid)
            base_with_pbr = composite_pbr_ego_stream(base_f, chase_cfg=chase_cfg)
            ra_fused, fused_time = wan.refine_video(
                base_with_pbr,
                width=args.wan_w,
                height=args.wan_h,
                chunk_len=61,
                chunk_stride=40,
                strength=max(0.24, args.wan_strength - 0.06),
                num_inference_steps=args.wan_steps,
                guidance_scale=5.0,
            )
            _write_video_h264(s_out / "route_a_wan21_fused_car_rv.mp4", ra_fused, fps=30)
            imageio.imwrite(s_out / "route_a_wan21_fused_car_rv_mid.jpg", ra_fused[len(ra_fused) // 2], quality=93)
            fused_metrics = compute_video_quality_metrics(ra_fused, base_with_pbr)
            fused_metrics["infer_time_sec"] = round(fused_time, 2)

        # Build 2x2 synchronized comparison video & keyframes
        build_2x2_ab_comparison(
            out_mp4=out_root / f"pandaset_{sid}_ab_compare_2x2.mp4",
            out_kf_dir=out_root / "keyframes",
            sid=sid,
            base_frames=base_f,
            route_b_frames=rb_f,
            route_a_frames=ra_f,
            route_a_rv_frames=ra_pbr,
            fps=30,
        )

        m_base = compute_video_quality_metrics(base_f, base_f)
        m_rb = compute_video_quality_metrics(rb_f, base_f)
        m_rb["infer_time_sec"] = round(rb_time, 2)
        m_rb["fps"] = round(len(rb_f) / max(rb_time, 1e-3), 2)
        m_ra = compute_video_quality_metrics(ra_f, base_f)
        m_ra["infer_time_sec"] = round(ra_time, 2)
        m_ra["fps"] = round(len(ra_f) / max(ra_time, 1e-3), 2)

        scene_m = {
            "scene": sid,
            "num_frames": len(base_f),
            "wan_strength": args.wan_strength,
            "wan_res": f"{args.wan_w}x{args.wan_h}",
            "baseline_v16_4dgs": m_base,
            "route_b_difix3d_plus": m_rb,
            "route_a_wan21_video_diffusion": m_ra,
        }
        if fused_metrics is not None:
            scene_m["route_a_wan21_fused_car_bonus"] = fused_metrics
        all_metrics.append(scene_m)
        (s_out / "metrics.json").write_text(json.dumps(scene_m, indent=2))
        logger.info("Scene %s A/B metrics: %s", sid, json.dumps(scene_m))

    agg_p = out_root / "gen_refiner_ab_metrics.json"
    agg_p.write_text(json.dumps(all_metrics, indent=2))
    logger.info("ALL ROUTE A vs ROUTE B EXPERIMENTS COMPLETED! Metrics -> %s", agg_p)


if __name__ == "__main__":
    main()
