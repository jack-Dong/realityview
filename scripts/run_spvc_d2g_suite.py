"""Unified SPVC (Wan2.2-Fun-A14B-Control) + Drive2Gauss + DriveRender-Lite benchmark on PandaSet 001/002/011.

Runs memory-safe FP8 CPU offload (~34GB RAM, ~34GB VRAM on 48GB A40) in a SINGLE model load across:
  - Route C1: v16 Pure 4DGS + SPVC Panoptic-Fix (world & PBR 3D Tesla ego car fusion)
  - Route C2: v16 Pure 4DGS + SPVC Structured NVS-Fix (3D BBox + relative camera pose)
  - Route D:  Drive2Gauss Feed-Forward 4DGS + SPVC Structured NVS-Fix
  - Route E:  DriveRender-Lite (64-beam Colored LiDAR Projection, ZERO 4DGS) + SPVC Structured NVS-Fix
"""

from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim_fn

os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = "/workspace/models"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

sys.path.insert(0, "/workspace/SPVC")
sys.path.insert(0, "/workspace/realityview")

from diffsynth.core.loader.config import ModelConfig
from diffsynth.models.camera_pose_encoder import load_camera_pose_encoder
from diffsynth.pipelines.wan_video import WanVideoPipeline
from diffsynth.utils.data import VideoData, save_video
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

PREP_ROOT = Path("/workspace/exp_out/prepared")
OUT_ROOT = Path("/workspace/exp_out/spvc_suite")
W_OUT, H_OUT, N_FRAMES, FPS = 800, 464, 25, 10
STEPS = 25


def rss_gb() -> float:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024 / 1024
    return 0.0


def load_frames_pil(path: Path):
    vd = VideoData(str(path), height=H_OUT, width=W_OUT)
    return [vd[i] for i in range(N_FRAMES)]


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
    return frs[:N_FRAMES]


def compute_video_metrics(frames_u8, ref_frames_u8):
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    H, W = frames_u8[0].shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    warps, hfs, laps, psnrs, ssims = [], [], [], [], []
    for i, fr in enumerate(frames_u8):
        g = cv2.cvtColor(fr, cv2.COLOR_RGB2GRAY)
        laps.append(float(cv2.Laplacian(g, cv2.CV_64F).var()))
        ref = ref_frames_u8[min(i, len(ref_frames_u8) - 1)]
        mse = float(np.mean((fr.astype(np.float32) / 255.0 - ref.astype(np.float32) / 255.0) ** 2))
        psnrs.append(float("inf") if mse < 1e-10 else -10.0 * math.log10(mse))
        ssims.append(float(ssim_fn(fr, ref, channel_axis=-1, data_range=255)))
        if i > 0:
            prev = frames_u8[i - 1]
            g0 = cv2.cvtColor(prev, cv2.COLOR_RGB2GRAY)
            flow = dis.calc(g, g0, None)
            map_x = (xx + flow[..., 0]).astype(np.float32)
            map_y = (yy + flow[..., 1]).astype(np.float32)
            warped = cv2.remap(prev, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            valid = (map_x >= 1) & (map_x <= W - 2) & (map_y >= 1) & (map_y <= H - 2)
            if valid.any():
                diff = np.abs(fr.astype(np.float32) - warped.astype(np.float32)) / 255.0
                warps.append(float(diff[valid].mean()))
                hp_cur = fr.astype(np.float32) - cv2.GaussianBlur(fr.astype(np.float32), (0, 0), 1.5)
                hp_w = warped.astype(np.float32) - cv2.GaussianBlur(warped.astype(np.float32), (0, 0), 1.5)
                hfs.append(float((np.abs(hp_cur - hp_w) / 255.0)[valid].mean()))
    return {
        "flow_warp_l1": round(float(np.mean(warps)), 5),
        "hf_boiling_l1": round(float(np.mean(hfs)), 5),
        "laplacian_sharpness": round(float(np.mean(laps)), 2),
        "psnr_vs_v16": round(float(np.mean(psnrs)), 3) if np.isfinite(psnrs[0]) else None,
        "ssim_vs_v16": round(float(np.mean(ssims)), 4),
    }


def composite_pbr_ego(world_frames, meta_path: Path):
    meta = np.load(meta_path)
    ego_to_wds = meta["ego_to_wds"]
    chase_c2w_wds = meta["chase_c2w_wds"]
    K = meta["chase_K"]
    mesh = build_tesla_model3_mesh()
    out = []
    for k, fr in enumerate(world_frames):
        c = fr.copy()
        w2c = np.linalg.inv(chase_c2w_wds[k])
        rasterize_tesla_ego_car(c, ego_to_wds[k], w2c, K, mesh, ssaa=2)
        out.append(c)
    return out


def write_h264(path: Path, frames, fps: int = 10):
    w = imageio.get_writer(str(path), fps=fps, codec="libx264", quality=8)
    for fr in frames:
        w.append_data(fr)
    w.close()


def add_label(img, text: str, bg=(15, 23, 42)):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (W_OUT, 32), bg, -1)
    cv2.putText(out, text, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (248, 250, 252), 2, cv2.LINE_AA)
    return out


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    t_load = time.time()
    print("Loading SPVC Wan2.2-Fun-A14B-Control ONCE with FP8 CPU offload...", flush=True)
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
    load_camera_pose_encoder(pipe, "/workspace/spvc_ckpts/spvc_high_noise.safetensors", device="cuda", dtype=torch.bfloat16)
    gc.collect()
    torch.cuda.empty_cache()
    print(f"SPVC Pipeline + LoRAs + CameraPoseEncoder READY in {time.time()-t_load:.1f}s | RSS={rss_gb():.2f} GB", flush=True)

    # Ordered queue: PandaSet 002 hero comparison FIRST, then 001 & 011 core 3-way routes!
    # Note: Clean Panoptic-Fix (control + front_cam ref) avoids wireframe bleed on PandaSet (no nuScenes HDMap) and runs 1.5x faster!
    jobs = [
        # --- PandaSet 002 ---
        ("002", "route_c1_v16_panoptic", "v16_chase_25f.mp4", False, False),
        ("002", "route_c1_v16_pbr_ego_fused", "v16_chase_pbr_ego_25f.mp4", False, True),
        ("002", "route_c2_v16_structured", "v16_chase_25f.mp4", True, False),
        ("002", "route_d_drive2gauss_spvc", "d2g_chase_25f.mp4", False, False),
        ("002", "route_e_driverender_lite_spvc", "lidar_proj_chase_25f.mp4", False, False),
        # --- PandaSet 001 ---
        ("001", "route_c1_v16_panoptic", "v16_chase_25f.mp4", False, False),
        ("001", "route_d_drive2gauss_spvc", "d2g_chase_25f.mp4", False, False),
        ("001", "route_e_driverender_lite_spvc", "lidar_proj_chase_25f.mp4", False, False),
        # --- PandaSet 011 ---
        ("011", "route_c1_v16_panoptic", "v16_chase_25f.mp4", False, False),
        ("011", "route_d_drive2gauss_spvc", "d2g_chase_25f.mp4", False, False),
        ("011", "route_e_driverender_lite_spvc", "lidar_proj_chase_25f.mp4", False, False),
    ]

    all_metrics = {"001": {}, "002": {}, "011": {}}
    for sid in ["001", "002", "011"]:
        pdir = PREP_ROOT / sid
        v16_frs = read_rgb_cv2(pdir / "v16_chase_25f.mp4")
        all_metrics[sid]["baseline_v16_4dgs"] = compute_video_metrics(v16_frs, v16_frs)
        all_metrics[sid]["raw_drive2gauss_4dgs"] = compute_video_metrics(read_rgb_cv2(pdir / "d2g_chase_25f.mp4"), v16_frs)
        all_metrics[sid]["raw_lidar_proj_driverender"] = compute_video_metrics(read_rgb_cv2(pdir / "lidar_proj_chase_25f.mp4"), v16_frs)

    for idx, (sid, tag, ctrl_name, use_structured, already_has_ego) in enumerate(jobs, 1):
        pdir = PREP_ROOT / sid
        sdir = OUT_ROOT / sid
        sdir.mkdir(parents=True, exist_ok=True)
        out_mp4 = sdir / f"{tag}.mp4"
        out_pbr_mp4 = sdir / f"{tag}_pbr_rv.mp4"
        out_mid_jpg = sdir / f"{tag}_mid.jpg"

        print(f"\n[{idx}/{len(jobs)}] PandaSet {sid} :: {tag} (ctrl={ctrl_name}, struct={use_structured}) | RSS={rss_gb():.2f} GB", flush=True)
        t0 = time.time()
        if not out_mp4.exists():
            ctrl_vid = load_frames_pil(pdir / ctrl_name)
            ref_vid = load_frames_pil(pdir / "front_cam_25f.mp4")
            bbox_vid = load_frames_pil(pdir / "bbox_chase_25f.mp4") if use_structured else None
            cam_pose = torch.load(pdir / "cam_pose_25f.pt", map_location="cpu", weights_only=True) if use_structured else None

            with torch.inference_mode():
                vid = pipe(
                    prompt=DEFAULT_PROMPT,
                    negative_prompt=DEFAULT_NEGATIVE_PROMPT,
                    control_video=ctrl_vid,
                    reference_combined_video=bbox_vid,
                    reference_video=ref_vid,
                    cam_pose=cam_pose,
                    height=H_OUT,
                    width=W_OUT,
                    num_frames=N_FRAMES,
                    cfg_scale=5.0,
                    switch_DiT_boundary=0.875,
                    num_inference_steps=STEPS,
                    sigma_shift=5.0,
                    seed=1,
                    tiled=True,
                    tile_size=(30, 52),
                    tile_stride=(15, 26),
                )
            save_video(vid, str(out_mp4), fps=FPS, quality=7)
            elapsed = time.time() - t0
            gc.collect()
            torch.cuda.empty_cache()
        else:
            elapsed = 0.0
            print(f"  Skipping existing {out_mp4}", flush=True)

        frs = read_rgb_cv2(out_mp4)
        v16_frs = read_rgb_cv2(pdir / "v16_chase_25f.mp4")
        m = compute_video_metrics(frs, v16_frs)
        m["infer_time_sec"] = round(elapsed, 2)
        m["fps"] = round(N_FRAMES / max(elapsed, 1e-3), 3) if elapsed > 0 else None
        all_metrics[sid][tag] = m
        cv2.imwrite(str(out_mid_jpg), cv2.cvtColor(frs[len(frs) // 2], cv2.COLOR_RGB2BGR))

        if not already_has_ego:
            pbr_frs = composite_pbr_ego(frs, pdir / "chase_meta.npz")
            write_h264(out_pbr_mp4, pbr_frs, fps=FPS)
            cv2.imwrite(str(sdir / f"{tag}_pbr_mid.jpg"), cv2.cvtColor(pbr_frs[len(pbr_frs) // 2], cv2.COLOR_RGB2BGR))

        (OUT_ROOT / "spvc_d2g_metrics.json").write_text(json.dumps(all_metrics, indent=2))
        print(
            f"  DONE {sid}/{tag} in {elapsed:.1f}s | warp={m['flow_warp_l1']} | "
            f"hf={m['hf_boiling_l1']} | sharp={m['laplacian_sharpness']} | RSS={rss_gb():.2f} GB",
            flush=True,
        )

    for sid in ["001", "002", "011"]:
        pdir = PREP_ROOT / sid
        sdir = OUT_ROOT / sid
        tl = read_rgb_cv2(pdir / "v16_chase_25f.mp4")
        tr = read_rgb_cv2(sdir / "route_c1_v16_panoptic.mp4")
        bl = read_rgb_cv2(sdir / "route_d_drive2gauss_spvc.mp4")
        br = read_rgb_cv2(sdir / "route_e_driverender_lite_spvc.mp4")
        grid_frs = []
        for k in range(N_FRAMES):
            top = np.concatenate(
                [
                    add_label(tl[k], f"Baseline: v16 Pure 4DGS | PandaSet {sid}"),
                    add_label(tr[k], "Route C: v16 4DGS + SPVC (Wan2.2-14B)"),
                ],
                axis=1,
            )
            bot = np.concatenate(
                [
                    add_label(bl[k], "Route D: Drive2Gauss (Feed-Forward) + SPVC"),
                    add_label(br[k], "Route E: DriveRender-Lite (LiDAR Proj) + SPVC"),
                ],
                axis=1,
            )
            grid_frs.append(np.concatenate([top, bot], axis=0))
        write_h264(OUT_ROOT / f"pandaset_{sid}_spvc_4way_2x2.mp4", grid_frs, fps=FPS)
        cv2.imwrite(str(OUT_ROOT / f"pandaset_{sid}_spvc_4way_mid.jpg"), cv2.cvtColor(grid_frs[N_FRAMES // 2], cv2.COLOR_RGB2BGR))

        for fn in ["d2g_chase_25f.mp4", "d2g_front_check_25f.mp4", "lidar_proj_chase_25f.mp4", "bbox_chase_25f.mp4", "v16_chase_25f.mp4", "v16_chase_pbr_ego_25f.mp4"]:
            src = pdir / fn
            dst = sdir / f"input_{fn}"
            if src.exists() and not dst.exists():
                os.link(src, dst)

    print("\nALL_SPVC_SUITE_COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
