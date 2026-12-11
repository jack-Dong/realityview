import argparse, gzip, json, math, os, pickle, sys, time
from pathlib import Path
import cv2
import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/workspace/Drive2Gauss_/src")
sys.path.insert(0, "/workspace/Turbo-VAED/diffusers_vae/src")

from diffusers import AutoencoderKLCogVideoX
from diffusers.models.autoencoders.autoencoder_kl_turbo_vaed import AutoencoderKLTurboVAED
from gsplat import rasterization
from drive2gauss.training import gaussian_decoder as ms
from drive2gauss.models.gaussian_decoder import Drive2GaussGaussianDecoder
from drive2gauss.rendering import gsplat_renderer as gr

RAW_ROOT = Path("/workspace/pandaset_raw")
PREP_ROOT = Path("/workspace/exp_out/prepared")
FRONT3 = ["front_left_camera", "front_camera", "front_right_camera"]
W_D2G, H_D2G = 800, 424
W_OUT, H_OUT = 800, 464
COG_SCALE = 1.15258426

def quat_to_rot(h):
    w, x, y, z = float(h["w"]), float(h["x"]), float(h["y"]), float(h["z"])
    n = math.sqrt(w*w + x*x + y*y + z*z) + 1e-12
    w, x, y, z = w/n, x/n, y/n, z/n
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ], dtype=np.float64)

def pose_dict_to_mat(d):
    M = np.eye(4, dtype=np.float64)
    M[:3, :3] = quat_to_rot(d["heading"])
    M[:3, 3] = [float(d["position"]["x"]), float(d["position"]["y"]), float(d["position"]["z"])]
    return M

def intr_dict_to_K(d, orig_w=1920, orig_h=1080, dst_w=W_D2G, dst_h=H_D2G):
    K = np.array([
        [float(d["fx"]) * dst_w / orig_w, 0.0, float(d["cx"]) * dst_w / orig_w],
        [0.0, float(d["fy"]) * dst_h / orig_h, float(d["cy"]) * dst_h / orig_h],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    return K

def build_dense_lidar_depth(pts_w, w2c, K, W=W_D2G, H=H_D2G):
    pc = (pts_w @ w2c[:3, :3].T) + w2c[:3, 3]
    z = pc[:, 2]
    ok = (z > 0.3) & (z < 99.0)
    pc, z = pc[ok], z[ok]
    uv = pc @ K.T
    u = np.round(uv[:, 0] / z).astype(np.int32)
    v = np.round(uv[:, 1] / z).astype(np.int32)
    inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, z = u[inb], v[inb], z[inb]
    depth = np.full((H, W), 1e6, dtype=np.float32)
    # Closest depth per pixel
    order = np.argsort(-z)
    depth[v[order], u[order]] = z[order].astype(np.float32)
    valid = depth < 100.0
    # Fast morphological dilation / nearest-neighbor fill to densify 64-beam LiDAR cleanly
    inv_d = np.where(valid, 1.0 / np.clip(depth, 0.3, 99.0), 0.0).astype(np.float32)
    for ksz in (5, 9, 15):
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))
        dil = cv2.dilate(inv_d, ker)
        inv_d = np.where(inv_d > 0, inv_d, dil)
    dense = np.where(inv_d > 1e-4, 1.0 / np.clip(inv_d, 1e-4, 10.0), 0.0).astype(np.float32)
    dense = np.clip(dense, 0.0, 99.0)
    return dense

device = torch.device("cuda")
print("Loading CogVideoX-2b VAE encoder...", flush=True)
cog_vae = AutoencoderKLCogVideoX.from_pretrained("/workspace/cog_vae", torch_dtype=torch.float16).to(device).eval()

print("Loading hustvl/Turbo-VAED-Cog decoder...", flush=True)
with open("/workspace/Turbo-VAED/configs/Turbo-VAED-Cog.json") as f:
    tcfg = json.load(f)
turbo_vae = AutoencoderKLTurboVAED.from_config(config=tcfg)
tstate = torch.load("/workspace/turbo_vaed/Turbo-VAED-Cog.pth", map_location="cpu", weights_only=False)
if isinstance(tstate, dict) and "state_dict" in tstate: tstate = tstate["state_dict"]
if isinstance(tstate, dict) and "gen_model" in tstate: tstate = tstate["gen_model"]
tstate = {k[len("module."):] if k.startswith("module.") else k: v for k, v in tstate.items()}
m_miss, m_unexp = turbo_vae.decoder.load_state_dict(tstate, strict=False)
print(f"Turbo-VAED loaded (missing={len(m_miss)}, unexpected={len(m_unexp)})", flush=True)
turbo_vae = turbo_vae.to(device=device, dtype=torch.float16).eval()

print("Loading Drive2Gauss Gaussian Decoder (drive2gauss_feature_unet_step3744.pt)...", flush=True)
ckpt = torch.load("/workspace/d2g_ckpts/drive2gauss_feature_unet_step3744.pt", map_location="cpu", weights_only=False)
train_args = argparse.Namespace(**dict(ckpt["config"]))
train_args.zero_flow_input = True  # Use LiDAR geometry without nuScenes-specific flow RGB
train_args.allow_missing_flow_rgb = True
d2g_model = Drive2GaussGaussianDecoder(train_args).to(device).eval()
d2g_model.load_state_dict(ckpt["model"], strict=True)
print("Drive2GaussGaussianDecoder loaded strictly!", flush=True)

for sid in ["001", "002", "011"]:
    t0 = time.time()
    print(f"\n=== Running Drive2Gauss Feed-Forward 4DGS on PandaSet {sid} ===", flush=True)
    raw_scene = RAW_ROOT / sid
    prep_dir = PREP_ROOT / sid
    meta = np.load(prep_dir / "chase_meta.npz")
    raw_indices = meta["raw_indices"].tolist()  # 25 frames
    chase_c2w_world = meta["chase_c2w_world"]   # [25, 4, 4]
    chase_K = meta["chase_K"]                   # [3, 3] (for 800x464)
    T = len(raw_indices)

    cam_poses = {c: [pose_dict_to_mat(p) for p in json.loads((raw_scene / "camera" / c / "poses.json").read_text())] for c in FRONT3}
    cam_Ks = {c: intr_dict_to_K(json.loads((raw_scene / "camera" / c / "intrinsics.json").read_text())) for c in FRONT3}
    lidar_poses = [pose_dict_to_mat(p) for p in json.loads((raw_scene / "lidar" / "poses.json").read_text())]

    # Reference frame = lidar_poses[raw_indices[0]]
    ref_l2w = lidar_poses[raw_indices[0]]
    ref_w2l = np.linalg.inv(ref_l2w)

    rgb_v = np.zeros((3, T, H_D2G, W_D2G, 3), dtype=np.uint8)
    depth_v = np.zeros((3, T, H_D2G, W_D2G), dtype=np.float32)
    lidar2cam = np.zeros((T, 3, 4, 4), dtype=np.float32)
    frame2ref = np.zeros((T, 4, 4), dtype=np.float32)
    Ks_all = np.zeros((T, 3, 3, 3), dtype=np.float32)

    # Fuse 3 nearby LiDAR sweeps per frame for dense depth
    lidar_pts = {}
    for rt in range(max(0, raw_indices[0]-2), min(len(lidar_poses), raw_indices[-1]+3)):
        with gzip.open(raw_scene / "lidar" / f"{rt:02d}.pkl.gz", "rb") as f:
            ldf = pickle.load(f)
        lidar_pts[rt] = ldf[["x", "y", "z"]].to_numpy(dtype=np.float64)

    for k, rt in enumerate(raw_indices):
        l2w = lidar_poses[rt]
        frame2ref[k] = (ref_w2l @ l2w).astype(np.float32)
        pts_fused = np.concatenate([lidar_pts[t2] for t2 in range(max(0, rt-1), min(len(lidar_poses), rt+2)) if t2 in lidar_pts], axis=0)
        for vi, cname in enumerate(FRONT3):
            bgr = cv2.imread(str(raw_scene / "camera" / cname / f"{rt:02d}.jpg"))
            rgb = cv2.cvtColor(cv2.resize(bgr, (W_D2G, H_D2G), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            rgb_v[vi, k] = rgb
            c2w = cam_poses[cname][rt]
            w2c = np.linalg.inv(c2w)
            lidar2cam[k, vi] = (w2c @ l2w).astype(np.float32)
            Ks_all[k, vi] = cam_Ks[cname].astype(np.float32)
            depth_v[vi, k] = build_dense_lidar_depth(pts_fused, w2c, cam_Ks[cname], W_D2G, H_D2G)

    # Encode 3 front views through CogVideoX-VAE -> Turbo-VAED up_block_2 features (32-ch)
    # Process in 17-frame + remaining chunk (CogVideoX temporal compression 4x+1 -> 25 frames = 7 latent frames!)
    feat_list = []
    rgb_u8_list = []
    with torch.no_grad():
        for vi in range(3):
            # [1, 3, T, H, W] in [-1, 1]
            vid_t = torch.from_numpy(rgb_v[vi]).permute(3, 0, 1, 2).unsqueeze(0).to(device=device, dtype=torch.float16) / 127.5 - 1.0
            lat = cog_vae.encode(vid_t).latent_dist.mode()  # [1, 16, T_lat, H/8, W/8]
            dec_rgb, fdict = turbo_vae.decode(lat, feature_enabled=True)
            fmap = fdict["up_block_2"][:, :, :T].float().cpu()  # [1, 32, T, H_f, W_f]
            feat_list.append(fmap[0])
            # Keep crisp ground-truth RGB for query colors
            rgb_u8_list.append(torch.from_numpy(rgb_v[vi]).permute(3, 0, 1, 2))  # [3, T, H, W]
            del vid_t, lat, dec_rgb, fdict
            torch.cuda.empty_cache()

    feature_maps = torch.stack(feat_list, dim=0)    # [3, 32, T, H_f, W_f]
    rgb_u8 = torch.stack(rgb_u8_list, dim=0)        # [3, 3, T, H, W]
    depth_m = torch.from_numpy(depth_v)             # [3, T, H, W]
    print(f"Extracted Turbo-VAED features: {tuple(feature_maps.shape)} in {time.time()-t0:.1f}s", flush=True)

    # Build Drive2Gauss clip & cache payload
    clip = {
        "video_length": T,
        "camera_intrinsics": torch.from_numpy(Ks_all),            # [T, 3, 3, 3]
        "frame_to_ref_lidar": torch.from_numpy(frame2ref),        # [T, 4, 4]
        "lidar2camera": torch.from_numpy(lidar2cam),              # [T, 3, 4, 4]
        "camera2lidar": torch.linalg.inv(torch.from_numpy(lidar2cam)),
        "rgb_target": rgb_u8.permute(2, 0, 1, 3, 4).float() / 255.0,
        "static_mask_target": (depth_m.permute(1, 0, 2, 3) > 0.2),
        "flow_rgb_target": torch.full((T - 1, 3, H_D2G, W_D2G, 3), 255, dtype=torch.uint8),
        "flow_rgb_valid_target": torch.zeros((T - 1, 3, H_D2G, W_D2G), dtype=torch.uint8),
    }
    cache_payload = {
        "view_indices": [0, 1, 2],
        "rgb_u8": rgb_u8,
        "depth_m": depth_m,
        "feature_maps": feature_maps,
    }
    row = {"manifest_index": 0, "scene_index": int(sid), "scene_frame_start": 0}

    # Feed-forward 4DGS across contiguous 4-frame windows covering all 25 frames + render chase camera AND front origin check
    chase_frames = []
    front_check_frames = []
    # 7 windows covering 0..24: [0..3],[4..7],[8..11],[12..15],[16..19],[20..23],[21..24]
    win_specs = [(0, [0,1,2,3]), (4, [4,5,6,7]), (8, [8,9,10,11]), (12, [12,13,14,15]), (16, [16,17,18,19]), (20, [20,21,22,23]), (21, [24])]
    K_chase_t = torch.from_numpy(chase_K).float().to(device)[None]

    with torch.no_grad():
        for w_start, render_f_list in win_specs:
            sample = ms.build_window_sample(row, w_start, cache_payload, clip, train_args, device)
            gaussian = d2g_model.predict_gaussians(sample, train_args)
            for f_idx in render_f_list:
                # 1) Render front_cam origin sanity check
                front_img = gr.render_output(gaussian, d2g_model.appearance_decoder, clip, f_idx, 1, H_D2G, W_D2G, train_args, device)
                front_u8 = (front_img.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
                front_check_frames.append(front_u8)

                # 2) Render novel third-person chase camera!
                # ref_to_chase = inv(chase_c2w_world[f_idx]) @ ref_l2w
                vm_chase = torch.from_numpy((np.linalg.inv(chase_c2w_world[f_idx]) @ ref_l2w).astype(np.float32)).to(device)[None]
                fdim = gaussian["appearance_features"].shape[-1]
                feats, _, _ = rasterization(
                    means=gr.means_at_frame(gaussian, f_idx),
                    quats=gaussian["quats"],
                    scales=gaussian["scales"],
                    opacities=gr.opacities_at_frame(gaussian, f_idx, train_args),
                    colors=gaussian["appearance_features"],
                    viewmats=vm_chase,
                    Ks=K_chase_t,
                    width=W_OUT, height=H_OUT,
                    near_plane=0.1, far_plane=200.0,
                    backgrounds=torch.zeros((fdim,), dtype=torch.float32, device=device),
                    render_mode="RGB", packed=True,
                )
                fm = feats[0].permute(2, 0, 1)
                ci = torch.tensor([1], device=device)  # CAM_FRONT appearance decoder conditioning
                rgb_chase = d2g_model.appearance_decoder(fm[None], ci)[0].clamp(0, 1)
                chase_u8 = (rgb_chase.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
                chase_frames.append(chase_u8)
            del sample, gaussian
            torch.cuda.empty_cache()

    # Compute origin front_cam PSNR vs GT to measure Drive2Gauss feed-forward fidelity on PandaSet!
    psnrs = []
    for k in range(T):
        gt = rgb_v[1, k].astype(np.float32) / 255.0
        pr = front_check_frames[k].astype(np.float32) / 255.0
        mse = float(np.mean((gt - pr) ** 2))
        psnrs.append(-10.0 * math.log10(max(mse, 1e-8)))
    mean_psnr = float(np.mean(psnrs))
    print(f"PandaSet {sid} Drive2Gauss Feed-Forward DONE in {time.time()-t0:.1f}s | Front-cam PSNR={mean_psnr:.2f} dB", flush=True)

    for fn, frs in [("d2g_chase_25f.mp4", chase_frames), ("d2g_front_check_25f.mp4", front_check_frames)]:
        w = imageio.get_writer(str(prep_dir / fn), fps=10, codec="libx264", quality=8)
        for fr in frs: w.append_data(fr)
        w.close()
print("ALL_DRIVE2GAUSS_PANDASET_DONE!")
