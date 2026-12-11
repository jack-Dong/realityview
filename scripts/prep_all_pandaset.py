import gzip, json, math, pickle, sys
from pathlib import Path
import cv2
import imageio.v2 as imageio
import numpy as np
import torch

sys.path.insert(0, "/workspace/realityview")
from src.render.chase_camera import ChaseCameraConfig, generate_chase_camera_trajectory
from src.render.ego_car_3d import build_tesla_model3_mesh, rasterize_tesla_ego_car
TESLA_MESH = build_tesla_model3_mesh()

RAW_ROOT = Path("/workspace/pandaset_raw")
V16_ROOT = Path("/workspace/inputs/outputs/pandaset_v16")
OUT_ROOT = Path("/workspace/exp_out/prepared")
OUT_ROOT.mkdir(parents=True, exist_ok=True)

CAMS_6 = [
    "front_camera", "front_left_camera", "front_right_camera",
    "left_camera", "right_camera", "back_camera",
]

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

def intr_dict_to_K(d):
    return np.array([
        [float(d["fx"]), 0.0, float(d["cx"])],
        [0.0, float(d["fy"]), float(d["cy"])],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)

def read_all_cv2(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok: break
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames

def write_mp4(path, frames, fps=10):
    w = imageio.get_writer(str(path), fps=fps, codec="libx264", quality=8)
    for fr in frames:
        w.append_data(fr)
    w.close()

def cuboid_corners_world(row):
    cx, cy, cz = float(row["position.x"]), float(row["position.y"]), float(row["position.z"])
    dx, dy, dz = float(row["dimensions.x"]), float(row["dimensions.y"]), float(row["dimensions.z"])
    yaw = float(row["yaw"])
    # PandaSet cuboid convention: dimensions.x=width, dimensions.y=length, dimensions.z=height; yaw around +Z
    hx, hy, hz = dx * 0.5, dy * 0.5, dz * 0.5
    local = np.array([
        [-hx, -hy, -hz], [ hx, -hy, -hz], [ hx,  hy, -hz], [-hx,  hy, -hz],
        [-hx, -hy,  hz], [ hx, -hy,  hz], [ hx,  hy,  hz], [-hx,  hy,  hz],
    ], dtype=np.float64)
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return (local @ R.T) + np.array([cx, cy, cz])

BOX_EDGES = [
    (0,1),(1,2),(2,3),(3,0),
    (4,5),(5,6),(6,7),(7,4),
    (0,4),(1,5),(2,6),(3,7),
]

def label_color_rgb(label: str):
    l = label.lower()
    if "car" in l or "pickup" in l: return (255, 158, 0)
    if "truck" in l or "bus" in l or "semi" in l: return (255, 99, 71)
    if "pedestrian" in l: return (0, 128, 255)
    if "bicycle" in l or "motor" in l: return (255, 61, 99)
    return (200, 200, 80)

def render_bbox_frame(cuboids_df, w2c, K, W, H, bg_rgb=None):
    canvas = np.zeros((H, W, 3), dtype=np.uint8) if bg_rgb is None else bg_rgb.copy()
    if cuboids_df is None or len(cuboids_df) == 0:
        return canvas
    for _, row in cuboids_df.iterrows():
        lbl = str(row.get("label", ""))
        if any(k in lbl.lower() for k in ("sign", "cone", "barrier", "pylon")):
            continue
        pts_w = cuboid_corners_world(row)
        pts_c = (pts_w @ w2c[:3, :3].T) + w2c[:3, 3]
        if np.all(pts_c[:, 2] < 0.5) or np.min(pts_c[:, 2]) < 0.1:
            continue
        uv = pts_c @ K.T
        uv = uv[:, :2] / np.clip(uv[:, 2:3], 1e-4, None)
        col = label_color_rgb(lbl)
        for a, b in BOX_EDGES:
            if pts_c[a, 2] > 0.2 and pts_c[b, 2] > 0.2:
                p1 = (int(round(uv[a, 0])), int(round(uv[a, 1])))
                p2 = (int(round(uv[b, 0])), int(round(uv[b, 1])))
                if -W <= p1[0] <= 2*W and -H <= p1[1] <= 2*H and -W <= p2[0] <= 2*W and -H <= p2[1] <= 2*H:
                    cv2.line(canvas, p1, p2, col, 2, cv2.LINE_AA)
    return canvas

def points_in_dynamic_cuboids(pts_w, cuboids_df):
    if cuboids_df is None or len(cuboids_df) == 0:
        return np.zeros(len(pts_w), dtype=bool)
    mask = np.zeros(len(pts_w), dtype=bool)
    for _, row in cuboids_df.iterrows():
        if bool(row.get("stationary", False)):
            continue
        cx, cy, cz = float(row["position.x"]), float(row["position.y"]), float(row["position.z"])
        dx, dy, dz = float(row["dimensions.x"]) + 0.4, float(row["dimensions.y"]) + 0.4, float(row["dimensions.z"]) + 0.4
        yaw = float(row["yaw"])
        rel = pts_w - np.array([cx, cy, cz])
        c, s = math.cos(-yaw), math.sin(-yaw)
        lx = c * rel[:, 0] - s * rel[:, 1]
        ly = s * rel[:, 0] + c * rel[:, 1]
        lz = rel[:, 2]
        hit = (np.abs(lx) <= dx*0.5) & (np.abs(ly) <= dy*0.5) & (np.abs(lz) <= dz*0.5)
        mask |= hit
    return mask

def colorize_lidar_world(pts_w, raw_scene, raw_t, cam_poses, cam_Ks):
    N = len(pts_w)
    rgb = np.zeros((N, 3), dtype=np.uint8)
    valid_col = np.zeros(N, dtype=bool)
    for cname in CAMS_6:
        img_p = raw_scene / "camera" / cname / f"{raw_t:02d}.jpg"
        if not img_p.exists(): continue
        bgr = cv2.imread(str(img_p))
        if bgr is None: continue
        H_i, W_i = bgr.shape[:2]
        c2w = cam_poses[cname][raw_t]
        w2c = np.linalg.inv(c2w)
        pc = (pts_w @ w2c[:3, :3].T) + w2c[:3, 3]
        z = pc[:, 2]
        uv = pc @ cam_Ks[cname].T
        u = uv[:, 0] / np.clip(z, 1e-4, None)
        v = uv[:, 1] / np.clip(z, 1e-4, None)
        ok = (~valid_col) & (z > 0.5) & (u >= 0) & (u < W_i - 1) & (v >= 0) & (v < H_i - 1)
        idx = np.where(ok)[0]
        if len(idx) == 0: continue
        ui = np.round(u[idx]).astype(np.int32)
        vi = np.round(v[idx]).astype(np.int32)
        rgb[idx] = bgr[vi, ui, ::-1]
        valid_col[idx] = True
    return rgb, valid_col

def splat_pointcloud_zbuf(pts_w, cols_rgb, w2c, K, W, H, radius=2):
    pc = (pts_w @ w2c[:3, :3].T) + w2c[:3, 3]
    z = pc[:, 2]
    ok = (z > 0.5) & (z < 120.0)
    pc, cols, z = pc[ok], cols_rgb[ok], z[ok]
    uv = pc @ K.T
    u = np.round(uv[:, 0] / z).astype(np.int32)
    v = np.round(uv[:, 1] / z).astype(np.int32)
    inb = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, z, cols = u[inb], v[inb], z[inb], cols[inb]
    # Painter's algorithm: far to near
    order = np.argsort(-z)
    u, v, cols = u[order], v[order], cols[order]
    canvas = np.zeros((H, W, 3), dtype=np.uint8)
    # 3x3 / 5x5 splat for near density
    for dv in range(-radius, radius + 1):
        vv = np.clip(v + dv, 0, H - 1)
        for du in range(-radius, radius + 1):
            if du*du + dv*dv > radius*radius + 1:
                continue
            uu = np.clip(u + du, 0, W - 1)
            canvas[vv, uu] = cols
    # Sky gradient fill for empty upper pixels so SPVC gets clean context
    mask_empty = (canvas.sum(axis=-1) == 0)
    y_norm = np.linspace(0, 1, H)[:, None]
    sky_grad = np.zeros((H, W, 3), dtype=np.uint8)
    sky_grad[:, :, 0] = np.clip((185 - 55 * y_norm), 60, 220).astype(np.uint8)
    sky_grad[:, :, 1] = np.clip((198 - 50 * y_norm), 65, 230).astype(np.uint8)
    sky_grad[:, :, 2] = np.clip((218 - 45 * y_norm), 70, 240).astype(np.uint8)
    sky_empty = mask_empty & (np.arange(H)[:, None] < int(H * 0.45))
    canvas[sky_empty] = sky_grad[sky_empty]
    return canvas

W_OUT, H_OUT = 800, 464
START_V16_10HZ = 18  # v16 starts at raw frame 12 -> 12 + 18 = raw frame 30..54 (25 frames)
N_FRAMES = 25

for sid in ["001", "002", "011"]:
    print(f"=== Preparing PandaSet {sid} ===", flush=True)
    raw_scene = RAW_ROOT / sid
    out_dir = OUT_ROOT / sid
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load poses & intrinsics
    cam_poses = {c: [pose_dict_to_mat(p) for p in json.loads((raw_scene / "camera" / c / "poses.json").read_text())] for c in CAMS_6}
    cam_Ks = {c: intr_dict_to_K(json.loads((raw_scene / "camera" / c / "intrinsics.json").read_text())) for c in CAMS_6}
    lidar_poses = [pose_dict_to_mat(p) for p in json.loads((raw_scene / "lidar" / "poses.json").read_text())]
    T_raw = len(lidar_poses)

    # Build canonical road-grounded ego_to_world (matching prepare_pandaset.py exact convention!)
    cam0_start = cam_poses["front_camera"][0]
    cam0_start_inv = np.linalg.inv(cam0_start)
    lidar_to_wds = np.stack([cam0_start_inv @ M for M in lidar_poses], axis=0)
    front_to_wds = np.stack([cam0_start_inv @ M for M in cam_poses["front_camera"]], axis=0)

    cam0_fwd_0 = front_to_wds[0, :3, 2]
    cam0_up_0 = -front_to_wds[0, :3, 1]
    R_l0 = lidar_to_wds[0, :3, :3]
    up_dots = [float(np.dot(R_l0[:, a], cam0_up_0)) for a in range(3)]
    up_axis = int(np.argmax(np.abs(up_dots))); up_sign = 1.0 if up_dots[up_axis] >= 0 else -1.0
    fwd_dots = [float(np.dot(R_l0[:, a], cam0_fwd_0)) if a != up_axis else 0.0 for a in range(3)]
    fwd_axis = int(np.argmax(np.abs(fwd_dots))); fwd_sign = 1.0 if fwd_dots[fwd_axis] >= 0 else -1.0

    # Measure lidar height above asphalt from frame 0
    with gzip.open(raw_scene / "lidar/00.pkl.gz", "rb") as f:
        ldf0 = pickle.load(f)
    pts0_w = ldf0[["x", "y", "z"]].to_numpy(dtype=np.float64)
    l2w0_inv = np.linalg.inv(lidar_poses[0])
    pts0_l = (pts0_w @ l2w0_inv[:3, :3].T) + l2w0_inv[:3, 3]
    near = (np.linalg.norm(pts0_l[:, :2], axis=1) > 2.5) & (np.linalg.norm(pts0_l[:, :2], axis=1) < 16.0)
    up_vals = pts0_l[near, up_axis] * up_sign
    lidar_h = float(np.clip(-np.percentile(up_vals, 5), 0.0, 2.25))

    ego_to_wds = np.zeros((T_raw, 4, 4), dtype=np.float64)
    for f in range(T_raw):
        R_l = lidar_to_wds[f, :3, :3]; p_l = lidar_to_wds[f, :3, 3]
        up_w = R_l[:, up_axis] * up_sign; up_w /= np.linalg.norm(up_w)
        fwd_raw = R_l[:, fwd_axis] * fwd_sign
        fwd_w = fwd_raw - np.dot(fwd_raw, up_w) * up_w; fwd_w /= np.linalg.norm(fwd_w)
        left_w = np.cross(up_w, fwd_w); left_w /= np.linalg.norm(left_w)
        fwd_w = np.cross(left_w, up_w); fwd_w /= np.linalg.norm(fwd_w)
        p_ego = p_l - lidar_h * up_w - 0.85 * fwd_w
        Te = np.eye(4); Te[:3, 0] = fwd_w; Te[:3, 1] = left_w; Te[:3, 2] = up_w; Te[:3, 3] = p_ego
        ego_to_wds[f] = Te

    # Build EXACT gentle chase camera trajectory matching v16 (back=5.40, height=2.55, look_ahead=22, fov=70)
    cfg = ChaseCameraConfig(
        back_offset_m=5.40, side_offset_m=0.0, height_m=2.55,
        look_ahead_m=22.0, look_height_m=0.95, fov_deg=70.0,
        width=W_OUT, height=H_OUT, smooth_sigma=2.0,
    )
    chase_c2w_wds_all, _, chase_K = generate_chase_camera_trajectory(ego_to_wds, cfg)
    chase_c2w_world_all = np.einsum("ij,tjk->tik", cam0_start, chase_c2w_wds_all)

    # Slice the 25 aligned frames (v16 frame 18..42 == raw frame 30..54)
    raw_start = 12 + START_V16_10HZ
    raw_indices = list(range(raw_start, raw_start + N_FRAMES))

    c_v16 = read_all_cv2(V16_ROOT / sid / "chase_raw.mp4")
    f_v16 = read_all_cv2(V16_ROOT / sid / "front_cam.mp4")
    v16_25 = [cv2.resize(c_v16[min(len(c_v16)-1, (START_V16_10HZ + k)*3)], (W_OUT, H_OUT), interpolation=cv2.INTER_AREA) for k in range(N_FRAMES)]
    front_25 = [cv2.resize(f_v16[min(len(f_v16)-1, START_V16_10HZ + k)], (W_OUT, H_OUT), interpolation=cv2.INTER_AREA) for k in range(N_FRAMES)]

    # Render PBR 3D Tesla ego car onto v16_25
    v16_pbr_25 = []
    for k, rt in enumerate(raw_indices):
        canvas = v16_25[k].copy()
        w2c_wds = np.linalg.inv(chase_c2w_wds_all[rt])
        rasterize_tesla_ego_car(canvas, ego_to_wds[rt], w2c_wds, chase_K, TESLA_MESH, ssaa=2)
        v16_pbr_25.append(canvas)

    # Render 3D BBox structured condition + relative cam_pose + multi-frame 64-beam colored LiDAR projection (DriveRender-Lite)
    bbox_25 = []
    rel_poses = []
    lidar_proj_25 = []
    # Pre-cache static colored LiDAR sweeps from raw_start-7 .. raw_start+N_FRAMES-1
    static_cache = {}
    cuboid_cache = {}
    for rt in range(max(0, raw_start - 7), raw_start + N_FRAMES):
        with gzip.open(raw_scene / "annotations/cuboids" / f"{rt:02d}.pkl.gz", "rb") as f:
            cdf = pickle.load(f)
        cuboid_cache[rt] = cdf
        with gzip.open(raw_scene / "lidar" / f"{rt:02d}.pkl.gz", "rb") as f:
            ldf = pickle.load(f)
        pts_w = ldf[["x", "y", "z"]].to_numpy(dtype=np.float64)
        # Subsample slightly if huge (>120k) for speed while keeping full density
        if len(pts_w) > 100000:
            step = max(1, len(pts_w) // 100000)
            pts_w = pts_w[::step]
        cols, ok = colorize_lidar_world(pts_w, raw_scene, rt, cam_poses, cam_Ks)
        pts_w, cols = pts_w[ok], cols[ok]
        is_dyn = points_in_dynamic_cuboids(pts_w, cdf)
        static_cache[rt] = (pts_w[~is_dyn], cols[~is_dyn], pts_w[is_dyn], cols[is_dyn])

    for k, rt in enumerate(raw_indices):
        c2w_chase = chase_c2w_world_all[rt]
        w2c_chase = np.linalg.inv(c2w_chase)
        c2w_front = cam_poses["front_camera"][rt]
        # Relative pose from reference (front_cam) to target (chase_cam): inv(c2w_ref) @ c2w_ctrl
        rel_T = np.linalg.inv(c2w_front) @ c2w_chase
        rel_poses.append(rel_T.astype(np.float32))

        bbox_fr = render_bbox_frame(cuboid_cache[rt], w2c_chase, chase_K, W_OUT, H_OUT)
        bbox_25.append(bbox_fr)

        # Causal multi-frame colored LiDAR fusion (past 7 frames static + current full)
        pts_list = [static_cache[rt][2]]
        col_list = [static_cache[rt][3]]
        for prev_t in range(max(0, rt - 7), rt + 1):
            pts_list.append(static_cache[prev_t][0])
            col_list.append(static_cache[prev_t][1])
        fused_pts = np.concatenate(pts_list, axis=0)
        fused_cols = np.concatenate(col_list, axis=0)
        pc_fr = splat_pointcloud_zbuf(fused_pts, fused_cols, w2c_chase, chase_K, W_OUT, H_OUT, radius=2)
        lidar_proj_25.append(pc_fr)

    write_mp4(out_dir / "v16_chase_25f.mp4", v16_25, fps=10)
    write_mp4(out_dir / "v16_chase_pbr_ego_25f.mp4", v16_pbr_25, fps=10)
    write_mp4(out_dir / "front_cam_25f.mp4", front_25, fps=10)
    write_mp4(out_dir / "bbox_chase_25f.mp4", bbox_25, fps=10)
    write_mp4(out_dir / "lidar_proj_chase_25f.mp4", lidar_proj_25, fps=10)
    torch.save(torch.from_numpy(np.stack(rel_poses, axis=0)), out_dir / "cam_pose_25f.pt")
    np.savez(
        out_dir / "chase_meta.npz",
        raw_indices=np.array(raw_indices, dtype=np.int32),
        chase_c2w_world=chase_c2w_world_all[raw_indices],
        chase_c2w_wds=chase_c2w_wds_all[raw_indices],
        ego_to_wds=ego_to_wds[raw_indices],
        chase_K=chase_K,
        cam0_start=cam0_start,
        lidar_h=np.float32(lidar_h),
    )
    print(f"Done PandaSet {sid}: saved all 6 videos + cam_pose_25f.pt + chase_meta.npz", flush=True)
