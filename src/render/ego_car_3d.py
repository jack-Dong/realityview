"""Photorealistic Per-Pixel Phong PBR 3D Tesla Model 3/Y Fastback Ego Vehicle Renderer.

Upgraded v17 PBR engine:
  - True per-vertex smooth normals + vectorized per-pixel barycentric Phong Z-buffer
    rasterization (ZERO faceted polygon stripes on curved panoramic glass or trunk!).
  - Scene-adaptive IBL environment reflections sampled directly from the live rendered frame's
    sky, horizon, and asphalt tones -> metallic pearl clearcoat & smoked glass fuse naturally
    into the real scene lighting instead of looking like a flat toy sticker.
  - 2x supersampled anti-aliasing (SSAA), slim Tesla Highland crimson LED taillight bar with
    optical bloom, and realistic multi-layer soft ground AO contact shadow.

Coordinate convention (canonical ego frame):
  +X forward (rear axle = 0.0, rear bumper = -0.96m, front nose = +3.72m)
  +Y left    (half-width ~= 0.94m)
  +Z up      (ground = 0.0m, roof apex ~= 1.44m)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class MeshLayer:
    verts: np.ndarray       # [V, 3] float64 in ego frame
    faces: np.ndarray       # [F, 3] int32 CCW outward
    base_rgb: np.ndarray    # [3] float64 in [0, 1]
    material: str           # "paint" | "glass" | "trim" | "wheel" | "led"
    smooth: bool = True     # True -> per-vertex smooth Phong normals; False -> crisp flat normals
    vnormals: Optional[np.ndarray] = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.vnormals is None:
            self.vnormals = _compute_vertex_normals(self.verts, self.faces)


def _compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute area-weighted smooth per-vertex outward normals."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)  # area-weighted face normal
    vn = np.zeros_like(verts, dtype=np.float64)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    norms = np.linalg.norm(vn, axis=-1, keepdims=True)
    return vn / np.maximum(norms, 1e-8)


def _project_pts(
    pts_wds: np.ndarray,
    wds_to_cam: np.ndarray,
    K: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    pts_h = np.concatenate([pts_wds, np.ones((pts_wds.shape[0], 1), dtype=np.float64)], axis=1)
    pts_cam = (wds_to_cam @ pts_h.T).T[:, :3]
    z = pts_cam[:, 2]
    z_safe = np.where(np.abs(z) < 1e-4, 1e-4, z)
    u = K[0, 0] * (pts_cam[:, 0] / z_safe) + K[0, 2]
    v = K[1, 1] * (pts_cam[:, 1] / z_safe) + K[1, 2]
    return np.stack([u, v], axis=-1), z


def _build_lofted_shell(
    x_stations: List[float],
    half_widths: List[float],
    z_bottoms: List[float],
    z_tops: List[float],
    crown_heights: List[float],
    tumblehome: List[float],
    n_arc: int = 24,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build a closed smooth lofted automotive shell from longitudinal cross-section stations."""
    rings: List[np.ndarray] = []
    for x, hw, zb, zt, cr, th in zip(x_stations, half_widths, z_bottoms, z_tops, crown_heights, tumblehome):
        ring_pts = []
        hw_bot = hw * 0.90
        ring_pts.append([x, -hw_bot, zb])
        ring_pts.append([x, -hw, zb + 0.14 * (zt - zb)])
        ring_pts.append([x, -hw * 1.01, zb + 0.55 * (zt - zb)])
        hw_top = hw * (1.0 - th)
        for k in range(n_arc + 1):
            ang = -np.pi * 0.5 + np.pi * (k / n_arc)
            s = np.sin(ang)
            c = np.cos(ang)
            y_val = np.sign(s) * (abs(s) ** 0.78) * hw_top
            z_val = zt + cr * (c ** 1.35)
            ring_pts.append([x, y_val, z_val])
        ring_pts.append([x, hw * 1.01, zb + 0.55 * (zt - zb)])
        ring_pts.append([x, hw, zb + 0.14 * (zt - zb)])
        ring_pts.append([x, hw_bot, zb])
        rings.append(np.array(ring_pts, dtype=np.float64))

    n_st = len(rings)
    n_ring = rings[0].shape[0]
    verts = np.concatenate(rings, axis=0)

    rear_c = rings[0].mean(axis=0, keepdims=True)
    front_c = rings[-1].mean(axis=0, keepdims=True)
    idx_rear_c = verts.shape[0]
    idx_front_c = verts.shape[0] + 1
    verts = np.concatenate([verts, rear_c, front_c], axis=0)

    faces: List[List[int]] = []
    for s in range(n_st - 1):
        b0 = s * n_ring
        b1 = (s + 1) * n_ring
        for j in range(n_ring):
            jn = (j + 1) % n_ring
            v00, v01 = b0 + j, b0 + jn
            v10, v11 = b1 + j, b1 + jn
            faces.append([v00, v10, v11])
            faces.append([v00, v11, v01])

    for j in range(n_ring):
        jn = (j + 1) % n_ring
        faces.append([idx_rear_c, j, jn])

    last_b = (n_st - 1) * n_ring
    for j in range(n_ring):
        jn = (j + 1) % n_ring
        faces.append([idx_front_c, last_b + jn, last_b + j])

    faces_arr = np.array(faces, dtype=np.int32)
    center = verts[:-2].mean(axis=0)
    p0, p1, p2 = verts[faces_arr[:, 0]], verts[faces_arr[:, 1]], verts[faces_arr[:, 2]]
    flip = np.einsum("ij,ij->i", np.cross(p1 - p0, p2 - p0), (p0 + p1 + p2) / 3.0 - center) < 0.0
    faces_arr[flip] = faces_arr[flip][:, [0, 2, 1]]
    return verts, faces_arr


def _build_cylinder_wheel(
    cx: float, cy: float, cz: float, radius: float = 0.33, width: float = 0.23, n_seg: int = 18
) -> Tuple[np.ndarray, np.ndarray]:
    angles = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    y0, y1 = cy - width * 0.5, cy + width * 0.5
    ring0 = np.stack([cx + radius * np.cos(angles), np.full(n_seg, y0), cz + radius * np.sin(angles)], axis=1)
    ring1 = np.stack([cx + radius * np.cos(angles), np.full(n_seg, y1), cz + radius * np.sin(angles)], axis=1)
    c0, c1 = np.array([[cx, y0, cz]]), np.array([[cx, y1, cz]])
    verts = np.concatenate([ring0, ring1, c0, c1], axis=0)
    ic0, ic1 = 2 * n_seg, 2 * n_seg + 1
    faces = []
    for j in range(n_seg):
        jn = (j + 1) % n_seg
        faces.extend([[j, n_seg + j, n_seg + jn], [j, n_seg + jn, jn], [ic0, jn, j], [ic1, n_seg + j, n_seg + jn]])
    faces_arr = np.array(faces, dtype=np.int32)
    center = np.array([cx, cy, cz])
    p0, p1, p2 = verts[faces_arr[:, 0]], verts[faces_arr[:, 1]], verts[faces_arr[:, 2]]
    flip = np.einsum("ij,ij->i", np.cross(p1 - p0, p2 - p0), (p0 + p1 + p2) / 3.0 - center) < 0.0
    faces_arr[flip] = faces_arr[flip][:, [0, 2, 1]]
    return verts, faces_arr


def _build_box(
    x0: float, x1: float, y0: float, y1: float, z0: float, z1: float,
    taper_top_x: Tuple[float, float] = (0.0, 0.0),
    taper_top_y: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    dx_b, dx_f = taper_top_x
    v = np.array([
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0 + dx_b, y0 + taper_top_y, z1],
        [x1 - dx_f, y0 + taper_top_y, z1],
        [x1 - dx_f, y1 - taper_top_y, z1],
        [x0 + dx_b, y1 - taper_top_y, z1],
    ], dtype=np.float64)
    f = np.array([
        [0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6],
        [0, 4, 5], [0, 5, 1], [2, 6, 7], [2, 7, 3],
        [1, 5, 6], [1, 6, 2], [3, 7, 4], [3, 4, 0],
    ], dtype=np.int32)
    center = v.mean(axis=0)
    p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    flip = np.einsum("ij,ij->i", np.cross(p1 - p0, p2 - p0), (p0 + p1 + p2) / 3.0 - center) < 0.0
    f[flip] = f[flip][:, [0, 2, 1]]
    return v, f


def build_tesla_model3_mesh() -> List[MeshLayer]:
    """Construct a sleek sculpted multi-layer Tesla Model 3 Highland fastback ego mesh."""
    layers: List[MeshLayer] = []

    # 1) 4 rounded dark tires + metallic 5-spoke-style alloy wheel hubs (clean in 90/270 deg profiles!)
    for wx in [0.02, 2.86]:
        for wy in [-0.86, 0.86]:
            wv, wf = _build_cylinder_wheel(wx, wy, 0.33, radius=0.33, width=0.23, n_seg=22)
            layers.append(MeshLayer(wv, wf, np.array([0.09, 0.10, 0.12]), "wheel", smooth=True))
            # Recessed silver-gunmetal alloy rim hub
            rv_w, rf_w = _build_cylinder_wheel(wx, wy, 0.33, radius=0.20, width=0.242, n_seg=20)
            layers.append(MeshLayer(rv_w, rf_w, np.array([0.52, 0.56, 0.62]), "trim", smooth=True))

    # 2) Dark aerodynamic rear diffuser & lower rocker skirts
    dv, df = _build_lofted_shell(
        x_stations=[-0.98, -0.78, 0.0, 2.85, 3.60],
        half_widths=[0.78, 0.87, 0.90, 0.90, 0.78],
        z_bottoms=[0.20, 0.17, 0.15, 0.15, 0.18],
        z_tops=[0.38, 0.36, 0.32, 0.32, 0.34],
        crown_heights=[0.02, 0.02, 0.02, 0.02, 0.02],
        tumblehome=[0.04, 0.03, 0.02, 0.02, 0.05],
        n_arc=8,
    )
    layers.append(MeshLayer(dv, df, np.array([0.10, 0.11, 0.13]), "trim", smooth=True))

    # 3) Main sculpted metallic pearl-white lower fastback body (dense smooth stations)
    bv, bf = _build_lofted_shell(
        x_stations=[-0.96, -0.90, -0.78, -0.58, -0.25, 0.25, 0.85, 1.45, 2.05, 2.65, 3.10, 3.45, 3.64, 3.74],
        half_widths=[0.79, 0.85, 0.91, 0.94, 0.95, 0.94, 0.93, 0.93, 0.94, 0.93, 0.90, 0.84, 0.72, 0.48],
        z_bottoms=[0.34, 0.30, 0.26, 0.23, 0.22, 0.21, 0.21, 0.21, 0.22, 0.23, 0.24, 0.27, 0.31, 0.36],
        z_tops=[0.84, 0.89, 0.93, 0.94, 0.93, 0.91, 0.89, 0.88, 0.87, 0.84, 0.78, 0.70, 0.60, 0.48],
        crown_heights=[0.04, 0.055, 0.065, 0.072, 0.068, 0.058, 0.052, 0.050, 0.055, 0.060, 0.055, 0.050, 0.040, 0.020],
        tumblehome=[0.08, 0.075, 0.065, 0.060, 0.060, 0.055, 0.050, 0.050, 0.055, 0.070, 0.090, 0.100, 0.120, 0.140],
        n_arc=24,
    )
    layers.append(MeshLayer(bv, bf, np.array([0.88, 0.90, 0.93]), "paint", smooth=True))

    # 4) Sculpted white roof rails / fastback C-pillar halo framing panoramic glass
    rv, rf = _build_lofted_shell(
        x_stations=[-0.52, -0.34, -0.10, 0.20, 0.58, 0.98, 1.38, 1.75, 2.05, 2.28],
        half_widths=[0.74, 0.76, 0.77, 0.78, 0.78, 0.77, 0.76, 0.75, 0.73, 0.71],
        z_bottoms=[0.91, 0.91, 0.91, 0.90, 0.90, 0.89, 0.89, 0.88, 0.87, 0.86],
        z_tops=[0.97, 1.07, 1.19, 1.30, 1.36, 1.37, 1.34, 1.24, 1.09, 0.94],
        crown_heights=[0.04, 0.055, 0.072, 0.086, 0.092, 0.092, 0.086, 0.070, 0.050, 0.030],
        tumblehome=[0.11, 0.125, 0.140, 0.155, 0.160, 0.160, 0.155, 0.150, 0.135, 0.120],
        n_arc=24,
    )
    layers.append(MeshLayer(rv, rf, np.array([0.87, 0.89, 0.92]), "paint", smooth=True))

    # 5) Liquid-smooth smoked panoramic continuous fastback glass (rear window -> roof -> windshield)
    gv, gf = _build_lofted_shell(
        x_stations=[-0.56, -0.35, -0.12, 0.18, 0.56, 0.98, 1.38, 1.74, 2.06, 2.32],
        half_widths=[0.67, 0.69, 0.70, 0.70, 0.69, 0.68, 0.68, 0.68, 0.67, 0.66],
        z_bottoms=[0.92, 0.93, 0.93, 0.93, 0.93, 0.92, 0.92, 0.91, 0.89, 0.88],
        z_tops=[0.98, 1.09, 1.21, 1.32, 1.38, 1.39, 1.36, 1.26, 1.11, 0.95],
        crown_heights=[0.042, 0.058, 0.074, 0.088, 0.094, 0.094, 0.088, 0.072, 0.052, 0.032],
        tumblehome=[0.080, 0.095, 0.110, 0.125, 0.130, 0.130, 0.125, 0.120, 0.105, 0.090],
        n_arc=26,
    )
    layers.append(MeshLayer(gv, gf, np.array([0.05, 0.08, 0.12]), "glass", smooth=True))

    # 6) Sculpted aerodynamic side mirrors
    for sign_y in [-1.0, 1.0]:
        y_in = sign_y * 0.88
        y_out = sign_y * 1.09
        mv, mf = _build_box(
            1.66, 1.88, min(y_in, y_out), max(y_in, y_out), 0.85, 0.95,
            taper_top_x=(0.04, 0.06), taper_top_y=0.02,
        )
        layers.append(MeshLayer(mv, mf, np.array([0.85, 0.87, 0.91]), "paint", smooth=True))

    # 7) Recessed dark rear license fascia + slim Tesla Highland crimson LED C-bars (sleeker!)
    fv, ff = _build_box(-0.975, -0.92, -0.30, 0.30, 0.48, 0.64)
    layers.append(MeshLayer(fv, ff, np.array([0.13, 0.15, 0.18]), "trim", smooth=False))

    # Sleek slim Highland LED taillight signature (reduced height so it looks refined, never chunky)
    for y0, y1 in [(0.48, 0.82), (-0.82, -0.48)]:
        tv, tf = _build_box(-0.975, -0.91, y0, y1, 0.74, 0.79)
        layers.append(MeshLayer(tv, tf, np.array([0.96, 0.10, 0.10]), "led", smooth=False))
    cv_, cf_ = _build_box(-0.972, -0.92, -0.48, 0.48, 0.755, 0.775)
    layers.append(MeshLayer(cv_, cf_, np.array([0.82, 0.12, 0.12]), "led", smooth=False))

    # 8) Sleek Highland front white DRL/headlight blades fitted FLUSH inside the tapered nose
    for y0, y1 in [(0.38, 0.70), (-0.70, -0.38)]:
        hv, hf = _build_box(3.38, 3.58, y0, y1, 0.56, 0.61)
        layers.append(MeshLayer(hv, hf, np.array([0.96, 0.98, 1.00]), "led", smooth=False))

    return layers


def _sample_scene_ibl(canvas: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample real-time sky zenith, horizon, and road asphalt colors from the live frame for IBL matching."""
    H, W = canvas.shape[:2]
    f = canvas.astype(np.float32) / 255.0
    sky_top = np.median(f[: max(8, int(0.14 * H)), int(0.20 * W) : int(0.80 * W)].reshape(-1, 3), axis=0)
    sky_hor = np.median(f[int(0.16 * H) : int(0.32 * H), int(0.20 * W) : int(0.80 * W)].reshape(-1, 3), axis=0)
    road_col = np.median(f[int(0.68 * H) : int(0.92 * H), int(0.15 * W) : int(0.85 * W)].reshape(-1, 3), axis=0)
    # Keep sensible physical bounds
    sky_top = np.clip(sky_top, 0.25, 0.96).astype(np.float32)
    sky_hor = np.clip(sky_hor, 0.35, 0.98).astype(np.float32)
    road_col = np.clip(road_col, 0.12, 0.55).astype(np.float32)
    return sky_top, sky_hor, road_col


def _shade_pixels_pbr(
    normals: np.ndarray,      # [P, 3] unit world normals
    view_dirs: np.ndarray,    # [P, 3] unit world view dirs (surface -> cam)
    light_dir: np.ndarray,    # [3]
    up_wds: np.ndarray,       # [3]
    base_rgb: np.ndarray,     # [3]
    material: str,
    sky_top: np.ndarray,
    sky_hor: np.ndarray,
    road_col: np.ndarray,
) -> np.ndarray:
    """Vectorized per-pixel automotive Fresnel + Clearcoat + Scene-Adaptive IBL PBR shading."""
    P = normals.shape[0]
    if material == "led":
        return np.broadcast_to(base_rgb.astype(np.float32), (P, 3)).copy()

    ndotl = np.clip(normals @ light_dir, 0.0, 1.0)
    ndotv = np.clip(np.einsum("ij,ij->i", normals, view_dirs), 0.0, 1.0)
    up_fac = 0.5 + 0.5 * np.clip(normals @ up_wds, -1.0, 1.0)

    # Reflection vector R = 2*(N.V)*N - V
    refl = 2.0 * ndotv[:, None] * normals - view_dirs
    refl_up = np.clip(refl @ up_wds, -1.0, 1.0)

    # Scene-adaptive hemisphere IBL reflection map (matches real sky + bright horizon + road)
    env_col = np.empty((P, 3), dtype=np.float32)
    above = refl_up >= 0.0
    if above.any():
        t = np.power(refl_up[above], 0.60)[:, None]
        env_col[above] = (1.0 - t) * sky_hor[None, :] + t * sky_top[None, :]
    if (~above).any():
        t = np.power(-refl_up[~above], 0.65)[:, None]
        dark_gnd = road_col * 0.55
        env_col[~above] = (1.0 - t) * (road_col * 1.15)[None, :] + t * dark_gnd[None, :]

    half_v = light_dir[None, :] + view_dirs
    half_v /= np.maximum(np.linalg.norm(half_v, axis=-1, keepdims=True), 1e-6)
    ndoth = np.clip(np.einsum("ij,ij->i", normals, half_v), 0.0, 1.0)
    fresnel = np.power(1.0 - ndotv, 4.0)

    b = base_rgb.astype(np.float32)[None, :]
    if material == "paint":
        # Natural outdoor metallic pearl-white fused to live scene ambient brightness
        amb_tint = (0.55 * sky_hor + 0.45 * road_col + 0.25)[None, :]
        hemi = (0.34 + 0.30 * up_fac + 0.32 * ndotl)[:, None]
        diff = b * hemi * np.clip(amb_tint, 0.72, 1.08)
        spec = np.array([[1.0, 0.99, 0.97]], dtype=np.float32) * (0.34 * np.power(ndoth, 48.0))[:, None]
        clearcoat = env_col * (0.14 + 0.42 * fresnel)[:, None]
        return np.clip(diff * 0.78 + clearcoat * 0.82 + spec, 0.0, 0.95)

    if material == "glass":
        # Seamless smoked Tesla panoramic glass with crisp real-sky Fresnel reflection
        base = b * (0.30 + 0.22 * up_fac)[:, None]
        spec = np.array([[0.94, 0.97, 1.0]], dtype=np.float32) * (0.55 * np.power(ndoth, 64.0))[:, None]
        refl_w = (0.24 + 0.58 * fresnel)[:, None]
        return np.clip(base * (1.0 - refl_w * 0.50) + env_col * refl_w + spec, 0.0, 0.98)

    if material == "wheel":
        return np.clip(b * (0.40 + 0.60 * ndotl)[:, None], 0.0, 1.0)

    # trim / diffuser
    return np.clip(b * (0.35 + 0.35 * up_fac + 0.30 * ndotl)[:, None] + env_col * (0.10 * fresnel)[:, None], 0.0, 1.0)


def rasterize_tesla_ego_car(
    canvas: np.ndarray,
    ego_to_wds: np.ndarray,
    wds_to_cam: np.ndarray,
    K: np.ndarray,
    layers: List[MeshLayer],
    ssaa: int = 2,
    alpha_scale: float = 1.0,
) -> None:
    """Render photorealistic per-pixel Phong PBR Tesla Model 3 with 2x SSAA, live-scene IBL & AO shadow."""
    alpha_scale = float(np.clip(alpha_scale, 0.0, 1.0))
    if alpha_scale <= 1e-3:
        return
    H, W = canvas.shape[:2]
    sky_top, sky_hor, road_col = _sample_scene_ibl(canvas)

    # 1) Realistic two-stage Ambient Occlusion ground shadow (wide soft penumbra + tight dark under-chassis core)
    for pad_x, pad_y, blur_k, blur_s, strength in [
        (0.46, 0.36, 51, 16.0, 0.46),
        (0.08, 0.08, 19, 5.5, 0.66),
    ]:
        sh_ego = np.array([
            [-1.02 - pad_x, -0.96 - pad_y, 0.02],
            [3.74 + pad_x, -0.96 - pad_y, 0.02],
            [3.74 + pad_x, 0.96 + pad_y, 0.02],
            [-1.02 - pad_x, 0.96 + pad_y, 0.02],
        ], dtype=np.float64)
        sh_wds = (ego_to_wds[:3, :3] @ sh_ego.T).T + ego_to_wds[:3, 3]
        sh_uv, sh_z = _project_pts(sh_wds, wds_to_cam, K)
        if np.all(sh_z > 0.2):
            m = np.zeros((H, W), dtype=np.uint8)
            cv2.fillConvexPoly(m, np.round(sh_uv).astype(np.int32), 255)
            m_f = cv2.GaussianBlur(m.astype(np.float32) / 255.0, (blur_k, blur_k), blur_s)
            a = (m_f * strength * alpha_scale)[..., None]
            canvas[:] = np.clip(canvas.astype(np.float32) * (1.0 - a), 0, 255).astype(np.uint8)

    # Compute tight screen-space ROI for fast 2x SSAA per-pixel Phong Z-buffer rasterization
    R_ego = ego_to_wds[:3, :3]
    t_ego = ego_to_wds[:3, 3]
    all_v_ego = np.concatenate([ly.verts for ly in layers], axis=0)
    all_v_wds = (R_ego @ all_v_ego.T).T + t_ego
    all_uv, all_z = _project_pts(all_v_wds, wds_to_cam, K)
    valid_z = all_z > 0.25
    if not np.any(valid_z):
        return
    u_min = max(0, int(np.floor(all_uv[valid_z, 0].min())) - 10)
    u_max = min(W, int(np.ceil(all_uv[valid_z, 0].max())) + 10)
    v_min = max(0, int(np.floor(all_uv[valid_z, 1].min())) - 10)
    v_max = min(H, int(np.ceil(all_uv[valid_z, 1].max())) + 10)
    if u_max <= u_min + 2 or v_max <= v_min + 2:
        return

    rw, rh = u_max - u_min, v_max - v_min
    hi_w, hi_h = rw * ssaa, rh * ssaa
    hi_rgb = np.zeros((hi_h, hi_w, 3), dtype=np.float32)
    hi_mask = np.zeros((hi_h, hi_w), dtype=np.uint8)
    zbuf = np.full((hi_h, hi_w), 1e9, dtype=np.float32)

    light_dir_wds = (R_ego @ np.array([-0.26, 0.34, 0.90], dtype=np.float64)).astype(np.float32)
    light_dir_wds /= max(float(np.linalg.norm(light_dir_wds)), 1e-6)
    up_wds = R_ego[:, 2].astype(np.float32)
    cam_pos_wds = np.linalg.inv(wds_to_cam)[:3, 3].astype(np.float32)

    # Vectorized per-pixel barycentric Phong rasterizer per layer
    for ly in layers:
        verts_wds = ((R_ego @ ly.verts.T).T + t_ego).astype(np.float32)
        vnorms_wds = (R_ego @ ly.vnormals.T).T.astype(np.float32)
        vnorms_wds /= np.maximum(np.linalg.norm(vnorms_wds, axis=-1, keepdims=True), 1e-6)
        uv, z = _project_pts(verts_wds.astype(np.float64), wds_to_cam, K)
        uv_hi = (uv - np.array([[u_min, v_min]], dtype=np.float64)) * float(ssaa)

        for f in ly.faces:
            z0, z1, z2 = float(z[f[0]]), float(z[f[1]]), float(z[f[2]])
            if z0 <= 0.25 or z1 <= 0.25 or z2 <= 0.25:
                continue
            p0, p1, p2 = verts_wds[f[0]], verts_wds[f[1]], verts_wds[f[2]]
            fn = np.cross(p1 - p0, p2 - p0)
            fn_norm = float(np.linalg.norm(fn))
            if fn_norm < 1e-8:
                continue
            fn /= fn_norm
            if float(np.dot(fn, cam_pos_wds - (p0 + p1 + p2) * (1.0 / 3.0))) <= 0.0:
                continue

            x0, y0 = float(uv_hi[f[0], 0]), float(uv_hi[f[0], 1])
            x1, y1 = float(uv_hi[f[1], 0]), float(uv_hi[f[1], 1])
            x2, y2 = float(uv_hi[f[2], 0]), float(uv_hi[f[2], 1])

            bx0 = max(0, int(np.floor(min(x0, x1, x2))))
            bx1 = min(hi_w - 1, int(np.ceil(max(x0, x1, x2))))
            by0 = max(0, int(np.floor(min(y0, y1, y2))))
            by1 = min(hi_h - 1, int(np.ceil(max(y0, y1, y2))))
            if bx1 < bx0 or by1 < by0:
                continue

            area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
            if abs(area) < 1e-4:
                continue
            inv_area = 1.0 / area

            xs = np.arange(bx0, bx1 + 1, dtype=np.float32) + 0.5
            ys = np.arange(by0, by1 + 1, dtype=np.float32) + 0.5
            gx, gy = np.meshgrid(xs, ys)

            w0 = ((x1 - gx) * (y2 - gy) - (x2 - gx) * (y1 - gy)) * inv_area
            w1 = ((x2 - gx) * (y0 - gy) - (x0 - gx) * (y2 - gy)) * inv_area
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not inside.any():
                continue

            # Perspective-correct depth & barycentric weights
            iw0, iw1, iw2 = w0[inside], w1[inside], w2[inside]
            inv_z = iw0 / z0 + iw1 / z1 + iw2 / z2
            zp = 1.0 / np.maximum(inv_z, 1e-5)

            sub_y, sub_x = np.nonzero(inside)
            py, px = sub_y + by0, sub_x + bx0
            # Layer priority slight bias for glass/LED/wheel over body shell (eliminates z-fighting & wheel-skirt clipping)
            if ly.material in ("glass", "led"):
                z_bias = -0.015
            elif ly.material == "wheel":
                z_bias = -0.008
            else:
                z_bias = 0.0
            z_test = zp + z_bias
            closer = z_test < zbuf[py, px]
            if not closer.any():
                continue

            py, px = py[closer], px[closer]
            zbuf[py, px] = z_test[closer]
            hi_mask[py, px] = 255

            cw0 = (iw0[closer] / z0) * zp[closer]
            cw1 = (iw1[closer] / z1) * zp[closer]
            cw2 = (iw2[closer] / z2) * zp[closer]

            pos_w = cw0[:, None] * p0 + cw1[:, None] * p1 + cw2[:, None] * p2
            if ly.smooth:
                n_w = cw0[:, None] * vnorms_wds[f[0]] + cw1[:, None] * vnorms_wds[f[1]] + cw2[:, None] * vnorms_wds[f[2]]
                n_w /= np.maximum(np.linalg.norm(n_w, axis=-1, keepdims=True), 1e-6)
            else:
                n_w = np.broadcast_to(fn, pos_w.shape).copy()

            v_w = cam_pos_wds[None, :] - pos_w
            v_w /= np.maximum(np.linalg.norm(v_w, axis=-1, keepdims=True), 1e-6)

            hi_rgb[py, px] = _shade_pixels_pbr(
                n_w, v_w, light_dir_wds, up_wds, ly.base_rgb, ly.material, sky_top, sky_hor, road_col
            )

    # Clean 2x SSAA downsample with anti-aliased edge compositing onto canvas
    lo_rgb = cv2.resize(hi_rgb * 255.0, (rw, rh), interpolation=cv2.INTER_AREA)
    lo_alpha = (cv2.resize(hi_mask, (rw, rh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0 * alpha_scale)[..., None]
    roi = canvas[v_min:v_max, u_min:u_max].astype(np.float32)
    canvas[v_min:v_max, u_min:u_max] = np.clip(roi * (1.0 - lo_alpha) + lo_rgb * lo_alpha, 0, 255).astype(np.uint8)

    # Hemisphere-gated LED optical bloom (NEVER bleeds rear taillights onto front windshield at 180 deg!)
    ego_fwd_wds = R_ego[:, 0].astype(np.float32)
    rear_c_wds = (R_ego @ np.array([-0.98, 0.0, 0.765], dtype=np.float64) + t_ego).astype(np.float32)
    cam_to_rear = cam_pos_wds - rear_c_wds
    cam_to_rear /= max(float(np.linalg.norm(cam_to_rear)), 1e-6)
    rear_vis = float(np.dot(cam_to_rear, -ego_fwd_wds))
    if rear_vis > 0.12:
        vis_w = min(1.0, (rear_vis - 0.12) / 0.35) * alpha_scale
        tl_ego = np.array([[-0.98, 0.65, 0.765], [-0.98, 0.00, 0.765], [-0.98, -0.65, 0.765]], dtype=np.float64)
        tl_wds = (R_ego @ tl_ego.T).T + t_ego
        tl_uv, tl_z = _project_pts(tl_wds, wds_to_cam, K)
        glow = np.zeros((H, W, 3), dtype=np.float32)
        for idx_l, (pt, pz) in enumerate(zip(tl_uv, tl_z)):
            if pz > 0.5:
                rad = 8 if idx_l != 1 else 4
                cv2.circle(glow, (int(pt[0]), int(pt[1])), rad, (255, 36, 30), -1)
        glow = cv2.GaussianBlur(glow, (25, 25), 7.5)
        canvas[:] = np.clip(canvas.astype(np.float32) + glow * (0.28 * vis_w), 0, 255).astype(np.uint8)

    front_c_wds = (R_ego @ np.array([3.58, 0.0, 0.58], dtype=np.float64) + t_ego).astype(np.float32)
    cam_to_front = cam_pos_wds - front_c_wds
    cam_to_front /= max(float(np.linalg.norm(cam_to_front)), 1e-6)
    front_vis = float(np.dot(cam_to_front, ego_fwd_wds))
    if front_vis > 0.18:
        vis_w = min(1.0, (front_vis - 0.18) / 0.35) * alpha_scale
        hl_ego = np.array([[3.58, 0.56, 0.58], [3.58, -0.56, 0.58]], dtype=np.float64)
        hl_wds = (R_ego @ hl_ego.T).T + t_ego
        hl_uv, hl_z = _project_pts(hl_wds, wds_to_cam, K)
        glow = np.zeros((H, W, 3), dtype=np.float32)
        for pt, pz in zip(hl_uv, hl_z):
            if pz > 0.5:
                cv2.circle(glow, (int(pt[0]), int(pt[1])), 6, (235, 245, 255), -1)
        glow = cv2.GaussianBlur(glow, (21, 21), 6.0)
        canvas[:] = np.clip(canvas.astype(np.float32) + glow * (0.22 * vis_w), 0, 255).astype(np.uint8)
