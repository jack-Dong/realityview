"""Photorealistic Sculpted 3D Tesla Model 3/Y Fastback Ego Vehicle Renderer.

Replaces boxy low-poly primitives with a smooth parametric lofted fastback mesh
rendered with 2x supersampled anti-aliasing (SSAA), hemisphere sky/ground studio
Fresnel clearcoat shading, tinted panoramic glass reflections, slim crimson LED
taillight signature with optical bloom, and multi-layer soft ground AO shadow.

Coordinate convention (nuScenes ego frame):
  +X forward (rear axle = 0.0, rear bumper = -0.96m, front nose = +3.72m)
  +Y left    (half-width ~= 0.94m)
  +Z up      (ground = 0.0m, roof apex ~= 1.44m)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np


@dataclass
class MeshLayer:
    verts: np.ndarray       # [V, 3] float64 in ego frame
    faces: np.ndarray       # [F, 3] int32 CCW outward
    base_rgb: np.ndarray    # [3] float64 in [0, 1]
    material: str           # "paint" | "glass" | "trim" | "wheel" | "led"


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
    n_arc: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build a closed smooth lofted surface from longitudinal cross-section stations.

    Each station generates a smooth rounded superellipse-like cross-section ring
    (bottom-right -> right flank -> rounded shoulder -> curved crown -> left flank -> bottom-left).
    """
    rings: List[np.ndarray] = []
    # Build symmetric cross-section profile angles around perimeter (18 pts per ring)
    for x, hw, zb, zt, cr, th in zip(x_stations, half_widths, z_bottoms, z_tops, crown_heights, tumblehome):
        ring_pts = []
        # Bottom edge (right to left, slight bevel)
        hw_bot = hw * 0.90
        ring_pts.append([x, -hw_bot, zb])
        ring_pts.append([x, -hw, zb + 0.14 * (zt - zb)])
        ring_pts.append([x, -hw * 1.01, zb + 0.55 * (zt - zb)])
        # Rounded right shoulder -> roof/hood crown -> left shoulder
        hw_top = hw * (1.0 - th)
        for k in range(n_arc + 1):
            ang = -np.pi * 0.5 + np.pi * (k / n_arc)  # -pi/2 (right) -> +pi/2 (left)
            s = np.sin(ang)
            c = np.cos(ang)
            # Superellipse shoulder roundness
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

    # Add end-cap centers (rear cap at station 0, front cap at station -1)
    rear_c = rings[0].mean(axis=0, keepdims=True)
    front_c = rings[-1].mean(axis=0, keepdims=True)
    idx_rear_c = verts.shape[0]
    idx_front_c = verts.shape[0] + 1
    verts = np.concatenate([verts, rear_c, front_c], axis=0)

    faces: List[List[int]] = []
    # Side quad strips between consecutive rings (outward CCW)
    for s in range(n_st - 1):
        b0 = s * n_ring
        b1 = (s + 1) * n_ring
        for j in range(n_ring):
            jn = (j + 1) % n_ring
            v00, v01 = b0 + j, b0 + jn
            v10, v11 = b1 + j, b1 + jn
            # Check orientation: cross product along (+x, +ring_ccw) points outward
            faces.append([v00, v10, v11])
            faces.append([v00, v11, v01])

    # Rear cap (normal points -X)
    for j in range(n_ring):
        jn = (j + 1) % n_ring
        faces.append([idx_rear_c, j, jn])

    # Front cap (normal points +X)
    last_b = (n_st - 1) * n_ring
    for j in range(n_ring):
        jn = (j + 1) % n_ring
        faces.append([idx_front_c, last_b + jn, last_b + j])

    faces_arr = np.array(faces, dtype=np.int32)

    # Guarantee 100% outward-pointing normals relative to shell centroid
    center = verts[:-2].mean(axis=0)
    p0 = verts[faces_arr[:, 0]]
    p1 = verts[faces_arr[:, 1]]
    p2 = verts[faces_arr[:, 2]]
    tri_n = np.cross(p1 - p0, p2 - p0)
    tri_c = (p0 + p1 + p2) / 3.0
    flip = np.einsum("ij,ij->i", tri_n, tri_c - center) < 0.0
    faces_arr[flip] = faces_arr[flip][:, [0, 2, 1]]

    return verts, faces_arr


def _build_cylinder_wheel(
    cx: float,
    cy: float,
    cz: float,
    radius: float = 0.33,
    width: float = 0.23,
    n_seg: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build a clean cylindrical tire + rim aligned along ego Y axis."""
    angles = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    y0, y1 = cy - width * 0.5, cy + width * 0.5
    ring0 = np.stack([cx + radius * np.cos(angles), np.full(n_seg, y0), cz + radius * np.sin(angles)], axis=1)
    ring1 = np.stack([cx + radius * np.cos(angles), np.full(n_seg, y1), cz + radius * np.sin(angles)], axis=1)
    c0 = np.array([[cx, y0, cz]])
    c1 = np.array([[cx, y1, cz]])
    verts = np.concatenate([ring0, ring1, c0, c1], axis=0)
    ic0, ic1 = 2 * n_seg, 2 * n_seg + 1

    faces = []
    for j in range(n_seg):
        jn = (j + 1) % n_seg
        faces.append([j, n_seg + j, n_seg + jn])
        faces.append([j, n_seg + jn, jn])
        faces.append([ic0, jn, j])
        faces.append([ic1, n_seg + j, n_seg + jn])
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
        [0, 1, 2], [0, 2, 3],
        [4, 6, 5], [4, 7, 6],
        [0, 4, 5], [0, 5, 1],
        [2, 6, 7], [2, 7, 3],
        [1, 5, 6], [1, 6, 2],
        [3, 7, 4], [3, 4, 0],
    ], dtype=np.int32)
    center = v.mean(axis=0)
    p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    flip = np.einsum("ij,ij->i", np.cross(p1 - p0, p2 - p0), (p0 + p1 + p2) / 3.0 - center) < 0.0
    f[flip] = f[flip][:, [0, 2, 1]]
    return v, f


def build_tesla_model3_mesh() -> List[MeshLayer]:
    """Construct a sleek sculpted multi-layer Tesla Model 3/Y fastback ego mesh."""
    layers: List[MeshLayer] = []

    # 1) 4 rounded tires + alloy hubs
    for wx in [0.02, 2.86]:
        for wy in [-0.84, 0.84]:
            wv, wf = _build_cylinder_wheel(wx, wy, 0.33, radius=0.33, width=0.22, n_seg=16)
            layers.append(MeshLayer(wv, wf, np.array([0.09, 0.10, 0.12]), "wheel"))

    # 2) Dark aerodynamic rear diffuser & lower rocker skirts
    dv, df = _build_lofted_shell(
        x_stations=[-0.98, -0.78, 0.0, 2.85, 3.60],
        half_widths=[0.78, 0.87, 0.90, 0.90, 0.78],
        z_bottoms=[0.20, 0.17, 0.15, 0.15, 0.18],
        z_tops=[0.38, 0.36, 0.32, 0.32, 0.34],
        crown_heights=[0.02, 0.02, 0.02, 0.02, 0.02],
        tumblehome=[0.04, 0.03, 0.02, 0.02, 0.05],
        n_arc=6,
    )
    layers.append(MeshLayer(dv, df, np.array([0.11, 0.12, 0.15]), "trim"))

    # 3) Main sculpted metallic pearl-white lower fastback body (dense smooth stations!)
    bv, bf = _build_lofted_shell(
        x_stations=[-0.96, -0.88, -0.72, -0.45, -0.05, 0.45, 1.05, 1.65, 2.25, 2.75, 3.15, 3.45, 3.64, 3.74],
        half_widths=[0.79, 0.86, 0.92, 0.94, 0.95, 0.94, 0.93, 0.93, 0.94, 0.93, 0.90, 0.84, 0.72, 0.48],
        z_bottoms=[0.34, 0.30, 0.26, 0.23, 0.22, 0.21, 0.21, 0.21, 0.22, 0.23, 0.24, 0.27, 0.31, 0.36],
        z_tops=[0.84, 0.90, 0.93, 0.94, 0.92, 0.90, 0.89, 0.88, 0.87, 0.84, 0.78, 0.70, 0.60, 0.48],
        crown_heights=[0.04, 0.055, 0.065, 0.07, 0.065, 0.055, 0.05, 0.05, 0.055, 0.06, 0.055, 0.05, 0.04, 0.02],
        tumblehome=[0.08, 0.075, 0.065, 0.06, 0.06, 0.055, 0.05, 0.05, 0.055, 0.07, 0.09, 0.10, 0.12, 0.14],
        n_arc=20,
    )
    layers.append(MeshLayer(bv, bf, np.array([0.92, 0.94, 0.97]), "paint"))

    # 4) Sculpted white roof rails / fastback C-pillar halo framing the panoramic glass
    rv, rf = _build_lofted_shell(
        x_stations=[-0.50, -0.30, -0.05, 0.25, 0.60, 1.00, 1.40, 1.75, 2.05, 2.28],
        half_widths=[0.74, 0.76, 0.77, 0.78, 0.78, 0.77, 0.76, 0.75, 0.73, 0.71],
        z_bottoms=[0.91, 0.91, 0.91, 0.90, 0.90, 0.89, 0.89, 0.88, 0.87, 0.86],
        z_tops=[0.98, 1.08, 1.20, 1.31, 1.36, 1.37, 1.34, 1.24, 1.09, 0.94],
        crown_heights=[0.04, 0.055, 0.07, 0.085, 0.09, 0.09, 0.085, 0.07, 0.05, 0.03],
        tumblehome=[0.11, 0.125, 0.14, 0.155, 0.16, 0.16, 0.155, 0.15, 0.135, 0.12],
        n_arc=20,
    )
    layers.append(MeshLayer(rv, rf, np.array([0.90, 0.92, 0.96]), "paint"))

    # 5) Liquid-smooth smoked panoramic continuous fastback glass (rear window -> roof -> front windshield)
    gv, gf = _build_lofted_shell(
        x_stations=[-0.54, -0.32, -0.08, 0.22, 0.58, 0.98, 1.38, 1.74, 2.06, 2.32],
        half_widths=[0.68, 0.70, 0.71, 0.71, 0.70, 0.69, 0.69, 0.69, 0.68, 0.67],
        z_bottoms=[0.92, 0.93, 0.93, 0.93, 0.93, 0.92, 0.92, 0.91, 0.89, 0.88],
        z_tops=[0.99, 1.10, 1.22, 1.33, 1.38, 1.39, 1.36, 1.26, 1.11, 0.95],
        crown_heights=[0.04, 0.055, 0.07, 0.085, 0.09, 0.09, 0.085, 0.07, 0.05, 0.03],
        tumblehome=[0.08, 0.095, 0.11, 0.125, 0.13, 0.13, 0.125, 0.12, 0.105, 0.09],
        n_arc=22,
    )
    layers.append(MeshLayer(gv, gf, np.array([0.07, 0.11, 0.17]), "glass"))

    # 6) Sleek sculpted aerodynamic side mirrors
    for sign_y in [-1.0, 1.0]:
        y_in = sign_y * 0.88
        y_out = sign_y * 1.10
        mv, mf = _build_box(
            1.66, 1.88,
            min(y_in, y_out), max(y_in, y_out),
            0.85, 0.96,
            taper_top_x=(0.04, 0.06), taper_top_y=0.02,
        )
        layers.append(MeshLayer(mv, mf, np.array([0.88, 0.90, 0.94]), "paint"))

    # 7) Recessed dark rear license fascia + slim Tesla Highland crimson LED taillight signature
    fv, ff = _build_box(-0.975, -0.92, -0.34, 0.34, 0.50, 0.68)
    layers.append(MeshLayer(fv, ff, np.array([0.16, 0.18, 0.21]), "trim"))

    # Left & right crisp crimson LED C-bars + subtle center light strip
    for y0, y1 in [(0.42, 0.82), (-0.82, -0.42)]:
        tv, tf = _build_box(-0.975, -0.91, y0, y1, 0.72, 0.81)
        layers.append(MeshLayer(tv, tf, np.array([1.0, 0.10, 0.10]), "led"))
    cv_, cf_ = _build_box(-0.972, -0.92, -0.42, 0.42, 0.75, 0.78)
    layers.append(MeshLayer(cv_, cf_, np.array([0.92, 0.14, 0.14]), "led"))

    return layers


def _shade_triangle(
    normal_wds: np.ndarray,
    view_dir_wds: np.ndarray,
    light_dir_wds: np.ndarray,
    up_wds: np.ndarray,
    base_rgb: np.ndarray,
    material: str,
) -> np.ndarray:
    """Studio-quality Tesla FSD v15 Fresnel + Hemisphere Environment Shading."""
    if material == "led":
        return base_rgb

    ndotl = max(0.0, float(np.dot(normal_wds, light_dir_wds)))
    ndotv = max(0.0, float(np.dot(normal_wds, view_dir_wds)))
    up_fac = 0.5 + 0.5 * float(np.dot(normal_wds, up_wds))  # 0=ground, 1=sky

    # Reflection vector for clearcoat / glass environment sheen
    refl = 2.0 * ndotv * normal_wds - view_dir_wds
    refl_up = float(np.clip(np.dot(refl, up_wds), -1.0, 1.0))

    # Crisp studio sky-horizon-asphalt gradient
    if refl_up >= 0.0:
        t = refl_up ** 0.65
        env_col = (1.0 - t) * np.array([0.86, 0.90, 0.95]) + t * np.array([0.52, 0.68, 0.88])
    else:
        t = (-refl_up) ** 0.75
        env_col = (1.0 - t) * np.array([0.55, 0.58, 0.62]) + t * np.array([0.18, 0.20, 0.23])

    # Half-vector Blinn-Phong specular highlight
    half_v = light_dir_wds + view_dir_wds
    half_v /= max(np.linalg.norm(half_v), 1e-6)
    ndoth = max(0.0, float(np.dot(normal_wds, half_v)))
    fresnel = (1.0 - ndotv) ** 4.0

    if material == "paint":
        # Natural outdoor metallic pearl-white: avoids chalky overexposure on overcast/sunny asphalt
        hemi = 0.38 + 0.28 * up_fac + 0.30 * ndotl
        diff = base_rgb * hemi
        spec = np.array([1.0, 0.99, 0.98]) * (0.28 * (ndoth ** 32.0))
        clearcoat = env_col * (0.16 + 0.34 * fresnel)
        return np.clip(diff * 0.80 + clearcoat * 0.85 + spec, 0.0, 0.94)

    if material == "glass":
        # Deep tinted Tesla panoramic roof glass with sleek cool sky reflections
        base = base_rgb * (0.38 + 0.25 * up_fac)
        spec = np.array([0.92, 0.96, 1.0]) * (0.45 * (ndoth ** 42.0))
        refl_w = 0.22 + 0.52 * fresnel
        return np.clip(base * (1.0 - refl_w * 0.55) + env_col * refl_w + spec, 0.0, 1.0)

    if material == "wheel":
        return np.clip(base_rgb * (0.45 + 0.55 * ndotl), 0.0, 1.0)

    # trim / dark diffuser
    return np.clip(base_rgb * (0.40 + 0.35 * up_fac + 0.30 * ndotl) + env_col * (0.08 * fresnel), 0.0, 1.0)


def rasterize_tesla_ego_car(
    canvas: np.ndarray,
    ego_to_wds: np.ndarray,
    wds_to_cam: np.ndarray,
    K: np.ndarray,
    layers: List[MeshLayer],
    ssaa: int = 2,
) -> None:
    """Render photorealistic sculpted Tesla Model 3/Y ego car with 2x SSAA & layered AO shadow."""
    H, W = canvas.shape[:2]

    # 1) Realistic two-stage Ambient Occlusion ground shadow (wide soft penumbra + tight dark core)
    for pad_x, pad_y, blur_k, blur_s, strength in [
        (0.42, 0.32, 45, 14.0, 0.44),  # wide soft outdoor ambient penumbra
        (0.06, 0.06, 17, 5.0, 0.62),   # deep dark under-chassis occlusion core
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
            a = (m_f * strength)[..., None]
            canvas[:] = np.clip(canvas.astype(np.float32) * (1.0 - a), 0, 255).astype(np.uint8)

    # Compute tight screen-space bounding box of ego car for fast 2x SSAA ROI rendering
    all_v_ego = np.concatenate([ly.verts for ly in layers], axis=0)
    all_v_wds = (ego_to_wds[:3, :3] @ all_v_ego.T).T + ego_to_wds[:3, 3]
    all_uv, all_z = _project_pts(all_v_wds, wds_to_cam, K)
    valid_z = all_z > 0.25
    if not np.any(valid_z):
        return
    u_min = max(0, int(np.floor(all_uv[valid_z, 0].min())) - 12)
    u_max = min(W, int(np.ceil(all_uv[valid_z, 0].max())) + 12)
    v_min = max(0, int(np.floor(all_uv[valid_z, 1].min())) - 12)
    v_max = min(H, int(np.ceil(all_uv[valid_z, 1].max())) + 12)
    if u_max <= u_min + 2 or v_max <= v_min + 2:
        return

    rw, rh = u_max - u_min, v_max - v_min
    hi_w, hi_h = rw * ssaa, rh * ssaa
    hi_rgb = np.zeros((hi_h, hi_w, 3), dtype=np.uint8)
    hi_mask = np.zeros((hi_h, hi_w), dtype=np.uint8)

    # Studio directional sun/sky key light relative to ego orientation
    R_ego = ego_to_wds[:3, :3]
    light_dir_wds = R_ego @ np.array([-0.28, 0.36, 0.89], dtype=np.float64)
    light_dir_wds /= max(np.linalg.norm(light_dir_wds), 1e-6)
    up_wds = R_ego[:, 2]
    cam_pos_wds = np.linalg.inv(wds_to_cam)[:3, 3]

    # Render each semantic layer in painter order (wheels -> diffuser -> body -> roof -> glass -> mirrors -> LEDs)
    for ly in layers:
        verts_wds = (R_ego @ ly.verts.T).T + ego_to_wds[:3, 3]
        uv, z = _project_pts(verts_wds, wds_to_cam, K)

        tri_depths = z[ly.faces].mean(axis=1)
        for fi in np.argsort(-tri_depths):
            f = ly.faces[fi]
            if np.any(z[f] <= 0.25):
                continue
            p0, p1, p2 = verts_wds[f[0]], verts_wds[f[1]], verts_wds[f[2]]
            normal = np.cross(p1 - p0, p2 - p0)
            n_norm = np.linalg.norm(normal)
            if n_norm < 1e-8:
                continue
            normal /= n_norm

            tri_c = (p0 + p1 + p2) / 3.0
            view_dir = cam_pos_wds - tri_c
            v_norm = np.linalg.norm(view_dir)
            if v_norm < 1e-6:
                continue
            view_dir /= v_norm
            if float(np.dot(normal, view_dir)) <= 0.0:
                continue

            shaded = _shade_triangle(normal, view_dir, light_dir_wds, up_wds, ly.base_rgb, ly.material)
            col_u8 = tuple(int(np.clip(c * 255.0, 0, 255)) for c in shaded)

            pts_hi = np.round((uv[f] - np.array([u_min, v_min])) * ssaa).astype(np.int32)
            cv2.fillConvexPoly(hi_rgb, pts_hi, col_u8, lineType=cv2.LINE_AA)
            cv2.fillConvexPoly(hi_mask, pts_hi, 255, lineType=cv2.LINE_AA)

    # Downsample 2x SSAA ROI cleanly onto canvas with anti-aliased alpha edge
    # Apply subtle edge-preserving bilateral smooth ONLY inside the car interior to make glass/paint liquid-smooth
    lo_rgb = cv2.resize(hi_rgb, (rw, rh), interpolation=cv2.INTER_AREA)
    lo_rgb_smooth = cv2.bilateralFilter(lo_rgb, d=5, sigmaColor=22, sigmaSpace=5).astype(np.float32)
    lo_alpha = (cv2.resize(hi_mask, (rw, rh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0)[..., None]
    roi = canvas[v_min:v_max, u_min:u_max].astype(np.float32)
    canvas[v_min:v_max, u_min:u_max] = np.clip(roi * (1.0 - lo_alpha) + lo_rgb_smooth * lo_alpha, 0, 255).astype(np.uint8)

    # Subtle crimson LED taillight bloom on the full canvas
    tl_ego = np.array([
        [-0.98, 0.64, 0.76],
        [-0.98, 0.00, 0.76],
        [-0.98, -0.64, 0.76],
    ], dtype=np.float64)
    tl_wds = (R_ego @ tl_ego.T).T + ego_to_wds[:3, 3]
    tl_uv, tl_z = _project_pts(tl_wds, wds_to_cam, K)
    glow = np.zeros((H, W, 3), dtype=np.float32)
    for idx_l, (pt, pz) in enumerate(zip(tl_uv, tl_z)):
        if pz > 0.5:
            rad = 11 if idx_l != 1 else 6
            cv2.circle(glow, (int(pt[0]), int(pt[1])), rad, (255, 38, 32), -1)
    glow = cv2.GaussianBlur(glow, (25, 25), 7.5)
    canvas[:] = np.clip(canvas.astype(np.float32) + glow * 0.36, 0, 255).astype(np.uint8)
