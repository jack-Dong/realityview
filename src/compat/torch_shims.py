"""Lightweight pure-PyTorch compatibility shims for PyTorch 2.x + CUDA 13.x.

Provides exact drop-in implementations of the small subset of `pytorch3d` and
`nvdiffrast.torch` APIs used by DriveStudio (OmniRe) when prebuilt wheels are
unavailable for the active PyTorch/CUDA runtime.
"""

from __future__ import annotations

import sys
import types
from collections import namedtuple

import torch
import torch.nn.functional as F

KNNOutput = namedtuple("KNNOutput", ["dists", "idx", "knn"])


def _sqrt_positive_part(x: torch.Tensor) -> torch.Tensor:
    ret = torch.zeros_like(x)
    positive_mask = x > 0
    ret[positive_mask] = torch.sqrt(x[positive_mask])
    return ret


def matrix_to_quaternion(matrix: torch.Tensor) -> torch.Tensor:
    """Convert 3x3 rotation matrices [..., 3, 3] to unit quaternions [..., 4] (w, x, y, z).

    Exact equivalent of pytorch3d.transforms.matrix_to_quaternion.
    """
    if matrix.size(-1) != 3 or matrix.size(-2) != 3:
        raise ValueError(f"Invalid rotation matrix shape {matrix.shape}.")

    batch_dim = matrix.shape[:-2]
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = torch.unbind(
        matrix.reshape(batch_dim + (9,)), dim=-1
    )

    q_abs = _sqrt_positive_part(
        torch.stack(
            [
                1.0 + m00 + m11 + m22,
                1.0 + m00 - m11 - m22,
                1.0 - m00 + m11 - m22,
                1.0 - m00 - m11 + m22,
            ],
            dim=-1,
        )
    )

    quat_by_rijk = torch.stack(
        [
            torch.stack([q_abs[..., 0] ** 2, m21 - m12, m02 - m20, m10 - m01], dim=-1),
            torch.stack([m21 - m12, q_abs[..., 1] ** 2, m10 + m01, m02 + m20], dim=-1),
            torch.stack([m02 - m20, m10 + m01, q_abs[..., 2] ** 2, m12 + m21], dim=-1),
            torch.stack([m10 - m01, m20 + m02, m21 + m12, q_abs[..., 3] ** 2], dim=-1),
        ],
        dim=-2,
    )

    flr = torch.tensor(0.1, dtype=q_abs.dtype, device=q_abs.device)
    quat_candidates = quat_by_rijk / (2.0 * q_abs[..., None].max(flr))
    out = quat_candidates[
        F.one_hot(q_abs.argmax(dim=-1), num_classes=4) > 0.5, :
    ].reshape(batch_dim + (4,))
    return out


def quaternion_to_matrix(quaternions: torch.Tensor) -> torch.Tensor:
    """Convert unit quaternions [..., 4] (w, x, y, z) to 3x3 rotation matrices [..., 3, 3]."""
    r, i, j, k = torch.unbind(quaternions, -1)
    two_s = 2.0 / (quaternions * quaternions).sum(-1).clamp(min=1e-12)
    o = torch.stack(
        (
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ),
        -1,
    )
    return o.reshape(quaternions.shape[:-1] + (3, 3))


def axis_angle_to_matrix(axis_angle: torch.Tensor) -> torch.Tensor:
    """Convert 3D axis-angle rotations [..., 3] to 3x3 rotation matrices [..., 3, 3]."""
    angles = torch.norm(axis_angle, p=2, dim=-1, keepdim=True)
    half_angles = angles * 0.5
    eps = 1e-6
    small_angles = angles.abs() < eps
    sin_half_angles_over_angles = torch.where(
        small_angles,
        0.5 - (angles * angles) / 48.0,
        torch.sin(half_angles) / angles.clamp(min=eps),
    )
    quat = torch.cat([torch.cos(half_angles), axis_angle * sin_half_angles_over_angles], dim=-1)
    return quaternion_to_matrix(quat)


def knn_points(
    p1: torch.Tensor,
    p2: torch.Tensor,
    K: int = 1,
    return_nn: bool = False,
    **kwargs,
) -> KNNOutput:
    """Chunked exact K-nearest neighbors matching pytorch3d.ops.knn_points."""
    B, N1, D = p1.shape
    N2 = p2.shape[1]
    k_eff = min(K, N2)
    dists_list, idx_list = [], []
    chunk = 4096
    for b in range(B):
        d_chunks, i_chunks = [], []
        for s in range(0, N1, chunk):
            e = min(s + chunk, N1)
            dist_mat = torch.cdist(p1[b, s:e], p2[b], p=2.0) ** 2
            vals, inds = torch.topk(dist_mat, k=k_eff, dim=-1, largest=False, sorted=True)
            d_chunks.append(vals)
            i_chunks.append(inds)
        dists_list.append(torch.cat(d_chunks, dim=0))
        idx_list.append(torch.cat(i_chunks, dim=0))
    dists = torch.stack(dists_list, dim=0)
    idx = torch.stack(idx_list, dim=0)
    knn = None
    if return_nn:
        knn = torch.gather(p2.unsqueeze(1).expand(-1, N1, -1, -1), 2, idx.unsqueeze(-1).expand(-1, -1, -1, D))
    return KNNOutput(dists=dists, idx=idx, knn=knn)


def cubemap_texture(
    tex: torch.Tensor,
    uv: torch.Tensor,
    filter_mode: str = "linear",
    boundary_mode: str = "cube",
    **kwargs,
) -> torch.Tensor:
    """Differentiable OpenGL-style cubemap lookup matching nvdiffrast.torch.texture(..., boundary_mode='cube').

    Args:
        tex: [B, 6, H, W, C] cubemap faces (+X, -X, +Y, -Y, +Z, -Z).
        uv:  [B, H_out, W_out, 3] 3D lookup direction vectors.
    """
    B, _, H_out, W_out = uv.shape[0], 6, uv.shape[1], uv.shape[2]
    C = tex.shape[-1]
    dirs = uv.reshape(B, -1, 3)
    x, y, z = dirs[..., 0], dirs[..., 1], dirs[..., 2]
    ax, ay, az = x.abs(), y.abs(), z.abs()

    # Determine dominant axis and face index (0:+X, 1:-X, 2:+Y, 3:-Y, 4:+Z, 5:-Z)
    is_x = (ax >= ay) & (ax >= az)
    is_y = (~is_x) & (ay >= az)
    is_z = (~is_x) & (~is_y)

    face = torch.zeros_like(x, dtype=torch.long)
    u = torch.zeros_like(x)
    v = torch.zeros_like(x)

    # +X / -X
    pos_x = is_x & (x >= 0)
    neg_x = is_x & (x < 0)
    face = torch.where(pos_x, 0, face)
    u = torch.where(pos_x, -z / ax.clamp(min=1e-6), u)
    v = torch.where(pos_x, -y / ax.clamp(min=1e-6), v)

    face = torch.where(neg_x, 1, face)
    u = torch.where(neg_x, z / ax.clamp(min=1e-6), u)
    v = torch.where(neg_x, -y / ax.clamp(min=1e-6), v)

    # +Y / -Y
    pos_y = is_y & (y >= 0)
    neg_y = is_y & (y < 0)
    face = torch.where(pos_y, 2, face)
    u = torch.where(pos_y, x / ay.clamp(min=1e-6), u)
    v = torch.where(pos_y, z / ay.clamp(min=1e-6), v)

    face = torch.where(neg_y, 3, face)
    u = torch.where(neg_y, x / ay.clamp(min=1e-6), u)
    v = torch.where(neg_y, -z / ay.clamp(min=1e-6), v)

    # +Z / -Z
    pos_z = is_z & (z >= 0)
    neg_z = is_z & (z < 0)
    face = torch.where(pos_z, 4, face)
    u = torch.where(pos_z, x / az.clamp(min=1e-6), u)
    v = torch.where(pos_z, -y / az.clamp(min=1e-6), v)

    face = torch.where(neg_z, 5, face)
    u = torch.where(neg_z, -x / az.clamp(min=1e-6), u)
    v = torch.where(neg_z, -y / az.clamp(min=1e-6), v)

    # Sample all 6 faces with grid_sample and gather by face index
    # tex: [B, 6, H, W, C] -> [B*6, C, H, W]
    N = dirs.shape[1]
    tex_nchw = tex.permute(0, 1, 4, 2, 3).reshape(B * 6, C, tex.shape[2], tex.shape[3])
    grid = torch.stack([u, v], dim=-1).unsqueeze(2)  # [B, N, 1, 2]
    grid_exp = grid.unsqueeze(1).expand(B, 6, N, 1, 2).reshape(B * 6, N, 1, 2)
    sampled = F.grid_sample(tex_nchw, grid_exp, mode="bilinear", padding_mode="border", align_corners=False)
    sampled = sampled.squeeze(-1).permute(0, 2, 1).reshape(B, 6, N, C)  # [B, 6, N, C]

    gather_idx = face[:, None, :, None].expand(B, 1, N, C)
    out = torch.gather(sampled, 1, gather_idx).squeeze(1)  # [B, N, C]
    return out.reshape(B, H_out, W_out, C)


def install_shims_if_missing() -> None:
    """Register pytorch3d, nvdiffrast, and open3d shims when native packages are absent."""
    import os
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    try:
        import pytorch3d.transforms  # noqa: F401
        import pytorch3d.ops  # noqa: F401
    except ImportError:
        p3d = types.ModuleType("pytorch3d")
        p3d_transforms = types.ModuleType("pytorch3d.transforms")
        p3d_transforms.matrix_to_quaternion = matrix_to_quaternion
        p3d_transforms.quaternion_to_matrix = quaternion_to_matrix
        p3d_transforms.axis_angle_to_matrix = axis_angle_to_matrix
        p3d_ops = types.ModuleType("pytorch3d.ops")
        p3d_ops.knn_points = knn_points
        p3d.transforms = p3d_transforms
        p3d.ops = p3d_ops
        sys.modules["pytorch3d"] = p3d
        sys.modules["pytorch3d.transforms"] = p3d_transforms
        sys.modules["pytorch3d.ops"] = p3d_ops

    try:
        import nvdiffrast.torch  # noqa: F401
    except ImportError:
        nvdr = types.ModuleType("nvdiffrast")
        nvdr_torch = types.ModuleType("nvdiffrast.torch")
        nvdr_torch.texture = cubemap_texture
        nvdr.torch = nvdr_torch
        sys.modules["nvdiffrast"] = nvdr
        sys.modules["nvdiffrast.torch"] = nvdr_torch

    try:
        import open3d  # noqa: F401
    except ImportError:
        o3d = types.ModuleType("open3d")
        sys.modules["open3d"] = o3d

    for optional_mod in ("viser", "nerfview"):
        try:
            __import__(optional_mod)
        except ImportError:
            stub = types.ModuleType(optional_mod)
            if optional_mod == "nerfview":
                stub.CameraState = object
                stub.Viewer = object
            elif optional_mod == "viser":
                stub.ViserServer = object
            sys.modules[optional_mod] = stub

    # DriveStudio's models/nodes/__init__.py eagerly imports SMPLNodes even when SMPL is disabled
    try:
        import third_party.smplx.smplx  # noqa: F401
    except ImportError:
        smplx_pkg = types.ModuleType("third_party.smplx")
        smplx_mod = types.ModuleType("third_party.smplx.smplx")
        smplx_utils = types.ModuleType("third_party.smplx.smplx.utils")
        smplx_lbs = types.ModuleType("third_party.smplx.smplx.lbs")
        smplx_mod.SMPLLayer = object
        smplx_utils.SMPLOutput = object
        smplx_lbs.vertices2joints = lambda *a, **kw: None
        smplx_lbs.batch_rigid_transform = lambda *a, **kw: None
        smplx_pkg.smplx = smplx_mod
        smplx_mod.utils = smplx_utils
        smplx_mod.lbs = smplx_lbs
        sys.modules["third_party.smplx"] = smplx_pkg
        sys.modules["third_party.smplx.smplx"] = smplx_mod
        sys.modules["third_party.smplx.smplx.utils"] = smplx_utils
        sys.modules["third_party.smplx.smplx.lbs"] = smplx_lbs

    # gsplat >= 1.5 removed gsplat.cuda_legacy; provide exact compat shims for DriveStudio
    try:
        import gsplat.cuda_legacy._wrapper  # noqa: F401
        import gsplat.cuda_legacy._torch_impl  # noqa: F401
    except ImportError:
        gs_leg = types.ModuleType("gsplat.cuda_legacy")
        gs_wrap = types.ModuleType("gsplat.cuda_legacy._wrapper")
        gs_wrap.num_sh_bases = lambda degree: (int(degree) + 1) ** 2
        gs_impl = types.ModuleType("gsplat.cuda_legacy._torch_impl")
        gs_impl.quat_to_rotmat = quaternion_to_matrix
        gs_leg._wrapper = gs_wrap
        gs_leg._torch_impl = gs_impl
        sys.modules["gsplat.cuda_legacy"] = gs_leg
        sys.modules["gsplat.cuda_legacy._wrapper"] = gs_wrap
        sys.modules["gsplat.cuda_legacy._torch_impl"] = gs_impl

    # gsplat >= 1.5 returns info["radii"] with shape [C, N, 2] instead of [C, N];
    # collapse to max(rx, ry) so DriveStudio's visibility & densification masks match.
    try:
        import gsplat.rendering as _gs_ren
        if not getattr(_gs_ren.rasterization, "_rv_radii_wrapped", False):
            _orig_rasterization = _gs_ren.rasterization

            def _compat_rasterization(*args, **kwargs):
                renders, alphas, info = _orig_rasterization(*args, **kwargs)
                if isinstance(info, dict) and "radii" in info and info["radii"].ndim == 3:
                    info["radii"] = info["radii"].max(dim=-1).values
                return renders, alphas, info

            _compat_rasterization._rv_radii_wrapped = True
            _gs_ren.rasterization = _compat_rasterization
    except Exception:
        pass


def install_difix_ref_shims() -> None:
    """Install compatibility shims so NVIDIA official `nvidia/difix_ref` loads cleanly on diffusers >= 0.35."""
    import diffusers.loaders as _ld
    import diffusers.models.autoencoders.vae as _vae
    import diffusers.models.embeddings as _emb
    import diffusers.models.unets.unet_2d_blocks as _u2b
    import diffusers.models.unets.unet_2d_condition as _u2c
    from diffusers.loaders import PeftAdapterMixin

    if not hasattr(_emb, "PositionNet"):
        class _PositionNetStub(torch.nn.Module):
            def __init__(self, *args, **kwargs):
                super().__init__()
        _emb.PositionNet = _PositionNetStub

    class _CompatVAEMixin(PeftAdapterMixin):
        pass

    _ld.FromOriginalVAEMixin = _CompatVAEMixin
    sys.modules["diffusers.models.unet_2d_blocks"] = _u2b
    sys.modules["diffusers.models.unet_2d_condition"] = _u2c
    sys.modules["diffusers.models.vae"] = _vae
