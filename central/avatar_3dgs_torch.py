"""
Optional PyTorch / `gsplat` CUDA differentiable 3DGS avatar refiner.

Designed for a Windows RTX PC or cloud GPU to refine the canonical rigged 3D
Gaussians produced by `CanonicalAvatar3DGSFitter` (`central/avatar_3dgs.py`)
directly against multi-view RGB-D turnaround frames through differentiable
4-bone forward LBS:

  - Optimizes `pos`, `log_scale`, `quat` (xyzw), `rgb` (via sigmoid logit),
    and `logit_opacity`.
  - Losses: L1 RGB + SSIM-like (1 - SSIM) RGB + masked L1 depth + silhouette
    alpha + flatness (`sz`) + scale-bound + opacity-entropy regularizers.
  - Periodic opacity/scale pruning and gradient-guided Gaussian splitting
    (recomputing canonical LBS weights via `avatar_rig.compute_lbs_weights`).
  - Two differentiable rasterization paths:
      1. `gsplat` CUDA fast-path (`gsplat.rasterization`, `render_mode="RGB+ED"`).
      2. Pure-PyTorch differentiable tile-based EWA fallback (CUDA / MPS / CPU).

Both `torch` and `gsplat` are strictly lazy-imported so CPU-only relays and
tests import this module with zero GPU dependencies.

NOTE: CUDA and `gsplat` execution are UNTESTED on the CPU-only
development environment (where neither `torch`, `gsplat`, nor a GPU is
installed). Only AST validity, import guards, and backend routing are verified
there; validate on a real CUDA GPU (e.g. Windows RTX PC) before production use.
"""

import copy
import inspect
import math
import time

import numpy as np

from central import avatar_rig


def _try_import_torch():
    try:
        import torch
        return torch
    except ImportError:
        return None


def _try_import_gsplat():
    try:
        import gsplat
        return gsplat
    except ImportError:
        return None


def probe_torch_backend():
    """Inspect optional `torch` / CUDA / MPS / `gsplat` availability without
    raising when packages are absent."""
    torch = _try_import_torch()
    if torch is None:
        return {
            "has_torch": False,
            "has_cuda": False,
            "has_mps": False,
            "has_gsplat": False,
            "device": None,
            "torch_version": None,
            "gsplat_version": None,
        }
    has_cuda = bool(torch.cuda.is_available())
    mps_mod = getattr(getattr(torch, "backends", None), "mps", None)
    has_mps = bool(mps_mod is not None and mps_mod.is_available())
    gsplat = _try_import_gsplat()
    has_gsplat = gsplat is not None and hasattr(gsplat, "rasterization")
    device = "cuda" if has_cuda else ("mps" if has_mps else "cpu")
    return {
        "has_torch": True,
        "has_cuda": has_cuda,
        "has_mps": has_mps,
        "has_gsplat": has_gsplat,
        "device": device,
        "torch_version": getattr(torch, "__version__", None),
        "gsplat_version": getattr(gsplat, "__version__", None) if gsplat else None,
    }


def resolve_backend(requested="auto"):
    """Resolve `"auto" | "pca" | "torch" | "gsplat"` to a concrete backend name.

    `"auto"` selects `"gsplat"` (preferred) or `"torch"` ONLY when
    `torch.cuda.is_available()` is True; otherwise it selects `"pca"` so
    CPU-only hosts always take the fast NumPy/SciPy path.
    """
    req = str(requested or "auto").strip().lower()
    if req == "pca":
        return "pca"
    if req == "auto":
        info = probe_torch_backend()
        if info["has_torch"] and info["has_cuda"]:
            return "gsplat" if info["has_gsplat"] else "torch"
        return "pca"
    if req == "torch":
        info = probe_torch_backend()
        if not info["has_torch"]:
            raise ImportError(
                "backend='torch' requires PyTorch (install with: "
                "pip install torch --index-url https://download.pytorch.org/whl/cu124)"
            )
        return "torch"
    if req == "gsplat":
        info = probe_torch_backend()
        if not info["has_torch"] or not info["has_gsplat"]:
            raise ImportError(
                "backend='gsplat' requires PyTorch + gsplat "
                "(pip install torch gsplat; see docs/ai_pipeline.md)"
            )
        if not info["has_cuda"]:
            raise RuntimeError(
                "backend='gsplat' requires a CUDA-capable GPU "
                "(torch.cuda.is_available() is False); use backend='torch' or 'pca'"
            )
        return "gsplat"
    raise ValueError("unknown 3DGS backend %r (expected auto|pca|torch|gsplat)"
                     % (requested,))


def _world_to_opencv_viewmat(ext, rig):
    """Build a `(4, 4)` float32 row-major world -> optical (OpenCV +X right,
    +Y down, +Z forward) matrix from `sensor_calib` `ext` and `rig`."""
    # Forward (optical -> world):
    #   P_d = R_ext P_o + t_ext
    #   P_v = F P_d,  F = diag(1, -1, -1)
    #   P_w = R_rig P_v + t_rig
    F = np.diag((1.0, -1.0, -1.0))
    T_ext = np.eye(4, dtype=np.float64)
    if ext is not None:
        T_ext[:3, :3] = np.asarray(ext[0], dtype=np.float64).reshape(3, 3)
        T_ext[:3, 3] = np.asarray(ext[1], dtype=np.float64).reshape(3)
    T_flip = np.eye(4, dtype=np.float64)
    T_flip[:3, :3] = F
    T_rig = np.eye(4, dtype=np.float64)
    if rig is not None:
        T_rig[:3, :3] = np.asarray(rig[0], dtype=np.float64).reshape(3, 3)
        T_rig[:3, 3] = np.asarray(rig[1], dtype=np.float64).reshape(3)
    T_o2w = T_rig @ T_flip @ T_ext
    return np.linalg.inv(T_o2w).astype(np.float32)


def _quat_xyzw_to_rot_torch(torch, q):
    qn = q / torch.clamp(torch.linalg.norm(q, dim=-1, keepdim=True), min=1e-8)
    x, y, z, w = qn[:, 0], qn[:, 1], qn[:, 2], qn[:, 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    row0 = torch.stack((1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)), dim=-1)
    row1 = torch.stack((2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)), dim=-1)
    row2 = torch.stack((2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def _rot_to_quat_wxyz_torch(torch, R):
    """Differentiable proper 3x3 rotation matrix -> (w, x, y, z) unit quat."""
    m00, m11, m22 = R[:, 0, 0], R[:, 1, 1], R[:, 2, 2]
    tr = m00 + m11 + m22
    q0 = torch.stack((
        tr + 1.0,
        R[:, 2, 1] - R[:, 1, 2],
        R[:, 0, 2] - R[:, 2, 0],
        R[:, 1, 0] - R[:, 0, 1],
    ), dim=-1)
    q1 = torch.stack((
        R[:, 2, 1] - R[:, 1, 2],
        1.0 + m00 - m11 - m22,
        R[:, 0, 1] + R[:, 1, 0],
        R[:, 0, 2] + R[:, 2, 0],
    ), dim=-1)
    q2 = torch.stack((
        R[:, 0, 2] - R[:, 2, 0],
        R[:, 0, 1] + R[:, 1, 0],
        1.0 + m11 - m00 - m22,
        R[:, 1, 2] + R[:, 2, 1],
    ), dim=-1)
    q3 = torch.stack((
        R[:, 1, 0] - R[:, 0, 1],
        R[:, 0, 2] + R[:, 2, 0],
        R[:, 1, 2] + R[:, 2, 1],
        1.0 + m22 - m00 - m11,
    ), dim=-1)
    c0 = (tr > 0.0).unsqueeze(-1)
    c1 = ((m00 >= m11) & (m00 >= m22)).unsqueeze(-1)
    c2 = (m11 >= m22).unsqueeze(-1)
    q = torch.where(c0, q0, torch.where(c1, q1, torch.where(c2, q2, q3)))
    return q / torch.clamp(torch.linalg.norm(q, dim=-1, keepdim=True), min=1e-8)


def _forward_lbs_torch(torch, pos, scales, quat_xyzw, bone_idx, bone_w, skin_mats):
    """Differentiable 4-bone LBS returning `(pos_w, cov_w, R_loc)`."""
    R_loc = _quat_xyzw_to_rot_torch(torch, quat_xyzw)
    RS = R_loc * scales.unsqueeze(-2)
    M = (
        bone_w[:, 0].view(-1, 1, 1) * skin_mats[bone_idx[:, 0]]
        + bone_w[:, 1].view(-1, 1, 1) * skin_mats[bone_idx[:, 1]]
        + bone_w[:, 2].view(-1, 1, 1) * skin_mats[bone_idx[:, 2]]
        + bone_w[:, 3].view(-1, 1, 1) * skin_mats[bone_idx[:, 3]]
    )
    A = M[:, :3, :3]
    t = M[:, :3, 3]
    pos_w = torch.bmm(A, pos.unsqueeze(-1)).squeeze(-1) + t
    ARS = torch.bmm(A, RS)
    cov_w = torch.bmm(ARS, ARS.transpose(-1, -2))
    return pos_w, cov_w, R_loc


def _ssim_loss_torch(torch, F, pred_hwc, gt_hwc, window=7):
    """Differentiable local-window `1 - SSIM` loss on `(H, W, 3)` in [0, 1]."""
    x = pred_hwc.permute(2, 0, 1).unsqueeze(0)
    y = gt_hwc.permute(2, 0, 1).unsqueeze(0)
    if x.shape[2] < window or x.shape[3] < window:
        return torch.mean(torch.abs(x - y))
    pad = window // 2
    mu_x = F.avg_pool2d(x, window, stride=1, padding=pad)
    mu_y = F.avg_pool2d(y, window, stride=1, padding=pad)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y
    sig_x2 = torch.clamp(F.avg_pool2d(x * x, window, stride=1, padding=pad) - mu_x2, min=0.0)
    sig_y2 = torch.clamp(F.avg_pool2d(y * y, window, stride=1, padding=pad) - mu_y2, min=0.0)
    sig_xy = F.avg_pool2d(x * y, window, stride=1, padding=pad) - mu_xy
    c1 = 0.01 * 0.01
    c2 = 0.03 * 0.03
    ssim = ((2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)) / (
        (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2)
    )
    return torch.clamp(1.0 - ssim.mean(), min=0.0, max=2.0)


def _render_ewa_torch(torch, pos_w, cov_w, colors, opacities, viewmat_cv, K,
                      width, height, bg_rgb, tile_size=16, eps2d=0.3,
                      near=0.05, max_radius_px=128):
    """Pure-PyTorch differentiable tile-based EWA 3DGS rasterizer (OpenCV
    camera convention: +X right, +Y down, +Z forward). Works on CUDA/MPS/CPU."""
    device = pos_w.device
    dtype = pos_w.dtype
    W_rot = viewmat_cv[:3, :3]
    t_v = viewmat_cv[:3, 3]
    p_cam = pos_w @ W_rot.t() + t_v.unsqueeze(0)
    tz = p_cam[:, 2]

    with torch.no_grad():
        vis = (tz > near) & torch.isfinite(tz) & (opacities >= (1.0 / 255.0))
        vis_idx = torch.nonzero(vis, as_tuple=False).squeeze(-1)
    if vis_idx.numel() == 0:
        rgb_out = bg_rgb.view(1, 1, 3).expand(height, width, 3).clone()
        z_out = torch.zeros((height, width), device=device, dtype=dtype)
        return rgb_out, z_out, z_out

    pc = p_cam[vis_idx]
    z = pc[:, 2]
    inv_z = 1.0 / z
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    xn = pc[:, 0] * inv_z
    yn = pc[:, 1] * inv_z
    u = fx * xn + cx
    v = fy * yn + cy

    lim_x = 1.3 * max(float(cx), float(width - cx), 1.0) / max(float(fx), 1e-6)
    lim_y = 1.3 * max(float(cy), float(height - cy), 1.0) / max(float(fy), 1e-6)
    xnc = torch.clamp(xn, -lim_x, lim_x)
    ync = torch.clamp(yn, -lim_y, lim_y)

    cov_c = torch.einsum("ij,njk,lk->nil", W_rot, cov_w[vis_idx], W_rot)
    zeros = torch.zeros_like(z)
    j0 = torch.stack((fx * inv_z, zeros, -fx * xnc * inv_z), dim=-1)
    j1 = torch.stack((zeros, fy * inv_z, -fy * ync * inv_z), dim=-1)
    J = torch.stack((j0, j1), dim=-2)
    cov2 = torch.bmm(torch.bmm(J, cov_c), J.transpose(-1, -2))
    a = cov2[:, 0, 0] + eps2d
    b = cov2[:, 0, 1]
    c = cov2[:, 1, 1] + eps2d
    det = a * c - b * b

    with torch.no_grad():
        rx = torch.clamp(torch.ceil(3.0 * torch.sqrt(torch.clamp(a, min=1e-4))),
                         max=float(max_radius_px))
        ry = torch.clamp(torch.ceil(3.0 * torch.sqrt(torch.clamp(c, min=1e-4))),
                         max=float(max_radius_px))
        in_scr = (
            (det > 1e-8) & torch.isfinite(det)
            & (u + rx >= 0) & (u - rx < width)
            & (v + ry >= 0) & (v - ry < height)
        )
        scr_idx = torch.nonzero(in_scr, as_tuple=False).squeeze(-1)
        if scr_idx.numel() == 0:
            rgb_out = bg_rgb.view(1, 1, 3).expand(height, width, 3).clone()
            z_out = torch.zeros((height, width), device=device, dtype=dtype)
            return rgb_out, z_out, z_out
        order = scr_idx[torch.argsort(z[scr_idx])]

    u_s = u[order]
    v_s = v[order]
    z_s = z[order]
    inv_det = 1.0 / torch.clamp(det[order], min=1e-8)
    c0 = c[order] * inv_det
    c1 = -b[order] * inv_det
    c2 = a[order] * inv_det
    orig_idx = vis_idx[order]
    op_s = opacities[orig_idx]
    col_s = colors[orig_idx]

    ts = max(8, int(tile_size))
    ntx = (width + ts - 1) // ts
    nty = (height + ts - 1) // ts
    with torch.no_grad():
        u_np = u_s.detach().cpu().numpy()
        v_np = v_s.detach().cpu().numpy()
        rx_np = rx[order].detach().cpu().numpy()
        ry_np = ry[order].detach().cpu().numpy()
        x0_t = np.clip(np.floor(u_np - rx_np).astype(np.int32) // ts, 0, ntx - 1)
        x1_t = np.clip(np.floor(u_np + rx_np).astype(np.int32) // ts, 0, ntx - 1)
        y0_t = np.clip(np.floor(v_np - ry_np).astype(np.int32) // ts, 0, nty - 1)
        y1_t = np.clip(np.floor(v_np + ry_np).astype(np.int32) // ts, 0, nty - 1)
        nxs = (x1_t - x0_t + 1).astype(np.int64)
        nys = (y1_t - y0_t + 1).astype(np.int64)
        ne = nxs * nys
        ns = u_np.shape[0]
        g_ids = np.repeat(np.arange(ns, dtype=np.int64), ne)
        starts = np.zeros(ns, dtype=np.int64)
        if ns > 1:
            np.cumsum(ne[:-1], out=starts[1:])
        loc = np.arange(int(ne.sum()), dtype=np.int64) - starts[g_ids]
        tid = (y0_t[g_ids] + loc // nxs[g_ids]) * ntx + (x0_t[g_ids] + loc % nxs[g_ids])
        to = np.argsort(tid, kind="mergesort")
        tid_s = tid[to]
        gid_s = g_ids[to]
        uniq_t, t_st, t_cnt = np.unique(tid_s, return_index=True, return_counts=True)
        tile_map = {
            int(t): gid_s[int(s):int(s + cn)]
            for t, s, cn in zip(uniq_t, t_st, t_cnt)
        }

    # Assemble image cleanly from tile tensors (no in-place autograd hazards).
    rgb_rows = []
    alpha_rows = []
    depth_rows = []
    chunk_sz = 48
    for ty_i in range(nty):
        py0 = ty_i * ts
        py1 = min(height, py0 + ts)
        th = py1 - py0
        py = torch.arange(py0, py1, device=device, dtype=dtype).view(1, th, 1)
        r_cols, a_cols, d_cols = [], [], []
        for tx_i in range(ntx):
            px0 = tx_i * ts
            px1 = min(width, px0 + ts)
            tw = px1 - px0
            g_np = tile_map.get(ty_i * ntx + tx_i)
            if g_np is None or g_np.size == 0:
                r_cols.append(bg_rgb.view(1, 1, 3).expand(th, tw, 3))
                a_cols.append(torch.zeros((th, tw), device=device, dtype=dtype))
                d_cols.append(torch.zeros((th, tw), device=device, dtype=dtype))
                continue
            px = torch.arange(px0, px1, device=device, dtype=dtype).view(1, 1, tw)
            T_tile = torch.ones((th, tw), device=device, dtype=dtype)
            c_tile = torch.zeros((th, tw, 3), device=device, dtype=dtype)
            d_tile = torch.zeros((th, tw), device=device, dtype=dtype)
            for off in range(0, g_np.size, chunk_sz):
                gi = torch.as_tensor(g_np[off:off + chunk_sz],
                                     device=device, dtype=torch.long)
                dx = px - u_s[gi].view(-1, 1, 1)
                dy = py - v_s[gi].view(-1, 1, 1)
                power = -0.5 * (
                    c0[gi].view(-1, 1, 1) * dx * dx
                    + 2.0 * c1[gi].view(-1, 1, 1) * dx * dy
                    + c2[gi].view(-1, 1, 1) * dy * dy
                )
                inside = (power >= -4.5) & (power <= 0.0)
                p_safe = torch.where(inside, power, torch.full_like(power, -20.0))
                alpha = torch.clamp(op_s[gi].view(-1, 1, 1) * torch.exp(p_safe),
                                    max=0.99)
                alpha = torch.where(inside & (alpha >= (1.0 / 255.0)),
                                    alpha, torch.zeros_like(alpha))
                cp = torch.cumprod(1.0 - alpha, dim=0)
                if gi.numel() > 1:
                    T_bef = torch.cat(
                        (T_tile.unsqueeze(0), T_tile.unsqueeze(0) * cp[:-1]),
                        dim=0)
                else:
                    T_bef = T_tile.unsqueeze(0)
                wt = T_bef * alpha
                c_tile = c_tile + torch.einsum("khw,kc->hwc", wt, col_s[gi])
                d_tile = d_tile + torch.einsum("khw,k->hw", wt, z_s[gi])
                T_tile = T_tile * cp[-1]
                if float(T_tile.detach().max().item()) < 1e-3:
                    break
            a_tile = torch.clamp(1.0 - T_tile, 0.0, 1.0)
            r_cols.append(c_tile + T_tile.unsqueeze(-1) * bg_rgb.view(1, 1, 3))
            a_cols.append(a_tile)
            d_cols.append(torch.where(
                a_tile > 1e-4, d_tile / torch.clamp(a_tile, min=1e-4),
                torch.zeros_like(d_tile)))
        rgb_rows.append(torch.cat(r_cols, dim=1))
        alpha_rows.append(torch.cat(a_cols, dim=1))
        depth_rows.append(torch.cat(d_cols, dim=1))

    return (torch.cat(rgb_rows, dim=0),
            torch.cat(alpha_rows, dim=0),
            torch.cat(depth_rows, dim=0))


def _render_gsplat(torch, gsplat, pos_w, cov_w, colors, opacities, viewmat_cv,
                   K, width, height, bg_rgb, supports_covars):
    """Differentiable `gsplat` CUDA fast-path (`render_mode='RGB+ED'`)."""
    if supports_covars:
        # gsplat >= 1.0 accepts precomputed 3D world covariances directly.
        renders, alphas, _info = gsplat.rasterization(
            means=pos_w,
            quats=None,
            scales=None,
            opacities=opacities,
            colors=colors,
            viewmats=viewmat_cv.unsqueeze(0),
            Ks=K.unsqueeze(0),
            width=int(width),
            height=int(height),
            near_plane=0.05,
            backgrounds=bg_rgb.unsqueeze(0),
            render_mode="RGB+ED",
            covars=cov_w,
        )
    else:
        evals, evecs = torch.linalg.eigh(
            cov_w + 1e-10 * torch.eye(3, device=cov_w.device, dtype=cov_w.dtype))
        scales_w = torch.sqrt(torch.clamp(evals, min=1e-10))
        det = torch.linalg.det(evecs)
        evecs = torch.where(
            (det < 0.0).view(-1, 1, 1),
            torch.cat((-evecs[:, :, :1], evecs[:, :, 1:]), dim=-1),
            evecs,
        )
        quats_wxyz = _rot_to_quat_wxyz_torch(torch, evecs)
        renders, alphas, _info = gsplat.rasterization(
            means=pos_w,
            quats=quats_wxyz,
            scales=scales_w,
            opacities=opacities,
            colors=colors,
            viewmats=viewmat_cv.unsqueeze(0),
            Ks=K.unsqueeze(0),
            width=int(width),
            height=int(height),
            near_plane=0.05,
            backgrounds=bg_rgb.unsqueeze(0),
            render_mode="RGB+ED",
        )
    rgb = renders[0, :, :, :3]
    depth = renders[0, :, :, 3]
    alpha = alphas[0, :, :, 0]
    return rgb, alpha, depth


def _undistort_rgbd_to_pinhole(d_u16, rgb_u8, fx, fy, cx, cy, dist, step):
    """Resample a Brown-Conrady distorted RGB-D frame onto a pinhole grid at
    `1/step` resolution so `gsplat` / EWA pinhole `K` matches Kinect rays."""
    h0, w0 = d_u16.shape
    h = (h0 + step - 1) // step
    w = (w0 + step - 1) // step
    fx_s = fx / step
    fy_s = fy / step
    cx_s = cx / step
    cy_s = cy / step
    k1, k2, p1, p2, k3, k4, k5, k6 = (list(dist) + [0.0] * 8)[:8]
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float64),
                         np.arange(h, dtype=np.float64))
    x = (uu - cx_s) / fx_s
    y = (vv - cy_s) / fy_s
    r2 = x * x + y * y
    denom = 1.0 + r2 * (k4 + r2 * (k5 + r2 * k6))
    denom = np.where(np.abs(denom) > 1e-6, denom, 1.0)
    radial = (1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))) / denom
    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    ud = np.rint(fx * xd + cx).astype(np.int32)
    vd = np.rint(fy * yd + cy).astype(np.int32)
    inside = (ud >= 0) & (ud < w0) & (vd >= 0) & (vd < h0)
    ud_c = np.clip(ud, 0, w0 - 1)
    vd_c = np.clip(vd, 0, h0 - 1)
    d_out = np.where(inside, d_u16[vd_c, ud_c], np.uint16(0))
    rgb_out = np.where(inside[:, :, None], rgb_u8[vd_c, ud_c], np.uint8(0))
    return d_out, rgb_out, fx_s, fy_s, cx_s, cy_s


def _prepare_view(view, rest_bones, render_scale):
    """Downsample (and undistort if Brown-Conrady `dist` is non-zero) one
    RGB-D turnaround view for pinhole differentiable rasterization."""
    d_u16 = np.asarray(view["depth_u16"], dtype=np.uint16)
    rgb_u8 = np.asarray(view["rgb_u8"], dtype=np.uint8)
    step = max(1, int(round(1.0 / max(0.125, min(1.0, float(render_scale))))))
    dist = view.get("dist")
    if dist is not None and any(abs(float(c)) > 1e-9 for c in dist):
        d_sub, rgb_sub, fx, fy, cx, cy = _undistort_rgbd_to_pinhole(
            d_u16, rgb_u8, float(view["fx"]), float(view["fy"]),
            float(view["cx"]), float(view["cy"]), dist, step)
    else:
        d_sub = d_u16[::step, ::step]
        rgb_sub = rgb_u8[::step, ::step]
        fx = float(view["fx"]) / step
        fy = float(view["fy"]) / step
        cx = float(view["cx"]) / step
        cy = float(view["cy"]) / step
    h, w = d_sub.shape
    K = np.array(((fx, 0.0, cx), (0.0, fy, cy), (0.0, 0.0, 1.0)),
                 dtype=np.float32)
    if "viewmat_cv" in view and view["viewmat_cv"] is not None:
        vmat = np.asarray(view["viewmat_cv"], dtype=np.float32).reshape(4, 4)
    else:
        vmat = _world_to_opencv_viewmat(view.get("ext"), view.get("rig"))
    skin = avatar_rig.compute_skinning_matrices(
        rest_bones, view.get("skeleton_joints")).astype(np.float32)
    depth_m = d_sub.astype(np.float32) * np.float32(0.001)
    mask = (d_sub > 0).astype(np.float32)
    rgb_f = rgb_sub.astype(np.float32) / np.float32(255.0)
    return {
        "rgb": rgb_f,
        "depth": depth_m,
        "mask": mask,
        "K": K,
        "viewmat": vmat,
        "skin_mats": skin,
        "width": w,
        "height": h,
    }


class TorchAvatar3DGSRefiner:
    """Differentiable PyTorch / `gsplat` 3DGS refiner initialized from a
    `CanonicalAvatar3DGSFitter` canonical avatar.

    NOTE: CUDA / `gsplat` execution is untested on CPU-only hosts.
    """

    def __init__(self, backend="auto", device=None, num_iters=250,
                 max_gaussians=65000, lr_pos=1.6e-4, lr_scale=5e-3,
                 lr_quat=1e-3, lr_rgb=8e-3, lr_opacity=2e-2,
                 lambda_ssim=0.2, lambda_depth=0.5, lambda_alpha=0.5,
                 lambda_flat=2.0, lambda_scale=0.5, lambda_opacity=0.01,
                 min_scale_m=0.0008, max_scale_m=0.022, max_normal_scale_m=0.004,
                 densify_every=60, densify_until=180, prune_opacity=0.05,
                 split_grad_thresh=2e-4, render_scale=0.5, tile_size=16,
                 seed=42):
        self.requested_backend = str(backend or "auto").strip().lower()
        self.device_arg = device
        self.num_iters = max(1, int(num_iters))
        self.max_gaussians = max(64, int(max_gaussians))
        self.lr_pos = float(lr_pos)
        self.lr_scale = float(lr_scale)
        self.lr_quat = float(lr_quat)
        self.lr_rgb = float(lr_rgb)
        self.lr_opacity = float(lr_opacity)
        self.lambda_ssim = float(lambda_ssim)
        self.lambda_depth = float(lambda_depth)
        self.lambda_alpha = float(lambda_alpha)
        self.lambda_flat = float(lambda_flat)
        self.lambda_scale = float(lambda_scale)
        self.lambda_opacity = float(lambda_opacity)
        self.min_scale_m = float(min_scale_m)
        self.max_scale_m = float(max_scale_m)
        self.max_normal_scale_m = float(max_normal_scale_m)
        self.densify_every = max(0, int(densify_every))
        self.densify_until = max(0, int(densify_until))
        self.prune_opacity = float(prune_opacity)
        self.split_grad_thresh = float(split_grad_thresh)
        self.render_scale = float(render_scale)
        self.tile_size = int(tile_size)
        self.seed = int(seed)

    def refine(self, init_avatar, views, progress_cb=None, timeout_s=None):
        """Refine `init_avatar` in canonical space against `views`.

        Returns a new avatar dict with updated `positions, scales, quats, rgba,
        rgb, opacity, bone_idx, bone_weights, normals, confidence, meta`.
        """
        torch = _try_import_torch()
        if torch is None:
            raise ImportError(
                "TorchAvatar3DGSRefiner requires PyTorch "
                "(pip install torch; see docs/ai_pipeline.md)"
            )
        import torch.nn.functional as F

        use_gsplat = False
        gsplat = None
        supports_covars = False
        if self.requested_backend == "gsplat":
            resolve_backend("gsplat")
            gsplat = _try_import_gsplat()
            use_gsplat = True
        elif self.requested_backend == "auto":
            if torch.cuda.is_available():
                gsplat = _try_import_gsplat()
                use_gsplat = gsplat is not None and hasattr(gsplat, "rasterization")
        elif self.requested_backend != "torch":
            raise ValueError("unsupported refiner backend: %r"
                             % (self.requested_backend,))

        if self.device_arg is not None:
            device = torch.device(self.device_arg)
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        elif (getattr(getattr(torch, "backends", None), "mps", None) is not None
              and torch.backends.mps.is_available()):
            device = torch.device("mps")
        else:
            device = torch.device("cpu")

        if use_gsplat and device.type != "cuda":
            use_gsplat = False
        if use_gsplat:
            sig = inspect.signature(gsplat.rasterization)
            supports_covars = "covars" in sig.parameters

        meta = copy.deepcopy(init_avatar.get("meta") or {})
        rest_bones = meta.get("rest_bones")
        if not rest_bones or not views:
            return copy.deepcopy(init_avatar)

        t0 = time.perf_counter()
        rng = np.random.RandomState(self.seed)
        torch.manual_seed(self.seed)

        prep_views = []
        for vw in views:
            pv = _prepare_view(vw, rest_bones, self.render_scale)
            prep_views.append({
                "rgb": torch.from_numpy(pv["rgb"]).to(device),
                "depth": torch.from_numpy(pv["depth"]).to(device),
                "mask": torch.from_numpy(pv["mask"]).to(device),
                "K": torch.from_numpy(pv["K"]).to(device),
                "viewmat": torch.from_numpy(pv["viewmat"]).to(device),
                "skin_mats": torch.from_numpy(pv["skin_mats"]).to(device),
                "width": pv["width"],
                "height": pv["height"],
            })

        def _logit_np(x):
            xc = np.clip(x, 1e-4, 1.0 - 1e-4)
            return np.log(xc / (1.0 - xc)).astype(np.float32)

        pos_np = np.asarray(init_avatar["positions"], dtype=np.float32)
        sc_np = np.clip(np.asarray(init_avatar["scales"], dtype=np.float32),
                        self.min_scale_m, self.max_scale_m)
        q_np = np.asarray(init_avatar["quats"], dtype=np.float32)
        rgba_np = np.asarray(init_avatar["rgba"], dtype=np.uint8)
        rgb01_np = rgba_np[:, :3].astype(np.float32) / 255.0
        op01_np = rgba_np[:, 3].astype(np.float32) / 255.0
        bi_np = np.asarray(init_avatar["bone_idx"], dtype=np.int64)
        bw_np = np.asarray(init_avatar["bone_weights"], dtype=np.float32)
        bw_np = bw_np / np.maximum(bw_np.sum(axis=1, keepdims=True), 1e-8)

        pos = torch.nn.Parameter(torch.from_numpy(pos_np.copy()).to(device))
        log_scale = torch.nn.Parameter(
            torch.from_numpy(np.log(sc_np)).to(device))
        quat = torch.nn.Parameter(torch.from_numpy(q_np.copy()).to(device))
        rgb_logit = torch.nn.Parameter(
            torch.from_numpy(_logit_np(rgb01_np)).to(device))
        logit_op = torch.nn.Parameter(
            torch.from_numpy(_logit_np(op01_np)).to(device))
        bone_idx = torch.from_numpy(bi_np).to(device)
        bone_w = torch.from_numpy(bw_np).to(device)

        def _make_opt():
            return torch.optim.Adam([
                {"params": [pos], "lr": self.lr_pos},
                {"params": [log_scale], "lr": self.lr_scale},
                {"params": [quat], "lr": self.lr_quat},
                {"params": [rgb_logit], "lr": self.lr_rgb},
                {"params": [logit_op], "lr": self.lr_opacity},
            ], eps=1e-15)

        opt = _make_opt()
        grad_accum = torch.zeros(pos.shape[0], device=device)
        grad_count = 0
        first_loss = None
        last_loss = None
        iters_done = 0
        n_pruned_total = 0
        n_split_total = 0
        n_views = len(prep_views)

        for it in range(self.num_iters):
            if timeout_s is not None and (time.perf_counter() - t0) >= float(timeout_s):
                break
            vw = prep_views[int(rng.randint(0, n_views))]
            # Random dark/light background discourages transparent floaters.
            bg_val = 0.0 if (it % 2 == 0) else float(rng.uniform(0.0, 1.0))
            bg = torch.full((3,), bg_val, device=device, dtype=torch.float32)

            opt.zero_grad(set_to_none=True)
            scales = torch.exp(torch.clamp(
                log_scale, math.log(self.min_scale_m), math.log(self.max_scale_m * 1.5)))
            colors = torch.sigmoid(rgb_logit)
            opacities = torch.sigmoid(logit_op)

            pos_w, cov_w, _R_loc = _forward_lbs_torch(
                torch, pos, scales, quat, bone_idx, bone_w, vw["skin_mats"])

            if use_gsplat:
                pred_rgb, pred_a, pred_d = _render_gsplat(
                    torch, gsplat, pos_w, cov_w, colors, opacities,
                    vw["viewmat"], vw["K"], vw["width"], vw["height"],
                    bg, supports_covars)
            else:
                pred_rgb, pred_a, pred_d = _render_ewa_torch(
                    torch, pos_w, cov_w, colors, opacities,
                    vw["viewmat"], vw["K"], vw["width"], vw["height"],
                    bg, tile_size=self.tile_size)

            mask = vw["mask"]
            gt_rgb = vw["rgb"] * mask.unsqueeze(-1) + bg.view(1, 1, 3) * (1.0 - mask.unsqueeze(-1))
            l1 = torch.mean(torch.abs(pred_rgb - gt_rgb))
            l_ssim = _ssim_loss_torch(torch, F, pred_rgb, gt_rgb)
            l_rgb = (1.0 - self.lambda_ssim) * l1 + self.lambda_ssim * l_ssim

            valid_d = (mask > 0.5) & (vw["depth"] > 0.1)
            if bool(valid_d.any()):
                l_depth = torch.mean(torch.abs(pred_d[valid_d] - vw["depth"][valid_d]))
            else:
                l_depth = torch.zeros((), device=device)

            l_alpha = torch.mean(torch.abs(pred_a - mask))
            l_flat = torch.mean(F.relu(scales[:, 2] - self.max_normal_scale_m))
            l_scale = torch.mean(F.relu(scales[:, :2] - self.max_scale_m))
            op_c = torch.clamp(opacities, 1e-4, 1.0 - 1e-4)
            l_op = -torch.mean(op_c * torch.log(op_c) + (1.0 - op_c) * torch.log(1.0 - op_c))

            loss = (
                l_rgb
                + self.lambda_depth * l_depth
                + self.lambda_alpha * l_alpha
                + self.lambda_flat * l_flat
                + self.lambda_scale * l_scale
                + self.lambda_opacity * l_op
            )
            loss.backward()
            if pos.grad is not None and pos.grad.shape[0] == grad_accum.shape[0]:
                with torch.no_grad():
                    grad_accum += torch.linalg.norm(pos.grad, dim=-1)
                    grad_count += 1
            opt.step()

            lv = float(loss.detach().item())
            if first_loss is None:
                first_loss = lv
            last_loss = lv
            iters_done += 1

            # Periodic prune & split in canonical space.
            if (self.densify_every > 0 and (it + 1) % self.densify_every == 0
                    and (it + 1) <= self.densify_until and grad_count > 0):
                with torch.no_grad():
                    op_now = torch.sigmoid(logit_op)
                    sc_now = torch.exp(log_scale)
                    keep = (
                        (op_now >= self.prune_opacity)
                        & torch.isfinite(pos).all(dim=-1)
                        & (sc_now.max(dim=-1).values <= self.max_scale_m * 1.4)
                    )
                    if int(keep.sum().item()) >= 64:
                        n_pruned_total += int((~keep).sum().item())
                        avg_g = (grad_accum / float(grad_count))[keep]
                        p_k = pos[keep]
                        ls_k = log_scale[keep]
                        q_k = quat[keep]
                        r_k = rgb_logit[keep]
                        o_k = logit_op[keep]
                        sc_k = sc_now[keep]

                        room = max(0, self.max_gaussians - int(p_k.shape[0]))
                        split_mask = (
                            (avg_g >= self.split_grad_thresh)
                            & (sc_k[:, :2].max(dim=-1).values > self.max_scale_m * 0.45)
                        )
                        s_idx = torch.nonzero(split_mask, as_tuple=False).squeeze(-1)
                        if room > 0 and s_idx.numel() > 0:
                            if s_idx.numel() > room:
                                top = torch.topk(avg_g[s_idx], k=room).indices
                                s_idx = s_idx[top]
                            R_s = _quat_xyzw_to_rot_torch(torch, q_k[s_idx])
                            major = R_s[:, :, 0] * (0.45 * sc_k[s_idx, 0:1])
                            p_child = p_k[s_idx] - major
                            p_k[s_idx] = p_k[s_idx] + major
                            ls_new = ls_k[s_idx].clone()
                            ls_new[:, 0] -= math.log(1.45)
                            ls_k[s_idx] = ls_new
                            p_k = torch.cat((p_k, p_child), dim=0)
                            ls_k = torch.cat((ls_k, ls_new), dim=0)
                            q_k = torch.cat((q_k, q_k[s_idx]), dim=0)
                            r_k = torch.cat((r_k, r_k[s_idx]), dim=0)
                            o_k = torch.cat((o_k, o_k[s_idx]), dim=0)
                            n_split_total += int(s_idx.numel())

                        bi_new, bw_new = avatar_rig.compute_lbs_weights(
                            p_k.cpu().numpy(), rest_bones)
                        pos = torch.nn.Parameter(p_k)
                        log_scale = torch.nn.Parameter(ls_k)
                        quat = torch.nn.Parameter(q_k)
                        rgb_logit = torch.nn.Parameter(r_k)
                        logit_op = torch.nn.Parameter(o_k)
                        bone_idx = torch.from_numpy(bi_new.astype(np.int64)).to(device)
                        bone_w = torch.from_numpy(bw_new.astype(np.float32)).to(device)
                        opt = _make_opt()
                        grad_accum = torch.zeros(pos.shape[0], device=device)
                        grad_count = 0

            if progress_cb is not None and (it + 1) % max(1, self.num_iters // 5) == 0:
                progress_cb((it + 1) / float(self.num_iters),
                            "Refining 3DGS iter %d/%d (loss=%.4f)"
                            % (it + 1, self.num_iters, lv))

        with torch.no_grad():
            pos_out = pos.detach().cpu().numpy().astype(np.float32)
            sc_out = torch.exp(torch.clamp(
                log_scale, math.log(self.min_scale_m), math.log(self.max_scale_m)
            )).detach().cpu().numpy().astype(np.float32)
            sc_out[:, 2] = np.minimum(sc_out[:, 2], self.max_normal_scale_m)
            qn = quat / torch.clamp(torch.linalg.norm(quat, dim=-1, keepdim=True), min=1e-8)
            R_out = _quat_xyzw_to_rot_torch(torch, qn)
            nrm_out = R_out[:, :, 2].detach().cpu().numpy().astype(np.float32)
            q_out = qn.detach().cpu().numpy().astype(np.float32)
            flip = q_out[:, 3] < 0.0
            q_out[flip] = -q_out[flip]
            rgb_out = np.clip(
                np.rint(torch.sigmoid(rgb_logit).detach().cpu().numpy() * 255.0),
                0, 255).astype(np.uint8)
            op_out = torch.sigmoid(logit_op).detach().cpu().numpy().astype(np.float32)
            rgba_out = np.empty((pos_out.shape[0], 4), dtype=np.uint8)
            rgba_out[:, :3] = rgb_out
            rgba_out[:, 3] = np.clip(np.rint(op_out * 255.0), 0, 255).astype(np.uint8)
            bi_f, bw_f = avatar_rig.compute_lbs_weights(pos_out, rest_bones)
            bw_u8 = avatar_rig.quantize_lbs_weights_u8(bw_f)
            conf_u8 = np.clip(np.rint(op_out * 255.0), 0, 255).astype(np.uint8)

        tag = "gsplat" if use_gsplat else "torch"
        meta["backend"] = "canonical-pca+" + tag
        if pos_out.shape[0] > 0:
            meta["bounds"] = {
                "min": [round(float(v), 5) for v in pos_out.min(axis=0)],
                "max": [round(float(v), 5) for v in pos_out.max(axis=0)],
            }
        metrics = dict(meta.get("metrics") or {})
        metrics["refiner"] = {
            "backend": tag,
            "device": str(device),
            "iters": int(iters_done),
            "views": int(n_views),
            "loss_start": round(float(first_loss), 5) if first_loss is not None else None,
            "loss_end": round(float(last_loss), 5) if last_loss is not None else None,
            "pruned": int(n_pruned_total),
            "split": int(n_split_total),
            "refine_s": round(time.perf_counter() - t0, 3),
        }
        meta["metrics"] = metrics

        return {
            "meta": meta,
            "count": int(pos_out.shape[0]),
            "num_bones": int(len(rest_bones)),
            "positions": pos_out,
            "scales": sc_out,
            "quats": q_out,
            "rgba": rgba_out,
            "rgb": rgba_out[:, :3].copy(),
            "opacity": rgba_out[:, 3].astype(np.float32) / np.float32(255.0),
            "bone_idx": bi_f,
            "bone_weights": bw_u8,
            "normals": nrm_out,
            "confidence": conf_u8,
        }
