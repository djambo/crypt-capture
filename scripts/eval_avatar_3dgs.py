#!/usr/bin/env python3
"""Quantitative 3DGS human avatar evaluation harness.

Fits ``CanonicalAvatar3DGSFitter`` on:
  (a) 3-cam noisy 360-deg turnaround (``high`` and ``standalone`` LODs)
  (b) 1-cam (K0-only) noisy 360-deg turnaround (``high`` and ``standalone``)

Evaluates against clean, exterior-only 360-deg ground truth on **held-out**
walking and novel poses (strictly disjoint from the turnaround capture) and
**held-out** novel pinhole views (front, back, ``k0_rear``, side_left,
side_right, elevated).

Compares:
  - Raw 1-cam (K0)
  - Raw 3-cam
  - 3DGS Avatar (1-cam fit, standalone)
  - 3DGS Avatar (1-cam fit, high)
  - 3DGS Avatar (3-cam fit, standalone)
  - 3DGS Avatar (3-cam fit, high)
  - Hybrid (1-cam K0 + 3DGS)
  - Hybrid (3-cam + 3DGS)

Metrics:
  - 3D completeness % @ 15 mm and @ 25 mm, 3D precision % @ 25 mm
  - Symmetric L1 Chamfer distance (mm), plus GT->pred and pred->GT (mm)
  - Occluded-region recall % @ 15 mm and @ 25 mm (GT points > 25 mm from any
    clean K0-visible point)
  - 2D silhouette IoU (alpha >= 0.5) and depth-accurate surface IoU @ 30 mm
  - 2D PSNR (dB): full-image, GT-masked, and union-masked (penalizes halos)
  - 2D depth MAE (mm) on GT silhouette (overall and on ``k0_rear``)
  - Fit time (s), Gaussian count, ``.cpg1`` size (KB / MB)

Outputs a JSON report, a crisp multi-panel PIL comparison PNG, and optionally
installs the fitted 3-cam avatar into ``AvatarStore`` (e.g.
``avatars/synth-mannequin/``) and copies ``demo_avatar_{high,standalone}.cpg1``
into ``web/data/``.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
import shutil
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from central import avatar_rig

METHOD_ORDER = (
    "Raw 1-cam (K0)",
    "Raw 3-cam",
    "3DGS Avatar (1-cam fit, standalone)",
    "3DGS Avatar (1-cam fit, high)",
    "3DGS Avatar (3-cam fit, standalone)",
    "3DGS Avatar (3-cam fit, high)",
    "Hybrid (1-cam K0 + 3DGS)",
    "Hybrid (3-cam + 3DGS)",
)

_FONT_PATHS_BOLD = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf",
)
_FONT_PATHS_REG = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed.ttf",
)


def _load_font(size, bold=False):
    for p in (_FONT_PATHS_BOLD if bold else _FONT_PATHS_REG):
        if os.path.isfile(p):
            try:
                return ImageFont.truetype(p, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def compute_3d_metrics(pred_xyz, gt_xyz, k0_visible_xyz,
                       occ_thresh_m=0.025, gt_tree=None, occ_mask=None,
                       deep_occ_mask=None):
    """Compute 3D completeness, precision, symmetric L1 Chamfer, and
    K0-occluded-region recall between ``pred_xyz`` and ``gt_xyz`` (metres)."""
    gt = np.asarray(gt_xyz, dtype=np.float32).reshape(-1, 3)
    pred = np.asarray(pred_xyz, dtype=np.float32).reshape(-1, 3)
    if gt_tree is None:
        gt_tree = cKDTree(gt)
    if occ_mask is None:
        k0 = np.asarray(k0_visible_xyz, dtype=np.float32).reshape(-1, 3)
        if len(k0) == 0:
            occ_mask = np.ones(len(gt), dtype=bool)
        else:
            d_k0, _ = cKDTree(k0).query(gt)
            occ_mask = d_k0 > float(occ_thresh_m)

    if len(pred) == 0:
        return {
            "pred_points": 0,
            "gt_points": int(len(gt)),
            "occluded_gt_frac": float(occ_mask.mean()) if len(gt) else 0.0,
            "completeness_15mm_pct": 0.0,
            "completeness_25mm_pct": 0.0,
            "precision_15mm_pct": 0.0,
            "precision_25mm_pct": 0.0,
            "gt_to_pred_mm": float("inf"),
            "pred_to_gt_mm": float("inf"),
            "chamfer_mm": float("inf"),
            "occluded_recall_15mm_pct": 0.0,
            "occluded_recall_25mm_pct": 0.0,
            "deep_occluded_recall_25mm_pct": 0.0,
        }

    pred_tree = cKDTree(pred)
    d_g2p, _ = pred_tree.query(gt)
    d_p2g, _ = gt_tree.query(pred)

    g2p_mm = float(d_g2p.mean() * 1000.0)
    p2g_mm = float(d_p2g.mean() * 1000.0)
    occ_n = int(occ_mask.sum())
    if occ_n > 0:
        d_occ = d_g2p[occ_mask]
        occ_r15 = float((d_occ <= 0.015).mean() * 100.0)
        occ_r25 = float((d_occ <= 0.025).mean() * 100.0)
    else:
        occ_r15 = 100.0
        occ_r25 = 100.0

    # Deeply occluded subset (> 60 mm from clean K0), beyond the 18-60 mm
    # silhouette flying-pixel band.
    if deep_occ_mask is None:
        k0_arr = np.asarray(k0_visible_xyz, dtype=np.float32).reshape(-1, 3)
        if len(k0_arr) > 0:
            d_k0_all, _ = cKDTree(k0_arr).query(gt)
            deep_mask = d_k0_all > 0.060
        else:
            deep_mask = np.ones(len(gt), dtype=bool)
    else:
        deep_mask = deep_occ_mask
    deep_r25 = (float((d_g2p[deep_mask] <= 0.025).mean() * 100.0)
                if int(deep_mask.sum()) > 0 else 100.0)

    return {
        "pred_points": int(len(pred)),
        "gt_points": int(len(gt)),
        "occluded_gt_frac": float(occ_mask.mean()),
        "completeness_15mm_pct": float((d_g2p <= 0.015).mean() * 100.0),
        "completeness_25mm_pct": float((d_g2p <= 0.025).mean() * 100.0),
        "precision_15mm_pct": float((d_p2g <= 0.015).mean() * 100.0),
        "precision_25mm_pct": float((d_p2g <= 0.025).mean() * 100.0),
        "gt_to_pred_mm": g2p_mm,
        "pred_to_gt_mm": p2g_mm,
        "chamfer_mm": 0.5 * (g2p_mm + p2g_mm),
        "occluded_recall_15mm_pct": occ_r15,
        "occluded_recall_25mm_pct": occ_r25,
        "deep_occluded_recall_25mm_pct": deep_r25,
    }


def merge_hybrid_cloud(raw_xyz, avatar_xyz, dedup_radius_m=0.010):
    """Merge live Kinect points with deformed 3DGS centers, keeping all raw
    live points and adding avatar centers in gaps > ``dedup_radius_m``."""
    raw = np.asarray(raw_xyz, dtype=np.float32).reshape(-1, 3)
    av = np.asarray(avatar_xyz, dtype=np.float32).reshape(-1, 3)
    if len(raw) == 0:
        return av.copy()
    if len(av) == 0:
        return raw.copy()
    d, _ = cKDTree(raw).query(av)
    fill = av[d > float(dedup_radius_m)]
    return np.vstack((raw, fill)) if len(fill) else raw.copy()


def render_point_cloud_view(xyz, rgb, cam, splat_radius_px=1, bg_rgb=(0, 0, 0)):
    """Exact z-buffered pinhole point-cloud rasterizer (vectorized NumPy).

    Uses a compact 1-px disk/cross matching the ~4.3 mm Azure Kinect pixel
    footprint at 2.2 m so observed surfaces render cleanly without inflating
    silhouettes or hiding real occlusion gaps/dropout patches.

    Returns ``(rgb_u8 [H,W,3], alpha_f32 [H,W], depth_f32 [H,W])``.
    """
    w = int(cam["width"])
    h = int(cam["height"])
    out_rgb = np.empty((h, w, 3), dtype=np.uint8)
    out_rgb[:] = np.asarray(bg_rgb, dtype=np.uint8)
    out_alpha = np.zeros((h, w), dtype=np.float32)
    out_depth = np.zeros((h, w), dtype=np.float32)

    pts = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
    cols = np.asarray(rgb, dtype=np.uint8).reshape(-1, 3)
    if len(pts) == 0:
        return out_rgb, out_alpha, out_depth

    r_c2w = np.asarray(cam["R_c2w"], dtype=np.float32).reshape(3, 3)
    t_c2w = np.asarray(cam["t_c2w"], dtype=np.float32).reshape(3)
    pc = (pts - t_c2w[None, :]) @ r_c2w
    z = pc[:, 2]
    ok = z > 0.1
    if not ok.any():
        return out_rgb, out_alpha, out_depth

    pc = pc[ok]
    z = z[ok]
    cols = cols[ok]
    u = np.rint(float(cam["fx"]) * (pc[:, 0] / z) + float(cam["cx"])).astype(np.int32)
    v = np.rint(float(cam["fy"]) * (pc[:, 1] / z) + float(cam["cy"])).astype(np.int32)

    rad = max(0, int(splat_radius_px))
    if rad == 0:
        offsets = ((0, 0),)
    elif rad == 1:
        offsets = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))
    else:
        offsets = tuple(
            (du, dv)
            for dv in range(-rad, rad + 1)
            for du in range(-rad, rad + 1)
            if du * du + dv * dv <= rad * rad
        )

    uu_l, vv_l, zz_l, cc_l = [], [], [], []
    for du, dv in offsets:
        uu = u + du
        vv = v + dv
        inb = (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h)
        if inb.any():
            uu_l.append(uu[inb])
            vv_l.append(vv[inb])
            zz_l.append(z[inb])
            cc_l.append(cols[inb])
    if not uu_l:
        return out_rgb, out_alpha, out_depth

    uu = np.concatenate(uu_l)
    vv = np.concatenate(vv_l)
    zz = np.concatenate(zz_l)
    cc = np.vstack(cc_l)

    # Far-to-near painter's order gives exact nearest-z overwrite.
    order = np.argsort(-zz, kind="mergesort")
    uu = uu[order]
    vv = vv[order]
    out_rgb[vv, uu] = cc[order]
    out_depth[vv, uu] = zz[order]
    out_alpha[vv, uu] = 1.0
    return out_rgb, out_alpha, out_depth


def composite_hybrid_view(raw_rgb, raw_alpha, raw_depth,
                          av_rgb, av_alpha, av_depth,
                          depth_bias_m=0.018):
    """Depth-tested Hybrid Fill composite mirroring ``Avatar3DGSRenderer``
    (``mode='hybrid'``, ``DEPTH_TEST LEQUAL``, ``uDepthBiasM``).

    ``av_rgb`` is assumed rendered over black ``bg_rgb=(0, 0, 0)``.
    Real live Kinect depth wins wherever ``raw_depth <= av_depth + bias``;
    the 3DGS avatar fills missing pixels and occludes any farther inside-out
    front-shell points when viewing an occluded back surface.
    """
    raw_m = (raw_alpha > 0.5) & (raw_depth > 0.0)
    av_a = np.clip(np.asarray(av_alpha, dtype=np.float32), 0.0, 1.0)
    av_d = np.asarray(av_depth, dtype=np.float32)
    av_m = (av_a > 1.0 / 255.0) & (av_d > 0.0)

    out_rgb = av_rgb.copy()
    out_alpha = av_a.copy()
    out_depth = av_d.copy()

    # Case 1: raw only, or raw wins the biased depth test.
    raw_wins = raw_m & ((~av_m) | (raw_depth <= av_d + float(depth_bias_m)))
    out_rgb[raw_wins] = raw_rgb[raw_wins]
    out_alpha[raw_wins] = 1.0
    out_depth[raw_wins] = raw_depth[raw_wins]

    # Case 2: both present, avatar is strictly in front of raw (e.g. viewing
    # K0's occluded back, where avatar back sits ~20 cm in front of K0's
    # inside-out front shell). Blend avatar over raw in linear-ish space.
    av_over = raw_m & av_m & (~raw_wins)
    if av_over.any():
        from central import avatar_3dgs
        a = av_a[av_over, None]
        av_lin = avatar_3dgs.srgb_to_linear(
            av_rgb[av_over].astype(np.float32) / 255.0)
        raw_lin = avatar_3dgs.srgb_to_linear(
            raw_rgb[av_over].astype(np.float32) / 255.0)
        comp_lin = np.clip(av_lin + (1.0 - a) * raw_lin, 0.0, 1.0)
        out_rgb[av_over] = np.clip(
            np.rint(avatar_3dgs.linear_to_srgb(comp_lin) * 255.0), 0, 255
        ).astype(np.uint8)
        out_alpha[av_over] = 1.0
        out_depth[av_over] = np.where(
            av_a[av_over] >= 0.5, av_d[av_over], raw_depth[av_over])

    return out_rgb, out_alpha, out_depth


def _psnr_from_mse(mse):
    if mse <= 1e-10:
        return 60.0
    return float(10.0 * math.log10((255.0 * 255.0) / float(mse)))


def compute_2d_metrics(pred_rgb, pred_alpha, pred_depth,
                       gt_rgb, gt_mask, gt_depth,
                       alpha_thresh=0.5, surf_tol_m=0.030):
    """Compute 2D silhouette IoU, depth-accurate surface IoU @ 30 mm,
    full/masked/union PSNR (dB), and depth MAE (mm) on GT silhouette."""
    gm = np.asarray(gt_mask, dtype=bool)
    pm = np.asarray(pred_alpha, dtype=np.float32) >= float(alpha_thresh)
    inter = gm & pm
    union = gm | pm
    n_union = int(union.sum())
    n_gt = int(gm.sum())
    sil_iou = float(inter.sum() / n_union) if n_union > 0 else 1.0

    pd = np.asarray(pred_depth, dtype=np.float32)
    gd = np.asarray(gt_depth, dtype=np.float32)
    d_err = np.abs(pd - gd)
    surf_hit = inter & (pd > 0.0) & (d_err <= float(surf_tol_m))
    surf_iou = float(surf_hit.sum() / n_union) if n_union > 0 else 1.0

    # Depth MAE on overlapping valid pixels (plus penalized MAE on full GT mask
    # clamping missing pixels to 250 mm so empty/missing renders aren't favored).
    valid_inter = inter & (pd > 0.0)
    depth_mae_mm = (float(d_err[valid_inter].mean() * 1000.0)
                    if valid_inter.any() else 250.0)
    if n_gt > 0:
        pen = np.where(pm[gm] & (pd[gm] > 0.0),
                       np.minimum(d_err[gm], 0.25), 0.25)
        depth_mae_gt_mm = float(pen.mean() * 1000.0)
    else:
        depth_mae_gt_mm = 0.0

    diff2 = (pred_rgb.astype(np.float32) - gt_rgb.astype(np.float32)) ** 2
    psnr_full = _psnr_from_mse(float(diff2.mean()))
    psnr_masked = (_psnr_from_mse(float(diff2[gm].mean()))
                   if n_gt > 0 else psnr_full)
    psnr_union = (_psnr_from_mse(float(diff2[union].mean()))
                  if n_union > 0 else psnr_full)

    return {
        "silhouette_iou": sil_iou,
        "surface_iou_30mm": surf_iou,
        "psnr_full_db": psnr_full,
        "psnr_masked_db": psnr_masked,
        "psnr_union_db": psnr_union,
        "depth_mae_mm": depth_mae_mm,
        "depth_mae_gt_clamped_mm": depth_mae_gt_mm,
    }


def _colorize_depth_error(pred_alpha, pred_depth, gt_mask, gt_depth,
                          max_err_mm=150.0, bg_rgb=(12, 14, 18)):
    """Render a crisp depth-error heatmap (0 mm=teal/green, 50 mm=amber,
    >=150 mm or missing GT=crimson, false-positive halo=magenta)."""
    h, w = gt_mask.shape
    out = np.empty((h, w, 3), dtype=np.uint8)
    out[:] = np.asarray(bg_rgb, dtype=np.uint8)
    gm = gt_mask.astype(bool)
    pm = (pred_alpha >= 0.5) & (pred_depth > 0.0)

    both = gm & pm
    if both.any():
        t = np.clip(np.abs(pred_depth[both] - gt_depth[both]) * 1000.0
                    / float(max_err_mm), 0.0, 1.0)
        # 0.0 -> (32, 210, 145), 0.35 -> (245, 200, 55), 1.0 -> (235, 48, 52)
        r = np.where(t < 0.35, 32 + (t / 0.35) * 213,
                     245 - ((t - 0.35) / 0.65) * 10)
        g = np.where(t < 0.35, 210 - (t / 0.35) * 10,
                     200 - ((t - 0.35) / 0.65) * 152)
        b = np.where(t < 0.35, 145 - (t / 0.35) * 90,
                     55 - ((t - 0.35) / 0.65) * 3)
        out[both] = np.stack([r, g, b], axis=-1).astype(np.uint8)

    missing = gm & (~pm)
    out[missing] = (220, 38, 60)
    extra = pm & (~gm)
    out[extra] = (180, 90, 235)
    return out


def _composite_on_studio_bg(rgb_u8, alpha_f32, bg_rgb=(18, 21, 27)):
    """Place a black-background render cleanly onto a dark studio backdrop."""
    a = np.clip(alpha_f32, 0.0, 1.0)[:, :, None]
    bg = np.asarray(bg_rgb, dtype=np.float32)[None, None, :]
    out = rgb_u8.astype(np.float32) + (1.0 - a) * bg
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _mean_dict(records, keys):
    out = {}
    for k in keys:
        vals = [r[k] for r in records if k in r and math.isfinite(r[k])]
        out[k] = round(float(np.mean(vals)), 4) if vals else None
    return out


def fit_take_avatars(cpr_path, avatar_id, name, backend="pca", max_frames=None,
                     store=None):
    """Fit both ``high`` and ``standalone`` CPG1 avatars from a CPR2 take.

    Returns ``(tiers_dict, cpg_bytes_dict, fit_time_s, raw_result)`` where
    ``tiers_dict[tier]`` is a decoded CPG1 avatar dict (round-tripped through
    ``encode_cpg1`` / ``decode_cpg1`` so quantized wire fidelity is evaluated).
    """
    from central import avatar_3dgs

    fitter = avatar_3dgs.CanonicalAvatar3DGSFitter(backend=backend)
    kwargs = {
        "avatar_id": avatar_id,
        "name": name,
        "backend": backend,
        "store": store,
        "overwrite": True,
    }
    if max_frames is not None:
        kwargs["max_frames"] = int(max_frames)
    t0 = time.monotonic()
    res = fitter.fit_from_recording(cpr_path, **kwargs)
    elapsed = time.monotonic() - t0
    if not res.get("ok"):
        raise RuntimeError("fit_from_recording failed for %s: %s"
                           % (cpr_path, res.get("error") or res))

    tiers = res["avatars"]
    cpg_bytes = {}
    decoded = {}
    for tier in ("high", "standalone"):
        item = tiers[tier]
        if isinstance(item, (bytes, bytearray)):
            raw = bytes(item)
            av = avatar_3dgs.decode_cpg1(raw)
        else:
            raw = avatar_3dgs.encode_cpg1(item)
            av = avatar_3dgs.decode_cpg1(raw)
        cpg_bytes[tier] = raw
        decoded[tier] = av
    return decoded, cpg_bytes, elapsed, res


_WORKER_AVATARS = {}


def _init_render_worker(avatar_bytes_map):
    """Decode CPG1 avatars once per worker process (spawn/fork safe)."""
    from central import avatar_3dgs

    _WORKER_AVATARS.clear()
    for mname, raw in avatar_bytes_map.items():
        _WORKER_AVATARS[mname] = avatar_3dgs.decode_cpg1(raw)


def _render_worker_task(args):
    """Render one (pose_name, view_name, method_name) EWA 3DGS view."""
    pname, vname, mname, cam, skin_mats = args
    rgb, alpha, depth = render_avatar_view(
        _WORKER_AVATARS[mname], cam, skin_mats=skin_mats, bg_rgb=(0, 0, 0))
    return pname, vname, mname, rgb, alpha, depth


def render_avatar_view(avatar, cam, skin_mats=None, bg_rgb=(0, 0, 0)):
    """Render a decoded CPG1 avatar into a GT pinhole camera using
    ``central.avatar_3dgs.render_cpg1_view``."""
    from central import avatar_3dgs

    view_mat = np.asarray(cam["view_mat_gl"], dtype=np.float64)
    intr = {
        "fx": float(cam["fx"]),
        "fy": float(cam["fy"]),
        "cx": float(cam["cx"]),
        "cy": float(cam["cy"]),
    }
    rgb, alpha, depth = avatar_3dgs.render_cpg1_view(
        avatar, view_mat, intr, int(cam["width"]), int(cam["height"]),
        skin_mats=skin_mats, bg_rgb=bg_rgb)
    return (
        np.asarray(rgb, dtype=np.uint8),
        np.asarray(alpha, dtype=np.float32),
        np.abs(np.asarray(depth, dtype=np.float32)),
    )


def save_comparison_png(out_png, title, subtitle, pose_name, panels,
                        col_specs, row_specs, summary_metrics,
                        panel_w=230, panel_h=276):
    """Compose a crisp, labeled multi-panel dark-theme comparison sheet."""
    parent = os.path.dirname(os.path.abspath(out_png))
    if parent:
        os.makedirs(parent, exist_ok=True)

    n_cols = len(col_specs)
    n_rows = len(row_specs)
    pad = 10
    left_w = 156
    title_h = 62
    col_hdr_h = 46
    cap_h = 24
    footer_h = 34
    cell_h = panel_h + cap_h

    W = left_w + n_cols * (panel_w + pad) + pad
    H = title_h + col_hdr_h + n_rows * (cell_h + pad) + footer_h

    img = Image.new("RGB", (W, H), (11, 13, 17))
    draw = ImageDraw.Draw(img)
    f_title = _load_font(19, bold=True)
    f_sub = _load_font(12, bold=False)
    f_hdr = _load_font(13, bold=True)
    f_hdr2 = _load_font(11, bold=False)
    f_row = _load_font(12, bold=True)
    f_cap = _load_font(11, bold=False)

    draw.text((pad + 6, 12), title, fill=(238, 242, 248), font=f_title)
    draw.text((pad + 6, 37), subtitle, fill=(154, 166, 184), font=f_sub)
    draw.line([(pad, title_h - 4), (W - pad, title_h - 4)],
              fill=(42, 48, 60), width=1)

    for ci, (ckey, clabel) in enumerate(col_specs):
        x0 = left_w + ci * (panel_w + pad)
        y0 = title_h + 4
        draw.text((x0 + 4, y0), clabel, fill=(230, 236, 244), font=f_hdr)
        if ckey == "GT":
            line2 = "Clean 360-deg mesh"
        else:
            sm = summary_metrics.get(ckey, {}).get("all_heldout", {})
            c25 = sm.get("completeness_25mm_pct")
            occ = sm.get("occluded_recall_25mm_pct")
            cd = sm.get("chamfer_mm")
            if c25 is not None and occ is not None and cd is not None:
                line2 = "C@25 %.1f%% | Occ %.1f%% | CD %.1fmm" % (c25, occ, cd)
            else:
                line2 = ""
        draw.text((x0 + 4, y0 + 19), line2, fill=(130, 195, 230), font=f_hdr2)

    for ri, (rkey, rlabel, rsub) in enumerate(row_specs):
        y0 = title_h + col_hdr_h + ri * (cell_h + pad)
        draw.text((pad + 4, y0 + panel_h // 2 - 18), rlabel,
                  fill=(226, 232, 240), font=f_row)
        draw.text((pad + 4, y0 + panel_h // 2 + 2), rsub,
                  fill=(136, 148, 166), font=f_cap)
        for ci, (ckey, _clabel) in enumerate(col_specs):
            x0 = left_w + ci * (panel_w + pad)
            arr, cap = panels[(rkey, ckey)]
            tile = Image.fromarray(arr, "RGB").resize(
                (panel_w, panel_h), Image.Resampling.BILINEAR)
            img.paste(tile, (x0, y0))
            draw.rectangle([x0, y0, x0 + panel_w - 1, y0 + panel_h - 1],
                           outline=(42, 48, 60), width=1)
            draw.text((x0 + 4, y0 + panel_h + 4), cap,
                      fill=(178, 188, 202), font=f_cap)

    fy = H - footer_h + 8
    legend = (
        "Pose: %s (held-out, unseen during turnaround fit)  |  "
        "Depth error row: green = 0 mm, amber = 50 mm, red = >=150 mm or "
        "missing GT, purple = extra silhouette pixel  |  "
        "sIoU = depth-accurate IoU (<=30 mm)" % pose_name
    )
    draw.text((pad + 6, fy), legend, fill=(136, 148, 166), font=f_cap)
    img.save(out_png, format="PNG")
    return out_png


def evaluate(
    take_3cam,
    take_1cam,
    gt_dir,
    report_out=None,
    png_out=None,
    backend="pca",
    max_frames=None,
    depth_bias_m=0.018,
    vis_pose="walk_08",
    install_avatar_id=None,
    install_avatar_name="Synthetic Mannequin (3-cam)",
    avatars_dir="avatars",
    install_demo_dir=None,
    splat_radius_px=1,
    workers=8,
):
    """Run full 1-cam vs 3-cam 3DGS fitting + held-out 3D/2D evaluation."""
    from central import avatar_3dgs

    with open(os.path.join(gt_dir, "manifest.json"), "r", encoding="utf-8") as f:
        manifest = json.load(f)
    views = manifest["views"]
    poses = manifest["poses"]
    color_pattern = manifest.get("color_pattern", "mannequin")

    # Verify zero train/test leakage (held-out poses must not be turnaround).
    for pm in poses:
        if pm.get("kind") == "turnaround":
            raise ValueError("Train/test leakage: turnaround pose in GT: %s"
                             % pm.get("name"))

    print("[eval] Fitting 3-cam turnaround: %s (backend=%s)..."
          % (take_3cam, backend), flush=True)
    av3, bytes3, t_fit3, res3 = fit_take_avatars(
        take_3cam,
        avatar_id=install_avatar_id or "eval-3cam",
        name=install_avatar_name,
        backend=backend,
        max_frames=max_frames,
    )
    print("[eval]   3-cam fit done in %.2f s | high=%d (%.1f KB) | "
          "standalone=%d (%.1f KB)"
          % (t_fit3, len(av3["high"]["positions"]), len(bytes3["high"]) / 1024.0,
             len(av3["standalone"]["positions"]),
             len(bytes3["standalone"]) / 1024.0), flush=True)

    print("[eval] Fitting 1-cam turnaround: %s (backend=%s)..."
          % (take_1cam, backend), flush=True)
    av1, bytes1, t_fit1, _res1 = fit_take_avatars(
        take_1cam,
        avatar_id="eval-1cam",
        name="Synthetic Mannequin (1-cam)",
        backend=backend,
        max_frames=max_frames,
    )
    print("[eval]   1-cam fit done in %.2f s | high=%d (%.1f KB) | "
          "standalone=%d (%.1f KB)"
          % (t_fit1, len(av1["high"]["positions"]), len(bytes1["high"]) / 1024.0,
             len(av1["standalone"]["positions"]),
             len(bytes1["standalone"]) / 1024.0), flush=True)

    installed = {}
    if install_avatar_id:
        store = avatar_3dgs.AvatarStore(avatars_dir=avatars_dir)
        saved_meta = store.save(
            install_avatar_id,
            res3["avatars"]["high"],
            standalone_avatar=res3["avatars"].get("standalone"),
            name=install_avatar_name,
            source_take=res3.get("metadata", {}).get("source_take"),
            backend=res3.get("backend"),
            metrics=res3.get("metadata", {}).get("metrics"),
            export_ply=True,
            overwrite=True,
        )
        installed["avatar_dir"] = os.path.join(avatars_dir, saved_meta["id"])
        installed["meta"] = saved_meta
        print("[eval] Installed avatar -> %s" % installed["avatar_dir"],
              flush=True)
    if install_demo_dir:
        os.makedirs(install_demo_dir, exist_ok=True)
        for tier in ("high", "standalone"):
            dst = os.path.join(install_demo_dir, "demo_avatar_%s.cpg1" % tier)
            tmp_d = "%s.tmp.%d" % (dst, os.getpid())
            with open(tmp_d, "wb") as f:
                f.write(bytes3[tier])
            os.replace(tmp_d, dst)
            installed["demo_%s" % tier] = dst
        print("[eval] Copied demo_avatar_{high,standalone}.cpg1 -> %s"
              % install_demo_dir, flush=True)

    avatar_variants = {
        "3DGS Avatar (1-cam fit, standalone)": (av1["standalone"], bytes1["standalone"], t_fit1),
        "3DGS Avatar (1-cam fit, high)": (av1["high"], bytes1["high"], t_fit1),
        "3DGS Avatar (3-cam fit, standalone)": (av3["standalone"], bytes3["standalone"], t_fit3),
        "3DGS Avatar (3-cam fit, high)": (av3["high"], bytes3["high"], t_fit3),
    }

    # Diagnostic-only canonical A-pose reconstruction error (NOT in held-out!).
    canon_diag = {}
    canon_path = os.path.join(gt_dir, "canonical_surface.npz")
    if os.path.isfile(canon_path) and "canonical_skeleton" in manifest:
        with np.load(canon_path) as cz:
            c_gt = cz["xyz"]
        c_tree = cKDTree(c_gt)
        c_skel = manifest["canonical_skeleton"]
        for mname, (av, _raw, _tf) in avatar_variants.items():
            sm = avatar_rig.compute_skinning_matrices(
                av["meta"]["rest_bones"], c_skel)
            pw, _, _ = avatar_rig.forward_skin_gaussians(av, sm)
            canon_diag[mname] = compute_3d_metrics(
                pw, c_gt, np.empty((0, 3), dtype=np.float32),
                gt_tree=c_tree, occ_mask=np.ones(len(c_gt), dtype=bool))

    # Choose visualization pose (fallback to first pose if missing).
    pose_names = [pm["name"] for pm in poses]
    if vis_pose not in pose_names:
        vis_pose = pose_names[0]

    per_pose_3d = {m: [] for m in METHOD_ORDER}
    per_view_2d = {m: [] for m in METHOD_ORDER}
    vis_panels = {}

    col_specs = (
        ("GT", "Ground Truth"),
        ("Raw 1-cam (K0)", "Raw 1-cam (K0)"),
        ("Raw 3-cam", "Raw 3-cam"),
        ("3DGS Avatar (1-cam fit, high)", "3DGS (1-cam, High)"),
        ("3DGS Avatar (3-cam fit, standalone)", "3DGS (3-cam, Stand.)"),
        ("3DGS Avatar (3-cam fit, high)", "3DGS (3-cam, High)"),
        ("Hybrid (1-cam K0 + 3DGS)", "Hybrid (K0 + 3DGS)"),
    )
    row_specs = (
        ("front", "Front", "az = 0 deg (RGB)"),
        ("side_left", "Side-Left", "az = 90 deg (RGB)"),
        ("k0_rear", "K0 Rear (Occ.)", "az = 145 deg (RGB)"),
        ("k0_rear_derr", "K0 Rear Depth", "Err vs GT (0-150 mm)"),
    )
    vis_cols = {k for k, _ in col_specs}
    vis_views = {"front", "side_left", "k0_rear"}

    # Precompute skinning matrices for all held-out poses and render all 2D
    # EWA 3DGS views in one ProcessPoolExecutor (fitting above ran uncontended).
    pose_skin_mats = {}
    all_render_jobs = []
    for pm in poses:
        pname = pm["name"]
        skel = pm["skeleton"]
        sm_map = {}
        for mname, (av, _raw, _tf) in avatar_variants.items():
            sm_map[mname] = avatar_rig.compute_skinning_matrices(
                av["meta"]["rest_bones"], skel)
        pose_skin_mats[pname] = sm_map
        for vc in views:
            for mname in avatar_variants:
                all_render_jobs.append(
                    (pname, vc["name"], mname, vc, sm_map[mname]))

    av_rendered_all = {}
    n_workers = max(1, min(int(workers), len(all_render_jobs),
                           os.cpu_count() or 1))
    t_ren0 = time.monotonic()
    if n_workers > 1 and len(all_render_jobs) >= 4:
        bytes_map = {m: raw for m, (_av, raw, _tf) in avatar_variants.items()}
        with ProcessPoolExecutor(
            max_workers=n_workers,
            initializer=_init_render_worker,
            initargs=(bytes_map,),
        ) as pool:
            for pn, vn, mn, rgb, alpha, depth in pool.map(
                    _render_worker_task, all_render_jobs):
                av_rendered_all[(pn, vn, mn)] = (rgb, alpha, depth)
    else:
        for pn, vn, mn, vc, sm in all_render_jobs:
            av_rendered_all[(pn, vn, mn)] = render_avatar_view(
                avatar_variants[mn][0], vc, skin_mats=sm, bg_rgb=(0, 0, 0))
    print("[eval]   rendered %d EWA 3DGS views in %.2f s (workers=%d)"
          % (len(all_render_jobs), time.monotonic() - t_ren0, n_workers),
          flush=True)

    for pm in poses:
        pname = pm["name"]
        pkind = pm.get("kind", "unknown")
        pdir = os.path.join(gt_dir, "poses", pname)
        with np.load(os.path.join(pdir, "surface.npz")) as sz:
            gt_xyz = sz["xyz"]
        gt_tree = cKDTree(gt_xyz)
        with np.load(os.path.join(pdir, "raw_cams.npz")) as rc:
            k0_clean_xyz = rc["k0_clean_xyz"]
            k0_xyz = rc["k0_noisy_xyz"]
            k0_rgb = rc["k0_noisy_rgb"]
            k3_xyz = np.vstack([rc["k%d_noisy_xyz" % i] for i in range(3)])
            k3_rgb = np.vstack([rc["k%d_noisy_rgb" % i] for i in range(3)])

        d_k0, _ = cKDTree(k0_clean_xyz).query(gt_xyz)
        occ_mask = d_k0 > 0.025
        deep_occ_mask = d_k0 > 0.060

        # Deform each avatar variant into this held-out pose.
        skin_mats = pose_skin_mats[pname]
        av_xyz = {}
        for mname, (av, _raw, _tf) in avatar_variants.items():
            pw, _, _ = avatar_rig.forward_skin_gaussians(av, skin_mats[mname])
            av_xyz[mname] = pw

        av3h_xyz = av_xyz["3DGS Avatar (3-cam fit, high)"]
        clouds = {
            "Raw 1-cam (K0)": k0_xyz,
            "Raw 3-cam": k3_xyz,
            "3DGS Avatar (1-cam fit, standalone)": av_xyz["3DGS Avatar (1-cam fit, standalone)"],
            "3DGS Avatar (1-cam fit, high)": av_xyz["3DGS Avatar (1-cam fit, high)"],
            "3DGS Avatar (3-cam fit, standalone)": av_xyz["3DGS Avatar (3-cam fit, standalone)"],
            "3DGS Avatar (3-cam fit, high)": av3h_xyz,
            "Hybrid (1-cam K0 + 3DGS)": merge_hybrid_cloud(k0_xyz, av3h_xyz),
            "Hybrid (3-cam + 3DGS)": merge_hybrid_cloud(k3_xyz, av3h_xyz),
        }
        for mname in METHOD_ORDER:
            m3 = compute_3d_metrics(
                clouds[mname], gt_xyz, k0_clean_xyz,
                gt_tree=gt_tree, occ_mask=occ_mask,
                deep_occ_mask=deep_occ_mask)
            m3["pose"] = pname
            m3["kind"] = pkind
            per_pose_3d[mname].append(m3)

        # 2D novel-view evaluation.
        vdir = os.path.join(pdir, "views")
        for vc in views:
            vname = vc["name"]
            with Image.open(os.path.join(vdir, "%s_rgb.png" % vname)) as im_rgb:
                gt_rgb = np.asarray(im_rgb.convert("RGB"))
            with Image.open(os.path.join(vdir, "%s_mask.png" % vname)) as im_m:
                gt_mask = np.asarray(im_m) > 127
            with np.load(os.path.join(vdir, "%s_depth.npz" % vname)) as dz:
                gt_depth = dz["depth_m"]

            renders = {}
            renders["Raw 1-cam (K0)"] = render_point_cloud_view(
                k0_xyz, k0_rgb, vc, splat_radius_px=splat_radius_px)
            renders["Raw 3-cam"] = render_point_cloud_view(
                k3_xyz, k3_rgb, vc, splat_radius_px=splat_radius_px)
            for mname in avatar_variants:
                renders[mname] = av_rendered_all[(pname, vname, mname)]

            r_av3h = renders["3DGS Avatar (3-cam fit, high)"]
            renders["Hybrid (1-cam K0 + 3DGS)"] = composite_hybrid_view(
                *renders["Raw 1-cam (K0)"], *r_av3h, depth_bias_m=depth_bias_m)
            renders["Hybrid (3-cam + 3DGS)"] = composite_hybrid_view(
                *renders["Raw 3-cam"], *r_av3h, depth_bias_m=depth_bias_m)

            for mname in METHOD_ORDER:
                prgb, pa, pd = renders[mname]
                m2 = compute_2d_metrics(prgb, pa, pd, gt_rgb, gt_mask, gt_depth)
                m2["pose"] = pname
                m2["kind"] = pkind
                m2["view"] = vname
                per_view_2d[mname].append(m2)

                if pname == vis_pose and vname in vis_views and mname in vis_cols:
                    cap = "IoU %.2f | sIoU %.2f | %.1f dB" % (
                        m2["silhouette_iou"], m2["surface_iou_30mm"],
                        m2["psnr_masked_db"])
                    vis_panels[(vname, mname)] = (
                        _composite_on_studio_bg(prgb, pa), cap)
                    if vname == "k0_rear":
                        derr = _colorize_depth_error(pa, pd, gt_mask, gt_depth)
                        dcap = "dMAE %.1f mm | sIoU %.2f" % (
                            m2["depth_mae_gt_clamped_mm"], m2["surface_iou_30mm"])
                        vis_panels[("k0_rear_derr", mname)] = (derr, dcap)

            if pname == vis_pose and vname in vis_views:
                vis_panels[(vname, "GT")] = (
                    _composite_on_studio_bg(gt_rgb, gt_mask.astype(np.float32)),
                    "Reference (clean pinhole)",
                )
                if vname == "k0_rear":
                    derr_gt = _colorize_depth_error(
                        gt_mask.astype(np.float32), gt_depth, gt_mask, gt_depth)
                    vis_panels[("k0_rear_derr", "GT")] = (
                        derr_gt, "dMAE 0.0 mm | sIoU 1.00")

        print("[eval]   evaluated pose %s (%d GT pts, %.1f%% K0-occluded)"
              % (pname, len(gt_xyz), 100.0 * float(occ_mask.mean())),
              flush=True)

    keys_3d = (
        "completeness_15mm_pct", "completeness_25mm_pct",
        "precision_15mm_pct", "precision_25mm_pct",
        "gt_to_pred_mm", "pred_to_gt_mm", "chamfer_mm",
        "occluded_recall_15mm_pct", "occluded_recall_25mm_pct",
        "deep_occluded_recall_25mm_pct",
    )
    keys_2d = (
        "silhouette_iou", "surface_iou_30mm",
        "psnr_full_db", "psnr_masked_db", "psnr_union_db",
        "depth_mae_mm", "depth_mae_gt_clamped_mm",
    )

    summary = {}
    for mname in METHOD_ORDER:
        r3_all = per_pose_3d[mname]
        r3_walk = [r for r in r3_all if r["kind"] == "walk"]
        r2_all = per_view_2d[mname]
        r2_walk = [r for r in r2_all if r["kind"] == "walk"]
        r2_rear = [r for r in r2_all if r["view"] == "k0_rear"]
        r2_back = [r for r in r2_all if r["view"] in ("k0_rear", "back")]
        r2_front = [r for r in r2_all if r["view"] == "front"]

        all_m = _mean_dict(r3_all, keys_3d)
        all_m.update(_mean_dict(r2_all, keys_2d))
        walk_m = _mean_dict(r3_walk, keys_3d)
        walk_m.update(_mean_dict(r2_walk, keys_2d))

        info = {
            "all_heldout": all_m,
            "walk_only": walk_m,
            "k0_rear_2d": _mean_dict(r2_rear, keys_2d),
            "rear_views_2d": _mean_dict(r2_back, keys_2d),
            "front_2d": _mean_dict(r2_front, keys_2d),
        }
        if mname in avatar_variants:
            av, raw, tf = avatar_variants[mname]
            info["fit_time_s"] = round(float(tf), 3)
            info["num_gaussians"] = int(len(av["positions"]))
            info["cpg1_bytes"] = int(len(raw))
            info["cpg1_kb"] = round(len(raw) / 1024.0, 1)
            info["cpg1_mb"] = round(len(raw) / (1024.0 * 1024.0), 3)
            info["backend"] = av["meta"].get("backend", backend)
        elif mname.startswith("Hybrid"):
            av, raw, tf = avatar_variants["3DGS Avatar (3-cam fit, high)"]
            info["fit_time_s"] = round(float(tf), 3)
            info["num_gaussians"] = int(len(av["positions"]))
            info["cpg1_bytes"] = int(len(raw))
            info["cpg1_kb"] = round(len(raw) / 1024.0, 1)
            info["cpg1_mb"] = round(len(raw) / (1024.0 * 1024.0), 3)
            info["depth_bias_m"] = float(depth_bias_m)
        else:
            info["fit_time_s"] = 0.0
            info["num_gaussians"] = 0
            info["cpg1_bytes"] = 0
            info["cpg1_kb"] = 0.0
            info["cpg1_mb"] = 0.0
        summary[mname] = info

    report = {
        "schema": "crypt_avatar_3dgs_eval_v1",
        "color_pattern": color_pattern,
        "backend": backend,
        "take_3cam": os.path.abspath(take_3cam),
        "take_1cam": os.path.abspath(take_1cam),
        "gt_dir": os.path.abspath(gt_dir),
        "depth_bias_m": float(depth_bias_m),
        "num_heldout_poses": len(poses),
        "heldout_poses": [pm["name"] for pm in poses],
        "num_views": len(views),
        "views": [v["name"] for v in views],
        "leakage_check": (
            "PASS: turnaround fits use relaxed A-pose 360-deg sequence only; "
            "all held-out metrics use unseen Xbot walk/idle poses and clean "
            "pinhole novel views. Canonical A-pose is reported separately."
        ),
        "summary": summary,
        "canonical_diagnostic_only": canon_diag,
        "per_pose_3d": per_pose_3d,
        "per_view_2d": per_view_2d,
        "installed": installed,
    }

    if report_out:
        parent = os.path.dirname(os.path.abspath(report_out))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(report_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print("[eval] Wrote JSON report -> %s" % report_out, flush=True)

    if png_out:
        avail_rows = tuple(
            r for r in row_specs if (r[0], "GT") in vis_panels
        )
        if avail_rows:
            title = ("Crypt 3DGS Human Avatar Evaluation (%s, held-out %s)"
                     % (color_pattern, vis_pose))
            subtitle = (
                "Noisy 360-deg A-pose turnaround fit (backend=%s, 3-cam %.1fs / "
                "1-cam %.1fs) evaluated on %d unseen poses x %d novel views  |  "
                "Header stats = mean across all held-out poses"
                % (av3["high"]["meta"].get("backend", backend),
                   t_fit3, t_fit1, len(poses), len(views))
            )
            save_comparison_png(
                png_out, title, subtitle, vis_pose, vis_panels,
                col_specs, avail_rows, summary)
            print("[eval] Wrote comparison PNG -> %s" % png_out, flush=True)

    print_summary_table(summary)
    return report


def print_summary_table(summary):
    """Print a compact markdown-compatible metrics table to stdout."""
    hdr = (
        "| Method | C@15% | C@25% | CD mm | Occ@25% | IoU | sIoU@30 | "
        "PSNR m/f dB | Rear PSNR/dMAE | Splats | CPG1 | Fit s |"
    )
    sep = (
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    print("\n" + hdr)
    print(sep)
    for m in METHOD_ORDER:
        if m not in summary:
            continue
        info = summary[m]
        a = info["all_heldout"]
        rr = info.get("k0_rear_2d", {})
        sz = ("%.0f KB" % info["cpg1_kb"] if info["cpg1_kb"] < 1024
              else "%.2f MB" % info["cpg1_mb"]) if info["cpg1_bytes"] else "-"
        sp = "%d" % info["num_gaussians"] if info["num_gaussians"] else "-"
        ft = "%.1f" % info["fit_time_s"] if info["fit_time_s"] else "-"
        r_psnr = rr.get("psnr_masked_db")
        r_dmae = rr.get("depth_mae_gt_clamped_mm")
        r_str = ("%.1f / %.0fmm" % (r_psnr, r_dmae)
                 if (r_psnr is not None and r_dmae is not None) else "-")
        print(
            "| %s | %.1f | %.1f | %.1f | %.1f | %.3f | %.3f | "
            "%.1f / %.1f | %s | %s | %s | %s |"
            % (m, a["completeness_15mm_pct"], a["completeness_25mm_pct"],
               a["chamfer_mm"], a["occluded_recall_25mm_pct"],
               a["silhouette_iou"], a["surface_iou_30mm"],
               a["psnr_masked_db"], a["psnr_full_db"],
               r_str, sp, sz, ft)
        )
    print("")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Evaluate 3DGS human avatar fitting on held-out poses/views.")
    ap.add_argument("--take-3cam",
                    default="recordings/synth-turnaround-3cam.cpr")
    ap.add_argument("--take-1cam",
                    default="recordings/synth-turnaround-1cam.cpr")
    ap.add_argument("--gt-dir", required=True,
                    help="directory produced by generate_turnaround.py --gt-out")
    ap.add_argument("--report-out", default=None, help="output JSON report path")
    ap.add_argument("--png-out", default=None, help="output comparison PNG path")
    ap.add_argument("--backend", default="pca",
                    choices=("auto", "pca", "torch", "gsplat"))
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--depth-bias-m", type=float, default=0.018)
    ap.add_argument("--vis-pose", default="walk_08")
    ap.add_argument("--splat-radius-px", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8,
                    help="worker processes for 2D EWA 3DGS rendering")
    ap.add_argument("--install-avatar-id", default=None,
                    help="if set, save 3-cam fitted avatar into --avatars-dir")
    ap.add_argument("--install-avatar-name",
                    default="Synthetic Mannequin (3-cam)")
    ap.add_argument("--avatars-dir", default="avatars")
    ap.add_argument("--install-demo-dir", default=None,
                    help="if set, copy demo_avatar_{high,standalone}.cpg1 here")
    args = ap.parse_args(argv)

    evaluate(
        take_3cam=args.take_3cam,
        take_1cam=args.take_1cam,
        gt_dir=args.gt_dir,
        report_out=args.report_out,
        png_out=args.png_out,
        backend=args.backend,
        max_frames=args.max_frames,
        depth_bias_m=args.depth_bias_m,
        vis_pose=args.vis_pose,
        install_avatar_id=args.install_avatar_id,
        install_avatar_name=args.install_avatar_name,
        avatars_dir=args.avatars_dir,
        install_demo_dir=args.install_demo_dir,
        splat_radius_px=args.splat_radius_px,
        workers=args.workers,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
