"""
Rig extrinsic calibration from a tracked marker ball (the "wand" pass).

Why this method: the rig's sensors stand on a circle looking INWARD at the
subject, so any two cameras see mostly *different sides* of everything — ICP
has almost no shared surface to lock onto (and needs an initial guess anyway),
and a flat checkerboard/ArUco board can't face more than ~two cameras at once.
A small SPHERE has neither problem: it looks identical from every direction,
and although each camera only sees its facing cap, the fitted *center* is the
same physical 3D point for all of them. Waving the ball through the capture
volume for ~30 s therefore gives every camera a long, shared trajectory of
common 3D points — dense 3D↔3D correspondences — from which each camera's
rigid transform into a reference camera's frame is a closed-form solve
(Kabsch/Umeyama), no initial guess needed.

Pipeline (script wiring lives in scripts/calibrate_rig.py; this module is the
pure math, NumPy-only, unit-tested headlessly in tests/test_calibration.py):
  1. per sensor, per frame: foreground points of the ball -> fit_sphere()
     (known radius; the visible cap's centroid alone is biased toward each
     camera by ~r/2, which would poison the solve with a per-camera offset)
  2. pair each sensor's (time, center) track against the reference sensor's
     by nearest timestamp (pair_tracks) — hardware sync cables make this
     exact; without them a slowly-moved ball keeps pairing error small
  3. solve_rigid() per sensor -> R, t mapping that sensor's points into the
     reference frame; report RMS residual as the accuracy figure.

The transforms are applied at the RELAY (one canonical world frame on the
wire, per the north star), composed after unprojection; the viewer stays
source-agnostic and can place each sensor's gizmo from the same transforms.
"""

import json
import threading
from collections import deque

import numpy as np


def fit_sphere(points, radius, iters=10):
    """Center of a sphere of KNOWN radius fitted to surface points (N,3).

    Gauss-Newton on residuals (|p - c| - r), initialised at the centroid pushed
    half a radius away from the origin (the camera): a camera only sees the
    facing cap, whose centroid sits ~r/2 in front of the true center, so this
    start point is already close and GN converges in a few iterations.
    Returns (center (3,), rms) or (None, None) if degenerate (< 4 points).
    """
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if p.shape[0] < 4:
        return None, None
    c = p.mean(axis=0)
    n = np.linalg.norm(c)
    if n > 1e-9:
        c = c * (1.0 + 0.5 * radius / n)     # push away from the camera
    for _ in range(iters):
        d = p - c                             # (N,3)
        dist = np.linalg.norm(d, axis=1)
        dist = np.maximum(dist, 1e-12)
        res = dist - radius                   # (N,)
        J = -d / dist[:, None]                # d res / d c
        g = J.T.dot(res)
        H = J.T.dot(J)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        c = c - step
        if np.linalg.norm(step) < 1e-7:
            break
    dist = np.linalg.norm(p - c, axis=1)
    rms = float(np.sqrt(np.mean((dist - radius) ** 2)))
    return c, rms


def _verify_sphere_candidate(p_all, c0, r, min_points, max_points,
                             max_fit_rms, max_extent_factor,
                             min_extent_factor, min_aspect):
    """Trimmed full-resolution sphere refit + geometric verification for one
    candidate center `c0`.

    Verifies:
      1. Tight radial residual (`rms <= max_fit_rms`) on camera-facing cap;
      2. Extent and 2D tangent-plane isotropy (`aspect >= min_aspect`);
      3. Empty solid interior (no dense points at `< 0.72 * r`);
      4. Tilt-invariant symmetric quadratic curvature along BOTH orthogonal
         tangent axes (rejects flat walls AND tilted cylinders/legs/arms);
      5. 12-sector tight-collar silhouette clearance (`1.16*r .. 1.65*r`):
         cleanly allows a stick (1-2 sectors) or hand (2-4 sectors) while
         requiring tighter spherical purity on attached candidates to reject
         human heads on necks/shoulders (typically 9-12 mm RMS).
    Returns `(score, center, rms, n_inliers)` or `None`.
    """
    box = 1.85 * r
    m_box = ((p_all[:, 0] >= c0[0] - box) & (p_all[:, 0] <= c0[0] + box) &
             (p_all[:, 1] >= c0[1] - box) & (p_all[:, 1] <= c0[1] + box) &
             (p_all[:, 2] >= c0[2] - box) & (p_all[:, 2] <= c0[2] + box))
    p_near = p_all[m_box]
    if p_near.shape[0] < min_points:
        return None
    dvec = p_near - c0
    d2 = np.einsum("ij,ij->i", dvec, dvec)
    near_m = d2 < box * box
    p_near = p_near[near_m]
    if p_near.shape[0] < min_points:
        return None
    dist0 = np.sqrt(d2[near_m])
    shell_tol = max(0.024, 0.28 * r)
    tight_tol = max(max_fit_rms * 2.2, 0.018)
    in_shell = np.abs(dist0 - r) < shell_tol
    if np.count_nonzero(in_shell) < max(12, min_points // 2):
        return None

    pts_fit = p_near[in_shell]
    c = c0
    for _ in range(2):
        p_sub = (pts_fit if pts_fit.shape[0] <= 300
                 else pts_fit[::int(np.ceil(pts_fit.shape[0] / 300.0))])
        c_new, _ = fit_sphere(p_sub, r)
        if c_new is None:
            return None
        c = c_new
        cn = float(np.linalg.norm(c))
        if cn < 0.15:
            return None
        vdir = c / cn
        rel_n = p_near - c
        dn = np.linalg.norm(rel_n, axis=1)
        facing = rel_n.dot(-vdir) > -0.15 * r
        in_tight = (np.abs(dn - r) < tight_tol) & facing
        if np.count_nonzero(in_tight) < min_points:
            return None
        pts_fit = p_near[in_tight]

    p_sub = (pts_fit if pts_fit.shape[0] <= 360
             else pts_fit[::int(np.ceil(pts_fit.shape[0] / 360.0))])
    c, rms = fit_sphere(p_sub, r)
    if c is None or rms > max_fit_rms:
        return None
    n_inl = int(pts_fit.shape[0])
    if n_inl < min_points or n_inl > max_points:
        return None

    cn = float(np.linalg.norm(c))
    if cn < 0.15:
        return None
    vdir = c / cn
    rel = p_sub - c
    z_proj = rel.dot(vdir)
    perp = rel - z_proj[:, None] * vdir[None, :]

    extent = float(np.max(pts_fit.max(axis=0) - pts_fit.min(axis=0)))
    if extent < min_extent_factor * r or extent > max_extent_factor * r:
        return None
    p_c = perp - perp.mean(axis=0)
    ev2, evec2 = np.linalg.eigh(p_c.T.dot(p_c) / max(p_sub.shape[0], 1))
    if ev2[2] <= 1e-12 or np.sqrt(max(ev2[1], 0.0) / ev2[2]) < min_aspect:
        return None

    rel_all = p_near - c
    dn_all = np.linalg.norm(rel_all, axis=1)
    if int(np.count_nonzero(dn_all < 0.72 * r)) > max(8, int(0.08 * n_inl)):
        return None

    # Tilt-invariant symmetric quadratic curvature along BOTH tangent axes:
    # 0.5*(z_pos + z_neg) - z_apex cancels linear tilt identically to zero so
    # flat walls and tilted cylinders fail on >=1 axis while spheres give ~0.25*r.
    ax1 = evec2[:, 2]
    ax2 = evec2[:, 1]
    z_all = rel_all.dot(vdir)
    perp_all = rel_all - z_all[:, None] * vdir[None, :]
    front_m = (dn_all < 1.55 * r) & (z_all < 0.25 * r)
    s1 = perp_all[front_m].dot(ax1)
    s2 = perp_all[front_m].dot(ax2)
    zf = z_all[front_m]
    apex_m = (np.abs(s1) < 0.36 * r) & (np.abs(s2) < 0.36 * r)
    if np.count_nonzero(apex_m) < 4:
        return None
    z_apex = float(np.median(zf[apex_m]))

    def _axis_quad_curve(s_along, s_across):
        band = np.abs(s_across) < 0.38 * r
        p_side = band & (s_along > 0.52 * r) & (s_along < 1.05 * r)
        n_side = band & (s_along < -0.52 * r) & (s_along > -1.05 * r)
        if int(np.count_nonzero(p_side)) < 3 or int(np.count_nonzero(n_side)) < 3:
            return -1.0
        return 0.5 * (float(np.median(zf[p_side])) +
                      float(np.median(zf[n_side]))) - z_apex

    q1 = _axis_quad_curve(s1, s2)
    q2 = _axis_quad_curve(s2, s1)
    if min(q1, q2) < 0.10 * r:
        return None

    # 12-sector tight silhouette collar (1.16*r .. 1.65*r): inspects only what
    # physically touches the ball (stick, hand, or neck), NOT a torso 10+ cm away.
    pr_all = np.linalg.norm(perp_all, axis=1)
    collar = (pr_all > 1.16 * r) & (pr_all < 1.65 * r) & (np.abs(z_all) < 0.85 * r)
    occ_sectors = 0
    if np.any(collar):
        ang = np.arctan2(perp_all[collar].dot(ax2), perp_all[collar].dot(ax1))
        sec = np.floor((ang + np.pi) / (2.0 * np.pi) * 12.0).astype(np.int64) % 12
        sec_cnt = np.bincount(sec, minlength=12)
        occ_mask = sec_cnt >= max(4, int(0.02 * n_inl))
        occ_sectors = int(np.count_nonzero(occ_mask))
        if occ_sectors > 5:
            return None
        if occ_sectors >= 1:
            # Thin stick (1-2 sectors) gets generous headroom (<=8.5 mm);
            # wider attachment (3-5 sectors, e.g. hand or head-on-shoulders)
            # requires tighter rigid-sphere purity (<=7.2 mm) so human heads
            # (typically 8.9-12 mm RMS) never false-lock.
            lim_f = 0.085 if occ_sectors <= 2 else 0.072
            attached_rms_lim = min(max_fit_rms, max(lim_f * 0.10, lim_f * r))
            if rms > attached_rms_lim:
                return None

    tight_box = (pr_all < 1.05 * r) & (z_all < 0.15 * r) & (z_all > -1.45 * r)
    n_tight_box = int(np.count_nonzero(tight_box))
    if n_tight_box > 0 and (float(n_inl) / float(n_tight_box)) < 0.65:
        return None

    return (rms + 0.0005 * occ_sectors, c, rms, n_inl)


def segment_ball(points, radius, min_points=40, max_points=8000,
                 max_fit_rms=0.012, max_extent_factor=2.6,
                 min_extent_factor=0.5, min_aspect=0.5, max_input=8000,
                 hint=None):
    """Find the marker ball of known `radius` in a raw camera-frame cloud.

    Works whether the ball is floating in empty air, mounted on a thin or thick
    stick, held near the operator's body, or embedded in a 200k-point noisy
    foreground cloud:
      0. Optional temporal `hint` fast-track (<1 ms steady-state tracking):
         re-verifies the previous frame's center directly against full-res
         points before running global search.
      1. Zero-subsampling O(N) nearest-depth 2D ray Z-buffer (`np.minimum.at`)
         + jump-safe 3x3 smooth + doubly-convex curvature-gated 3D Normal-Hough
         voting: detects stick-attached and body-adjacent balls without merging
         them into the stick/arm connected component, and never starves the
         ball under heavy background clutter.
      2. Compact 1D-key connected-components fallback for ultra-sparse far balls.
      3. Full-resolution AABB trimmed sphere refit + tilt-invariant two-axis
         curvature + 12-sector tight-collar silhouette verification.

    Returns (center (3,), rms, n_inliers) or (None, None, 0).
    """
    p_all = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if p_all.shape[0] < min_points:
        return None, None, 0
    r = float(radius)
    if r <= 1e-6:
        return None, None, 0

    # 0. Temporal tracking hint fast-track (<1 ms while holding/moving smoothly).
    if hint is not None:
        hc = np.asarray(hint, dtype=np.float64).reshape(3)
        if np.all(np.isfinite(hc)):
            res_h = _verify_sphere_candidate(
                p_all, hc, r, min_points, max_points, max_fit_rms,
                max_extent_factor, min_extent_factor, min_aspect)
            if res_h is not None and res_h[2] <= min(max_fit_rms, max(0.0075, 0.075 * r)):
                return res_h[1], res_h[2], res_h[3]

    cand_centers = []

    def _add_cand(c0):
        if len(cand_centers) >= 10:
            return
        if any(np.linalg.norm(c0 - prev) < 0.65 * r for prev in cand_centers):
            return
        cand_centers.append(c0)

    # 1. Zero-subsampling O(N) nearest-depth 2D ray Z-buffer + Doubly-Convex
    # 3D Normal-Hough candidate discovery.
    dist = np.linalg.norm(p_all, axis=1)
    valid_d = dist > 0.15
    if np.count_nonzero(valid_d) >= min_points:
        pw = p_all[valid_d]
        dw = dist[valid_d]
        z_abs = np.maximum(np.abs(pw[:, 2]), 0.15)
        rx = pw[:, 0] / z_abs
        ry = pw[:, 1] / z_abs
        d_ref = float(np.percentile(dw, 10))
        ang_step = float(np.clip(0.32 * r / max(d_ref, 0.4), 0.010, 0.032))
        rx0, rx1 = float(rx.min()), float(rx.max())
        ry0, ry1 = float(ry.min()), float(ry.max())
        gw = int(np.clip(np.ceil((rx1 - rx0) / ang_step) + 1, 6, 84))
        gh = int(np.clip(np.ceil((ry1 - ry0) / ang_step) + 1, 6, 84))
        sx = max(ang_step, (rx1 - rx0) / max(gw - 1, 1))
        sy = max(ang_step, (ry1 - ry0) / max(gh - 1, 1))
        ix = np.clip(((rx - rx0) / sx).astype(np.int32), 0, gw - 1)
        iy = np.clip(((ry - ry0) / sy).astype(np.int32), 0, gh - 1)
        flat = iy * gw + ix

        min_d = np.full(gh * gw, np.inf, dtype=np.float64)
        np.minimum.at(min_d, flat, dw)
        front = dw <= (min_d[flat] + 0.004)
        grid_p = np.zeros((gh * gw, 3), dtype=np.float64)
        grid_v = np.zeros(gh * gw, dtype=np.bool_)
        f_front = flat[front]
        grid_p[f_front] = pw[front]
        grid_v[f_front] = True
        G = grid_p.reshape(gh, gw, 3)
        V = grid_v.reshape(gh, gw)

        if gh >= 3 and gw >= 3:
            Gs = np.zeros_like(G)
            Ws = np.zeros((gh, gw), dtype=np.float64)
            max_sm2 = max(0.85 * r, 0.05) ** 2
            Gref = G.copy()
            Vref = V.copy()
            if not np.all(V):
                for dy, dx in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                    sy0, sy1 = max(0, -dy), gh - max(0, dy)
                    sx0, sx1 = max(0, -dx), gw - max(0, dx)
                    ty0, ty1 = max(0, dy), gh - max(0, -dy)
                    tx0, tx1 = max(0, dx), gw - max(0, -dx)
                    fill = (~Vref[ty0:ty1, tx0:tx1]) & V[sy0:sy1, sx0:sx1]
                    if np.any(fill):
                        Gref[ty0:ty1, tx0:tx1][fill] = G[sy0:sy1, sx0:sx1][fill]
                        Vref[ty0:ty1, tx0:tx1][fill] = True
            for dy in (-1, 0, 1):
                sy0, sy1 = max(0, -dy), gh - max(0, dy)
                ty0, ty1 = max(0, dy), gh - max(0, -dy)
                for dx in (-1, 0, 1):
                    sx0, sx1 = max(0, -dx), gw - max(0, dx)
                    tx0, tx1 = max(0, dx), gw - max(0, -dx)
                    v_nb = V[sy0:sy1, sx0:sx1] & Vref[ty0:ty1, tx0:tx1]
                    if not np.any(v_nb):
                        continue
                    diff = G[sy0:sy1, sx0:sx1] - Gref[ty0:ty1, tx0:tx1]
                    ok = v_nb & (np.einsum("ijk,ijk->ij", diff, diff) < max_sm2)
                    w = ok.astype(np.float64)
                    Gs[ty0:ty1, tx0:tx1] += G[sy0:sy1, sx0:sx1] * w[:, :, None]
                    Ws[ty0:ty1, tx0:tx1] += w
            Vs = Ws >= 1.0
            Gs[Vs] /= Ws[Vs, None]

            vc = (Vs[1:-1, 1:-1] & Vs[1:-1, 2:] & Vs[1:-1, :-2] &
                  Vs[2:, 1:-1] & Vs[:-2, 1:-1])
            if np.any(vc):
                gc = Gs[1:-1, 1:-1][vc]
                gl = Gs[1:-1, :-2][vc]
                gr = Gs[1:-1, 2:][vc]
                gu = Gs[:-2, 1:-1][vc]
                gd = Gs[2:, 1:-1][vc]
                dx = gr - gl
                dy = gd - gu
                max_jmp = max(1.4 * r, 0.08)
                dx2 = np.einsum("ij,ij->i", dx, dx)
                dy2 = np.einsum("ij,ij->i", dy, dy)
                ok_jmp = (dx2 < max_jmp * max_jmp) & (dy2 < max_jmp * max_jmp)
                if np.any(ok_jmp):
                    gc = gc[ok_jmp]
                    gl = gl[ok_jmp]
                    gr = gr[ok_jmp]
                    gu = gu[ok_jmp]
                    gd = gd[ok_jmp]
                    dx = dx[ok_jmp]
                    dy = dy[ok_jmp]
                    nrm = np.cross(dx, dy)
                    nl = np.linalg.norm(nrm, axis=1)
                    ok_n = nl > 1e-8
                    if np.any(ok_n):
                        gc = gc[ok_n]
                        gl = gl[ok_n]
                        gr = gr[ok_n]
                        gu = gu[ok_n]
                        gd = gd[ok_n]
                        nrm = nrm[ok_n] / nl[ok_n, None]
                        dots = np.einsum("ij,ij->i", nrm, gc)
                        nrm = np.where(dots[:, None] < 0.0, -nrm, nrm)
                        cx = np.einsum("ij,ij->i", 0.5 * (gl + gr) - gc, nrm)
                        cy = np.einsum("ij,ij->i", 0.5 * (gu + gd) - gc, nrm)
                        hx2 = 0.25 * dx2[ok_jmp][ok_n]
                        hy2 = 0.25 * dy2[ok_jmp][ok_n]
                        exp_x = hx2 / (2.0 * r)
                        exp_y = hy2 / (2.0 * r)
                        min_sag = max(0.0012, 0.12 * min(r, 0.10) * 0.15)
                        convex = ((cx > np.maximum(0.15 * exp_x, min_sag)) &
                                  (cy > np.maximum(0.15 * exp_y, min_sag)) &
                                  (cx < 4.5 * exp_x + 0.01) &
                                  (cy < 4.5 * exp_y + 0.01))
                        if np.any(convex):
                            votes = gc[convex] + nrm[convex] * r
                            hsize = max(r * 0.45, 0.022)
                            hv = np.floor(votes / hsize).astype(np.int64)
                            hv0 = hv.min(axis=0)
                            hrel = hv - hv0
                            hkeys = ((hrel[:, 0] << 40) |
                                     (hrel[:, 1] << 20) | hrel[:, 2])
                            _, hidx, hcnt = np.unique(
                                hkeys, return_inverse=True, return_counts=True)
                            top_k = np.argsort(hcnt)[::-1][:16]
                            for tk in top_k:
                                if hcnt[tk] < 2:
                                    break
                                _add_cand(votes[hidx == tk].mean(axis=0))

    best = None
    for c0 in cand_centers:
        res = _verify_sphere_candidate(
            p_all, c0, r, min_points, max_points, max_fit_rms,
            max_extent_factor, min_extent_factor, min_aspect)
        if res is not None and (best is None or res[0] < best[0]):
            best = res
            if res[2] <= 0.0055:
                break

    if best is not None:
        return best[1], best[2], best[3]

    # 2. Compact 1D-key connected-components fallback for ultra-sparse far balls.
    cc_cap = max(int(max_input), 6000)
    p_cc = (p_all if p_all.shape[0] <= cc_cap
            else p_all[::int(np.ceil(p_all.shape[0] / float(cc_cap)))])
    cell = max(0.75 * r, 0.03)
    iv = np.floor(p_cc / cell).astype(np.int64)
    iv0 = iv.min(axis=0)
    irel = iv - iv0
    ckeys = (irel[:, 0] << 40) | (irel[:, 1] << 20) | irel[:, 2]
    uk, uinv = np.unique(ckeys, return_inverse=True)
    m = uk.shape[0]
    if m <= 1200:
        ux = uk >> 40
        uy = (uk >> 20) & 0xFFFFF
        uz = uk & 0xFFFFF
        cell_index = {(int(ux[i]), int(uy[i]), int(uz[i])): i
                      for i in range(m)}
        parent = list(range(m))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for (vx, vy, vz), i in cell_index.items():
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        if dx == 0 and dy == 0 and dz == 0:
                            continue
                        j = cell_index.get((vx + dx, vy + dy, vz + dz))
                        if j is not None and j > i:
                            ra, rb = find(i), find(j)
                            if ra != rb:
                                parent[ra] = rb
        croot = np.array([find(i) for i in range(m)], dtype=np.int64)
        proot = croot[uinv]
        roots, rcnt = np.unique(proot, return_counts=True)
        for rt, cnt in zip(roots, rcnt):
            if cnt < 8 or cnt > max_points:
                continue
            cl = p_cc[proot == rt]
            ext = float(np.max(cl.max(axis=0) - cl.min(axis=0)))
            if ext < min_extent_factor * r or ext > max_extent_factor * r:
                continue
            cm = cl.mean(axis=0)
            cn = float(np.linalg.norm(cm))
            if cn <= 0.15:
                continue
            c0 = cm * (1.0 + 0.5 * r / cn)
            res = _verify_sphere_candidate(
                p_all, c0, r, min_points, max_points, max_fit_rms,
                max_extent_factor, min_extent_factor, min_aspect)
            if res is not None and (best is None or res[0] < best[0]):
                best = res
        if best is not None:
            return best[1], best[2], best[3]
    return None, None, 0


def solve_rigid(A, B):
    """Rigid transform (R, t) minimising |R·A + t - B|^2 (Kabsch/Umeyama).

    A, B: (N,3) corresponding points (N >= 3, not collinear). Returns
    (R (3,3), t (3,), rms). R is a proper rotation (det +1).
    """
    A = np.asarray(A, dtype=np.float64).reshape(-1, 3)
    B = np.asarray(B, dtype=np.float64).reshape(-1, 3)
    ca = A.mean(axis=0)
    cb = B.mean(axis=0)
    H = (A - ca).T.dot(B - cb)
    U, _, Vt = np.linalg.svd(H)
    S = np.eye(3)
    if np.linalg.det(Vt.T.dot(U.T)) < 0:      # reflection guard
        S[2, 2] = -1.0
    R = Vt.T.dot(S).dot(U.T)
    t = cb - R.dot(ca)
    res = (A.dot(R.T) + t) - B
    rms = float(np.sqrt(np.mean(np.sum(res ** 2, axis=1))))
    return R, t, rms


def solve_rigid_ransac(A, B, threshold=0.03, iters=300, min_inliers=12,
                       seed=0):
    """Outlier-robust rigid solve (RANSAC around solve_rigid).

    The wand pass WILL feed a few bad correspondences — a frame where one
    camera locked the real ball while another briefly locked a leg/arm — and a
    plain least-squares Kabsch is wrecked by even a handful of them (this is why
    a fine pass could land on wildly wrong poses). RANSAC samples minimal
    3-point rigid fits, scores each by how many pairs register within
    `threshold` (metres), keeps the largest consensus set and refits on it.

    A, B: (N,3) corresponding points. Returns (R, t, rms, inlier_idx) or None
    if no consensus of at least min_inliers is found.
    """
    A = np.asarray(A, dtype=np.float64).reshape(-1, 3)
    B = np.asarray(B, dtype=np.float64).reshape(-1, 3)
    n = A.shape[0]
    if n < 3:
        return None
    if n <= max(4, min_inliers // 2):             # too few to bother — plain fit
        R, t, rms = solve_rigid(A, B)
        return R, t, rms, np.arange(n)
    rng = np.random.RandomState(seed)
    best = None                                    # (inlier_idx,)
    for _ in range(iters):
        idx = rng.choice(n, 3, replace=False)
        try:
            R, t, _ = solve_rigid(A[idx], B[idx])
        except np.linalg.LinAlgError:
            continue
        res = np.linalg.norm(A.dot(R.T) + t - B, axis=1)
        inl = np.nonzero(res < threshold)[0]
        if best is None or inl.shape[0] > best.shape[0]:
            best = inl
    if best is None or best.shape[0] < min_inliers:
        return None
    R, t, rms = solve_rigid(A[best], B[best])
    # One refit-and-reselect pass tightens the consensus set.
    res = np.linalg.norm(A.dot(R.T) + t - B, axis=1)
    inl = np.nonzero(res < threshold)[0]
    if inl.shape[0] >= 3:
        R, t, rms = solve_rigid(A[inl], B[inl])
        best = inl
    return R, t, rms, best


def pair_tracks(track_a, track_b, max_dt=0.02):
    """Pair two (time, point) tracks by nearest timestamp.

    track_*: sequences of (t_seconds, center (3,)). Returns (A, B) arrays of
    matched points (one match per track_a sample at most, within max_dt).
    Hardware-synced sensors pair exactly; free-running ones rely on a slowly
    moved ball (at 0.5 m/s, 16 ms of skew = 8 mm — folded into the residual).
    """
    if not track_a or not track_b:
        return np.zeros((0, 3)), np.zeros((0, 3))
    tb = np.array([s[0] for s in track_b])
    order = np.argsort(tb)
    tb = tb[order]
    pb = np.array([track_b[i][1] for i in order])
    A, B = [], []
    for ta, pa in track_a:
        i = int(np.searchsorted(tb, ta))
        best, bdt = None, max_dt
        for j in (i - 1, i):
            if 0 <= j < len(tb):
                dt = abs(tb[j] - ta)
                if dt <= bdt:
                    best, bdt = j, dt
        if best is not None:
            A.append(pa)
            B.append(pb[best])
    return np.asarray(A, dtype=np.float64), np.asarray(B, dtype=np.float64)


def _unpack_rt(entry):
    """Accept either a `(R, t)` tuple or a `{"R": R, "t": t}` dict."""
    if isinstance(entry, dict):
        R, t = entry["R"], entry["t"]
    else:
        R, t = entry
    return (np.asarray(R, dtype=np.float64).reshape(3, 3),
            np.asarray(t, dtype=np.float64).reshape(3))


def anchor_rig_to_prior(rig, prior_rig, ref=None):
    """Apply ONE global rigid transform to `rig` so an anchor sensor matches
    its pose in `prior_rig`, preserving every pairwise camera-to-camera
    transform in `rig` while keeping the prior world frame (e.g., a
    floor-leveled y = 0 ground plane)."""
    if not rig or not prior_rig:
        return rig
    anchor = None
    if ref is not None and ref in rig and ref in prior_rig:
        anchor = ref
    else:
        shared = sorted(set(rig) & set(prior_rig))
        if shared:
            anchor = shared[0]
    if anchor is None:
        return rig
    R_prev, t_prev = _unpack_rt(prior_rig[anchor])
    R_cur, t_cur = _unpack_rt(rig[anchor])
    R_w = R_prev.dot(R_cur.T)
    t_w = t_prev - R_w.dot(t_cur)
    out = {}
    for sid, entry in rig.items():
        R_i, t_i = _unpack_rt(entry)
        out[sid] = dict(entry, R=R_w.dot(R_i), t=R_w.dot(t_i) + t_w)
    return out


def center_rig_xz(rig, min_det=0.05, min_ray_depth=0.15, max_ray_depth=8.0):
    """Translate a multi-camera rig horizontally (X, Z only; Y and R untouched)
    so the capture area between the cameras sits at `(x = 0, z = 0)`.

    Uses the least-squares intersection of the cameras' horizontal viewing rays
    (`R @ [0, 0, -1]` projected onto XZ) when well-conditioned and in front of
    every camera; falls back to the mean camera XZ centroid otherwise. Leaves
    single-camera rigs unchanged.
    """
    if not rig or len(rig) < 2:
        return rig
    pts = []
    fwds = []
    for entry in rig.values():
        R_i, t_i = _unpack_rt(entry)
        pts.append([float(t_i[0]), float(t_i[2])])
        f = R_i.dot(np.array([0.0, 0.0, -1.0], dtype=np.float64))
        fn = float(np.hypot(f[0], f[2]))
        if fn > 1e-6:
            fwds.append([float(f[0]) / fn, float(f[2]) / fn])
    pts_arr = np.asarray(pts, dtype=np.float64)
    centroid = pts_arr.mean(axis=0)
    center = centroid

    if len(fwds) == len(pts):
        A = np.zeros((2, 2), dtype=np.float64)
        b = np.zeros(2, dtype=np.float64)
        I2 = np.eye(2, dtype=np.float64)
        for p, f in zip(pts_arr, fwds):
            fv = np.asarray(f, dtype=np.float64)
            P = I2 - np.outer(fv, fv)
            A += P
            b += P.dot(p)
        det = float(A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0])
        if det >= min_det:
            c_ray = np.linalg.solve(A, b)
            depths = [float(np.dot(c_ray - p, f)) for p, f in zip(pts_arr, fwds)]
            spread = float(np.max(np.linalg.norm(pts_arr - centroid, axis=1)))
            max_offset = max(2.0, 2.0 * spread)
            if (all(min_ray_depth <= d <= max_ray_depth for d in depths)
                    and float(np.linalg.norm(c_ray - centroid)) <= max_offset):
                center = c_ray

    shift = np.array([center[0], 0.0, center[1]], dtype=np.float64)
    out = {}
    for sid, entry in rig.items():
        R_i, t_i = _unpack_rt(entry)
        out[sid] = dict(entry, R=R_i, t=t_i - shift)
    return out


def _build_locked_world_track(tracks, locked_rig, max_dt=0.02, max_spread=None):
    """Map observations from all locked sensors into world space and merge
    co-visible timestamps (within `max_dt`) into a single virtual anchor track
    `[(t, p_world), ...]`.

    When >=2 locked sensors see the same landmark within `max_dt`, their world
    positions are averaged (reducing anchor noise); if `max_spread` is given
    and two locked observations disagree beyond `max_spread`, that noisy
    cluster is skipped instead of corrupting the anchor.
    """
    obs = []
    for sid, entry in locked_rig.items():
        tr = tracks.get(sid)
        if not tr:
            continue
        R_s, t_s = _unpack_rt(entry)
        for t, p in tr:
            pw = R_s.dot(np.asarray(p, dtype=np.float64).reshape(3)) + t_s
            obs.append((float(t), pw, int(sid)))
    if not obs:
        return []
    obs.sort(key=lambda item: item[0])
    out = []
    i = 0
    n = len(obs)
    while i < n:
        t0 = obs[i][0]
        j = i + 1
        while j < n and (obs[j][0] - t0) <= max_dt:
            j += 1
        cluster = obs[i:j]
        i = j
        pts = np.array([c[1] for c in cluster], dtype=np.float64)
        if pts.shape[0] == 1:
            out.append((cluster[0][0], pts[0]))
            continue
        if max_spread is not None:
            med = np.median(pts, axis=0)
            dists = np.linalg.norm(pts - med, axis=1)
            inl = dists <= float(max_spread)
            if not np.any(inl):
                continue
            if pts.shape[0] == 2 and float(np.linalg.norm(pts[0] - pts[1])) > float(max_spread):
                continue
            pts = pts[inl]
        t_mean = float(np.mean([c[0] for c in cluster]))
        out.append((t_mean, pts.mean(axis=0)))
    return out


def _locked_out_entry(sid, entry, locked_meta):
    R_s, t_s = _unpack_rt(entry)
    meta = (locked_meta or {}).get(sid)
    if meta is None and locked_meta is not None:
        meta = locked_meta.get(str(sid))
    meta = meta or {}
    return {
        "R": R_s.copy(),
        "t": t_s.copy(),
        "rms": float(meta.get("rms", 0.0)),
        "pairs": int(meta.get("pairs", 0)),
    }


def solve_rig(tracks, ref=None, max_dt=0.02, min_pairs=30, gravities=None,
              ransac_threshold=0.03, floor_rig=None,
              locked_rig=None, locked_meta=None):
    """Solve every sensor's rigid transform into a reference sensor's frame.

    tracks: {sensor_id: [(t_seconds, center (3,)), ...]} — the wand pass.
    ref: reference sensor id (default: lowest id present).
    gravities: optional {sensor_id: view-frame gravity (down)}. When given, the
        whole solution is post-rotated by the REFERENCE sensor's leveling so the
        fine world comes out gravity-aligned (floor ~flat), matching the rough
        tier's frame — so a fine calib refines the rough one instead of snapping
        to a differently-oriented frame. Detect Floor then perfects the level.
    locked_rig: optional {sensor_id: (R, t)} of cameras whose poses are fixed
        anchors in world space. Locked cameras keep their EXACT (R, t) unchanged
        and all unlocked cameras solve directly against the pooled world anchor
        track of the locked cameras (plus spanning-tree chaining for indirect
        cameras).
    Returns {sensor_id: {"R": (3,3), "t": (3,), "rms": float, "pairs": int}},
    with the reference mapping to identity (or its leveling). Correspondences are
    solved OUTLIER-ROBUSTLY (solve_rigid_ransac): a few ball/leg mis-locks can't
    corrupt the rigid fit.

    Registration is GRAPH-BASED, not direct-to-reference: it builds a pairwise
    transform for EVERY co-visible sensor pair and chains them from the reference
    along a max-support spanning tree. This is what makes a 3+-camera RING work —
    a ball spot is usually seen by only 2 of N cameras, so a camera that rarely
    shares the ball with the reference DIRECTLY still registers by chaining
    through a neighbour it does share it with (s1 -> s2 -> ref). With a star
    topology (every camera co-visible with the ref) it reduces to the old
    direct solve. Sensors with no sufficiently-supported path to the reference
    are omitted.
    """
    if not tracks:
        return {}
    if locked_rig:
        out = {}
        M = {}
        for sid, entry in locked_rig.items():
            R_s, t_s = _unpack_rt(entry)
            M[int(sid)] = (R_s.copy(), t_s.copy())
            out[int(sid)] = _locked_out_entry(int(sid), entry, locked_meta)
        world_track = _build_locked_world_track(
            tracks, M, max_dt=max_dt,
            max_spread=max(0.06, 2.5 * float(ransac_threshold)))
        unlocked = [int(s) for s in tracks
                    if int(s) not in M and len(tracks[s]) > 0]
        if world_track:
            for u in unlocked:
                A, B = pair_tracks(tracks[u], world_track, max_dt=max_dt)
                if A.shape[0] < min_pairs:
                    continue
                sol = solve_rigid_ransac(A, B, threshold=ransac_threshold,
                                         min_inliers=max(4, min_pairs // 2))
                if sol is None:
                    continue
                R_u, t_u, rms, inliers = sol
                M[u] = (R_u, t_u)
                out[u] = {"R": R_u, "t": t_u, "rms": rms,
                          "pairs": int(inliers.shape[0])}
        # Chain any remaining unlocked sensors through already-placed sensors.
        remaining = [u for u in unlocked if u not in M]
        if remaining:
            all_sensors = [int(s) for s in tracks if len(tracks[s]) > 0]
            edges = {}
            for u in remaining:
                for v in all_sensors:
                    if v == u:
                        continue
                    A, B = pair_tracks(tracks[u], tracks[v], max_dt=max_dt)
                    if A.shape[0] < min_pairs:
                        continue
                    sol = solve_rigid_ransac(A, B, threshold=ransac_threshold,
                                             min_inliers=max(4, min_pairs // 2))
                    if sol is None:
                        continue
                    R_uv, t_uv, rms, inliers = sol
                    edges[(u, v)] = (R_uv, t_uv, rms, int(inliers.shape[0]))
            while True:
                best = None
                for (u, v), (R_uv, t_uv, rms, npairs) in edges.items():
                    if v in M and u not in M:
                        Rv, tv = M[v]
                        Ru = Rv.dot(R_uv)
                        tu = Rv.dot(t_uv) + tv
                        if best is None or npairs > best[0]:
                            best = (npairs, u, Ru, tu, rms)
                if best is None:
                    break
                npairs, u, Ru, tu, rms = best
                M[u] = (Ru, tu)
                out[u] = {"R": Ru, "t": tu, "rms": rms, "pairs": npairs}
        return out
    if ref is None:
        ref = min(tracks)
    sensors = [s for s in tracks if len(tracks[s]) > 0]
    # Pairwise relative transforms (robust). edges[(i, j)] maps sensor i's points
    # INTO sensor j's frame: X_j = R·X_i + t. Compute once per unordered pair and
    # store both directions (the inverse is exact).
    edges = {}
    for a in range(len(sensors)):
        for b in range(a + 1, len(sensors)):
            i, j = sensors[a], sensors[b]
            A, B = pair_tracks(tracks[i], tracks[j], max_dt=max_dt)
            if A.shape[0] < min_pairs:
                continue
            sol = solve_rigid_ransac(A, B, threshold=ransac_threshold,
                                     min_inliers=max(4, min_pairs // 2))
            if sol is None:                        # no clean consensus for i<->j
                continue
            R, t, rms, inliers = sol               # maps i -> j
            npairs = int(inliers.shape[0])
            edges[(i, j)] = (R, t, rms, npairs)
            edges[(j, i)] = (R.T, -R.T.dot(t), rms, npairs)   # j -> i (inverse)
    # Max-support spanning tree from the reference (greedy Prim's, always taking
    # the edge with the MOST inlier pairs so error accumulates least along a
    # chain). M[s] = (R, t) maps sensor s's points into the reference frame.
    out = {ref: {"R": np.eye(3), "t": np.zeros(3), "rms": 0.0,
                 "pairs": len(tracks[ref])}}
    M = {ref: (np.eye(3), np.zeros(3))}
    while True:
        best = None            # (npairs, u, R_u_ref, t_u_ref, rms) for unvisited u
        for (u, v), (R_uv, t_uv, rms, npairs) in edges.items():
            if v in M and u not in M:              # edge from unvisited u -> visited v
                Rv, tv = M[v]                      # v -> ref
                Ru = Rv.dot(R_uv)                  # u -> ref = (v->ref) ∘ (u->v)
                tu = Rv.dot(t_uv) + tv
                if best is None or npairs > best[0]:
                    best = (npairs, u, Ru, tu, rms)
        if best is None:
            break
        npairs, u, Ru, tu, rms = best
        M[u] = (Ru, tu)
        out[u] = {"R": Ru, "t": tu, "rms": rms, "pairs": npairs}
    if floor_rig and (set(out) & set(floor_rig)):
        out = anchor_rig_to_prior(out, floor_rig, ref=ref)
    elif gravities is not None:
        L = level_rotation(gravities.get(ref, (0.0, -1.0, 0.0)))
        for s in out.values():
            s["R"] = L.dot(np.asarray(s["R"], dtype=np.float64))
            s["t"] = L.dot(np.asarray(s["t"], dtype=np.float64))
    return out


# --------------------------------------------------------------------------
# Frame-level collection (shared by scripts/calibrate_rig.py and the relay's
# viewer-driven calibration sessions). Frames come in as the raw per-sensor
# point clouds the relay unprojects (view frame, BEFORE any rig transform);
# the trackers gate out implausible frames and accumulate (time, point) tracks
# in the shape solve_rig()/solve_rough() consume.
# --------------------------------------------------------------------------

class BallTracker:
    """Accumulates per-sensor (time, ball-center) tracks for the Tier-2 wand
    pass. Each frame is gated before fitting:

      - point count must be plausible for the ball alone (a person in frame is
        tens of thousands of points; the ball's visible cap is tens..thousands
        depending on distance) — reject 'count';
      - the sphere fit must converge with a small residual (ToF noise is a few
        mm; a body part masquerading as foreground fits terribly) — reject 'fit'.

    Gates are deliberately loose defaults, tunable from the CLI/command.
    """

    def __init__(self, radius, min_points=40, max_points=8000,
                 max_fit_rms=0.012, min_aspect=0.5):
        self.radius = float(radius)
        self.min_points = int(min_points)
        self.max_points = int(max_points)
        self.max_fit_rms = float(max_fit_rms)
        self.min_aspect = float(min_aspect)
        self.tracks = {}            # sensor_id -> [(t_seconds, center (3,))]
        self.rejected = {}          # sensor_id -> {"count": n, "fit": n}
        self.last = {}              # sensor_id -> (center (3,), rms, n) latest ok
        self._last_t = {}           # sensor_id -> t_seconds of latest ok

    def _reject(self, sensor_id, reason):
        r = self.rejected.setdefault(sensor_id, {"count": 0, "fit": 0})
        r[reason] += 1
        return reason

    def add(self, sensor_id, t_seconds, points):
        """Consider one frame. Returns 'ok', 'count' or 'fit'.

        The ball is SEGMENTED out of the (background-subtracted) foreground as
        the best spherical surface (including stick-mounted balls), so the
        operator's body being in frame no longer kills the frame."""
        p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if p.shape[0] < self.min_points:
            return self._reject(sensor_id, "count")
        hint = None
        prev_t = self._last_t.get(sensor_id)
        if prev_t is not None and (float(t_seconds) - prev_t) <= 1.0:
            prev = self.last.get(sensor_id)
            if prev is not None:
                hint = prev[0]
        c, rms, n = segment_ball(p, self.radius, min_points=self.min_points,
                                 max_points=self.max_points,
                                 max_fit_rms=self.max_fit_rms,
                                 min_aspect=self.min_aspect,
                                 hint=hint)
        if c is None:
            return self._reject(sensor_id, "fit")
        self.tracks.setdefault(sensor_id, []).append((float(t_seconds), c))
        self.last[sensor_id] = (c, rms, n)
        self._last_t[sensor_id] = float(t_seconds)
        return "ok"

    def counts(self):
        return {sid: len(track) for sid, track in self.tracks.items()}


class StationaryBallSampler:
    """Stop-and-go wand sampling for UNSYNCED / slow rigs.

    Continuous waving pairs each camera's ball centre by nearest timestamp, but
    with no hardware frame-sync (and a slow node) the cameras grab the ball at
    different instants — while it MOVES — so the paired 3D points are the ball at
    different physical positions (error = speed x time-skew, tens of mm on a
    Nano). Holding the ball STILL removes that error entirely: a stationary ball
    is in the same place no matter when each camera sampled it.

    So this watches each camera's detection settle: a camera is "still" only when
    its detection SPEED across the rolling `still_window` is under
    `max_still_speed` (measured by averaging the window's two halves, so ToF
    jitter is suppressed) and it has observed for at least `min_still_time`. A
    velocity gate (not a fixed displacement) means a slow transition between
    spots is rejected regardless of how full the window is. When a quorum of
    cameras is simultaneously still AND
    the ball has moved to a NEW spot since the last capture (>= `move_dist`), it
    commits ONE averaged sample per still camera under a shared capture id. Those
    ids act as exact correspondence keys (solve_rig pairs by them, no max_dt
    guesswork), and the per-window averaging also beats down ToF noise. The
    operator's loop is: move the orb, hold ~1 s, it captures, move again.

    LATE JOIN (the 3+-camera ring fix): the capture commits the instant the
    QUORUM (`min_still_sensors`, default 2) settles — but on an inward ring the
    cameras see the ball at different distances/noise levels and settle at
    different times, so the slowest camera was systematically excluded from
    every capture (it can only pair through captures it shares, so its solve
    edges starved at ~1/3 the capture rate and the graph never reached it).
    Now, while the ball is still HELD at the captured spot, any camera that
    settles within `late_join_window` seconds of the commit appends its own
    window-averaged sample under the SAME capture id — correct because a
    stationary ball is at one physical spot no matter when each camera sampled
    it (the whole premise of stop-and-go). The operator's cue: keep holding
    until every camera's marker confirms it joined (see capture_members()).
    """

    # A camera is "still" when its detection's SPEED across the window is under
    # max_still_speed (m/s) — a velocity gate, so it rejects a slow transition
    # between spots regardless of how full the window is, unlike a fixed
    # displacement threshold. still_radius is a secondary jitter cap.
    def __init__(self, radius, still_window=0.75, min_still_time=0.50,
                 max_still_speed=0.012, still_radius=0.012, move_dist=0.08,
                 min_still_sensors=2, min_samples=3, min_points=40,
                 max_points=8000, max_fit_rms=0.012, min_aspect=0.5,
                 late_join_window=6.0, locked_sensors=None,
                 max_fresh_age=0.22, max_window_rms=0.0085,
                 prior_rig=None, prior_tol=None, dist_tol=0.032,
                 settle_grace=None):
        self.radius = float(radius)
        self.still_window = float(still_window)
        self.min_still_time = float(min_still_time)
        self.max_still_speed = float(max_still_speed)
        self.still_radius = float(still_radius)
        self.move_dist = float(move_dist)
        self.min_still_sensors = int(min_still_sensors)
        self.late_join_window = float(late_join_window)
        self.locked_sensors = (frozenset(int(s) for s in locked_sensors)
                               if locked_sensors else None)
        self.max_fresh_age = float(max_fresh_age)
        self.max_window_rms = float(max_window_rms)
        self.prior_rig = ({int(s): _unpack_rt(v) for s, v in prior_rig.items()}
                          if prior_rig else None)
        self.prior_tol = float(prior_tol) if prior_tol is not None else None
        self.dist_tol = float(dist_tol)
        if settle_grace is None:
            self.settle_grace = min(0.55, max(0.0, self.late_join_window * 0.25))
        else:
            self.settle_grace = max(0.0, float(settle_grace))
        self.min_samples = int(min_samples)
        self.min_points = int(min_points)
        self.max_points = int(max_points)
        self.max_fit_rms = float(max_fit_rms)
        self.min_aspect = float(min_aspect)
        self._lock = threading.Lock()
        self.tracks = {}            # sid -> [(capture_id, center)]
        self.buffers = {}           # sid -> deque[(t, center, rms, n)]
        self.still = {}             # sid -> bool (latest)
        self.mismatch = {}          # sid -> bool (spatial/distance consistency reject)
        self.last = {}              # sid -> (center, rms, n) latest detection
        self._last_t = {}           # sid -> t_seconds of latest ok detection
        self.captured_centers = {}  # sid -> center at the last committed capture
        self._prev_committed = {}   # sid -> center of previous committed spot
        self.captures = 0
        self.state = "armed"        # "armed" (ready) | "captured" (await move)
        self._capture_time = None   # t_seconds of the last commit (late join)
        self._grace_since = None    # t_seconds when quorum first waited for settling cams
        self.rejected = {}

    def _reject(self, sid, reason):
        r = self.rejected.setdefault(sid, {"count": 0, "fit": 0})
        r[reason] = r.get(reason, 0) + 1
        return reason

    def add(self, sensor_id, t_seconds, points):
        t_now = float(t_seconds)
        p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if p.shape[0] < self.min_points:
            with self._lock:
                self.still[sensor_id] = False
                self.mismatch[sensor_id] = False
            return self._reject(sensor_id, "count")
        hint = None
        with self._lock:
            prev_t = self._last_t.get(sensor_id)
            if prev_t is not None and (t_now - prev_t) <= 1.0:
                prev = self.last.get(sensor_id)
                if prev is not None:
                    hint = prev[0]
        c, rms, n = segment_ball(p, self.radius, min_points=self.min_points,
                                 max_points=self.max_points,
                                 max_fit_rms=self.max_fit_rms,
                                 min_aspect=self.min_aspect,
                                 hint=hint)
        if c is None:
            with self._lock:
                self.still[sensor_id] = False
                self.mismatch[sensor_id] = False
                buf = self.buffers.get(sensor_id)
                if buf and (t_now - buf[-1][0]) > self.still_window:
                    buf.clear()
            return self._reject(sensor_id, "fit")
        with self._lock:
            self.last[sensor_id] = (c, rms, n)
            self._last_t[sensor_id] = t_now
            buf = self.buffers.setdefault(sensor_id, deque())
            buf.append((t_now, c, float(rms), int(n)))
            while buf and t_now - buf[0][0] > self.still_window:
                buf.popleft()
            self.still[sensor_id] = self._is_still(buf)
            self._try_capture(t_now)
            return "ok"

    def _tail_samples(self, buf):
        """Return `(pts, ts, rmss)` for the clean trailing sub-window spanning
        at least `min_still_time` so approach motion at the head of
        `still_window` does not delay stillness once the stick stops."""
        if len(buf) < self.min_samples:
            return None, None, None
        t_end = buf[-1][0]
        if t_end - buf[0][0] < self.min_still_time:
            return None, None, None
        span = max(self.min_still_time * 1.15, self.min_still_time + 0.06)
        t_cut = t_end - span
        tail = [entry for entry in buf if entry[0] >= t_cut]
        if (len(tail) < self.min_samples or
                (tail[-1][0] - tail[0][0]) < self.min_still_time * 0.90):
            tail = list(buf)
        return (np.array([e[1] for e in tail], dtype=np.float64),
                np.array([e[0] for e in tail], dtype=np.float64),
                np.array([e[2] for e in tail], dtype=np.float64))

    def _is_still(self, buf):
        pts, ts, rmss = self._tail_samples(buf)
        if pts is None:
            return False
        # Fit-quality gate: reject partial/occluded/clipped sphere edges whose
        # median fit RMS across the hold window exceeds max_window_rms.
        if float(np.median(rmss)) > self.max_window_rms:
            return False
        # SPEED gate: compare the median position (and mean time) of the first
        # half of the tail window to the second half, divided by actual dt.
        # Median suppresses single-frame ToF spikes while strictly rejecting
        # slow continuous drift (e.g. 2 cm/s).
        half = max(1, len(pts) // 2)
        drift = float(np.linalg.norm(
            np.median(pts[:half], axis=0) - np.median(pts[half:], axis=0)))
        dt = float(ts[half:].mean() - ts[:half].mean())
        if dt <= 1e-6 or drift / dt > self.max_still_speed:
            return False
        # Robust spread gate: 85th-percentile radius from median so a single
        # noisy ToF frame does not poison the entire hold window, plus a looser
        # max guard against large jumps.
        med = np.median(pts, axis=0)
        dists = np.linalg.norm(pts - med, axis=1)
        if float(np.percentile(dists, 85)) >= self.still_radius:
            return False
        return float(dists.max()) < self.still_radius * 2.4

    def _window_center(self, sid):
        buf = self.buffers.get(sid)
        if not buf:
            return None
        pts, _, _ = self._tail_samples(buf)
        if pts is None:
            pts = np.array([e[1] for e in buf], dtype=np.float64)
        med = np.median(pts, axis=0)
        dists = np.linalg.norm(pts - med, axis=1)
        inl = dists <= self.still_radius
        return pts[inl].mean(axis=0) if np.any(inl) else med

    def _has_moved_from_prev(self, sid, ctr):
        prev = self._prev_committed.get(sid)
        if prev is None:
            return True
        return float(np.linalg.norm(ctr - prev)) >= self.move_dist

    def _validate_candidates(self, cand_centers, existing_centers=None):
        """Filter out spatially inconsistent or mis-locked cameras before
        committing a capture.

        Enforces three layered checks:
          1. Locked-anchor world agreement (<= 50 mm between locked cameras).
          2. Prior-rig world agreement (<= prior_tol against consensus world
             position when a prior rough/fine rig is available).
          3. Calibration-free pairwise rigid-distance invariant across previous
             captures (| ||c_s - p_s(j)|| - ||c_r - p_r(j)|| | <= dist_tol).

        Returns `(accepted_dict, rejected_set)`.
        """
        existing = dict(existing_centers or {})
        accepted = dict(cand_centers)
        rejected = set()

        def _all_cur():
            m = dict(existing)
            m.update(accepted)
            return m

        # 1. Locked-anchor world agreement (tight 50 mm check).
        if self.prior_rig and self.locked_sensors:
            all_c = _all_cur()
            locked_w = {}
            for s in all_c:
                if s in self.locked_sensors and s in self.prior_rig:
                    R_s, t_s = self.prior_rig[s]
                    locked_w[s] = R_s.dot(all_c[s]) + t_s
            if len(locked_w) == 2:
                s0, s1 = list(locked_w.keys())
                if float(np.linalg.norm(locked_w[s0] - locked_w[s1])) > 0.050:
                    for s in (s0, s1):
                        if s in accepted:
                            accepted.pop(s, None)
                            rejected.add(s)
            elif len(locked_w) >= 3:
                wpts = np.array(list(locked_w.values()), dtype=np.float64)
                med = np.median(wpts, axis=0)
                for s, pw in locked_w.items():
                    if float(np.linalg.norm(pw - med)) > 0.050 and s in accepted:
                        accepted.pop(s, None)
                        rejected.add(s)

        # 2. Prior-rig world agreement (rejects a camera mis-locked onto body/stick).
        if self.prior_rig and self.prior_tol is not None:
            all_c = _all_cur()
            mapped = {}
            for s, c in all_c.items():
                if s in self.prior_rig:
                    R_s, t_s = self.prior_rig[s]
                    mapped[s] = R_s.dot(c) + t_s
            if len(mapped) >= 2:
                # Prefer locked anchors (if any) as reference; else median.
                locked_pts = [pw for s, pw in mapped.items()
                              if self.locked_sensors and s in self.locked_sensors]
                if locked_pts:
                    ref_w = np.mean(np.array(locked_pts, dtype=np.float64), axis=0)
                elif len(mapped) == 2:
                    s0, s1 = list(mapped.keys())
                    if float(np.linalg.norm(mapped[s0] - mapped[s1])) > self.prior_tol:
                        for s in (s0, s1):
                            if s in accepted:
                                accepted.pop(s, None)
                                rejected.add(s)
                    ref_w = None
                else:
                    ref_w = np.median(np.array(list(mapped.values()), dtype=np.float64), axis=0)
                if ref_w is not None:
                    for s, pw in mapped.items():
                        if self.locked_sensors and s in self.locked_sensors:
                            continue
                        if float(np.linalg.norm(pw - ref_w)) > self.prior_tol and s in accepted:
                            accepted.pop(s, None)
                            rejected.add(s)

        # 3. Calibration-free pairwise rigid-distance invariant across prior captures.
        all_c = _all_cur()
        if len(all_c) >= 2:
            # Build {sid: {cid: center}} lookup for existing committed tracks.
            hist = {s: {cid: p for cid, p in self.tracks.get(s, [])} for s in all_c}
            bad_votes = {s: 0 for s in all_c}
            checked_peers = {s: 0 for s in all_c}
            sids = sorted(all_c.keys())
            for ia in range(len(sids)):
                for ib in range(ia + 1, len(sids)):
                    sa, sb = sids[ia], sids[ib]
                    shared = sorted(set(hist[sa]) & set(hist[sb]))
                    if len(shared) < 2:
                        continue
                    errs = []
                    for cid in shared:
                        da = float(np.linalg.norm(all_c[sa] - hist[sa][cid]))
                        db = float(np.linalg.norm(all_c[sb] - hist[sb][cid]))
                        errs.append(abs(da - db))
                    ok_cnt = sum(1 for e in errs if e <= self.dist_tol)
                    checked_peers[sa] += 1
                    checked_peers[sb] += 1
                    if ok_cnt < max(1, (len(shared) + 1) // 2):
                        bad_votes[sa] += 1
                        bad_votes[sb] += 1
            for s in list(accepted.keys()):
                if checked_peers[s] == 0:
                    continue
                # If locked anchors exist and s is unlocked, any disagreement
                # with a locked peer immediately rejects s. Otherwise reject
                # when s fails against more than half of its checked peers (or
                # both sensors in a 2-camera capture fail rigid distance).
                if bad_votes[s] > 0 and bad_votes[s] * 2 >= checked_peers[s]:
                    if (self.locked_sensors and s in self.locked_sensors and
                            any(p not in self.locked_sensors and bad_votes[p] > 0
                                for p in all_c)):
                        continue
                    accepted.pop(s, None)
                    rejected.add(s)

        return accepted, rejected

    def _try_capture(self, t_seconds):
        """Global state machine (called under the lock). One capture per hold:
        require fresh live detections (no lagged/stale buffers), wait briefly
        for other visible cameras to finish settling, verify multi-camera
        spatial/rigid-distance consistency before committing, allow slower
        cameras to late-join the same capture, then require moving away before
        re-arming."""
        # Freshness gate: only cameras with a live detection within max_fresh_age
        # are eligible — never pair a live camera with a stale/lagged buffer.
        still_sensors = [
            s for s, v in self.still.items()
            if v and s in self.buffers and self.buffers[s]
            and (t_seconds - self.buffers[s][-1][0]) <= self.max_fresh_age
        ]
        # Clear stale mismatch flags for sensors no longer fresh.
        for s in list(self.mismatch):
            if t_seconds - self._last_t.get(s, -1e9) > self.still_window:
                self.mismatch[s] = False

        if self.state == "armed":
            # Enforce per-sensor must-have-moved from previous committed spot
            # and synchronous freshness across participating cameras.
            cand = {}
            cand_t = {}
            for s in still_sensors:
                ctr = self._window_center(s)
                if ctr is None:
                    continue
                if not self._has_moved_from_prev(s, ctr):
                    continue
                cand[s] = ctr
                cand_t[s] = self.buffers[s][-1][0]

            # Drop any sensor whose latest frame lags behind the newest candidate
            # by more than max_fresh_age (prevents cross-spot lag skew).
            if cand_t:
                t_newest = max(cand_t.values())
                for s in list(cand.keys()):
                    if t_newest - cand_t[s] > self.max_fresh_age:
                        cand.pop(s, None)

            if len(cand) < self.min_still_sensors:
                self._grace_since = None
                return

            # Validate spatial + rigid-distance consistency before committing.
            valid, bad = self._validate_candidates(cand)
            for s in valid:
                self.mismatch[s] = False
            for s in bad:
                self.mismatch[s] = True
                self._reject(s, "mismatch")

            quorum = len(valid) >= self.min_still_sensors
            if quorum and self.locked_sensors:
                has_locked = any(s in self.locked_sensors for s in valid)
                has_unlocked = any(s not in self.locked_sensors for s in valid)
                quorum = has_locked and has_unlocked
            if not quorum:
                self._grace_since = None
                return

            # Pre-commit grace: if another camera currently sees the ball fresh
            # and is still settling, wait up to `settle_grace` so all visible
            # cameras commit together in one synchronized capture.
            if self.settle_grace > 0.0:
                settling_other = any(
                    s not in valid and s not in bad
                    and (t_seconds - lt) <= self.max_fresh_age
                    for s, lt in self._last_t.items()
                )
                if settling_other:
                    if self._grace_since is None:
                        self._grace_since = t_seconds
                        return
                    if (t_seconds - self._grace_since) < self.settle_grace:
                        return

            cid = float(self.captures + 1)
            self.captured_centers = {}
            for s, ctr in valid.items():
                self.tracks.setdefault(s, []).append((cid, ctr))
                self.captured_centers[s] = ctr
            self.captures += 1
            self.state = "captured"
            self._capture_time = t_seconds
            self._grace_since = None
            return

        # captured: (1) LATE JOIN — a camera that settles while the ball is
        # still held at this spot appends its sample under the SAME capture id
        # ONLY after passing freshness, moved-from-prev, and consistency checks.
        if (self._capture_time is not None and
                t_seconds - self._capture_time <= self.late_join_window):
            cid = float(self.captures)
            late_cand = {}
            for s in still_sensors:
                if s in self.captured_centers:
                    continue
                ctr = self._window_center(s)
                if ctr is None or not self._has_moved_from_prev(s, ctr):
                    continue
                late_cand[s] = ctr
            if late_cand:
                valid_late, bad_late = self._validate_candidates(
                    late_cand, existing_centers=self.captured_centers)
                for s in valid_late:
                    self.mismatch[s] = False
                    self.tracks.setdefault(s, []).append((cid, valid_late[s]))
                    self.captured_centers[s] = valid_late[s]
                for s in bad_late:
                    self.mismatch[s] = True
                    self._reject(s, "mismatch")

        # (2) re-arm once the ball genuinely moved away (>=2 recent frames or
        # sole sample >= move_dist so a 1-frame glitch can't prematurely re-arm).
        for s, cap in self.captured_centers.items():
            buf = self.buffers.get(s)
            if buf and len(buf) >= 2:
                moved = (np.linalg.norm(buf[-1][1] - cap) >= self.move_dist and
                         np.linalg.norm(buf[-2][1] - cap) >= self.move_dist * 0.85)
            else:
                cur = self.last.get(s)
                moved = (cur is not None and
                         np.linalg.norm(cur[0] - cap) >= self.move_dist)
            if moved:
                # Remember each sensor's committed center and clear stale still
                # flags so no lagged camera can re-commit the old spot!
                for cs, ccap in self.captured_centers.items():
                    self._prev_committed[cs] = ccap
                for ks in list(self.still):
                    self.still[ks] = False
                for ks in list(self.mismatch):
                    self.mismatch[ks] = False
                self.state = "armed"
                self.captured_centers = {}
                self._grace_since = None
                break

    def counts(self):
        with self._lock:
            return {sid: len(t) for sid, t in self.tracks.items()}

    def capture_members(self):
        """Sensors whose sample is committed into the CURRENT capture (empty
        once the ball moves away and the sampler re-arms). Drives the viewer's
        per-camera 'your sample is in' confirmation — the operator holds the
        spot until every camera that can see the ball appears here."""
        with self._lock:
            if self.state != "captured":
                return set()
            return set(self.captured_centers)


class CentroidTracker:
    """Accumulates per-sensor (time, foreground-centroid) tracks for the Tier-1
    rough pass. The landmark is the operator's body (after background
    subtraction), so the only gate is 'enough points to be a person'."""

    def __init__(self, min_points=300):
        self.min_points = int(min_points)
        self.tracks = {}            # sensor_id -> [(t_seconds, centroid (3,))]

    def add(self, sensor_id, t_seconds, points):
        p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if p.shape[0] < self.min_points:
            return "count"
        self.tracks.setdefault(sensor_id, []).append(
            (float(t_seconds), p.mean(axis=0)))
        return "ok"

    def counts(self):
        return {sid: len(track) for sid, track in self.tracks.items()}


# --------------------------------------------------------------------------
# Tier-1 rough solve: per-camera IMU roll/pitch (leveling) + body-centroid
# track match for yaw/XY (+ relative height). See docs/rig_calibration.md.
# --------------------------------------------------------------------------

def level_rotation(gravity_view):
    """Rotation taking a measured view-frame gravity (down) unit vector onto
    world down (0,-1,0) — the roll/pitch part of a sensor's pose, straight from
    its IMU. Returns identity for a degenerate input."""
    g = np.asarray(gravity_view, dtype=np.float64).reshape(3)
    n = np.linalg.norm(g)
    if n < 1e-9:
        return np.eye(3)
    g = g / n
    d = np.array([0.0, -1.0, 0.0])
    v = np.cross(g, d)
    c = float(g.dot(d))
    if c < -1.0 + 1e-9:                  # g points straight UP: 180° roll about Z
        return np.diag([-1.0, -1.0, 1.0])
    vx = np.array([[0.0, -v[2], v[1]],
                   [v[2], 0.0, -v[0]],
                   [-v[1], v[0], 0.0]])
    return np.eye(3) + vx + vx.dot(vx) * (1.0 / (1.0 + c))


def solve_yaw_translation(A, B, lock_y=False):
    """Best yaw (rotation about +Y) + translation mapping A onto B (N,3 each,
    already leveled). Restricting the rotation to yaw is what makes centroid
    tracks usable: the centroid is biased toward each camera by roughly half
    the body depth, and a full 3D Kabsch would convert that bias into a bogus
    tilt — leveling comes from the IMU instead, which measures it directly.
    When `lock_y=True`, vertical translation is locked to 0 so sensors whose
    floors are already leveled onto a common y = floor_y stay glued to it.
    Returns (R (3,3), t (3,), rms)."""
    A = np.asarray(A, dtype=np.float64).reshape(-1, 3)
    B = np.asarray(B, dtype=np.float64).reshape(-1, 3)
    ca = A.mean(axis=0)
    cb = B.mean(axis=0)
    a = A - ca
    b = B - cb
    # R_y(phi): x' = c·x + s·z ; z' = -s·x + c·z. Maximise sum(b · R a).
    C = float(np.sum(a[:, 0] * b[:, 0] + a[:, 2] * b[:, 2]))
    S = float(np.sum(a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2]))
    phi = np.arctan2(S, C)
    c, s = np.cos(phi), np.sin(phi)
    R = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    t = cb - R.dot(ca)
    if lock_y:
        t[1] = 0.0
    res = A.dot(R.T) + t - B
    rms = float(np.sqrt(np.mean(np.sum(res ** 2, axis=1))))
    return R, t, rms


def solve_rough(tracks, gravities, ref=None, max_dt=0.05, min_pairs=15,
                floor_rig=None, locked_rig=None, locked_meta=None):
    """Tier-1 rough rig solve (zero props, ~5-10 cm expected).

    tracks: {sensor_id: [(t_seconds, centroid (3,)), ...]} — the operator's
        foreground-centroid track per sensor (walk a small "L").
    gravities: {sensor_id: (gx,gy,gz)} — view-frame gravity per sensor (IMU).
    floor_rig: optional {sensor_id: (R, t)} of sensors whose floor plane is
        already leveled onto y = 0. Those sensors keep their floor-fitted
        roll/pitch/height and solve only yaw + horizontal (X, Z) translation so
        the floor stays glued to y = 0 instead of dropping below the ground.
    locked_rig: optional {sensor_id: (R, t)} of cameras kept fixed in world
        space; unlocked cameras solve directly against their pooled world track.

    Per sensor: level by its floor pose (if in `floor_rig`) or IMU gravity,
    then solve yaw + translation against the reference sensor's leveled track.
    Returns the same shape as solve_rig(); sensors with too few matched pairs
    are omitted.
    """
    if not tracks:
        return {}
    floor_rig = floor_rig or {}
    if locked_rig:
        out = {}
        locked_map = {}
        for sid, entry in locked_rig.items():
            R_s, t_s = _unpack_rt(entry)
            locked_map[int(sid)] = (R_s.copy(), t_s.copy())
            out[int(sid)] = _locked_out_entry(int(sid), entry, locked_meta)
        world_track = _build_locked_world_track(
            tracks, locked_map, max_dt=max_dt, max_spread=0.35)
        if not world_track:
            return out
        for sid, track in tracks.items():
            sid = int(sid)
            if sid in locked_map or not track:
                continue
            if sid in floor_rig:
                R0, t0 = _unpack_rt(floor_rig[sid])
                sid_floored = True
            else:
                R0 = level_rotation(gravities.get(sid, (0.0, -1.0, 0.0)))
                t0 = np.zeros(3)
                sid_floored = False
            leveled_u = [(t, R0.dot(c) + t0) for t, c in track]
            A, B = pair_tracks(leveled_u, world_track, max_dt=max_dt)
            if A.shape[0] < min_pairs:
                continue
            R_yaw, t_delta, rms = solve_yaw_translation(
                A, B, lock_y=sid_floored)
            out[sid] = {"R": R_yaw.dot(R0), "t": R_yaw.dot(t0) + t_delta,
                        "rms": rms, "pairs": int(A.shape[0])}
        return out
    if ref is None:
        floored = [s for s in tracks if s in floor_rig]
        ref = min(floored) if floored else min(tracks)
    base = {}
    leveled = {}
    for sid, track in tracks.items():
        if sid in floor_rig:
            R0, t0 = _unpack_rt(floor_rig[sid])
            base[sid] = (R0, t0, True)
        else:
            R0 = level_rotation(gravities.get(sid, (0.0, -1.0, 0.0)))
            t0 = np.zeros(3)
            base[sid] = (R0, t0, False)
        leveled[sid] = [(t, R0.dot(c) + t0) for t, c in track]
    R_ref, t_ref, ref_floored = base[ref]
    out = {ref: {"R": R_ref.copy(), "t": t_ref.copy(), "rms": 0.0,
                 "pairs": len(tracks[ref])}}
    for sid, track in leveled.items():
        if sid == ref:
            continue
        A, B = pair_tracks(track, leveled[ref], max_dt=max_dt)
        if A.shape[0] < min_pairs:
            continue
        R0, t0, sid_floored = base[sid]
        R_yaw, t_delta, rms = solve_yaw_translation(
            A, B, lock_y=(sid_floored and ref_floored))
        out[sid] = {"R": R_yaw.dot(R0), "t": R_yaw.dot(t0) + t_delta,
                    "rms": rms, "pairs": int(A.shape[0])}
    if not ref_floored and floor_rig and (set(out) & set(floor_rig)):
        out = anchor_rig_to_prior(out, floor_rig, ref=ref)
    return out


# --------------------------------------------------------------------------
# Skeleton-based alignment ("skeleton" tier, docs/skeleton_pose.md). A pose
# model on each node turns the operator into ~17 named 3D landmarks per frame
# — unlike the body CENTROID (biased toward each camera by half the body
# depth), a named joint is semantically the SAME physical point from every
# viewpoint, so joints give dense true 3D<->3D correspondences and support a
# full 3D Kabsch solve (no yaw-only restriction, no IMU dependency).
# Expected accuracy ~2-5 cm (2D keypoint jitter + surface-vs-joint-center
# depth), i.e. a better ROUGH tier; the wand pass remains the ~mm answer.
# --------------------------------------------------------------------------

class JointTracker:
    """Accumulates per-sensor, PER-JOINT (time, 3D point) tracks from pose
    keypoints already unprojected into each sensor's view frame."""

    def __init__(self, min_conf=0.35):
        self.min_conf = float(min_conf)
        self.tracks = {}      # sensor_id -> {joint_id: [(t, p (3,))]}

    def add(self, sensor_id, t_seconds, joints):
        """joints: iterable of (joint_id, p (3,), conf). Low-confidence or
        depth-less (all-zero) joints are skipped. Returns kept count."""
        per = self.tracks.setdefault(sensor_id, {})
        kept = 0
        for jid, p, conf in joints:
            if conf < self.min_conf:
                continue
            p = np.asarray(p, dtype=np.float64).reshape(3)
            if not np.any(p):
                continue
            per.setdefault(int(jid), []).append((float(t_seconds), p))
            kept += 1
        return kept

    def counts(self):
        """Total joint samples per sensor (for progress display)."""
        return {sid: sum(len(tr) for tr in per.values())
                for sid, per in self.tracks.items()}


def solve_skeleton(tracks, ref=None, max_dt=0.05, min_pairs=60,
                   gravities=None, floor_rig=None,
                   locked_rig=None, locked_meta=None):
    """Solve every sensor's rigid transform into the reference sensor's frame
    from matched per-joint tracks.

    tracks: {sensor_id: {joint_id: [(t, p), ...]}} (JointTracker.tracks).
    gravities: optional {sensor_id: view-frame gravity (down)}. When given (and
        `floor_rig` is not active), the whole solution is post-rotated by the
        REFERENCE sensor's leveling so a tilted or vertically mounted reference
        camera produces an upright world frame (matching solve_rig and
        solve_rough).
    floor_rig: optional {sensor_id: (R, t)} of sensors whose floor plane is
        already leveled onto y = 0. When `ref` is in `floor_rig`, `ref` keeps
        its exact floor-leveled pose, every other floor-leveled sensor solves
        only yaw + horizontal (X, Z) translation (keeping every camera's floor
        glued to y = 0 and immune to skeleton pitch/roll/height jitter), and
        any non-floored sensor solves full 6-DoF directly into `ref`'s floor
        frame.
    locked_rig: optional {sensor_id: (R, t)} of fixed world-frame anchors;
        unlocked cameras solve directly against the locked sensors' pooled
        per-joint world tracks.
    Correspondences are paired per joint by nearest timestamp, then stacked
    across all joints into one closed-form solve per sensor. Returns the
    solve_rig()-shaped dict; sensors with < min_pairs total matched joint
    samples are omitted.
    """
    if not tracks:
        return {}
    floor_rig = floor_rig or {}
    if locked_rig:
        out = {}
        locked_map = {}
        for sid, entry in locked_rig.items():
            R_s, t_s = _unpack_rt(entry)
            locked_map[int(sid)] = (R_s.copy(), t_s.copy())
            out[int(sid)] = _locked_out_entry(int(sid), entry, locked_meta)
        # Build pooled world track per joint across all locked cameras.
        joint_ids = set()
        for sid in locked_map:
            joint_ids.update((tracks.get(sid) or {}).keys())
        world_by_joint = {}
        for jid in joint_ids:
            per_cam = {sid: (tracks.get(sid) or {}).get(jid, [])
                       for sid in locked_map}
            wt = _build_locked_world_track(
                per_cam, locked_map, max_dt=max_dt, max_spread=0.25)
            if wt:
                world_by_joint[jid] = wt
        for sid, per in tracks.items():
            sid = int(sid)
            if sid in locked_map:
                continue
            A_all, B_all = [], []
            for jid, track in per.items():
                wt = world_by_joint.get(jid)
                if not wt:
                    continue
                A, B = pair_tracks(track, wt, max_dt=max_dt)
                if A.shape[0]:
                    A_all.append(A)
                    B_all.append(B)
            if not A_all:
                continue
            A = np.vstack(A_all)
            B = np.vstack(B_all)
            if A.shape[0] < min_pairs:
                continue
            if sid in floor_rig:
                R0, t0 = _unpack_rt(floor_rig[sid])
                A_floor = A.dot(R0.T) + t0
                R_yaw, t_delta, rms = solve_yaw_translation(
                    A_floor, B, lock_y=True)
                out[sid] = {"R": R_yaw.dot(R0), "t": R_yaw.dot(t0) + t_delta,
                            "rms": rms, "pairs": int(A.shape[0])}
            else:
                R, t, rms = solve_rigid(A, B)
                out[sid] = {"R": R, "t": t, "rms": rms,
                            "pairs": int(A.shape[0])}
        return out
    if ref is None:
        floored = [s for s in tracks if s in floor_rig]
        ref = min(floored) if floored else min(tracks)
    ref_joints = tracks[ref]
    ref_floored = ref in floor_rig
    if ref_floored:
        R_ref, t_ref = _unpack_rt(floor_rig[ref])
        out = {ref: {"R": R_ref.copy(), "t": t_ref.copy(), "rms": 0.0,
                     "pairs": sum(len(tr) for tr in ref_joints.values())}}
    else:
        out = {ref: {"R": np.eye(3), "t": np.zeros(3), "rms": 0.0,
                     "pairs": sum(len(tr) for tr in ref_joints.values())}}
    for sid, per in tracks.items():
        if sid == ref:
            continue
        A_all, B_all = [], []
        for jid, track in per.items():
            ref_track = ref_joints.get(jid)
            if not ref_track:
                continue
            A, B = pair_tracks(track, ref_track, max_dt=max_dt)
            if A.shape[0]:
                A_all.append(A)
                B_all.append(B)
        if not A_all:
            continue
        A = np.vstack(A_all)
        B = np.vstack(B_all)
        if A.shape[0] < min_pairs:
            continue
        if ref_floored:
            B_w = B.dot(R_ref.T) + t_ref
            if sid in floor_rig:
                R0, t0 = _unpack_rt(floor_rig[sid])
                A_floor = A.dot(R0.T) + t0
                R_yaw, t_delta, rms = solve_yaw_translation(
                    A_floor, B_w, lock_y=True)
                out[sid] = {"R": R_yaw.dot(R0), "t": R_yaw.dot(t0) + t_delta,
                            "rms": rms, "pairs": int(A.shape[0])}
            else:
                R, t, rms = solve_rigid(A, B_w)
                out[sid] = {"R": R, "t": t, "rms": rms, "pairs": int(A.shape[0])}
        else:
            R, t, rms = solve_rigid(A, B)
            out[sid] = {"R": R, "t": t, "rms": rms, "pairs": int(A.shape[0])}
    if not ref_floored:
        if floor_rig and (set(out) & set(floor_rig)):
            out = anchor_rig_to_prior(out, floor_rig, ref=ref)
        elif gravities is not None:
            L = level_rotation(gravities.get(ref, (0.0, -1.0, 0.0)))
            for s in out.values():
                s["R"] = L.dot(np.asarray(s["R"], dtype=np.float64))
                s["t"] = L.dot(np.asarray(s["t"], dtype=np.float64))
    return out


# --------------------------------------------------------------------------
# Per-sensor floor leveling ("floor" tier). One rigid transform can only
# flatten ONE plane — with several uncalibrated (or IMU-rough-aligned)
# cameras, each cloud carries its own floor tilt, so making every cloud sit
# flush on the world floor requires a per-sensor correction folded into the
# rig calibration. Each sensor's floor plane is fitted in its own cloud and a
# correction (rotate its floor normal onto +Y about the floor centroid, then
# shift to one common height) is composed onto that sensor's existing rig
# transform (identity if uncalibrated). This levels roll/pitch/height per
# camera; yaw/XY still come from the rough/fine solves.
# NOTE: on a FINE (wand) calibrated rig the floors are already coplanar to
# ~mm — re-leveling per sensor there can only degrade the mm registration, so
# it's meant for uncalibrated/rough rigs (the viewer gates accordingly).
# --------------------------------------------------------------------------

class FloorSampler:
    """Accumulates a bounded per-sensor sample of RAW view-frame points for
    the floor fit (per-frame subsample, hard cap per sensor)."""

    def __init__(self, per_frame=4000, cap=80000):
        self.per_frame = int(per_frame)
        self.cap = int(cap)
        self.samples = {}           # sensor_id -> [np (n,3), ...]
        self._totals = {}

    def add(self, sensor_id, t_seconds, points):
        p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if p.shape[0] == 0:
            return "count"
        if self._totals.get(sensor_id, 0) >= self.cap:
            return "full"
        if p.shape[0] > self.per_frame:
            idx = np.linspace(0, p.shape[0] - 1, self.per_frame).astype(int)
            p = p[idx]
        self.samples.setdefault(sensor_id, []).append(p)
        self._totals[sensor_id] = self._totals.get(sensor_id, 0) + p.shape[0]
        return "ok"

    def counts(self):
        return dict(self._totals)

    def stacked(self):
        return {sid: np.vstack(chunks) for sid, chunks in self.samples.items()}


def _fit_plane_ols(pts):
    """Orthogonal least-squares plane (unit normal, centroid) or (None, None)
    if fewer than 3 points or degenerate/collinear."""
    if pts.shape[0] < 3:
        return None, None
    c = pts.mean(axis=0)
    d = pts - c
    evals, V = np.linalg.eigh(d.T.dot(d))
    if not (evals[1] > 1e-10 and np.isfinite(evals[2])):
        return None, None
    n = V[:, 0]
    nn = np.linalg.norm(n)
    if nn < 1e-12:
        return None, None
    return n / nn, c


def _lowest_supported_height(proj):
    """Histogram `proj` (128 bins) to find the lowest elevation with real
    point support, ignoring isolated stray outliers below the floor while still
    catching tilted floors spread across adjacent thin bins."""
    h_min = float(proj.min())
    h_max = float(proj.max())
    if h_max <= h_min + 1e-3:
        return h_min
    nb = 128
    bin_h = (h_max - h_min) / nb
    hist, _ = np.histogram(proj, bins=nb, range=(h_min, h_max))
    min_support = max(10.0, proj.shape[0] * 0.01)
    win_bins = max(1, min(8, int(round(0.06 / bin_h))))
    win_sum = 0
    for b in range(nb):
        win_sum += int(hist[b])
        if b >= win_bins:
            win_sum -= int(hist[b - win_bins])
        if hist[b] >= min_support:
            return h_min + (b + 0.5) * bin_h
        if win_sum >= min_support:
            start = max(0, b - win_bins + 1)
            while start < b and hist[start] == 0:
                start += 1
            return h_min + (start + 0.5) * bin_h
    return h_min


def fit_floor(points, up_hint, band=0.35, refine_tol=0.025, min_inliers=300,
              max_tilt_deg=40.0, min_inlier_frac=0.2, iters=250,
              max_ransac_points=6000, seed=0):
    """Fit the floor plane in a cloud via lower-bounded height gating, RANSAC,
    and orthogonal least-squares refinement (matching the viewer's
    floor_detector.js). Returns (normal (3,), centroid (3,), rms, inliers) with
    the normal oriented along `up_hint`, or (None, None, None, 0) if no
    credible floor plane lies within `max_tilt_deg` of `up_hint`."""
    W = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if W.shape[0] == 0:
        return None, None, None, 0
    finite = np.all(np.isfinite(W), axis=1)
    if not np.all(finite):
        W = W[finite]
    if W.shape[0] < min_inliers:
        return None, None, None, 0

    u = np.asarray(up_hint, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(u)):
        u = np.array([0.0, 1.0, 0.0])
    n_u = np.linalg.norm(u)
    u = np.array([0.0, 1.0, 0.0]) if n_u < 1e-9 else u / n_u
    min_dot = float(np.cos(np.radians(max_tilt_deg)))

    proj = W.dot(u)
    lvl = _lowest_supported_height(proj)
    gate = (proj >= lvl - refine_tol * 3.0) & (proj <= lvl + band)
    G = W[gate]
    if G.shape[0] < min(min_inliers, 50):
        return None, None, None, 0

    if max_ransac_points > 0 and G.shape[0] > max_ransac_points:
        idx = np.linspace(0, G.shape[0] - 1, max_ransac_points).astype(np.int64)
        Rpts = G[idx]
    else:
        Rpts = G

    rn = Rpts.shape[0]
    rng = np.random.RandomState(seed)
    best_n = None
    best_d = 0.0
    best_cnt = 0
    for _ in range(int(iters)):
        tri = rng.choice(rn, 3, replace=False)
        a, b, c_pt = Rpts[tri[0]], Rpts[tri[1]], Rpts[tri[2]]
        n = np.cross(b - a, c_pt - a)
        ln = float(np.linalg.norm(n))
        if ln < 1e-6:
            continue
        n = n / ln
        du = float(n.dot(u))
        if du < 0.0:
            n = -n
            du = -du
        if du < min_dot:
            continue
        d = -float(n.dot(a))
        cnt = int(np.count_nonzero(np.abs(Rpts.dot(n) + d) < refine_tol))
        if cnt > best_cnt:
            best_cnt = cnt
            best_n = n
            best_d = d

    if best_n is None:
        return None, None, None, 0

    g_mask = np.abs(G.dot(best_n) + best_d) < refine_tol
    if int(np.count_nonzero(g_mask)) < max(3, G.shape[0] * min_inlier_frac):
        return None, None, None, 0

    n, c = _fit_plane_ols(G[g_mask])
    if n is None:
        return None, None, None, 0
    if n.dot(u) < 0.0:
        n = -n
    if float(n.dot(u)) < min_dot:
        return None, None, None, 0

    # Refine across all valid points so a tilted floor rising above `band`
    # contributes its full baseline.
    for _ in range(2):
        w_mask = np.abs((W - c).dot(n)) < refine_tol
        P = W[w_mask]
        n2, c2 = _fit_plane_ols(P)
        if n2 is None:
            break
        if n2.dot(u) < 0.0:
            n2 = -n2
        if float(n2.dot(u)) < min_dot:
            break
        n, c = n2, c2

    P = W[np.abs((W - c).dot(n)) < refine_tol]
    if P.shape[0] < min_inliers:
        return None, None, None, 0
    g_inl = int(np.count_nonzero(np.abs((G - c).dot(n)) < refine_tol))
    if g_inl < max(3, G.shape[0] * min_inlier_frac):
        return None, None, None, 0
    rms = float(np.sqrt(np.mean(((P - c).dot(n)) ** 2)))
    return n, c, rms, int(P.shape[0])


def fit_floor_at_seed(points, seed_point, camera_origin=(0.0, 0.0, 0.0),
                      up_hint=None, radii=(0.45, 0.85), refine_tol=0.025,
                      seed_tol=0.05, min_local_inliers=25, min_inliers=80,
                      min_local_frac=0.2, iters=250, seed=0):
    """Fit the dominant plane passing near a user-picked 3D `seed_point` (no
    IMU tilt rejection). Searches a local sphere around the seed, refines over
    all coplanar points in `points` while keeping the seed on the plane, and
    orients the normal toward `camera_origin` (the camera sits above the floor).
    Returns (normal (3,), centroid (3,), rms, inliers) or (None, None, None, 0).
    """
    W = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    s = np.asarray(seed_point, dtype=np.float64).reshape(3)
    if W.shape[0] == 0 or not np.all(np.isfinite(s)):
        return None, None, None, 0
    finite = np.all(np.isfinite(W), axis=1)
    if not np.all(finite):
        W = W[finite]
    if W.shape[0] < min_inliers:
        return None, None, None, 0

    d2 = np.sum((W - s) ** 2, axis=1)
    rng = np.random.RandomState(seed)
    best_n = None
    best_c = None
    for rad in radii:
        L = W[d2 <= float(rad) ** 2]
        if L.shape[0] < min_local_inliers:
            continue
        if L.shape[0] > 4000:
            idx = np.linspace(0, L.shape[0] - 1, 4000).astype(np.int64)
            Rpts = L[idx]
        else:
            Rpts = L
        rn = Rpts.shape[0]
        bn = None
        bd = 0.0
        bcnt = 0
        for _ in range(int(iters)):
            tri = rng.choice(rn, 3, replace=False)
            a, b, c_pt = Rpts[tri[0]], Rpts[tri[1]], Rpts[tri[2]]
            n = np.cross(b - a, c_pt - a)
            ln = float(np.linalg.norm(n))
            if ln < 1e-6:
                continue
            n = n / ln
            d = -float(n.dot(a))
            if abs(float(n.dot(s)) + d) > seed_tol:
                continue
            cnt = int(np.count_nonzero(np.abs(Rpts.dot(n) + d) < refine_tol))
            if cnt > bcnt:
                bcnt = cnt
                bn = n
                bd = d
        if bn is None:
            continue
        l_mask = np.abs(L.dot(bn) + bd) < refine_tol
        l_cnt = int(np.count_nonzero(l_mask))
        if l_cnt < max(min_local_inliers, L.shape[0] * min_local_frac):
            continue
        n1, c1 = _fit_plane_ols(L[l_mask])
        if n1 is None or abs(float((s - c1).dot(n1))) > seed_tol * 1.5:
            continue
        best_n, best_c = n1, c1
        break

    if best_n is None:
        return None, None, None, 0

    n, c = best_n, best_c
    for _ in range(2):
        P = W[np.abs((W - c).dot(n)) < refine_tol]
        n2, c2 = _fit_plane_ols(P)
        if n2 is None:
            break
        if abs(float((s - c2).dot(n2))) > seed_tol * 1.5:
            break
        n, c = n2, c2

    P = W[np.abs((W - c).dot(n)) < refine_tol]
    if P.shape[0] < min_inliers:
        return None, None, None, 0

    # Orient normal toward the camera (always on the upper side of the floor).
    oriented = False
    if camera_origin is not None:
        cam = np.asarray(camera_origin, dtype=np.float64).reshape(3)
        if np.all(np.isfinite(cam)):
            dc = float((cam - c).dot(n))
            if abs(dc) > 1e-3:
                if dc < 0.0:
                    n = -n
                oriented = True
    if not oriented and up_hint is not None:
        u = np.asarray(up_hint, dtype=np.float64).reshape(3)
        if np.all(np.isfinite(u)) and float(n.dot(u)) < 0.0:
            n = -n

    rms = float(np.sqrt(np.mean(((P - c).dot(n)) ** 2)))
    return n, c, rms, int(P.shape[0])


def solve_floor_level(samples, up_hints, rig=None, ref=None, seeds=None,
                      initial_rotations=None, target_y=None):
    """Per-sensor floor leveling composed onto an existing rig solution.

    samples:  {sensor_id: (N,3) RAW view-frame points} (floor in view!).
    up_hints: {sensor_id: up unit vector in each sensor's starting frame (R0)}
              (e.g. -R0·gravity_i; missing -> (0,1,0)).
    rig:      existing {sensor_id: {"R","t",...}} or None (uncalibrated).
    seeds:    optional {sensor_id: (x,y,z)} user-picked floor points in RAW
              view frame. When provided, only seeded sensors are fitted (via
              fit_floor_at_seed, without IMU tilt gating); others stay as-is.
    initial_rotations: optional {sensor_id: 0|90|180|270} CW roll applied as
              R0 for sensors NOT yet in `rig`, so a vertical camera unrolls
              about its own optical axis before the small pitch/roll correction.
    target_y: optional common world floor height (e.g. 0.0). When None, keeps
              the reference sensor's fitted floor centroid Y.

    Returns the merged solution dict; "rms" is the plane-fit rms and "pairs"
    the inlier count for floor-levelled sensors.
    """
    from node import camera_modes
    rig = rig or {}
    init_rots = initial_rotations or {}
    fits = {}
    for sid, pts in samples.items():
        if seeds is not None and sid not in seeds:
            continue
        prev = rig.get(sid)
        if prev is not None:
            R0 = np.asarray(prev["R"], dtype=np.float64)
            t0 = np.asarray(prev["t"], dtype=np.float64)
        else:
            rot = init_rots.get(sid, 0)
            R0 = np.asarray(camera_modes.roll_matrix_view(rot),
                            dtype=np.float64)
            t0 = np.zeros(3)
        W = np.asarray(pts, dtype=np.float64).dot(R0.T) + t0
        hint = up_hints.get(sid, (0.0, 1.0, 0.0))
        if seeds is not None:
            seed_raw = np.asarray(seeds[sid], dtype=np.float64).reshape(3)
            seed_w = R0.dot(seed_raw) + t0
            n, c, rms, inliers = fit_floor_at_seed(
                W, seed_w, camera_origin=t0, up_hint=hint)
        else:
            n, c, rms, inliers = fit_floor(W, hint)
        if n is None:
            continue
        fits[sid] = (R0, t0, n, c, rms, inliers)
    if not fits:
        return {}
    if ref is None or ref not in fits:
        ref = min(fits)
    h = float(target_y) if target_y is not None else float(fits[ref][3][1])
    up = np.array([0.0, 1.0, 0.0])
    out = dict(rig)                          # unsolved sensors keep old entries
    for sid, (R0, t0, n, c, rms, inliers) in fits.items():
        # Correction about the floor centroid: x' = Rc·(x - c) + c + dy.
        v = np.cross(n, up)
        cos = float(n.dot(up))
        if cos < -1.0 + 1e-9:
            Rc = np.diag([-1.0, -1.0, 1.0])
        else:
            vx = np.array([[0.0, -v[2], v[1]],
                           [v[2], 0.0, -v[0]],
                           [-v[1], v[0], 0.0]])
            Rc = np.eye(3) + vx + vx.dot(vx) * (1.0 / (1.0 + cos))
        dy = np.array([0.0, h - c[1], 0.0])
        out[sid] = {"R": Rc.dot(R0),
                    "t": Rc.dot(t0 - c) + c + dy,
                    "rms": rms, "pairs": inliers}
    return out


# --------------------------------------------------------------------------
# rig_calib.json I/O — the file the calibration writes and the relay applies.
# Per sensor: R (3x3, row-major nested lists), t (metres), rms, pairs; plus
# tier ("fine" | "rough"), reference sensor id and the ball radius used.
# --------------------------------------------------------------------------

def rig_to_dict(solution, tier, ref, ball_radius=None,
                floor_y=None, floor_sensors=None):
    sensors = {}
    for sid, s in solution.items():
        sensors[str(int(sid))] = {
            "R": np.asarray(s["R"], dtype=float).reshape(3, 3).tolist(),
            "t": np.asarray(s["t"], dtype=float).reshape(3).tolist(),
            "rms": float(s["rms"]),
            "pairs": int(s["pairs"]),
        }
    out = {"version": 1, "tier": tier, "ref": int(ref), "sensors": sensors}
    if ball_radius is not None:
        out["ball_radius"] = float(ball_radius)
    if floor_y is not None:
        out["floor_y"] = float(floor_y)
    if floor_sensors is not None:
        out["floor_sensors"] = sorted(int(s) for s in floor_sensors)
    return out


def save_rig_calib(path, solution, tier, ref, ball_radius=None,
                   floor_y=None, floor_sensors=None):
    with open(path, "w") as f:
        json.dump(rig_to_dict(solution, tier, ref, ball_radius,
                              floor_y=floor_y, floor_sensors=floor_sensors),
                  f, indent=2)
        f.write("\n")


def load_rig_calib(path):
    """Load rig_calib.json -> ({sensor_id: (R (3,3) f32, t (3,) f32)}, meta).
    meta echoes tier/ref/ball_radius/floor_y/floor_sensors plus per-sensor
    rms/pairs for display."""
    with open(path) as f:
        data = json.load(f)
    transforms = {}
    raw_floor_sensors = data.get("floor_sensors")
    meta = {"tier": data.get("tier"), "ref": data.get("ref"),
            "ball_radius": data.get("ball_radius"),
            "floor_y": data.get("floor_y"),
            "floor_sensors": ([int(s) for s in raw_floor_sensors]
                              if isinstance(raw_floor_sensors, list)
                              else None),
            "sensors": {}}
    for sid_str, s in data.get("sensors", {}).items():
        sid = int(sid_str)
        R = np.asarray(s["R"], dtype=np.float32).reshape(3, 3)
        t = np.asarray(s["t"], dtype=np.float32).reshape(3)
        transforms[sid] = (R, t)
        meta["sensors"][sid] = {"rms": float(s.get("rms", 0.0)),
                                "pairs": int(s.get("pairs", 0))}
    if meta["floor_sensors"] is None and meta["tier"] == "floor":
        meta["floor_sensors"] = sorted(transforms)
        if meta["floor_y"] is None:
            meta["floor_y"] = 0.0
    return transforms, meta
