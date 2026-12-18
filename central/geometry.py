"""
Depth-grid geometry, camera intrinsics, unprojection, and aligned-color helpers
for the central live-preview relay.

All optical-frame coordinates follow Azure Kinect / OpenCV convention
(+X right, +Y down, +Z forward). View-frame coordinates flip Y and Z
(+X right, +Y up, -Z forward, i.e. F = diag(1, -1, -1)).
"""

import io
import json
import math
import struct

import numpy as np


def gravity_to_view(g_optical):
    """Re-express a gravity (down) unit vector from the depth OPTICAL frame
    (x right, y down, z forward) into the cloud/view frame the viewer renders in
    (x right, y up, z toward viewer). The unprojector negates Y and Z to build
    the cloud, so gravity transforms the same way. Returns a normalized tuple,
    or None if degenerate."""
    gx, gy, gz = g_optical
    vx, vy, vz = gx, -gy, -gz
    n = math.sqrt(vx * vx + vy * vy + vz * vz)
    if n < 1e-9:
        return None
    return (vx / n, vy / n, vz / n)


def default_intrinsics(w, h, hfov_deg=75.0):
    """Rough pinhole intrinsics from horizontal FOV (Azure Kinect NFOV ~ 75 deg).

    Good enough to eyeball a live cloud; pass a real --calib for metric accuracy.
    """
    fx = (w / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    return fx, fx, w / 2.0, h / 2.0


def load_intrinsics(calib_path, w, h):
    """Load (fx, fy, cx, cy, dist8) from a JSON file, or fall back to a rough
    pinhole estimate for (w, h)."""
    if calib_path:
        with open(calib_path, "r", encoding="utf-8") as f:
            c = json.load(f)
        return (c["fx"], c["fy"], c["cx"], c["cy"],
                tuple(c.get("dist", (0.0,) * 8)))
    fx, fy, cx, cy = default_intrinsics(w, h)
    return fx, fy, cx, cy, (0.0,) * 8


def compute_ray_table(w, h, fx, fy, cx, cy, dist, iters=8):
    """Per-pixel viewing rays (X/Z, Y/Z) for a full-res grid, applying the
    Brown-Conrady distortion model via iterative undistortion. Without this, the
    Kinect's wide-FOV lens distortion bows flat surfaces into cones. With dist
    all-zero it reduces exactly to the pinhole (u-cx)/fx."""
    k1, k2, p1, p2, k3, k4, k5, k6 = (list(dist) + [0.0] * 8)[:8]
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float64),
                         np.arange(h, dtype=np.float64))
    xd = (uu - cx) / fx          # distorted (observed) normalized coords
    yd = (vv - cy) / fy
    x, y = xd.copy(), yd.copy()
    for _ in range(iters):       # invert the distortion to recover true rays
        r2 = x * x + y * y
        radial = (1 + r2 * (k1 + r2 * (k2 + r2 * k3))) / \
                 (1 + r2 * (k4 + r2 * (k5 + r2 * k6)))
        dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        x = (xd - dx) / radial
        y = (yd - dy) / radial
    return x.astype(np.float32), y.astype(np.float32)


def _project_color_uv(xo, yo, zo, calib):
    """Project depth-frame optical points into the COLOUR image -> normalised UVs
    (count x 2 float32 in [0,1], top-left origin), for the textured mesh.
    Applies the DEPTH->COLOR extrinsic then the colour intrinsics +
    Brown-Conrady (rational) forward distortion, the inverse of the ray table's
    undistortion."""
    fx, fy, cx, cy = calib["fx"], calib["fy"], calib["cx"], calib["cy"]
    k1, k2, p1, p2, k3, k4, k5, k6 = calib["dist"]
    R = np.asarray(calib["R"], dtype=np.float64).reshape(3, 3)
    t = np.asarray(calib["t"], dtype=np.float64)
    W = float(calib["width"]) or 1.0
    H = float(calib["height"]) or 1.0
    P = np.column_stack((xo, yo, zo)).astype(np.float64) @ R.T + t
    z = np.where(P[:, 2] != 0.0, P[:, 2], 1e-9)
    x = P[:, 0] / z
    y = P[:, 1] / z
    r2 = x * x + y * y
    radial = ((1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3)
              / (1 + k4 * r2 + k5 * r2 ** 2 + k6 * r2 ** 3))
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    u = (fx * xd + cx) / W
    v = (fy * yd + cy) / H
    return np.clip(np.column_stack((u, v)), 0.0, 1.0).astype(np.float32)


def _coarsen_depth_grid(depth_u16, w, h, stride, max_points):
    """Slice a (h, w) uint16 depth buffer into a coherent strided view, growing
    the denser axis stride until valid pixel count fits within `max_points`."""
    d = np.frombuffer(depth_u16, dtype=np.uint16).reshape(h, w)
    su = sv = stride
    while True:
        # Strided slice views avoid copying the whole grid twice per frame.
        sub = d[::sv, ::su]
        m = sub != 0
        if not max_points or int(np.count_nonzero(m)) <= max_points:
            return sub, m, su, sv
        # Over budget: coarsen the denser axis so decimation stays roughly
        # isotropic. A 1x1 grid always satisfies any positive max_points.
        if sub.shape[1] >= sub.shape[0]:
            su += 1
        else:
            sv += 1


def unproject(depth_u16, w, h, ray_x, ray_y, stride, node_stride=1,
              color_grid=None, extrinsic=None, max_points=None,
              color_calib=None):
    """Depth grid -> (xyz, rgb, grid) for the valid (non-zero) pixels, using the
    distortion-aware full-res ray table. The grid may be node-downsampled
    (`node_stride`): grid pixel (u,v) maps to ray_table[v*node_stride, u*node_stride].
    `stride` is an additional relay-side downsample.

    `grid` is (grid_w, grid_h, indices): the dimensions of the (strided)
    sub-grid the points were sampled from and, per point, its row-major linear
    index into that sub-grid (uint32, ascending). This preserves connectivity
    so the viewer can re-mesh neighbouring grid pixels into triangles (FLAG_GRID).

    `max_points` caps the output by growing the stride (per axis, denser axis
    first) until the valid count fits, keeping the emitted sub-grid coherent
    and watertight instead of punching periodic holes into the mesh.

    `extrinsic` (R 3x3, t 3) optionally rigid-transforms the points from the
    streamed grid's camera frame into the canonical DEPTH frame (P_depth = R*P+t),
    applied in optical space BEFORE the optical->view flip. None = identity.

    When `color_calib` is provided, returns a 4-tuple (xyz, rgb, grid, uv).
    """
    sub, m, su, sv = _coarsen_depth_grid(depth_u16, w, h, stride, max_points)
    grid_h, grid_w = sub.shape
    if not m.any():
        empty = (np.empty((0, 3), dtype=np.float32),
                 np.empty((0, 3), dtype=np.uint8) if color_grid is not None
                 else None,
                 (grid_w, grid_h, np.empty(0, dtype=np.uint32)))
        if color_calib is not None:
            return empty + (np.empty((0, 2), dtype=np.float32),)
        return empty
    rx = ray_x[::sv * node_stride, ::su * node_stride]
    ry = ray_y[::sv * node_stride, ::su * node_stride]
    z = sub[m].astype(np.float32) / 1000.0          # mm -> m
    xo = rx[m] * z                                   # optical: x right
    yo = ry[m] * z                                   #          y down
    zo = z                                           #          z forward
    if extrinsic is not None:
        R, t = extrinsic
        opt = np.column_stack((xo, yo, zo)) @ R.T + t   # P_depth = R*P + t
        xo, yo, zo = opt[:, 0], opt[:, 1], opt[:, 2]
    # UVs are projected from the DEPTH-frame optical points (post-extrinsic,
    # pre-view-flip) so they share unproject's exact valid mask + point order.
    uv = (_project_color_uv(xo, yo, zo, color_calib)
          if color_calib is not None else None)
    xyz = np.column_stack((xo, -yo, -zo)).astype(np.float32)  # optical->view
    rgb = color_grid[::sv, ::su][m] if color_grid is not None else None
    # Row-major flatten order of `sub[m]` == flatnonzero order.
    grid = (grid_w, grid_h, np.flatnonzero(m).astype(np.uint32))
    if color_calib is not None:
        return xyz, rgb, grid, uv
    return xyz, rgb, grid


def extract_depth_grid(depth_u16, w, h, stride, node_stride=1, max_points=None,
                       color_grid=None):
    """The front half of unproject, without ray*depth expansion, for CPV3
    (where the browser unprojects on the GPU). Applies the same stride and
    max_points coarsening so (grid_w, grid_h, indices) match unproject exactly,
    and returns valid depth values in grid row-major order plus the per-axis
    full-res pixel step (u*step_u, v*step_v).

    Returns (depth_vals uint16, grid_w, grid_h, indices uint32, step_u, step_v, rgb).
    `rgb` is None when `color_grid` is None.
    """
    depth_vals, grid_w, grid_h, m, step_u, step_v, rgb = extract_depth_grid_mask(
        depth_u16, w, h, stride, node_stride=node_stride,
        max_points=max_points, color_grid=color_grid)
    indices = np.flatnonzero(m).astype(np.uint32)
    return (depth_vals, grid_w, grid_h, indices, step_u, step_v, rgb)


def extract_depth_grid_mask(depth_u16, w, h, stride, node_stride=1,
                            max_points=None, color_grid=None,
                            color_bbox=None, raw_rgb=None):
    """Fast CPV3 extraction returning the 2D boolean valid mask directly
    (avoiding `np.flatnonzero` + `zeros` + index scatter before `packbits`),
    with optional zero-scatter RGB paths:

      - `raw_rgb`: raw aligned RGB bytes from CVF1 (already in row-major valid
        pixel order when `su == 1 and sv == 1`, avoiding the 1.1 MB
        `aligned_color_grid` scatter-gather round-trip).
      - `color_bbox`: `(x0, y0, bw, bh, img)` from `jpeg_color_bbox` (crop-
        indexes `img` directly without allocating a full `(h, w, 3)` array).

    Returns (depth_vals uint16, grid_w, grid_h, mask bool[gh,gw], step_u, step_v, rgb).
    `rgb` may be a uint8 ndarray, raw `bytes` (from `raw_rgb`), or None.
    """
    sub, m, su, sv = _coarsen_depth_grid(depth_u16, w, h, stride, max_points)
    grid_h, grid_w = sub.shape
    depth_vals = sub[m]
    if depth_vals.dtype != np.uint16:
        depth_vals = depth_vals.astype(np.uint16)
    n_valid = int(depth_vals.size)

    rgb = None
    if raw_rgb is not None and su == 1 and sv == 1:
        if len(raw_rgb) == n_valid * 3:
            rgb = raw_rgb
    elif color_bbox is not None:
        x0, y0, bw, bh, img = color_bbox
        if su == 1 and sv == 1:
            sub_m = m[y0:y0 + bh, x0:x0 + bw]
            if int(np.count_nonzero(sub_m)) == n_valid:
                rgb = img[sub_m]
            else:
                # Rare edge case: valid depth pixel outside JPEG bbox -> pad
                # with zeros exactly like jpeg_color_grid().
                grid = np.zeros((h, w, 3), dtype=np.uint8)
                grid[y0:y0 + bh, x0:x0 + bw] = img
                rgb = grid[m]
        else:
            grid = np.zeros((h, w, 3), dtype=np.uint8)
            grid[y0:y0 + bh, x0:x0 + bw] = img
            rgb = grid[::sv, ::su][m]
    elif color_grid is not None:
        rgb = color_grid[::sv, ::su][m]

    return (depth_vals, grid_w, grid_h, m,
            su * node_stride, sv * node_stride, rgb)


def aligned_color_grid(color_bytes, depth_u16, w, h):
    """Scatter the foreground RGB payload back onto a full (h, w, 3) color grid.

    The node sent one RGB triple per non-zero depth pixel in row-major order, so
    the same valid mask (from the decoded depth) places each color correctly.
    Returns None if the payload count doesn't match the valid-pixel count.
    """
    d = np.frombuffer(depth_u16, dtype=np.uint16).reshape(h, w)
    valid = d != 0
    colors = np.frombuffer(color_bytes, dtype=np.uint8)
    if colors.size != int(valid.sum()) * 3:
        return None
    grid = np.zeros((h, w, 3), dtype=np.uint8)
    grid[valid] = colors.reshape(-1, 3)
    return grid


# JPEG decoder for FLAG_COLOR_JPEG (import-guarded: cv2 -> Pillow -> one-time
# warning). The node ships colour as a bbox-cropped JPEG; decode it back onto
# the full grid so everything downstream stays unchanged.
_JPEG_DEC = {"fn": None, "tried": False, "warned": False}


def _decode_jpeg_rgb(data):
    """JPEG bytes -> (h, w, 3) uint8 RGB array, or None (no codec/corrupt)."""
    if not _JPEG_DEC["tried"]:
        _JPEG_DEC["tried"] = True
        try:
            import cv2
            _JPEG_DEC["fn"] = ("cv2", cv2)
        except ImportError:
            try:
                from PIL import Image
                _JPEG_DEC["fn"] = ("pil", Image)
            except ImportError:
                _JPEG_DEC["fn"] = None
    fn = _JPEG_DEC["fn"]
    if fn is None:
        if not _JPEG_DEC["warned"]:
            _JPEG_DEC["warned"] = True
            print("[preview] node sends JPEG colour but neither cv2 nor "
                  "Pillow is installed on the relay; points will render "
                  "WHITE. Fix: pip install opencv-python (or Pillow), or "
                  "run nodes with --color-jpeg-quality 0")
        return None
    kind, mod = fn
    try:
        if kind == "cv2":
            img = mod.imdecode(np.frombuffer(data, np.uint8),
                               mod.IMREAD_COLOR)
            return None if img is None else img[..., ::-1]   # BGR -> RGB
        return np.asarray(mod.open(io.BytesIO(data)).convert("RGB"))
    except Exception:
        return None


def jpeg_color_bbox(payload, w, h):
    """Decode FLAG_COLOR_JPEG payload into `(x0, y0, bw, bh, img)` where `img`
    is a `(bh, bw, 3)` uint8 RGB array, without allocating a full `(h, w, 3)`
    zero buffer. Returns None if malformed or undecodable."""
    if len(payload) <= 8:
        return None
    x0, y0, bw, bh = struct.unpack_from("<HHHH", payload)
    if bw == 0 or bh == 0 or x0 + bw > w or y0 + bh > h:
        return None
    img = _decode_jpeg_rgb(payload[8:])
    if img is None or img.shape[0] != bh or img.shape[1] != bw:
        return None
    return (x0, y0, bw, bh, img)


def jpeg_color_grid(payload, w, h):
    """FLAG_COLOR_JPEG payload (u16 x0,y0,bw,bh + JPEG of the bbox crop of the
    aligned colour image) -> a full (h, w, 3) RGB grid, or None."""
    decoded = jpeg_color_bbox(payload, w, h)
    if decoded is None:
        return None
    x0, y0, bw, bh, img = decoded
    grid = np.zeros((h, w, 3), dtype=np.uint8)
    grid[y0:y0 + bh, x0:x0 + bw] = img
    return grid


def _remap_uv_to_crop(uv, crop):
    """Remap full-colour-image UVs [0,1] into a node crop rect (u0,v0,u1,v1):
    uv' = clip((uv - [u0,v0]) / [u1-u0, v1-v0], 0, 1). (0,0,1,1) = identity.
    The GPU-mesh shader does the identical remap from the crop rect in the
    texture block; this is the CPU-mesh (CPV1/CPV2) path."""
    if crop is None:
        return uv
    u0, v0, u1, v1 = crop
    if (u0, v0, u1, v1) == (0.0, 0.0, 1.0, 1.0):
        return uv
    du = (u1 - u0) or 1e-6
    dv = (v1 - v0) or 1e-6
    return np.clip((uv - np.array([u0, v0], dtype=np.float32))
                   / np.array([du, dv], dtype=np.float32), 0.0, 1.0)
