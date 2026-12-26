"""
Background-plate subtraction for a static rig.

The camera is fixed, so we can snapshot the empty scene once and then keep only
pixels that are *closer than the background* — removing floor/walls at any
distance (unlike a blunt depth-range clip) and leaving just whoever walks in.

Capture averages several frames per pixel to beat the ToF depth wobble; a margin
(mm) absorbs the residual per-frame noise so the static background doesn't
flicker back in. NumPy only (runs on the node, which already needs NumPy).
"""

import numpy as np

from protocol import rvl

try:
    from numba import njit as _njit
except ImportError:
    _njit = None

if _njit is not None:
    @_njit(nogil=True, cache=True)
    def _fused_mask_numba(depth, plate_thresh, has_pt, min_neighbors, erode_px):
        h = depth.shape[0]
        w = depth.shape[1]
        out = np.zeros((h, w), dtype=np.uint16)
        m1 = np.zeros((h, w), dtype=np.uint8)
        x0 = w
        y0 = h
        x1 = -1
        y1 = -1
        if has_pt:
            for y in range(h):
                for x in range(w):
                    d = depth[y, x]
                    if d == 0:
                        continue
                    pt = plate_thresh[y, x]
                    if pt != 0 and d >= pt:
                        continue
                    m1[y, x] = 1
                    if x < x0:
                        x0 = x
                    if x > x1:
                        x1 = x
                    if y < y0:
                        y0 = y
                    if y > y1:
                        y1 = y
        else:
            for y in range(h):
                for x in range(w):
                    if depth[y, x] == 0:
                        continue
                    m1[y, x] = 1
                    if x < x0:
                        x0 = x
                    if x > x1:
                        x1 = x
                    if y < y0:
                        y0 = y
                    if y > y1:
                        y1 = y
        if x1 < x0:
            return out, 0, 0, 0, 0, 0

        cur = m1
        if min_neighbors > 0 or erode_px > 0:
            nxt = np.zeros((h, w), dtype=np.uint8)
        else:
            nxt = np.empty((1, 1), dtype=np.uint8)

        if min_neighbors > 0:
            for y in range(y0, y1 + 1):
                y_lo = -1 if y > 0 else 0
                y_hi = 1 if y + 1 < h else 0
                for x in range(x0, x1 + 1):
                    if cur[y, x] == 0:
                        nxt[y, x] = 0
                        continue
                    x_lo = -1 if x > 0 else 0
                    x_hi = 1 if x + 1 < w else 0
                    c = 0
                    for dy in range(y_lo, y_hi + 1):
                        for dx in range(x_lo, x_hi + 1):
                            c += cur[y + dy, x + dx]
                    nxt[y, x] = 1 if (c - 1) >= min_neighbors else 0
            cur, nxt = nxt, cur

        for _ep in range(erode_px):
            for y in range(y0, y1 + 1):
                for x in range(x0, x1 + 1):
                    nxt[y, x] = 0
            ys = y0 if y0 > 1 else 1
            ye = y1 if y1 < h - 2 else h - 2
            xs = x0 if x0 > 1 else 1
            xe = x1 if x1 < w - 2 else w - 2
            for y in range(ys, ye + 1):
                for x in range(xs, xe + 1):
                    if cur[y, x] == 0:
                        continue
                    if (cur[y - 1, x - 1] & cur[y - 1, x] & cur[y - 1, x + 1]
                            & cur[y, x - 1] & cur[y, x + 1]
                            & cur[y + 1, x - 1] & cur[y + 1, x] & cur[y + 1, x + 1]):
                        nxt[y, x] = 1
            cur, nxt = nxt, cur
            if x0 < 1:
                x0 = 1
            if y0 < 1:
                y0 = 1
            if x1 > w - 2:
                x1 = w - 2
            if y1 > h - 2:
                y1 = h - 2
            if x1 < x0 or y1 < y0:
                break

        ox0 = w
        oy0 = h
        ox1 = -1
        oy1 = -1
        pts = 0
        if x1 >= x0 and y1 >= y0:
            for y in range(y0, y1 + 1):
                for x in range(x0, x1 + 1):
                    if cur[y, x] != 0:
                        out[y, x] = depth[y, x]
                        pts += 1
                        if x < ox0:
                            ox0 = x
                        if x > ox1:
                            ox1 = x
                        if y < oy0:
                            oy0 = y
                        if y > oy1:
                            oy1 = y
        if pts == 0:
            return out, 0, 0, 0, 0, 0
        return out, pts, ox0, oy0, ox1 - ox0 + 1, oy1 - oy0 + 1

    _DUMMY_PT = np.zeros((1, 1), dtype=np.uint16)


class BackgroundSubtractor:
    def __init__(self, margin_mm=50):
        self.margin = margin_mm
        self.plate = None          # (H,W) float32 background depth; 0 = unknown
        self._sum = None
        self._cnt = None
        self._remaining = 0
        self._thresh_cache_key = None
        self._thresh_cache = None

    @property
    def capturing(self):
        return self._remaining > 0

    @property
    def active(self):
        return self.plate is not None

    def start_capture(self, frames):
        """Begin averaging `frames` frames into a new background plate. Disables
        subtraction until the capture completes."""
        self._sum = None
        self._cnt = None
        self._remaining = int(frames)
        self.plate = None
        self._thresh_cache_key = None
        self._thresh_cache = None

    def clear(self):
        self.plate = None
        self._sum = None
        self._cnt = None
        self._remaining = 0
        self._thresh_cache_key = None
        self._thresh_cache = None

    def threshold_u16(self):
        """Cached uint16 foreground threshold array for the current plate and
        margin (recomputed only when plate or margin changes), or None if no
        plate is active."""
        plate = self.plate
        if plate is None:
            return None
        key = (id(plate), float(self.margin))
        if self._thresh_cache_key != key or self._thresh_cache is None:
            self._thresh_cache = plate_threshold_u16(plate, self.margin)
            self._thresh_cache_key = key
        return self._thresh_cache

    def feed(self, depth):
        """Accumulate one frame during capture. Returns True when the plate is
        finalized on this frame."""
        if self._sum is None:
            self._sum = np.zeros(depth.shape, np.float64)
            self._cnt = np.zeros(depth.shape, np.int64)
        valid = depth > 0
        self._sum[valid] += depth[valid]
        self._cnt[valid] += 1
        self._remaining -= 1
        if self._remaining <= 0:
            self.plate = np.where(self._cnt > 0,
                                  self._sum / np.maximum(self._cnt, 1),
                                  0.0).astype(np.float32)
            self._sum = None
            self._cnt = None
            return True
        return False

    def foreground(self, depth):
        """Boolean (H,W) mask: True = keep (closer than background, or background
        unknown). None if no plate yet."""
        return foreground_mask(self.plate, depth, self.margin)

    # --- persistence (2026-07-10) ------------------------------------------
    # The plate used to live only in process memory, so every node service
    # restart (WiFi stall killing the socket -> systemd relaunch) silently
    # dropped subtraction and the stream went back to full frames — "the
    # background capture worked and then stopped working". The rig is static,
    # so persist the plate to disk and reload it on start (shape-checked; a
    # camera-mode change makes it wrong-shaped and it's discarded).

    def save(self, path):
        """Write the current plate to `path` (.npz). No-op without a plate."""
        if self.plate is None:
            return False
        np.savez_compressed(path, plate=self.plate)
        return True

    def load(self, path, expect_shape=None):
        """Adopt a previously-saved plate. Returns True on success; a missing/
        corrupt file or a shape mismatch (camera mode changed since the save)
        leaves the subtractor untouched."""
        try:
            with np.load(path) as data:
                plate = data["plate"]
        except Exception:
            return False
        if expect_shape is not None and tuple(plate.shape) != tuple(expect_shape):
            return False
        self.plate = plate.astype(np.float32)
        self._sum = None
        self._cnt = None
        self._remaining = 0
        return True


def plate_threshold_u16(plate, margin):
    """Convert a float32 background plate + margin (mm) into a uint16
    per-pixel threshold array `T` such that for any uint16 depth `d > 0`:
        (T == 0) | (d < T)  <==>  (plate == 0) | (float32(d) < plate - margin)

    Exact integer semantics:
      - plate == 0 or (plate - margin) > 65535 -> T = 0 (keep any valid depth)
      - plate > 0 and (plate - margin) <= 0    -> T = 1 (no valid d >= 1 < 1)
      - otherwise                              -> T = ceil(plate - margin)
    """
    if plate is None:
        return None
    diff = plate.astype(np.float32, copy=False) - np.float32(margin)
    unknown = (plate == 0) | (diff > 65535.0)
    t = np.ceil(np.clip(diff, 1.0, 65535.0)).astype(np.uint16)
    t[unknown] = 0
    return np.ascontiguousarray(t)


def foreground_mask(plate, depth, margin):
    """Foreground mask against a *snapshotted* plate (see foreground()). Module-
    level so worker threads can pass a plate captured once per frame — a live
    `self.plate` could be clear()ed between accesses mid-computation."""
    if plate is None:
        return None
    return (plate == 0) | (depth.astype(np.float32) < plate - margin)


def fused_mask_depth(depth, plate_thresh=None, min_neighbors=2, erode_px=0):
    """Apply foreground threshold + speckle denoise + silhouette erosion to a
    2-D uint16 depth image, returning `(masked_u16, pts, bbox)` where `bbox` is
    `(x0, y0, bw, bh)` (all zeros if `pts == 0`).

    Uses the GIL-releasing C fast-path (`protocol._fast_rvl.c:fused_mask_c`)
    when available, falling back to bit-identical NumPy ops otherwise.
    """
    d = np.ascontiguousarray(depth, dtype=np.uint16)
    h, w = int(d.shape[0]), int(d.shape[1])
    lib = rvl.get_fast_lib()
    if lib is not None:
        pt = None
        pt_ptr = 0
        if plate_thresh is not None:
            pt = np.ascontiguousarray(plate_thresh, dtype=np.uint16)
            pt_ptr = pt.ctypes.data
        out = np.empty((h, w), dtype=np.uint16)
        bbox = np.zeros(4, dtype=np.int32)
        pts = int(lib.fused_mask_c(
            d.ctypes.data, pt_ptr, w, h,
            int(min_neighbors), int(erode_px),
            out.ctypes.data, bbox.ctypes.data))
        if pts >= 0:
            return out, pts, (int(bbox[0]), int(bbox[1]),
                              int(bbox[2]), int(bbox[3]))

    if _njit is not None:
        if plate_thresh is not None:
            pt = np.ascontiguousarray(plate_thresh, dtype=np.uint16)
            out, pts, bx, by, bw, bh = _fused_mask_numba(
                d, pt, True, int(min_neighbors), int(erode_px))
        else:
            out, pts, bx, by, bw, bh = _fused_mask_numba(
                d, _DUMMY_PT, False, int(min_neighbors), int(erode_px))
        return out, int(pts), (int(bx), int(by), int(bw), int(bh))

    keep = d > 0
    if plate_thresh is not None:
        keep &= (plate_thresh == 0) | (d < plate_thresh)
    keep = denoise_mask(keep, min_neighbors)
    if erode_px > 0:
        keep = erode_mask(keep, erode_px)
    masked = np.where(keep, d, 0).astype(np.uint16)
    pts = int(keep.sum())
    if pts == 0:
        return masked, 0, (0, 0, 0, 0)
    rows = np.flatnonzero(keep.any(axis=1))
    cols = np.flatnonzero(keep.any(axis=0))
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    return masked, pts, (x0, y0, x1 - x0, y1 - y0)


def erode_mask(mask, px=1):
    """Erode a boolean foreground mask by `px` pixels: a kept pixel survives
    only if all 8 neighbours are also kept (image-border pixels never survive).

    This cuts the subject's silhouette RIM — at every depth edge the ToF sensor
    returns 1-2 px of MIXED pixels whose depth lands between the subject and
    the wall behind (so they pass plate subtraction) and whose colour comes
    from the wall (the depth↔colour warp samples the background at occlusion
    boundaries) — the "white wall fringe" outlining the subject. Runs only
    while subtraction is active (see _process_frame); cost is a handful of
    boolean AND views per iteration, cheaper than denoise_mask, and it SHRINKS
    the point count/wire. `px <= 0` is a no-op."""
    for _ in range(int(px)):
        m = mask
        out = np.zeros(m.shape, np.bool_)
        out[1:-1, 1:-1] = (
            m[1:-1, 1:-1]
            & m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
            & m[:-2, :-2] & m[:-2, 2:] & m[2:, :-2] & m[2:, 2:])
        mask = out
    return mask


def denoise_mask(mask, min_neighbors=2):
    """Remove isolated speckles from a boolean foreground mask: drop any kept
    pixel with fewer than `min_neighbors` kept 8-neighbours. The subject is a
    dense blob (interior pixels have 8) so it's untouched; lone ToF-noise pixels
    (0–1 neighbours) disappear. `min_neighbors <= 0` is a no-op."""
    if min_neighbors <= 0:
        return mask
    m = mask.astype(np.uint8)
    c = np.zeros(mask.shape, np.uint8)
    c[1:, :] += m[:-1, :]; c[:-1, :] += m[1:, :]
    c[:, 1:] += m[:, :-1]; c[:, :-1] += m[:, 1:]
    c[1:, 1:] += m[:-1, :-1]; c[:-1, :-1] += m[1:, 1:]
    c[1:, :-1] += m[:-1, 1:]; c[:-1, 1:] += m[1:, :-1]
    return mask & (c >= min_neighbors)
