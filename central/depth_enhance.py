"""
PC-side real-data depth enhancer and pluggable AI backend interfaces.

Targets noisy Azure Kinect ToF depth streams (flying pixels, interior ToF
dropout holes, surface quantization/shimmer) so real multi-camera captures
render as cleanly as synthetic K4AS data without requiring PyTorch or ONNX
Runtime. Uses a GIL-releasing C fast-path (`central/_fast_denoise.c`,
`depth_enhance_u16`) cropped to the active foreground bounding box (< 1.5 ms
per 640x576 frame), with a silent vectorized NumPy fallback when no C compiler
is available.

Pluggable backend protocols (`NeuralDepthBackend`, `Avatar3DGSBackend`) let a
Windows GPU PC drop in an ONNX/PyTorch neural denoiser or 10-second turnaround
3DGS avatar fitter without touching `central/preview_server.py`.
"""

import abc
import ctypes
import hashlib
import math
import os
import platform
import shutil
import subprocess
import tempfile
import threading
import time

import numpy as np


_C_ENHANCE = None
_C_TRIED = False
_C_LOCK = threading.Lock()

# Tight curvature-safe bilateral limits so curved limbs and silhouettes do not
# shrink inward or separate across a multi-camera rig.
_BILATERAL_MAX_SIGMA_MM = 14.0
_BILATERAL_MAX_DZ_MM = 22
_BILATERAL_MAX_SHIFT_MM = 8.0


def _load_c_depth_enhance():
    """Best-effort load `depth_enhance_u16` from `central/_fast_denoise.c`.

    Reuses `central/temporal_denoise.py`'s auto-compile cache when available so
    both filters share a single compiled `.so` per source hash. Returns the
    GIL-releasing ctypes function or None (silent NumPy fallback).
    """
    global _C_ENHANCE, _C_TRIED
    if _C_TRIED:
        return _C_ENHANCE
    with _C_LOCK:
        if _C_TRIED:
            return _C_ENHANCE
        _C_TRIED = True
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "_fast_denoise.c")
        if not os.path.isfile(src):
            return None
        try:
            from central import temporal_denoise as _td
            _td._load_c_denoise()
        except Exception:
            pass
        try:
            with open(src, "rb") as f:
                src_hash = hashlib.sha256(f.read()).hexdigest()[:12]
        except OSError:
            return None
        ext = ".dylib" if platform.system() == "Darwin" else ".so"
        tag = "%s-%s-%s" % (platform.system().lower(),
                            platform.machine().lower(), src_hash)
        fname = "_fast_denoise_%s%s" % (tag, ext)
        cache_dirs = [
            os.path.join(os.path.dirname(src), "__pycache__"),
            os.path.join(tempfile.gettempdir(), "crypt_capture_cache"),
        ]
        so_path = None
        for cdir in cache_dirs:
            cand = os.path.join(cdir, fname)
            if os.path.isfile(cand):
                so_path = cand
                break
        if so_path is None:
            cc = shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
            if not cc:
                return None
            for cdir in cache_dirs:
                try:
                    os.makedirs(cdir, exist_ok=True)
                    cand = os.path.join(cdir, fname)
                    tmp = "%s.tmp.%d.%d" % (cand, os.getpid(),
                                            threading.get_ident())
                    cmd = [cc, "-O3", "-shared", "-fPIC", src, "-lm", "-o", tmp]
                    res = subprocess.run(cmd, stdout=subprocess.DEVNULL,
                                         stderr=subprocess.DEVNULL)
                    if res.returncode == 0 and os.path.isfile(tmp):
                        os.replace(tmp, cand)
                        so_path = cand
                        break
                    try:
                        os.remove(tmp)
                    except OSError:
                        pass
                except OSError:
                    continue
        if so_path is None:
            return None
        try:
            lib = ctypes.CDLL(so_path)
            fn = lib.depth_enhance_u16
            fn.argtypes = [
                ctypes.c_void_p,   # raw uint16*
                ctypes.c_int,      # h
                ctypes.c_int,      # w
                ctypes.c_void_p,   # prev uint16* (nullable)
                ctypes.c_void_p,   # prev2 uint16* (nullable)
                ctypes.c_void_p,   # scratch_a uint16*
                ctypes.c_void_p,   # scratch_b uint16*
                ctypes.c_void_p,   # out uint16*
                ctypes.c_int,      # hole_fill_px
                ctypes.c_float,    # smooth_sigma
                ctypes.c_int,      # discontinuity_mm
                ctypes.c_int,      # min_consistent
                ctypes.c_int,      # temporal_jump_mm
            ]
            fn.restype = ctypes.c_int
            _C_ENHANCE = fn
        except (OSError, AttributeError):
            _C_ENHANCE = None
        return _C_ENHANCE


def backend_name():
    """Return 'c' when the GIL-releasing C fast-path is active, else 'numpy'."""
    return "c" if _load_c_depth_enhance() is not None else "numpy"


class NeuralDepthBackend(abc.ABC):
    """Pluggable neural depth enhancement backend (ONNX Runtime / PyTorch).

    Subclasses override `enhance_depth()` to run a learned depth denoiser or
    completion model on a GPU PC. Set `replaces_heuristic = True` if the model
    replaces the built-in outlier/hole-fill/bilateral passes instead of running
    before them.
    """

    name = "custom-neural"
    replaces_heuristic = False

    @abc.abstractmethod
    def enhance_depth(self, sensor_id, depth_u16, rgb_grid=None,
                      timestamp_s=None):
        """Given a `(h, w)` uint16 depth map in millimetres (0 = invalid) and
        optional `(h, w, 3)` uint8 RGB grid, return a `(h, w)` uint16 depth
        map in millimetres."""

    def reset(self, sensor_id=None):
        """Reset any per-sensor temporal state held by the backend."""


class OnnxDepthBackend(NeuralDepthBackend):
    """Ready-to-use ONNX Runtime depth backend (lazy-imports `onnxruntime`).

    Expects a model taking float32 metres `[1, 1, H, W]` (0 = invalid) and
    emitting float32 metres `[1, 1, H, W]`. Prefers CUDA/DirectML/TensorRT
    execution providers when present and falls back cleanly to CPU.
    """

    name = "onnx-depth"

    def __init__(self, model_path, providers=None, replaces_heuristic=False):
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "OnnxDepthBackend requires onnxruntime (pip install "
                "onnxruntime-gpu or onnxruntime-directml)"
            ) from exc
        if providers is None:
            avail = set(ort.get_available_providers())
            preferred = [
                "CUDAExecutionProvider",
                "DmlExecutionProvider",
                "CPUExecutionProvider",
            ]
            providers = [p for p in preferred if p in avail] or None
        self.model_path = model_path
        self.replaces_heuristic = bool(replaces_heuristic)
        self._sess = ort.InferenceSession(model_path, providers=providers)
        self._in_name = self._sess.get_inputs()[0].name
        self._out_name = self._sess.get_outputs()[0].name

    def enhance_depth(self, sensor_id, depth_u16, rgb_grid=None,
                      timestamp_s=None):
        arr = np.asarray(depth_u16, dtype=np.uint16)
        inp = (arr.astype(np.float32) * 0.001)[None, None, :, :]
        out_m = self._sess.run([self._out_name], {self._in_name: inp})[0]
        out_mm = np.clip(np.rint(out_m[0, 0] * 1000.0), 0.0, 65535.0)
        return out_mm.astype(np.uint16)


class Avatar3DGSBackend(abc.ABC):
    """Pluggable 3D Gaussian Splatting human avatar fitter interface.

    Designed for a 10-second turnaround offline/semi-live capture pass on a
    Windows RTX PC (e.g., AnimatableGaussians / GauHuman / HumanGaussian).
    """

    name = "custom-3dgs"

    @abc.abstractmethod
    def fit_avatar(self, frames, calibrations, output_path=None,
                   timeout_s=15.0):
        """Fit a rigged 3DGS avatar from a short multi-view capture burst.

        Args:
            frames: list of `{sensor_id, depth_u16, rgb_u8, skeleton_joints, t}`
            calibrations: dict mapping `str(sensor_id)` -> `sensor_calib` dict
            output_path: optional `.ply`/`.splat` destination path
            timeout_s: wall-clock turnaround budget (default 15 s)

        Returns:
            dict with keys `{"ok", "ply_path", "num_gaussians", "fit_s",
            "backend", "metadata"}`.
        """

    def deform_avatar(self, avatar_handle, skeleton_joints):
        """Optional live skeletal pose-driving hook for a fitted avatar."""
        raise NotImplementedError("deform_avatar not implemented by %s"
                                  % self.name)


class NullAvatar3DGSBackend(Avatar3DGSBackend):
    """Default no-op placeholder when no local GPU 3DGS trainer is attached."""

    name = "none"

    def fit_avatar(self, frames, calibrations, output_path=None,
                   timeout_s=15.0):
        return {
            "ok": False,
            "ply_path": None,
            "num_gaussians": 0,
            "fit_s": 0.0,
            "backend": self.name,
            "metadata": {
                "frames_received": len(frames) if frames is not None else 0,
                "reason": "no 3DGS GPU backend configured (see docs/ai_pipeline.md)",
            },
        }


class _SensorHistory:
    __slots__ = ("shape", "prev", "prev2", "prev_t", "prev2_t",
                 "scratch_a", "scratch_b")

    def __init__(self, shape):
        self.shape = shape
        self.prev = None
        self.prev2 = None
        self.prev_t = 0.0
        self.prev2_t = 0.0
        self.scratch_a = None
        self.scratch_b = None

    def ensure_scratch(self):
        h, w = self.shape
        stride = (w + 9) & ~7
        need = (h + 2) * stride + 16
        if self.scratch_a is None or self.scratch_a.size < need:
            self.scratch_a = np.empty(need, dtype=np.uint16)
            self.scratch_b = np.empty(need, dtype=np.uint16)

    def push(self, frame, now):
        if self.prev is None:
            self.prev = np.ascontiguousarray(frame, dtype=np.uint16).copy()
            self.prev_t = now
        elif self.prev2 is None:
            self.prev2 = self.prev
            self.prev2_t = self.prev_t
            self.prev = np.ascontiguousarray(frame, dtype=np.uint16).copy()
            self.prev_t = now
        else:
            # Recycle prev2 buffer in-place to avoid per-frame 737 KB allocs.
            old_prev2 = self.prev2
            self.prev2 = self.prev
            self.prev2_t = self.prev_t
            self.prev = old_prev2
            np.copyto(self.prev, frame)
            self.prev_t = now


class DepthEnhancer:
    """Fast PC-side depth enhancer for real Azure Kinect streams.

    Pipeline (all cropped to the active foreground bounding box):
      1. Spatial + temporal outlier rejection (removes isolated flying pixels
         and single-frame multipath spikes without lagging coherent motion).
      2. Edge-preserving hole infill (iterative 8-neighbor fill up to
         `hole_fill_px` passes; strictly gated by `discontinuity_mm` so holes
         inside a body fill cleanly while depth discontinuities > 60 mm are
         never bridged and outer silhouettes never dilate).
      3. Tight curvature-safe symmetric-pair 3x3 bilateral smoothing
         (`smooth_sigma` clamped <= 14 mm, |dz| <= 22 mm, shift <= 8 mm) so
         curved limbs and silhouettes do not shift inward across multi-camera
         rigs.

    Uses the GIL-releasing C fast-path (`depth_enhance_u16` in
    `central/_fast_denoise.c`) when available and falls back silently to
    vectorized NumPy otherwise.
    """

    def __init__(self, enabled=True, hole_fill_px=2, smooth_sigma=25.0,
                 discontinuity_mm=60.0, min_consistent_neighbors=2,
                 temporal_jump_mm=120.0, max_gap_s=0.25,
                 neural_backend=None, use_c=True):
        self.enabled = bool(enabled)
        self.hole_fill_px = max(0, min(5, int(hole_fill_px)))
        self.smooth_sigma = max(0.0, min(150.0, float(smooth_sigma)))
        self.discontinuity_mm = max(5.0, float(discontinuity_mm))
        self.min_consistent_neighbors = max(0, min(8, int(min_consistent_neighbors)))
        self.temporal_jump_mm = max(10.0, float(temporal_jump_mm))
        self.max_gap_s = max(0.02, float(max_gap_s))
        self.neural_backend = neural_backend
        self._c_fn = _load_c_depth_enhance() if use_c else None
        self._history = {}
        self._hist_lock = threading.Lock()

        # Precompute 4 symmetric 3x3 pairs for tight curvature-safe bilateral.
        self._bilateral_pairs = (
            ((-1, 0), (1, 0), float(math.exp(-0.5))),
            ((0, -1), (0, 1), float(math.exp(-0.5))),
            ((-1, -1), (1, 1), float(math.exp(-1.0))),
            ((-1, 1), (1, -1), float(math.exp(-1.0))),
        )

    @property
    def backend(self):
        return "c" if self._c_fn is not None else "numpy"

    def configure(self, enabled=None, hole_fill_px=None, smooth_sigma=None,
                  discontinuity_mm=None):
        """Update runtime parameters safely (e.g. from `set_enhance` WS cmd)."""
        if enabled is not None:
            self.enabled = bool(enabled)
        if hole_fill_px is not None:
            self.hole_fill_px = max(0, min(5, int(hole_fill_px)))
        if smooth_sigma is not None:
            self.smooth_sigma = max(0.0, min(150.0, float(smooth_sigma)))
        if discontinuity_mm is not None:
            self.discontinuity_mm = max(5.0, float(discontinuity_mm))

    def config_dict(self):
        return {
            "enabled": bool(self.enabled),
            "hole_fill_px": int(self.hole_fill_px),
            "smooth_sigma": round(float(self.smooth_sigma), 2),
        }

    def reset(self, sensor_id=None):
        with self._hist_lock:
            if sensor_id is None:
                self._history.clear()
            else:
                self._history.pop(sensor_id, None)
        if self.neural_backend is not None:
            self.neural_backend.reset(sensor_id)

    def _reject_spatial_and_temporal_outliers(self, crop, hist, box, now):
        """Zero out isolated flying pixels and uncorroborated single-frame
        temporal multipath spikes inside the cropped bbox."""
        ch, cw = crop.shape
        d = crop.astype(np.int32)
        valid = d != 0
        if not valid.any():
            return crop

        dp = np.pad(d, 1, mode="constant", constant_values=0)
        vp = np.pad(valid, 1, mode="constant", constant_values=False)
        disc = int(self.discontinuity_mm)

        # Count 8-connected neighbors within `discontinuity_mm` of center.
        consistent = np.zeros((ch, cw), dtype=np.uint8)
        diff = np.empty((ch, cw), dtype=np.int32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                nd = dp[1 + dy:1 + dy + ch, 1 + dx:1 + dx + cw]
                nv = vp[1 + dy:1 + dy + ch, 1 + dx:1 + dx + cw]
                np.subtract(nd, d, out=diff)
                np.abs(diff, out=diff)
                consistent += (nv & (diff <= disc))

        out = crop.copy()
        if self.min_consistent_neighbors > 0:
            flying = valid & (consistent < self.min_consistent_neighbors)
            if flying.any():
                out[flying] = 0

        # Temporal spike rejection: if t-1 and t-2 were both valid & mutually
        # consistent, and current jumps > temporal_jump_mm with weak spatial
        # support (<3 consistent neighbors), snap back to prev frame's depth.
        if (hist.prev is not None and hist.prev2 is not None
                and (now - hist.prev_t) <= self.max_gap_s
                and (hist.prev_t - hist.prev2_t) <= self.max_gap_s):
            p1 = hist.prev[box].astype(np.int32)
            p2 = hist.prev2[box].astype(np.int32)
            stable_hist = (p1 != 0) & (p2 != 0) & (np.abs(p1 - p2) <= disc)
            spike = (
                (out != 0)
                & stable_hist
                & (np.abs(out.astype(np.int32) - p1) > int(self.temporal_jump_mm))
                & (consistent < 3)
            )
            if spike.any():
                out[spike] = hist.prev[box][spike]
        return out

    def _fill_holes_edge_preserving(self, crop):
        """Fill small ToF dropout holes without bridging depth discontinuities
        > `self.discontinuity_mm` and without dilating outer silhouettes."""
        if self.hole_fill_px <= 0:
            return crop
        ch, cw = crop.shape
        out = crop.copy()
        disc = int(self.discontinuity_mm)
        sentinel_hi = np.int32(100000)

        for _ in range(self.hole_fill_px):
            valid = out != 0
            holes = ~valid
            if not holes.any() or not valid.any():
                break

            dp = np.pad(out.astype(np.int32), 1, mode="constant", constant_values=0)
            vp = np.pad(valid, 1, mode="constant", constant_values=False)
            # Replace invalid 0s with sentinel_hi once in a padded copy for
            # branchless in-place np.minimum across all 8 neighbors.
            dp_hi = np.where(vp, dp, sentinel_hi)

            n_cnt = np.zeros((ch, cw), dtype=np.uint8)
            n_sum = np.zeros((ch, cw), dtype=np.int32)
            n_min = np.full((ch, cw), sentinel_hi, dtype=np.int32)
            n_max = np.zeros((ch, cw), dtype=np.int32)

            # Collect 8 neighbors for enclosure + discontinuity span checks.
            nv_map = {}
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    ys = slice(1 + dy, 1 + dy + ch)
                    xs = slice(1 + dx, 1 + dx + cw)
                    nd = dp[ys, xs]
                    nv = vp[ys, xs]
                    nv_map[(dy, dx)] = nv
                    n_cnt += nv
                    n_sum += nd
                    np.minimum(n_min, dp_hi[ys, xs], out=n_min)
                    np.maximum(n_max, nd, out=n_max)

            # Enclosure gate prevents outward silhouette dilation while
            # allowing 1x1, 2x2, and 3x3 interior dropout holes to close.
            has_opp = (
                (nv_map[(-1, 0)] & nv_map[(1, 0)])
                | (nv_map[(0, -1)] & nv_map[(0, 1)])
                | (nv_map[(-1, -1)] & nv_map[(1, 1)])
                | (nv_map[(-1, 1)] & nv_map[(1, -1)])
            )
            enclosed = (has_opp & (n_cnt >= 3)) | (n_cnt >= 4)
            continuous = (n_max - n_min) <= disc
            fill_mask = holes & enclosed & continuous
            if not fill_mask.any():
                break

            filled = np.rint(n_sum[fill_mask] / n_cnt[fill_mask].astype(np.float64))
            out[fill_mask] = np.clip(filled, 1, 65535).astype(np.uint16)
        return out

    def _bilateral_smooth(self, crop):
        """Tight curvature-safe symmetric-pair 3x3 bilateral smooth over valid
        pixels only (matches C `depth_enhance_u16` Stage 3)."""
        if self.smooth_sigma <= 0.0:
            return crop
        valid = crop != 0
        if not valid.any():
            return crop
        ch, cw = crop.shape
        d = crop.astype(np.float32)
        dp = np.pad(d, 1, mode="constant", constant_values=0.0)
        vp = np.pad(valid, 1, mode="constant", constant_values=False)

        eff_sigma = min(float(self.smooth_sigma), _BILATERAL_MAX_SIGMA_MM)
        max_dz = float(min(int(self.discontinuity_mm), _BILATERAL_MAX_DZ_MM))
        max_shift = min(_BILATERAL_MAX_SHIFT_MM, 0.6 * eff_sigma)
        inv2sd2 = np.float32(1.0 / (2.0 * eff_sigma * eff_sigma))

        wsum = np.ones((ch, cw), dtype=np.float32)
        dsum = d.copy()
        d1 = np.empty((ch, cw), dtype=np.float32)
        d2 = np.empty((ch, cw), dtype=np.float32)
        wt = np.empty((ch, cw), dtype=np.float32)

        for (dy1, dx1), (dy2, dx2), sw in self._bilateral_pairs:
            nd1 = dp[1 + dy1:1 + dy1 + ch, 1 + dx1:1 + dx1 + cw]
            nv1 = vp[1 + dy1:1 + dy1 + ch, 1 + dx1:1 + dx1 + cw]
            nd2 = dp[1 + dy2:1 + dy2 + ch, 1 + dx2:1 + dx2 + cw]
            nv2 = vp[1 + dy2:1 + dy2 + ch, 1 + dx2:1 + dx2 + cw]
            np.subtract(nd1, d, out=d1)
            np.abs(d1, out=d1)
            np.subtract(nd2, d, out=d2)
            np.abs(d2, out=d2)
            np.maximum(d1, d2, out=wt)
            ok = valid & nv1 & nv2 & (wt <= max_dz)
            np.multiply(wt, wt, out=wt)
            np.multiply(wt, -inv2sd2, out=wt)
            np.exp(wt, out=wt)
            np.multiply(wt, np.float32(sw), out=wt)
            wt *= ok
            wsum += np.float32(2.0) * wt
            dsum += wt * (nd1 + nd2)

        smoothed = np.divide(dsum, wsum, out=np.zeros((ch, cw), dtype=np.float32),
                             where=valid)
        np.clip(smoothed, d - np.float32(max_shift), d + np.float32(max_shift),
                out=smoothed)
        out = np.zeros((ch, cw), dtype=np.uint16)
        out[valid] = np.clip(np.rint(smoothed[valid]), 1.0, 65535.0).astype(np.uint16)
        return out

    def enhance(self, sensor_id, depth_u16, w=None, h=None, now=None,
                rgb_grid=None, out=None):
        """Enhance a `(h, w)` uint16 depth frame (or flat buffer with `w, h`).

        Returns a `(h, w)` uint16 ndarray. When `self.enabled` is False,
        returns a uint16 copy untouched. When `out` is provided as a contiguous
        `(h, w)` uint16 array, writes into it in-place.
        """
        if isinstance(depth_u16, np.ndarray) and depth_u16.ndim == 2:
            raw = np.ascontiguousarray(depth_u16, dtype=np.uint16)
            h, w = raw.shape
        else:
            if w is None or h is None:
                raise ValueError("w and h required for flat depth buffers")
            raw = np.ascontiguousarray(
                np.frombuffer(depth_u16, dtype=np.uint16).reshape(h, w))

        if (out is None or out.shape != (h, w) or out.dtype != np.uint16
                or not out.flags.c_contiguous):
            out_arr = np.empty((h, w), dtype=np.uint16)
        else:
            out_arr = out

        if not self.enabled:
            np.copyto(out_arr, raw)
            return out_arr

        if now is None:
            now = time.monotonic()

        work = raw
        if self.neural_backend is not None:
            work = np.ascontiguousarray(
                self.neural_backend.enhance_depth(
                    sensor_id, raw, rgb_grid=rgb_grid, timestamp_s=now),
                dtype=np.uint16,
            )
            if getattr(self.neural_backend, "replaces_heuristic", False):
                np.copyto(out_arr, work)
                return out_arr

        with self._hist_lock:
            hist = self._history.get(sensor_id)
            if hist is None or hist.shape != (h, w):
                hist = _SensorHistory((h, w))
                self._history[sensor_id] = hist

        if self._c_fn is not None:
            hist.ensure_scratch()
            use_temp = (
                hist.prev is not None and hist.prev2 is not None
                and (now - hist.prev_t) <= self.max_gap_s
                and (hist.prev_t - hist.prev2_t) <= self.max_gap_s
            )
            p1_ptr = hist.prev.ctypes.data if use_temp else 0
            p2_ptr = hist.prev2.ctypes.data if use_temp else 0
            self._c_fn(
                work.ctypes.data,
                int(h),
                int(w),
                p1_ptr,
                p2_ptr,
                hist.scratch_a.ctypes.data,
                hist.scratch_b.ctypes.data,
                out_arr.ctypes.data,
                int(self.hole_fill_px),
                float(self.smooth_sigma),
                int(self.discontinuity_mm),
                int(self.min_consistent_neighbors),
                int(self.temporal_jump_mm),
            )
            hist.push(raw, now)
            return out_arr

        valid_full = work != 0
        rows = np.flatnonzero(valid_full.any(axis=1))
        if rows.size == 0:
            hist.push(work, now)
            out_arr.fill(0)
            return out_arr
        cols = np.flatnonzero(valid_full.any(axis=0))

        pad = max(self.hole_fill_px, 1)
        r0 = max(0, int(rows[0]) - pad)
        r1 = min(h, int(rows[-1]) + 1 + pad)
        c0 = max(0, int(cols[0]) - pad)
        c1 = min(w, int(cols[-1]) + 1 + pad)
        box = (slice(r0, r1), slice(c0, c1))

        crop = work[box]
        crop = self._reject_spatial_and_temporal_outliers(crop, hist, box, now)
        crop = self._fill_holes_edge_preserving(crop)
        crop = self._bilateral_smooth(crop)

        out_arr.fill(0)
        out_arr[box] = crop
        hist.push(raw, now)
        return out_arr
