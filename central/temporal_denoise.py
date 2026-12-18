"""
EXPERIMENTAL — per-pixel temporal One-Euro filter over the raw depth grid.

Kills the Kinect's per-pixel ToF depth jitter (the "every point is vibrating"
look in the viewer, worst in VR where the eye is much closer to the surface)
by low-pass filtering each pixel's depth ACROSS FRAMES before unprojection.
The same One-Euro filter already smooths skeleton joints (node/pose.py's
`OneEuro`) — vectorized here over the whole depth array instead of one
scalar, and applied to depth instead of pixel-space joints.

Why this is correct and not a smear: a depth pixel (u, v) is the same
physical camera ray every frame (fixed optics), so filtering PER PIXEL,
BEFORE any relay/node stride subsampling and before the point list is
flattened, is filtering the same signal over time — unlike filtering the
flat XYZ point list, where index i is a DIFFERENT physical point every frame
as the valid-pixel set shifts (that would smear unrelated points together).

Why One-Euro and not a plain EMA: it is adaptive — heavy smoothing while a
pixel's depth is nearly static (kills idle ToF shake) and light smoothing
the moment it's changing fast (a real-motion edge stays sharp, no added
lag/smear). A fixed-alpha EMA can't have both.

Critical invariant this file MUST preserve: the OUTPUT's zero/non-zero mask
is BYTE-IDENTICAL to the INPUT's. `central/preview_server.py`'s
`aligned_color_grid` pairs the node's foreground RGB payload with depth
pixels via `valid = depth != 0` — if filtering changed which pixels are
zero, colour would silently misalign (or drop) every frame. Filtered pixels
never round to exactly 0 in practice (Kinect's minimum range is far above
1mm), but the implementation still forces invalid-in -> invalid-out
EXPLICITLY (`np.where(valid, ...)` on the raw input mask) rather than
relying on that, and every test in tests/test_temporal_denoise.py checks
the mask directly.

Status: ON BY DEFAULT (per-pixel over time is a couple of vectorized passes,
negligible fps cost, and only helps). `preview_server.py` runs it
automatically; `--no-temporal-denoise` turns it off (`--temporal-denoise` is
now a no-op kept for compat). Relay-only (central/preview_server.py) — no node
or protocol change, so it can be toggled by restarting the relay on the laptop
while the Jetson nodes keep running untouched. Defaults are a first estimate
(no real noisy-Kinect data was available to tune against here) — expect to
retune --denoise-min-cutoff/--denoise-beta by eye once running on hardware.
"""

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


_C_LIB = None
_C_TRIED = False
_C_LOCK = threading.Lock()


def _load_c_denoise():
    """Best-effort auto-compile and load central/_fast_denoise.c via ctypes.

    Returns the ctypes function (which releases the Python GIL) or None if no C
    compiler is available, falling back silently to the NumPy implementation.
    """
    global _C_LIB, _C_TRIED
    if _C_TRIED:
        return _C_LIB
    with _C_LOCK:
        if _C_TRIED:
            return _C_LIB
        _C_TRIED = True
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "_fast_denoise.c")
        if not os.path.isfile(src):
            return None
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
            fn = lib.temporal_denoise_step_u16
            fn.argtypes = [
                ctypes.c_void_p,   # raw uint16*
                ctypes.c_int,      # n
                ctypes.c_void_p,   # x_hat float32*
                ctypes.c_void_p,   # dx_hat float32*
                ctypes.c_void_p,   # valid_prev uint8*
                ctypes.c_void_p,   # last_valid_t float64*
                ctypes.c_void_p,   # out uint16*
                ctypes.c_double,   # now
                ctypes.c_double,   # dt
                ctypes.c_double,   # min_cutoff
                ctypes.c_double,   # beta
                ctypes.c_double,   # d_cutoff
                ctypes.c_double,   # max_gap_s
            ]
            fn.restype = None
            _C_LIB = fn
        except OSError:
            _C_LIB = None
        return _C_LIB


def backend_name():
    """Return 'c' when the GIL-releasing C fast-path is active, else 'numpy'."""
    return "c" if _load_c_denoise() is not None else "numpy"


class _SensorState:
    __slots__ = ("shape", "x_hat", "dx_hat", "valid_prev", "last_valid_t",
                 "t_prev", "scratch_f32")

    def __init__(self, h, w, x0, now):
        self.shape = (h, w)
        self.x_hat = np.ascontiguousarray(x0, dtype=np.float32)
        self.dx_hat = np.zeros((h, w), dtype=np.float32)
        self.valid_prev = np.ascontiguousarray(x0 != 0, dtype=np.uint8)
        # last_valid_t seeded to `now` everywhere (harmless for never-valid
        # pixels: last_valid_t is only ever consulted where the CURRENT frame
        # is valid, via the gap_expired computation below).
        self.last_valid_t = np.full((h, w), now, dtype=np.float64)
        self.t_prev = now
        self.scratch_f32 = None


class TemporalDepthFilter:
    """Per-sensor, per-pixel One-Euro low-pass over raw depth (millimetres).

    min_cutoff: baseline smoothing strength when a pixel is static (Hz) --
      LOWER = more smoothing at rest. beta: how fast smoothing backs off as
      a pixel's depth starts changing (per mm/s) -- HIGHER = trusts motion
      sooner (less lag, but less denoising on borderline-slow motion).
    d_cutoff: smoothing of the internal velocity estimate itself (Hz);
      the standard One-Euro default, rarely needs tuning.
    max_gap_s: a pixel invalid for longer than this is treated as a FRESH
      target on its next valid frame (direct seed, no blend with the stale
      pre-gap value) instead of continuing the old filter state -- a subject
      that steps out of a pixel and back in later shouldn't have its new
      position dragged toward where it used to be.
    """

    def __init__(self, min_cutoff=1.0, beta=0.01, d_cutoff=1.0, max_gap_s=0.25,
                 use_c=True):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.max_gap_s = float(max_gap_s)
        self._c_fn = _load_c_denoise() if use_c else None
        self._state = {}  # sensor_id -> _SensorState

    @property
    def backend(self):
        return "c" if self._c_fn is not None else "numpy"

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self, sensor_id=None):
        """Drop filter memory (a sensor's, or all). Call when a sensor's
        camera mode changes (handled automatically via shape mismatch below)
        or on any other event that makes stale state actively wrong."""
        if sensor_id is None:
            self._state.clear()
        else:
            self._state.pop(sensor_id, None)

    def filter(self, sensor_id, depth_u16, w, h, now=None, out=None):
        """depth_u16: bytes-like (buffer-protocol) row-major uint16 mm, length
        w*h -- exactly what `rvl.decompress()` returns. Returns a numpy uint16
        array of shape (h, w) (buffer-compatible with every existing
        `np.frombuffer(depth, ...)` call site downstream).

        When `out` is provided as a contiguous `(h, w)` uint16 array, writes
        into it in-place to avoid per-frame 737 KB allocations."""
        if now is None:
            now = time.monotonic()
        raw = np.frombuffer(depth_u16, dtype=np.uint16).reshape(h, w)

        if out is None or out.shape != (h, w) or out.dtype != np.uint16 or not out.flags.c_contiguous:
            out_arr = np.empty((h, w), dtype=np.uint16)
        else:
            out_arr = out

        state = self._state.get(sensor_id)
        if state is None or state.shape != (h, w):
            # First sighting of this sensor, or its frame shape changed (camera
            # mode / stride switch): nothing to filter against yet -- pass the
            # raw frame through and seed memory from it.
            state = _SensorState(h, w, raw.astype(np.float32), now)
            self._state[sensor_id] = state
            np.copyto(out_arr, raw)
            return out_arr

        dt = max(now - state.t_prev, 1e-4)
        state.t_prev = now

        if self._c_fn is not None:
            raw_c = np.ascontiguousarray(raw, dtype=np.uint16)
            self._c_fn(
                raw_c.ctypes.data,
                int(w * h),
                state.x_hat.ctypes.data,
                state.dx_hat.ctypes.data,
                state.valid_prev.ctypes.data,
                state.last_valid_t.ctypes.data,
                out_arr.ctypes.data,
                float(now),
                float(dt),
                self.min_cutoff,
                self.beta,
                self.d_cutoff,
                self.max_gap_s,
            )
            return out_arr

        return self._filter_numpy(state, raw, w, h, now, dt, out_arr)

    def _filter_numpy(self, state, raw, w, h, now, dt, out_arr):
        # Fallback NumPy path: cropped to the valid-pixel bounding box with
        # in-place arithmetic and preallocated scratch buffers.
        valid_full = raw != 0
        rows = np.flatnonzero(valid_full.any(axis=1))
        if rows.size == 0:                     # empty frame: nothing to filter
            state.valid_prev.fill(0)
            out_arr.fill(0)
            return out_arr
        cols = np.flatnonzero(valid_full.any(axis=0))
        r0, r1 = int(rows[0]), int(rows[-1]) + 1
        c0, c1 = int(cols[0]), int(cols[-1]) + 1
        box = (slice(r0, r1), slice(c0, c1))
        bh, bw = r1 - r0, c1 - c0

        # Ensure reusable float32 scratch buffers sized to the full grid.
        if state.scratch_f32 is None or state.scratch_f32[0].shape != (h, w):
            state.scratch_f32 = (
                np.empty((h, w), dtype=np.float32),
                np.empty((h, w), dtype=np.float32),
                np.empty((h, w), dtype=np.float32),
            )
        x = state.scratch_f32[0][:bh, :bw]
        dx_buf = state.scratch_f32[1][:bh, :bw]
        a_buf = state.scratch_f32[2][:bh, :bw]
        np.copyto(x, raw[box], casting="unsafe")

        valid = valid_full[box]
        x_hat_prev = state.x_hat[box]          # views -- writes go through below
        dx_hat_prev = state.dx_hat[box]
        last_valid_t = state.last_valid_t[box]

        gap_expired = (now - last_valid_t) > self.max_gap_s
        continue_mask = valid & (state.valid_prev[box] != 0) & ~gap_expired
        seed_mask = valid & ~continue_mask  # valid now, but not continuing

        # One-Euro update in-place over scratch slices.
        inv_dt = np.float32(1.0 / dt)
        a_d = np.float32(self._alpha(self.d_cutoff, dt))
        np.subtract(x, x_hat_prev, out=dx_buf)
        dx_buf *= inv_dt
        dx_buf *= a_d
        np.multiply(dx_hat_prev, np.float32(1.0 - float(a_d)), out=a_buf)
        dx_buf += a_buf                        # dx_buf now holds dx_hat

        np.abs(dx_buf, out=a_buf)
        a_buf *= np.float32(self.beta)
        a_buf += np.float32(self.min_cutoff)   # cutoff
        # alpha = 1 / (1 + 1 / (2*pi*cutoff*dt))
        a_buf *= np.float32(2.0 * math.pi * dt)
        np.reciprocal(a_buf, out=a_buf)
        a_buf += np.float32(1.0)
        np.reciprocal(a_buf, out=a_buf)        # a_buf now holds alpha

        # x_hat = a * x + (1 - a) * x_hat_prev = x_hat_prev + a * (x - x_hat_prev)
        x_hat_new = a_buf * (x - x_hat_prev) + x_hat_prev

        new_x_hat = np.where(continue_mask, x_hat_new, x_hat_prev)
        new_dx_hat = np.where(continue_mask, dx_buf, dx_hat_prev)
        new_x_hat = np.where(seed_mask, x, new_x_hat)
        new_dx_hat = np.where(seed_mask, np.float32(0.0), new_dx_hat)

        state.x_hat[box] = new_x_hat
        state.dx_hat[box] = new_dx_hat
        state.valid_prev.fill(0)               # invalid everywhere...
        state.valid_prev[box] = valid          # ...except inside the box
        state.last_valid_t[box] = np.where(valid, now, last_valid_t)

        # Force the output mask to EXACTLY match the input mask regardless of
        # any floating-point edge case above.
        out_arr.fill(0)
        np.rint(new_x_hat, out=a_buf)
        np.clip(a_buf, 0.0, 65535.0, out=a_buf)
        out_arr[box] = np.where(valid, a_buf, 0.0).astype(np.uint16)
        return out_arr
