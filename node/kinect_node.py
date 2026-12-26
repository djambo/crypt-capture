"""
Real Azure Kinect capture node — drop-in replacement for node/sim_node.py.

Captures depth + color from an Azure Kinect via pyk4a, applies a cheap depth
range-clip (zeros everything outside a working distance — fast background
removal that also makes RVL compress well; AI matting with RVM/BGMv2 is the
later upgrade), RVL-compresses the masked depth, and streams Frames to the
central recorder using the exact same wire protocol as the simulator.

Color is pulled as BGRA from the sensor and warped to match the streamed point
grid (see "alignment" below).

**Live camera controls** (`set_camera` over the control channel, driven from the
UI): the depth FOV mode, color resolution, fps, and alignment direction can all
be changed while streaming.
  - depth FOV mode / color res / fps changes restart the sensor;
  - alignment is a free per-frame switch:
      color_to_depth — color warped into the DEPTH grid (1 pt / depth pixel);
      depth_to_color — depth warped into the COLOR grid (1 pt / color pixel) ->
                       much more color detail / a denser cloud.
The node re-reads its intrinsics (depth- or color-camera, per alignment) and
re-sends the CCAL handshake after any change, so the relay re-derives the cloud
correctly with zero viewer changes. See node/camera_modes.py for the tables.

Requires on the node: Azure Kinect SDK + depth engine installed (see
docs/jetson_setup.md), and `pip install pyk4a numpy`.

Single-sensor bring-up:
    # on the central machine:
    python3 -m central.recorder --port 9000 --sensors 1 --out takes/real1
    # on the Jetson (CENTRAL_IP = the recorder machine's LAN address):
    python3 -m node.kinect_node --host CENTRAL_IP --port 9000 --sensor 0 --frames 60

Multi-sensor (later): give the master sensor --sync master and the others
--sync sub, wire the 3.5mm sync cables, and trigger all nodes together.
"""

import argparse
import collections
import ctypes
import ctypes.util
import math
import os
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
try:
    import pyk4a
    from pyk4a import (
        PyK4A, Config, DepthMode, ColorResolution, FPS, ImageFormat,
        WiredSyncMode,
    )
except ImportError:
    from node import k4a_ctypes as pyk4a
    from node.k4a_ctypes import (
        PyK4A, Config, DepthMode, ColorResolution, FPS, ImageFormat,
        WiredSyncMode,
    )

from protocol import control, discovery, rvl
from protocol.frame import (Frame, encode_calib, encode_imu, encode_extrinsic,
                            encode_pose, encode_color_calib, encode_texture,
                            encode_status, STATUS_BG_CAPTURED,
                            STATUS_ADMIN_RESTARTING, STATUS_ADMIN_REBOOTING,
                            STATUS_SYNC_STANDALONE, STATUS_SYNC_MASTER,
                            STATUS_SYNC_SUB)
from node import camera_modes


_JPEG = {"fn": None, "tried": False}


def _resolve_jpeg_codec():
    if not _JPEG["tried"]:
        _JPEG["tried"] = True
        try:
            import cv2
            _JPEG["fn"] = ("cv2", cv2)
        except Exception:
            try:
                from PIL import Image
                _JPEG["fn"] = ("pil", Image)
            except Exception:
                print("texture: no cv2 or Pillow — install one for the textured "
                      "mesh; streaming continues without it")
                _JPEG["fn"] = None
    return _JPEG["fn"]


def _encode_jpeg(bgra, quality=85, is_rgb=False):
    """Encode a BGRA/BGR (or RGB when is_rgb=True) image to JPEG bytes. Uses
    OpenCV (libjpeg-turbo / nvjpeg on the Orin) if available, else Pillow;
    returns None if neither is installed. Resolved once and cached."""
    fn = _resolve_jpeg_codec()
    if fn is None:
        return None
    kind, mod = fn
    if kind == "cv2":
        # cv2 wants BGR; convert only if caller passed RGB.
        img = bgra[..., ::-1] if is_rgb else bgra[..., :3]
        ok, buf = mod.imencode(".jpg", img,
                               [mod.IMWRITE_JPEG_QUALITY, int(quality)])
        return buf.tobytes() if ok else None
    rgb = (np.ascontiguousarray(bgra[..., :3]) if is_rgb
           else np.ascontiguousarray(bgra[..., 2::-1]))
    import io
    b = io.BytesIO()
    mod.fromarray(rgb, "RGB").save(b, format="JPEG", quality=int(quality))
    return b.getvalue()

def _downscale_bgra(img, max_dim):
    """Downscale a BGRA/BGR image so its longest edge <= max_dim, for the
    textured-mesh JPEG (mesh-perf: the texture no longer has to carry the colour
    camera's full pixel budget). Uses cv2 (INTER_AREA) else Pillow; returns the
    image unchanged if no downscale is needed or no codec is present. max_dim<=0
    disables downscaling (crop only)."""
    h, w = int(img.shape[0]), int(img.shape[1])
    m = max(w, h)
    if max_dim <= 0 or m <= max_dim:
        return img
    scale = max_dim / float(m)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    try:
        import cv2
        return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    except Exception:
        pass
    try:
        from PIL import Image
        rgb = np.ascontiguousarray(img[..., 2::-1])          # BGRA/BGR -> RGB
        im = Image.fromarray(rgb, "RGB").resize((nw, nh))
        return np.ascontiguousarray(np.asarray(im)[..., ::-1])  # RGB -> BGR
    except Exception:
        return img


def _subject_color_bbox(depth, plate, margin, dintr, cintr, extr, cw, ch,
                        sub=6, pad=0.08):
    """Normalised (u0,v0,u1,v1) bbox of the subtracted subject in the FULL colour
    image — used to CROP the textured-mesh JPEG to the subject (so the mesh
    texture is subject-proportional like the point/splat wire, not the whole
    colour frame). Projects a SUBSAMPLED foreground of the depth grid into the
    colour camera: pinhole depth unproject -> DEPTH->COLOR extrinsic -> colour
    intrinsics + Brown-Conrady forward distortion (the same math as the relay's
    _project_color_uv). Deliberately APPROXIMATE (no depth undistort) and
    generously padded — the relay computes the EXACT per-point UVs and clamps
    them into this crop, so the crop only has to CONTAIN the subject, not be
    pixel-exact. Returns None (=> whole frame) when there's no plate / no
    subject / no calib."""
    if plate is None or cintr is None or extr is None:
        return None
    dfx, dfy, dcx, dcy = dintr
    if not (dfx and dfy):
        return None
    d = depth[::sub, ::sub]
    p = plate[::sub, ::sub]
    keep = d > 0
    fg = foreground_mask(p, d, margin)
    if fg is not None:
        keep &= fg
    if not keep.any():
        return None
    vs, us = np.nonzero(keep)
    z = d[keep].astype(np.float32) / 1000.0
    x = (us.astype(np.float32) * sub - dcx) / dfx * z        # depth optical
    y = (vs.astype(np.float32) * sub - dcy) / dfy * z
    R = np.asarray(extr[0], dtype=np.float32).reshape(3, 3)
    t = np.asarray(extr[1], dtype=np.float32)
    Pc = np.column_stack((x, y, z)) @ R.T + t                # -> colour optical
    zc = np.where(Pc[:, 2] != 0.0, Pc[:, 2], 1e-9)
    xn = Pc[:, 0] / zc
    yn = Pc[:, 1] / zc
    cfx, cfy, ccx, ccy, cdist = cintr
    k1, k2, p1, p2, k3, k4, k5, k6 = cdist
    r2 = xn * xn + yn * yn
    radial = ((1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3)
              / (1 + k4 * r2 + k5 * r2 ** 2 + k6 * r2 ** 3))
    xd = xn * radial + 2 * p1 * xn * yn + p2 * (r2 + 2 * xn * xn)
    yd = yn * radial + p1 * (r2 + 2 * yn * yn) + 2 * p2 * xn * yn
    u = (cfx * xd + ccx) / float(cw or 1)
    v = (cfy * yd + ccy) / float(ch or 1)
    ok = np.isfinite(u) & np.isfinite(v)
    if not ok.any():
        return None
    u = u[ok]
    v = v[ok]
    u0 = min(max(float(u.min()) - pad, 0.0), 1.0)
    u1 = min(max(float(u.max()) + pad, 0.0), 1.0)
    v0 = min(max(float(v.min()) - pad, 0.0), 1.0)
    v1 = min(max(float(v.max()) + pad, 0.0), 1.0)
    if u1 - u0 < 0.02 or v1 - v0 < 0.02:     # degenerate -> whole frame
        return None
    return (u0, v0, u1, v1)


_IDENTITY_EXTRINSIC = ((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
                       (0.0, 0.0, 0.0))

# --- IR colour mode (set_ir) -------------------------------------------------
# Render the ACTIVE-IR image as the point colours: the IR image shares the
# depth camera's geometry (same grid, same valid mask), so tone-mapped IR grey
# slots straight into the existing per-point colour payload and NOTHING
# downstream changes (relay pairing, CPV1/2/3 rgb blocks, viewer renders,
# recordings all just carry grey).
#
# The LEVELS are AUTO-GAINED, not fixed: active-IR brightness spans orders
# of magnitude with distance/reflectivity (skin at 1-2 m returns thousands —
# a fixed full-scale like k4aviewer's 0..1000 saturated the whole subject to
# white on hardware). Each frame's worker measures the subject's own IR
# percentiles; the node EMA-smooths them (IR_SCALE_EMA, so the gain doesn't
# flicker as the subject moves) and hands the smoothed levels to the NEXT
# frame's worker — classic auto-exposure, one frame of lag.
#
# It is a two-point STRETCH (black + white), not just a white point
# (2026-07-13): a white-point-only map put the whole subject — whose values
# cluster just under its own 99th percentile — in the top of the range, and
# the old sqrt curve compressed the highlights further: the render read
# "mostly white, no tonal depth". Stretching p5→black / p99→white spreads the
# subject's actual dynamic range over the full 8 bits BEFORE quantisation
# (a viewer-side remap of the already-crushed uint8 can't recover this), and
# the curve is a TUNABLE gamma (set_ir {"gamma"}: <1 lifts shadows, 1 =
# linear, >1 darkens/mid-contrast; the viewer's IR gamma slider drives it).
IR_WHITE_PERCENTILE = 99.0    # this fraction of subject IR maps below white
IR_BLACK_PERCENTILE = 5.0     # this fraction maps to black (the stretch low end)
IR_SCALE_EMA = 0.1            # per-frame blend toward the measured percentiles
IR_SCALE_FLOOR = 200.0        # never amplify an empty/dark scene's noise
IR_MIN_SPAN = 64.0            # min white-black span (raw IR units): a flat
                              # scene must not stretch its noise to full range
IR_DEFAULT_GAMMA = 0.7        # mild shadow lift; 0.5 was the old sqrt


def _ir_to_gray(vals, black, white, gamma=IR_DEFAULT_GAMMA):
    """Masked IR values (uint16 1-D) -> uint8 grey: levels stretch
    (black..white -> 0..1) then a gamma curve. Runs in the worker processes
    (pure NumPy)."""
    w = max(float(white), IR_SCALE_FLOOR)
    b = min(max(float(black), 0.0), w - IR_MIN_SPAN)
    t = np.clip((vals.astype(np.float32) - b) / (w - b), 0.0, 1.0)
    return (np.power(t, float(gamma)) * 255.0).astype(np.uint8)
from node.background import (BackgroundSubtractor, denoise_mask, erode_mask,
                             foreground_mask, fused_mask_depth,
                             plate_threshold_u16)

# Map the string mode names (node/camera_modes.py) onto the pyk4a enums.
_DEPTH_ENUM = {
    "NFOV_UNBINNED": DepthMode.NFOV_UNBINNED,
    "NFOV_2X2BINNED": DepthMode.NFOV_2X2BINNED,
    "WFOV_2X2BINNED": DepthMode.WFOV_2X2BINNED,
    "WFOV_UNBINNED": DepthMode.WFOV_UNBINNED,
}
_COLOR_ENUM = {
    "720P": ColorResolution.RES_720P,
    "1080P": ColorResolution.RES_1080P,
    "1440P": ColorResolution.RES_1440P,
    "1536P": ColorResolution.RES_1536P,
    "2160P": ColorResolution.RES_2160P,
    "3072P": ColorResolution.RES_3072P,
}
_FPS_ENUM = {5: FPS.FPS_5, 15: FPS.FPS_15, 30: FPS.FPS_30}

# When IMU streaming is on, re-read + re-send the gravity vector this often (in
# frames) so the cloud reorients live as the camera turns, without spamming.
IMU_EVERY = 5


def _build_config(cfg, sync, sub_delay_us):
    mode = {
        "standalone": WiredSyncMode.STANDALONE,
        "master": WiredSyncMode.MASTER,
        "sub": WiredSyncMode.SUBORDINATE,
    }[sync]
    fps = camera_modes.clamp_fps(cfg["fps"], cfg["depth_mode"],
                                 cfg["color_resolution"])
    return Config(
        color_resolution=_COLOR_ENUM[cfg["color_resolution"]],
        color_format=ImageFormat.COLOR_BGRA32,      # raw pixels: needed to warp
                                                    # color into the depth grid
        depth_mode=_DEPTH_ENUM[cfg["depth_mode"]],
        camera_fps=_FPS_ENUM[fps],
        synchronized_images_only=True,
        wired_sync_mode=mode,
        subordinate_delay_off_master_usec=sub_delay_us,
    )


def resolve_auto_sync(sync_in, sync_out, sub_delay_us=0, sensor_id=None):
    """Map physical Azure Kinect 3.5 mm sync-jack states `(sync_in, sync_out)`
    to `(mode, delay_us)` for a zero-config daisy-chain rig:
      - (False, False): standalone, 0 us   (no sync cables plugged in)
      - (False, True):  master, 0 us       (head of chain, SYNC OUT only)
      - (True,  True):  sub, 160 us        (middle daisy-chain camera)
      - (True,  False): sub, 320 us        (end of chain, SYNC IN only)
    An explicit positive `sub_delay_us` overrides the automatic 160/320 us IR
    stagger. For 3+ camera rigs (`sensor_id >= 2`) with no explicit override,
    automatically staggers by `160 * sensor_id` (capped at 1280 us, e.g. 320 us
    for K2 even when it becomes a middle IN+OUT camera in a 4-camera chain, and
    480 us for K3) so IR ToF lasers never collide."""
    s_in = bool(sync_in)
    s_out = bool(sync_out)
    override = int(sub_delay_us or 0)
    auto_extra = (min(1280, int(sensor_id) * 160)
                  if (sensor_id is not None and int(sensor_id) >= 2) else 0)
    if s_in and s_out:
        return "sub", (override if override > 0 else (auto_extra or 160))
    if s_in and not s_out:
        return "sub", (override if override > 0 else (auto_extra or 320))
    if (not s_in) and s_out:
        return "master", 0
    return "standalone", 0


def _probe_sync_jack_ctypes(device_id=0):
    """Query `(sync_in, sync_out)` directly via `libk4a` C API
    (`k4a_device_open` + `k4a_device_get_sync_jack` + `k4a_device_close`).
    Works on every Azure Kinect SDK 1.3/1.4 installation even when `pyk4a`
    does not expose `sync_jack_status`."""
    candidates = []
    dll_dir = os.environ.get("K4A_DLL_DIR")
    if dll_dir:
        candidates.append(os.path.join(dll_dir, "k4a.dll"))
        candidates.append(os.path.join(dll_dir, "libk4a.so.1.4"))
        candidates.append(os.path.join(dll_dir, "libk4a.so"))
    if sys.platform.startswith("win"):
        candidates.extend(["k4a.dll"])
    else:
        candidates.extend(["libk4a.so.1.4", "libk4a.so.1.4.1", "libk4a.so"])
    found = ctypes.util.find_library("k4a")
    if found and found not in candidates:
        candidates.append(found)

    lib = None
    for name in candidates:
        try:
            lib = ctypes.CDLL(name)
            break
        except OSError:
            continue
    if lib is None:
        return None

    try:
        fn_open = lib.k4a_device_open
        fn_open.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p)]
        fn_open.restype = ctypes.c_int

        fn_jack = lib.k4a_device_get_sync_jack
        fn_jack.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_bool),
            ctypes.POINTER(ctypes.c_bool),
        ]
        fn_jack.restype = ctypes.c_int

        fn_close = lib.k4a_device_close
        fn_close.argtypes = [ctypes.c_void_p]
        fn_close.restype = None
    except AttributeError:
        return None

    handle = ctypes.c_void_p()
    if fn_open(ctypes.c_uint32(int(device_id)), ctypes.byref(handle)) != 0:
        return None
    try:
        s_in = ctypes.c_bool(False)
        s_out = ctypes.c_bool(False)
        if fn_jack(handle, ctypes.byref(s_in), ctypes.byref(s_out)) != 0:
            return None
        return (bool(s_in.value), bool(s_out.value))
    finally:
        try:
            fn_close(handle)
        except Exception:
            pass
        time.sleep(0.05)


def _probe_sync_jack(device_id=0):
    """Detect whether 3.5 mm sync cables are plugged into SYNC IN / SYNC OUT.

    Tries `pyk4a`'s native `sync_jack_status` first (when available on the
    installed pyk4a build), then falls back to `libk4a` via `ctypes`. Returns
    `(sync_in_connected, sync_out_connected)` or `None` if unavailable."""
    if hasattr(PyK4A, "sync_jack_status"):
        probe = None
        try:
            probe = PyK4A(device_id=device_id)
            probe.open()
            status = probe.sync_jack_status
            if isinstance(status, (tuple, list)) and len(status) == 2:
                return (bool(status[0]), bool(status[1]))
        except Exception:
            pass
        finally:
            if probe is not None:
                try:
                    probe.close()
                except Exception:
                    pass
                time.sleep(0.05)
    return _probe_sync_jack_ctypes(device_id=device_id)


def _is_timeout_exc(exc):
    """True if `exc` represents a `get_capture()` timeout (compatible across
    pyk4a versions and unit-test stubs)."""
    k4a_to = getattr(pyk4a, "K4ATimeoutException", None)
    if k4a_to is not None and isinstance(exc, k4a_to):
        return True
    if isinstance(exc, TimeoutError):
        return True
    cname = type(exc).__name__.lower()
    msg = str(exc).lower()
    return ("timeout" in cname) or ("timeout" in msg) or ("timed out" in msg)


def _start_camera(cfg, sync_state, sensor_id, sync_timeout,
                  master_start_delay=0.0, device_id=0):
    """Open + start the Kinect, auto-detecting wired sync when `mode == "auto"`
    and falling back to STANDALONE if a wired-sync mode can't start (missing
    3.5 mm sync cable jack) or can't produce frames within `sync_timeout`.

    In libk4a, `k4a_device_start_cameras()` checks the physical jack-sense
    switch on SYNC IN (subordinate) / SYNC OUT (master) and fails immediately
    inside `k4a.start()` when no 3.5 mm cable is plugged in; and when the cable
    IS plugged in without the master running yet, `get_capture()` blocks until
    the master starts emitting pulses. Probing in responsive 2 s chunks up to
    `sync_timeout` lets subordinates survive out-of-order boots cleanly while
    still falling back to STANDALONE on a lone bench-test camera. When running
    as `master`, `master_start_delay` (seconds) lets simultaneously booting
    subordinates arm on SYNC IN before the master emits its first trigger pulse.

    `sync_state` = {"mode": <standalone|master|sub|auto>, "delay": sub_delay_us}.
    Mutated in place with the resolved/latched mode and delay so live restarts
    stay consistent. Returns the started PyK4A."""
    mode = sync_state["mode"]
    if mode == "auto":
        jacks = _probe_sync_jack(device_id=device_id)
        if jacks is None:
            print("sensor %d: sync-jack probe unavailable -- using STANDALONE"
                  % sensor_id)
            mode, delay = "standalone", 0
        else:
            mode, delay = resolve_auto_sync(
                jacks[0], jacks[1], sync_state.get("delay", 0),
                sensor_id=sensor_id)
            print("sensor %d: sync jacks IN=%s OUT=%s -> mode='%s' delay=%d us"
                  % (sensor_id, jacks[0], jacks[1], mode, delay))
        sync_state["mode"] = mode
        sync_state["delay"] = delay

    def _make_k4a(m, d):
        c = _build_config(cfg, m, d)
        if device_id:
            return PyK4A(c, device_id=device_id)
        return PyK4A(c)

    if mode == "standalone":
        k4a = _make_k4a(mode, sync_state["delay"])
        k4a.start()
        return k4a

    if mode == "master" and master_start_delay and float(master_start_delay) > 0.0:
        wait_s = float(master_start_delay)
        print("sensor %d: wired sync 'master' -- waiting %.1fs for "
              "subordinates to arm before sending sync pulses..."
              % (sensor_id, wait_s))
        time.sleep(wait_s)

    k4a = None
    timeout_s = max(0.1, float(sync_timeout))
    try:
        k4a = _make_k4a(mode, sync_state["delay"])
        k4a.start()
        # Probe in responsive chunks (<= 2 s) so a subordinate booting before
        # the master logs progress and locks on the instant the master starts.
        t_start = time.monotonic()
        deadline = t_start + timeout_s
        last_log = t_start
        while True:
            now = time.monotonic()
            remaining = deadline - now
            if remaining <= 0.0:
                raise TimeoutError("no wired-sync frame after %.1fs" % timeout_s)
            step_s = min(2.0, remaining)
            step_ms = max(50, int(round(step_s * 1000.0)))
            try:
                probe_cap = k4a.get_capture(timeout=step_ms)
                if hasattr(probe_cap, "close"):
                    probe_cap.close()
                break
            except Exception as exc:
                if not _is_timeout_exc(exc):
                    raise
                now2 = time.monotonic()
                if now2 >= deadline:
                    raise
                if now2 - last_log >= 5.0:
                    print("sensor %d: waiting for wired-sync '%s' pulse "
                          "(%.0f/%.0fs)..."
                          % (sensor_id, mode, now2 - t_start, timeout_s))
                    last_log = now2
        print("sensor %d: wired sync '%s' streaming (delay=%d us)"
              % (sensor_id, mode, sync_state["delay"]))
        return k4a
    except Exception as exc:
        print("sensor %d: wired sync '%s' unavailable (%s) -- falling back "
              "to STANDALONE so this camera streams alone"
              % (sensor_id, mode, exc))
    if k4a is not None:
        try:
            k4a.stop()
        except Exception:
            pass
        try:
            k4a.close()
        except Exception:
            pass
    sync_state["mode"] = "standalone"       # latch: restarts stay standalone
    sync_state["delay"] = 0
    k4a = _make_k4a("standalone", 0)
    k4a.start()
    return k4a


_IMU_EXTRINSIC_WARNED = [False]


def _default_accel_to_depth(x, y, z):
    """Azure Kinect DK accelerometer -> depth-camera optical axis fallback.

    The onboard LSM6DSM IMU is X backward, Y left, Z down (vs. depth optical
    X right, Y down, Z forward), so accel -> depth is (-y, z, -x). See
    camera_modes.default_accel_to_depth. The small per-device ~6 deg internal
    depth-camera tilt is recovered when the factory ACCEL->DEPTH extrinsic is
    available (tried by default).
    """
    return camera_modes.default_accel_to_depth(x, y, z)


def _sdk_accel_to_depth(k4a, x, y, z):
    """Factory ACCEL->DEPTH rotation via pyk4a's extrinsic getter. The accel is a
    direction (gravity), so only the rotation is applied — returns (x,y,z) in the
    depth optical frame, or None if pyk4a doesn't expose a valid proper rotation
    on this build."""
    try:
        cal = k4a.calibration
        accel = pyk4a.CalibrationType.ACCEL
        depth = pyk4a.CalibrationType.DEPTH
        R_mat, _ = cal.get_extrinsic_parameters(accel, depth)
        R = np.asarray(R_mat, dtype=float).reshape(3, 3)
        if not np.all(np.isfinite(R)):
            return None
        if abs(float(np.linalg.det(R)) - 1.0) > 0.05:
            return None
        if not np.allclose(R.dot(R.T), np.eye(3), atol=0.05):
            return None
        r = R.dot((x, y, z))
        return (float(r[0]), float(r[1]), float(r[2]))
    except Exception:
        return None


_AXIS_IDX = {"x": 0, "y": 1, "z": 2}


def parse_imu_axes(spec):
    """Parse a manual IMU->depth axis remap like "-y,-x,-z" into a function
    (x,y,z)->(x,y,z). For when the factory ACCEL->DEPTH extrinsic isn't available
    and the floor comes out wrong: pass the permutation/signs that put gravity on
    depth +Y when the camera is level. Returns None for an empty spec."""
    if not spec:
        return None
    parts = [p.strip().lower() for p in spec.split(",")]
    if len(parts) != 3:
        raise ValueError("--imu-axes needs 3 comma-separated terms, e.g. -y,-x,-z")
    plan = []
    for p in parts:
        sign = -1.0 if p.startswith("-") else 1.0
        plan.append((sign, _AXIS_IDX[p.lstrip("+-")]))
    return lambda x, y, z: tuple(s * (x, y, z)[i] for s, i in plan)


def _drain_accel(k4a, max_drain=4000):
    """Return the FRESHEST accelerometer sample (x,y,z) by draining the IMU FIFO.

    The Kinect streams IMU at ~1.6 kHz into a queue; if we read only a sample or
    two per call we keep consuming *stale* ones and the orientation lags badly.
    So take one (briefly blocking, in case the queue is momentarily empty) then
    pull the rest non-blocking and keep the last. Returns None if nothing.
    """
    last = None
    try:
        s = k4a.get_imu_sample()            # prime: brief block for one sample
        a = s.get("acc_sample") if isinstance(s, dict) else None
        if a:
            last = a
    except Exception:
        pass
    for _ in range(max_drain):              # drain the backlog to the newest
        try:
            s = k4a.get_imu_sample(0)       # non-blocking; raises when empty
        except Exception:
            break
        if not s:
            break
        a = s.get("acc_sample") if isinstance(s, dict) else None
        if a:
            last = a
    return last


def _read_gravity_optical_info(k4a, axes=None, use_extrinsic=True):
    """Freshest GRAVITY (down) unit vector in the depth optical frame (x right,
    y down, z forward), plus the raw accel and mapping source label. A static
    accelerometer reports the +1g reaction pointing UP, so gravity (down) is
    the negated, normalized reading mapped from IMU axes into the depth frame.
    Precedence: explicit `--imu-axes`, else factory ACCEL->DEPTH extrinsic
    (default), else the built-in Azure Kinect `(-y, z, -x)` axis convention.
    Returns (gravity, raw_accel, source).
    """
    a = _drain_accel(k4a)
    if a is None:
        return None, None, "none"
    if axes is not None:
        dx, dy, dz = axes(a[0], a[1], a[2])
        src = "imu-axes"
    elif use_extrinsic:
        r = _sdk_accel_to_depth(k4a, a[0], a[1], a[2])
        if r is None:
            if not _IMU_EXTRINSIC_WARNED[0]:
                print("IMU: pyk4a exposed no valid ACCEL->DEPTH extrinsic; "
                      "using default (-y,z,-x) axis map")
                _IMU_EXTRINSIC_WARNED[0] = True
            dx, dy, dz = _default_accel_to_depth(a[0], a[1], a[2])
            src = "default(-y,z,-x)"
        else:
            dx, dy, dz = r
            src = "sdk-extrinsic"
    else:
        dx, dy, dz = _default_accel_to_depth(a[0], a[1], a[2])
        src = "default(-y,z,-x)"
    mag = math.sqrt(dx * dx + dy * dy + dz * dz)
    if mag < 1e-6:
        return None, a, src
    return (-dx / mag, -dy / mag, -dz / mag), a, src


def _read_gravity_optical(k4a, axes=None, use_extrinsic=True):
    """Return (gravity, raw_accel) from _read_gravity_optical_info."""
    g, raw, _src = _read_gravity_optical_info(k4a, axes, use_extrinsic)
    return g, raw


_EXT_WARNED = [False]


def _grid_to_depth_extrinsic(k4a, align):
    """The rigid transform taking a streamed-grid point into the DEPTH optical
    frame, so every alignment registers to one canonical frame. Identity for
    color_to_depth (the grid IS the depth image); the factory COLOR->DEPTH
    extrinsic for depth_to_color (the grid is the colour image, whose camera is
    tilted ~a few° about X + offset ~a few cm from depth — that's the tilt you
    see when switching alignment). Returns (R 9 row-major, t 3 metres).

    Preferred source is pyk4a's `get_extrinsic_parameters` (R 3x3 + t already in
    metres, convention P_depth = R·P_color + t). Falls back to deriving it from
    the public `color_to_depth_3d` converter on basis vectors (mm; translation
    cancels for the columns, the origin gives t) for builds lacking the getter,
    then to identity.
    """
    if align != "depth_to_color":
        return _IDENTITY_EXTRINSIC
    cal = k4a.calibration
    color = pyk4a.CalibrationType.COLOR
    depth = pyk4a.CalibrationType.DEPTH
    # Preferred: the factory COLOR->DEPTH extrinsic straight from pyk4a.
    try:
        R_mat, t_vec = cal.get_extrinsic_parameters(color, depth)
        R = tuple(float(v) for v in np.asarray(R_mat, dtype=float).reshape(9))
        t = tuple(float(v) for v in np.asarray(t_vec, dtype=float).reshape(3))
        return R, t
    except Exception:
        pass
    # Fallback: basis vectors through the public 3D converter (works in mm).
    try:
        o = cal.color_to_depth_3d((0.0, 0.0, 0.0))
        ex = cal.color_to_depth_3d((1000.0, 0.0, 0.0))
        ey = cal.color_to_depth_3d((0.0, 1000.0, 0.0))
        ez = cal.color_to_depth_3d((0.0, 0.0, 1000.0))
        c0 = [(ex[i] - o[i]) / 1000.0 for i in range(3)]   # R columns
        c1 = [(ey[i] - o[i]) / 1000.0 for i in range(3)]
        c2 = [(ez[i] - o[i]) / 1000.0 for i in range(3)]
        R = (c0[0], c1[0], c2[0],                           # row-major 3x3
             c0[1], c1[1], c2[1],
             c0[2], c1[2], c2[2])
        t = (o[0] / 1000.0, o[1] / 1000.0, o[2] / 1000.0)   # mm -> m
        return R, t
    except Exception as exc:
        if not _EXT_WARNED[0]:
            print("extrinsic: no COLOR->DEPTH from pyk4a (%s); depth_to_color "
                  "frames won't register to the depth frame" % exc)
            _EXT_WARNED[0] = True
        return _IDENTITY_EXTRINSIC


def _read_color_intrinsics(k4a):
    """COLOR-camera intrinsics + Brown-Conrady distortion, for the textured-mesh
    UV projection at the relay. Returns (fx, fy, cx, cy, dist8)."""
    ctype = pyk4a.CalibrationType.COLOR
    mat = k4a.calibration.get_camera_matrix(ctype)
    fx, fy, cx, cy = mat[0][0], mat[1][1], mat[0][2], mat[1][2]
    try:
        dist = tuple(float(c) for c in
                     k4a.calibration.get_distortion_coefficients(ctype))
    except Exception:
        dist = (0.0,) * 8
    return fx, fy, cx, cy, dist


def _depth_to_color_extrinsic(k4a):
    """The DEPTH->COLOR rigid transform (P_color = R·P_depth + t; R row-major 3x3,
    t metres) so the relay can project depth points into the colour image. Uses
    pyk4a's factory extrinsic, with a basis-vector fallback via the public 3D
    converter; identity if neither works (UVs then only right at zero baseline)."""
    cal = k4a.calibration
    color = pyk4a.CalibrationType.COLOR
    depth = pyk4a.CalibrationType.DEPTH
    try:
        R_mat, t_vec = cal.get_extrinsic_parameters(depth, color)
        R = tuple(float(v) for v in np.asarray(R_mat, dtype=float).reshape(9))
        t = tuple(float(v) for v in np.asarray(t_vec, dtype=float).reshape(3))
        return R, t
    except Exception:
        pass
    try:                                                # basis vectors (mm)
        o = cal.depth_to_color_3d((0.0, 0.0, 0.0))
        ex = cal.depth_to_color_3d((1000.0, 0.0, 0.0))
        ey = cal.depth_to_color_3d((0.0, 1000.0, 0.0))
        ez = cal.depth_to_color_3d((0.0, 0.0, 1000.0))
        c0 = [(ex[i] - o[i]) / 1000.0 for i in range(3)]
        c1 = [(ey[i] - o[i]) / 1000.0 for i in range(3)]
        c2 = [(ez[i] - o[i]) / 1000.0 for i in range(3)]
        R = (c0[0], c1[0], c2[0], c0[1], c1[1], c2[1], c0[2], c1[2], c2[2])
        t = (o[0] / 1000.0, o[1] / 1000.0, o[2] / 1000.0)
        return R, t
    except Exception:
        return (1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0), (0.0, 0.0, 0.0)


def _read_intrinsics(k4a, align):
    """Intrinsics for the camera the streamed grid lives in: the COLOR camera in
    depth_to_color, else the DEPTH camera. Returns (fx, fy, cx, cy, dist8)."""
    ctype = (pyk4a.CalibrationType.COLOR if align == "depth_to_color"
             else pyk4a.CalibrationType.DEPTH)
    mat = k4a.calibration.get_camera_matrix(ctype)
    fx, fy, cx, cy = mat[0][0], mat[1][1], mat[0][2], mat[1][2]
    try:                                            # k1,k2,p1,p2,k3,k4,k5,k6
        dist = tuple(float(c) for c in
                     k4a.calibration.get_distortion_coefficients(ctype))
    except Exception:
        dist = (0.0,) * 8                           # fall back to pinhole
    return fx, fy, cx, cy, dist


try:
    from numba import njit as _njit
except ImportError:
    _njit = None

if _njit is not None:
    @_njit(nogil=True, cache=True)
    def _bleed_mean_fill_numba(src, msk, iters, swap_rb):
        h = src.shape[0]
        w = src.shape[1]
        out = np.empty((h, w, 3), dtype=np.uint8)
        mcur = np.zeros((h, w), dtype=np.uint8)
        s0 = np.uint64(0)
        s1 = np.uint64(0)
        s2 = np.uint64(0)
        cnt = np.uint64(0)
        for y in range(h):
            for x in range(w):
                if msk[y, x] != 0:
                    mcur[y, x] = 1
                    c0 = src[y, x, 2] if swap_rb else src[y, x, 0]
                    c1 = src[y, x, 1]
                    c2 = src[y, x, 0] if swap_rb else src[y, x, 2]
                    out[y, x, 0] = c0
                    out[y, x, 1] = c1
                    out[y, x, 2] = c2
                    s0 += np.uint64(c0)
                    s1 += np.uint64(c1)
                    s2 += np.uint64(c2)
                    cnt += np.uint64(1)
        if cnt == 0:
            out[:, :, :] = 0
            return out
        m0 = np.uint8((s0 + cnt // np.uint64(2)) // cnt)
        m1 = np.uint8((s1 + cnt // np.uint64(2)) // cnt)
        m2 = np.uint8((s2 + cnt // np.uint64(2)) // cnt)
        total = np.uint64(h) * np.uint64(w)
        if iters > 0 and cnt < total:
            mnxt = np.empty((h, w), dtype=np.uint8)
            for _it in range(iters):
                if cnt >= total:
                    break
                for y in range(h):
                    for x in range(w):
                        mnxt[y, x] = mcur[y, x]
                filled_any = False
                for y in range(h):
                    for x in range(w):
                        if mcur[y, x] != 0:
                            continue
                        a0 = 0
                        a1 = 0
                        a2 = 0
                        ac = 0
                        if y > 0 and mcur[y - 1, x] != 0:
                            a0 += int(out[y - 1, x, 0])
                            a1 += int(out[y - 1, x, 1])
                            a2 += int(out[y - 1, x, 2])
                            ac += 1
                        if y + 1 < h and mcur[y + 1, x] != 0:
                            a0 += int(out[y + 1, x, 0])
                            a1 += int(out[y + 1, x, 1])
                            a2 += int(out[y + 1, x, 2])
                            ac += 1
                        if x > 0 and mcur[y, x - 1] != 0:
                            a0 += int(out[y, x - 1, 0])
                            a1 += int(out[y, x - 1, 1])
                            a2 += int(out[y, x - 1, 2])
                            ac += 1
                        if x + 1 < w and mcur[y, x + 1] != 0:
                            a0 += int(out[y, x + 1, 0])
                            a1 += int(out[y, x + 1, 1])
                            a2 += int(out[y, x + 1, 2])
                            ac += 1
                        if ac > 0:
                            out[y, x, 0] = np.uint8(a0 // ac)
                            out[y, x, 1] = np.uint8(a1 // ac)
                            out[y, x, 2] = np.uint8(a2 // ac)
                            mnxt[y, x] = 1
                            cnt += np.uint64(1)
                            filled_any = True
                mcur, mnxt = mnxt, mcur
                if not filled_any:
                    break
        for y in range(h):
            for x in range(w):
                if mcur[y, x] == 0:
                    out[y, x, 0] = m0
                    out[y, x, 1] = m1
                    out[y, x, 2] = m2
        return out


def bleed_mean_fill(src_crop, mask_crop, iters=2, src_is_bgr=True,
                    out_is_bgr=False):
    """Fill non-subject pixels in a bbox crop using `iters` passes of 4-neighbour
    edge dilation followed by the mean foreground colour.

    Eliminates sharp black-to-skin 8x8 JPEG DCT ringing on the subject silhouette
    (+3.7 to +7.2 dB edge PSNR) AND shrinks bbox JPEG wire bytes by ~17-35% with
    zero wire protocol change. Uses the GIL-releasing C fast-path when available,
    falling back to pure NumPy otherwise. Returns a contiguous (H, W, 3) uint8
    array in BGR (out_is_bgr=True) or RGB (out_is_bgr=False) order.
    """
    h, w = int(src_crop.shape[0]), int(src_crop.shape[1])
    if h == 0 or w == 0:
        return np.zeros((h, w, 3), dtype=np.uint8)
    lib = rvl.get_fast_lib()
    if lib is not None:
        # Ensure positive strides for the C strided walker (standard slices).
        src = src_crop
        if src.dtype != np.uint8 or src.strides[0] < 0 or src.strides[1] < 0:
            src = np.ascontiguousarray(src, dtype=np.uint8)
        msk = mask_crop.view(np.uint8) if mask_crop.dtype == np.bool_ else mask_crop
        if msk.dtype != np.uint8 or msk.strides[0] < 0 or msk.strides[1] < 0:
            msk = np.ascontiguousarray(msk, dtype=np.uint8)
        out = np.empty((h, w, 3), dtype=np.uint8)
        rc = lib.bleed_mean_fill_c(
            src.ctypes.data, int(src.strides[0]), int(src.strides[1]),
            1 if src_is_bgr else 0,
            msk.ctypes.data, int(msk.strides[0]), int(msk.strides[1]),
            w, h, int(iters), 1 if out_is_bgr else 0, out.ctypes.data)
        if rc == 0:
            return out

    if _njit is not None:
        src = src_crop
        if src.dtype != np.uint8:
            src = np.ascontiguousarray(src, dtype=np.uint8)
        msk = mask_crop.view(np.uint8) if mask_crop.dtype == np.bool_ else mask_crop
        if msk.dtype != np.uint8:
            msk = np.ascontiguousarray(msk, dtype=np.uint8)
        return _bleed_mean_fill_numba(
            src, msk, int(iters), bool(src_is_bgr != out_is_bgr))

    # Pure-NumPy fallback (matches C semantics closely).
    m = mask_crop.astype(np.bool_, copy=True)
    if src_is_bgr != out_is_bgr:
        out = np.ascontiguousarray(src_crop[..., 2::-1], dtype=np.uint8)
    else:
        out = np.ascontiguousarray(src_crop[..., :3], dtype=np.uint8)
    if not m.any():
        out[:] = 0
        return out
    mean_c = np.rint(out[m].mean(axis=0)).astype(np.uint8)
    out[~m] = 0
    for _ in range(int(iters)):
        acc = np.zeros((h, w, 3), dtype=np.uint16)
        cnt = np.zeros((h, w), dtype=np.uint8)
        mu = m.astype(np.uint8)
        if h > 1:
            acc[1:, :] += out[:-1, :] * mu[:-1, :, None]
            cnt[1:, :] += mu[:-1, :]
            acc[:-1, :] += out[1:, :] * mu[1:, :, None]
            cnt[:-1, :] += mu[1:, :]
        if w > 1:
            acc[:, 1:] += out[:, :-1] * mu[:, :-1, None]
            cnt[:, 1:] += mu[:, :-1]
            acc[:, :-1] += out[:, 1:] * mu[:, 1:, None]
            cnt[:, :-1] += mu[:, 1:]
        fill = (~m) & (cnt > 0)
        if not fill.any():
            break
        out[fill] = (acc[fill] // cnt[fill, None]).astype(np.uint8)
        m |= fill
    if not m.all():
        out[~m] = mean_c
    return out


def _encode_color_bbox_jpeg(csrc, keep, quality, bbox=None):
    """Encode the ALIGNED colour image, cropped to the valid-pixel bounding
    box, as `u16 x0,y0,bw,bh + JPEG` (FLAG_COLOR_JPEG payload). `csrc` = the
    (strided) BGRA colour grid, `keep` = the (strided) valid mask. Returns
    None when there's nothing to encode or no codec — caller falls back to
    the raw-triples path. Non-subject pixels inside the crop are filled via
    2px edge bleed + mean foreground colour (smaller JPEG + no black halo)."""
    fn = _resolve_jpeg_codec()
    if fn is None:
        return None
    if bbox is not None:
        x0, y0, bw, bh = bbox
        if bw <= 0 or bh <= 0:
            return None
        x1, y1 = x0 + bw, y0 + bh
    else:
        rows = np.flatnonzero(keep.any(axis=1))
        if rows.size == 0:
            return None
        cols = np.flatnonzero(keep.any(axis=0))
        y0, y1 = int(rows[0]), int(rows[-1]) + 1
        x0, x1 = int(cols[0]), int(cols[-1]) + 1
    want_bgr = (fn[0] == "cv2")
    filled = bleed_mean_fill(
        csrc[y0:y1, x0:x1], keep[y0:y1, x0:x1],
        iters=2, src_is_bgr=True, out_is_bgr=want_bgr)
    jpeg = _encode_jpeg(filled, quality, is_rgb=not want_bgr)
    if jpeg is None:
        return None
    return struct.pack("<HHHH", x0, y0, x1 - x0, y1 - y0) + jpeg


class CaptureClock(object):
    """Hardware-anchored capture timestamp + deterministic cross-node frame_id.

    Maps Azure Kinect's crystal-locked `depth_timestamp_usec` (subtracting
    `sub_delay_us` on 3.5 mm sync-cable subordinates so all sensors share the
    exact master trigger instant) onto LAN wall clock (`chrony` / PTP) via a
    rolling median offset that rejects OS scheduling stalls, and derives a
    deterministic `frame_id = round(capture_us * fps / 1e6)` so cameras stay
    paired across restarts, parks, and dropped frames.
    """

    def __init__(self, window=45, step_reset_us=500000.0):
        self._window = max(1, int(window))
        self._step_reset_us = float(step_reset_us)
        self._offsets = collections.deque(maxlen=self._window)
        self._median_off = None
        self._step_run = 0
        self._last_fid = None

    def reset(self):
        """Reset the device->wall offset estimator (e.g. after camera restart,
        when the Kinect hardware clock resets to ~0). Keeps `_last_fid`
        monotonic."""
        self._offsets.clear()
        self._median_off = None
        self._step_run = 0

    def stamp(self, wall_s, dev_ts_usec=None, sub_delay_us=0, fps=30):
        """Return `(frame_id, timestamp_ns)` for a capture whose `get_capture()`
        returned at `wall_s` (epoch seconds).

        Uses a low-percentile offset estimator (since OS/GPU scheduling delay
        in `wall_s - dev_ts_usec` is strictly one-sided >= 0) and requires 5
        consecutive step outliers before resetting so temporary stalls never
        ratchet `frame_id` permanently ahead of `timestamp_ns`."""
        if dev_ts_usec is not None and dev_ts_usec > 0:
            aligned_us = float(dev_ts_usec) - float(sub_delay_us or 0)
            raw_off = float(wall_s) * 1e6 - aligned_us
            if (self._median_off is not None
                    and abs(raw_off - self._median_off) > self._step_reset_us):
                self._step_run += 1
                if self._step_run >= 5:
                    self._offsets.clear()
                    self._offsets.append(raw_off)
                    self._median_off = raw_off
                    self._step_run = 0
                # Otherwise ignore transient stall sample completely.
            else:
                self._step_run = 0
                self._offsets.append(raw_off)
                s_off = sorted(self._offsets)
                idx = 1 if len(s_off) >= 8 else 0
                self._median_off = s_off[idx]
            capture_us = self._median_off + aligned_us
        else:
            capture_us = float(wall_s) * 1e6

        ts_ns = int(round(capture_us * 1000.0))
        fid = int(round(capture_us * float(fps) / 1e6))
        if fid < 0:
            fid = 0
        if self._last_fid is not None and fid <= self._last_fid:
            fid = self._last_fid + 1
        self._last_fid = fid
        return fid, ts_ns


class _SendQueue(object):
    """Priority control queue + bounded frame queue behind one Condition.

    Decouples low-rate control/metadata blobs (`CCAL`, `CSTA`, `CPOS`, `CTEX`)
    from frame futures so `CTEX` bursts can never stall the capture thread, and
    replaces the old 4 ms sleep poll with immediate Condition wakeup as soon as
    the sender pops a frame.
    """

    def __init__(self, max_frames=3):
        self._max_frames = max(1, int(max_frames))
        self._ctrl = collections.deque()
        self._frames = collections.deque()
        self._closed = False
        self._cv = threading.Condition()

    def put_ctrl(self, raw_bytes, drop_limit=0):
        """Enqueue a raw wire message with priority over frames. When
        `drop_limit > 0`, drops silently if `len(ctrl) >= drop_limit`."""
        with self._cv:
            if self._closed:
                return False
            if drop_limit > 0 and len(self._ctrl) >= drop_limit:
                return False
            self._ctrl.append(("raw", raw_bytes))
            self._cv.notify_all()
            return True

    def put_frame(self, item):
        with self._cv:
            if self._closed:
                return False
            self._frames.append(("frame", item))
            self._cv.notify_all()
            return True

    def frames_full(self):
        with self._cv:
            return len(self._frames) >= self._max_frames

    def wait_frame_slot(self, timeout=0.05):
        """Wait up to `timeout` seconds for a frame slot (or queue close).
        Returns True if a slot is available (or closed), False on timeout."""
        with self._cv:
            if len(self._frames) < self._max_frames or self._closed:
                return True
            self._cv.wait(timeout)
            return len(self._frames) < self._max_frames or self._closed

    def get(self):
        with self._cv:
            while not self._ctrl and not self._frames and not self._closed:
                self._cv.wait()
            if self._ctrl:
                return self._ctrl.popleft()
            if self._frames:
                item = self._frames.popleft()
                self._cv.notify_all()
                return item
            return None

    def close(self):
        """Signal EOF after draining all already-queued items."""
        with self._cv:
            self._closed = True
            self._cv.notify_all()

    def abort(self):
        """Immediately wake producers/consumers on fatal sender error."""
        with self._cv:
            self._closed = True
            self._ctrl.clear()
            self._frames.clear()
            self._cv.notify_all()


def _configure_tcp_socket(sock):
    """Apply low-latency + WiFi-stall-resilient TCP options (guarded for
    non-Linux / older kernels)."""
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 524288)
    except OSError:
        pass
    if sys.platform.startswith("linux"):
        tcp_ut = getattr(socket, "TCP_USER_TIMEOUT", 18)
        try:
            sock.setsockopt(socket.IPPROTO_TCP, tcp_ut, 5000)
        except OSError:
            pass


def _process_frame(depth, csrc, plate, margin, denoise, stride, ir_src=None,
                   ir_scale=None, color_jpeg_quality=0, erode=0,
                   ir_gamma=IR_DEFAULT_GAMMA, plate_thresh=None):
    """Per-frame mask -> denoise -> erode -> RVL (+ foreground colour pick).

    Runs in worker threads when the GIL-releasing C fast-path is active (zero
    pickle IPC), or in a process pool fallback when C is unavailable.
    """
    t0 = time.time()
    has_plate = (plate_thresh is not None) or (plate is not None)
    if plate_thresh is None and plate is not None:
        plate_thresh = plate_threshold_u16(plate, margin)
    eff_erode = erode if (has_plate and erode > 0) else 0
    masked, pts, bbox = fused_mask_depth(
        depth, plate_thresh, min_neighbors=denoise, erode_px=eff_erode)
    if stride > 1:
        masked = np.ascontiguousarray(masked[::stride, ::stride])
        keep = masked != 0
        pts = int(keep.sum())
        bbox = None
    else:
        keep = None
    h, w = int(masked.shape[0]), int(masked.shape[1])
    comp = rvl.compress(masked.ravel())
    t1 = time.time()

    color = b""
    color_aligned = False
    color_jpeg = False
    ir_p = None
    if ir_src is not None:
        if stride > 1:
            ir_src = ir_src[::stride, ::stride]
        if keep is None:
            keep = masked != 0
        vals = ir_src[keep]                         # one IR value per point
        if vals.size:
            lo, hi = np.percentile(
                vals, (IR_BLACK_PERCENTILE, IR_WHITE_PERCENTILE))
            ir_p = (float(lo), float(hi))
        levels = ir_scale if ir_scale else (ir_p or (0.0, 0.0))
        gray = _ir_to_gray(vals, levels[0], levels[1], ir_gamma)
        color = np.ascontiguousarray(
            np.repeat(gray[:, None], 3, axis=1)).tobytes()
        color_aligned = True
    elif csrc is not None:
        if stride > 1:
            csrc = csrc[::stride, ::stride]
        if pts > 0:
            if keep is None:
                keep = masked != 0
            if color_jpeg_quality > 0:
                payload = _encode_color_bbox_jpeg(
                    csrc, keep, color_jpeg_quality, bbox=bbox)
                if payload is not None and len(payload) < pts * 3:
                    color = payload
                    color_aligned = True
                    color_jpeg = True
            if not color_jpeg:
                rgb = csrc[..., 2::-1]              # BGRA -> RGB
                color = np.ascontiguousarray(rgb[keep]).tobytes()
                color_aligned = True
        else:
            color_aligned = True
    t2 = time.time()
    return (comp, color, color_aligned, w, h, pts, t1 - t0, t2 - t1, ir_p,
            color_jpeg)


def _encode_ctex_crop(tex_color, tex_crop, tex_max_dim, tex_quality):
    """Downscale and JPEG-encode a cropped full-res BGRA image for CTEX."""
    if tex_color is None:
        return None
    color = _downscale_bgra(tex_color, tex_max_dim)
    jpeg = _encode_jpeg(color, tex_quality)
    if jpeg is None:
        return None
    crop = tex_crop if tex_crop is not None else (0.0, 0.0, 1.0, 1.0)
    return (jpeg, int(color.shape[1]), int(color.shape[0]), crop)


def _process_frame_with_ctex(depth, csrc, plate, margin, denoise, stride,
                             ir_src=None, ir_scale=None, color_jpeg_quality=0,
                             erode=0, ir_gamma=IR_DEFAULT_GAMMA,
                             plate_thresh=None, tex_color=None, tex_crop=None,
                             tex_max_dim=0, tex_quality=80):
    """Worker-pool entry point combining `_process_frame` with shutter-locked
    1536P CTEX JPEG encoding across all CPU worker cores (0 ms lag)."""
    res = _process_frame(depth, csrc, plate, margin, denoise, stride,
                         ir_src=ir_src, ir_scale=ir_scale,
                         color_jpeg_quality=color_jpeg_quality, erode=erode,
                         ir_gamma=ir_gamma, plate_thresh=plate_thresh)
    ctex = _encode_ctex_crop(tex_color, tex_crop, tex_max_dim, tex_quality)
    return res + (ctex,)


def _apply_color_controls(k4a, exposure, powerline, sensor_id,
                          gain=None, brightness=None,
                          backlight_compensation=None, auto_exposure=None,
                          wakeup_auto=False, wakeup_delay_s=0.15):
    """Best-effort colour-camera controls, applied after every k4a.start() and
    live on `set_color_controls` commands (no camera restart required).

    `auto_exposure`: True = return exposure/gain to SDK auto; False = manual
    mode (uses `exposure` in µs + optional `gain` 0..255); None = legacy CLI
    behaviour (auto unless `exposure` is truthy).
    `wakeup_auto`: when True and not in manual mode, briefly steps through
    manual (30000 us, gain 128, brightness 128) before switching to
    `exposure_mode_auto = True` to work around the Azure Kinect Linux/UVC
    dark-on-connect ISP quirk.
    THE 30 FPS TRAP manual exposure exists for: auto-exposure in a dim view
    picks the next flicker-safe exposure step ABOVE 33.3 ms (40 ms at 50 Hz
    mains -> 25 fps), and with synchronized_images_only the whole capture drops
    with it. Pinning manual 30000 µs (50 Hz) / 33330 µs (60 Hz) and raising
    `gain` (0..255) brightens a dark room while holding 30 fps.
    `powerline` (50/60) sets the anti-flicker frequency and must be applied
    before manual exposure because it selects the firmware step table."""
    if powerline:
        try:
            # K4A_COLOR_CONTROL_POWERLINE_FREQUENCY: 1 = 50 Hz, 2 = 60 Hz.
            k4a.powerline_frequency = 1 if int(powerline) == 50 else 2
            print("sensor %d: powerline anti-flicker -> %d Hz"
                  % (sensor_id, int(powerline)))
        except Exception as exc:
            print("sensor %d: powerline_frequency not applied (%s)"
                  % (sensor_id, exc))

    use_auto = (auto_exposure is True)
    use_manual = (auto_exposure is False) or (auto_exposure is None and bool(exposure))

    if wakeup_auto and not use_manual:
        try:
            k4a.exposure = 30000
        except Exception:
            pass
        try:
            k4a.gain = 128
        except Exception:
            pass
        try:
            k4a.brightness = (
                max(0, min(255, int(brightness)))
                if brightness is not None else 128)
        except Exception:
            pass
        if wakeup_delay_s and float(wakeup_delay_s) > 0.0:
            time.sleep(float(wakeup_delay_s))
        try:
            k4a.exposure_mode_auto = True
            print("sensor %d: colour exposure auto wake-up "
                  "(manual 30000 us -> auto)" % sensor_id)
        except Exception as exc:
            print("sensor %d: colour exposure auto wake-up failed (%s)"
                  % (sensor_id, exc))
    elif use_auto:
        try:
            k4a.exposure_mode_auto = True
            print("sensor %d: colour exposure -> auto" % sensor_id)
        except Exception as exc:
            print("sensor %d: auto exposure not applied (%s)"
                  % (sensor_id, exc))
    elif use_manual:
        if exposure:
            try:
                k4a.exposure = int(exposure)      # pyk4a switches to MANUAL mode
                # The firmware only supports a FIXED TABLE of exposure steps
                # that DEPENDS ON THE POWERLINE FREQUENCY (60 Hz: ...16670,
                # 33330; 50 Hz: 10 ms multiples — ...20000, 30000, 40000) and
                # snaps the request to a table entry. Read back what it chose.
                try:
                    actual = int(k4a.exposure)
                except Exception:
                    actual = int(exposure)
                print("sensor %d: colour exposure -> manual %d us (requested %d)"
                      % (sensor_id, actual, int(exposure)))
                if actual > 33330:
                    print("sensor %d: WARNING exposure %d us > 33.3 ms — the "
                          "colour camera cannot reach 30 fps; request a shorter "
                          "step (50 Hz mains: 30000)" % (sensor_id, actual))
            except Exception as exc:
                print("sensor %d: manual exposure not applied (%s)"
                      % (sensor_id, exc))
        else:
            try:
                k4a.exposure_mode_auto = False
                print("sensor %d: colour exposure -> manual" % sensor_id)
            except Exception as exc:
                print("sensor %d: manual exposure mode not applied (%s)"
                      % (sensor_id, exc))

    # K4A_COLOR_CONTROL_GAIN only takes effect in manual exposure mode; skip
    # when auto_exposure is explicitly True (or wakeup_auto ran) so firmware
    # auto-gain stays free.
    if gain is not None and not use_auto and not (wakeup_auto and not use_manual):
        try:
            gval = max(0, min(255, int(gain)))
            k4a.gain = gval
            try:
                actual_g = int(k4a.gain)
            except Exception:
                actual_g = gval
            print("sensor %d: colour gain -> %d (requested %d)"
                  % (sensor_id, actual_g, gval))
        except Exception as exc:
            print("sensor %d: colour gain not applied (%s)"
                  % (sensor_id, exc))

    if brightness is not None and not (wakeup_auto and not use_manual):
        try:
            bval = max(0, min(255, int(brightness)))
            k4a.brightness = bval
            print("sensor %d: colour brightness -> %d" % (sensor_id, bval))
        except Exception as exc:
            print("sensor %d: colour brightness not applied (%s)"
                  % (sensor_id, exc))

    if backlight_compensation is not None:
        try:
            bl = 1 if backlight_compensation else 0
            k4a.backlight_compensation = bl
            print("sensor %d: backlight compensation -> %d" % (sensor_id, bl))
        except Exception as exc:
            print("sensor %d: backlight_compensation not applied (%s)"
                  % (sensor_id, exc))


def _warmup_numba_kernels():
    """Pre-load / pre-compile all Numba nogil kernels on the main thread BEFORE
    opening Azure Kinect SDK DLLs or starting worker threads (llvmlite
    finalize_object can deadlock if multiple threads compile concurrently after
    depthengine/onnxruntime are loaded)."""
    if rvl.encoder_name() != "numba":
        return
    try:
        d = np.ones((4, 4), dtype=np.uint16)
        pt = np.ones((4, 4), dtype=np.uint16)
        c = np.zeros((6, 6, 4), dtype=np.uint8)
        m = np.ones((6, 6), dtype=np.bool_)
        fused_mask_depth(d, None, min_neighbors=2, erode_px=1)
        fused_mask_depth(d, pt, min_neighbors=2, erode_px=1)
        rvl.compress(d.ravel())
        # Warm both C-contiguous and strided slice layouts used by bbox crops.
        bleed_mean_fill(c, m, iters=2, src_is_bgr=True, out_is_bgr=True)
        bleed_mean_fill(c, m, iters=2, src_is_bgr=True, out_is_bgr=False)
        bleed_mean_fill(c[1:5, 1:5], m[1:5, 1:5], iters=2,
                        src_is_bgr=True, out_is_bgr=True)
        bleed_mean_fill(c[1:5, 1:5], m[1:5, 1:5], iters=2,
                        src_is_bgr=True, out_is_bgr=False)
    except Exception:
        pass


def run(host, port, sensor_id, frames,
        sync="standalone", sub_delay_us=0, preview_stride=1, profile=False,
        depth_mode=None, color_resolution=None, fps=None, align=None,
        imu_axes=None, imu_extrinsic=True, rig_id=discovery.DEFAULT_RIG_ID,
        discovery_port=discovery.DISCOVERY_PORT, workers=2,
        pose_model=None, pose_threads=2, pose_min_conf=0.2,
        pose_gate=0.35, pose_smooth=True, pose_joints="minimal",
        pose_trt=False, exposure=None, powerline=None, setup_fps=0.0,
        color_jpeg_quality=80, sync_timeout=45.0, texture_max_dim=960,
        rotation="auto", master_start_delay=8.0,
        device_id=0, device_serial=None, local_usb=False):
    _warmup_numba_kernels()
    # --host auto: find the central relay by broadcasting for its rig id, so a
    # changing DHCP IP on the central laptop doesn't need reconfiguring here. On
    # failure we exit (nonzero) and let systemd relaunch us to try again.
    if host == "auto":
        print("discovery: broadcasting for central (rig '%s', udp:%d)..."
              % (rig_id, discovery_port))
        found = discovery.discover_central(rig_id, port=discovery_port)
        if found is None:
            raise SystemExit("discovery: no central relay answered for rig '%s'"
                             % rig_id)
        host, port = found
        print("discovery: found central at %s:%d" % (host, port))

    imu_axes_fn = parse_imu_axes(imu_axes)
    cfg = dict(camera_modes.DEFAULTS)
    if depth_mode:
        cfg["depth_mode"] = depth_mode
    if color_resolution:
        cfg["color_resolution"] = color_resolution
    if fps:
        cfg["fps"] = int(fps)
    if align:
        cfg["align"] = align

    # Worker pool for the per-frame mask/RVL/color stage. When the GIL-releasing
    # C fast-path is active (`protocol/_fast_rvl.c`) or on Windows (where
    # ProcessPoolExecutor uses spawn + heavy pickling, while numba/cv2/numpy
    # release the GIL cleanly in threads), use bounded worker THREADS.
    use_c_threads = rvl.has_c_fastpath() or sys.platform.startswith("win")
    if use_c_threads:
        pool = ThreadPoolExecutor(max_workers=max(1, workers))
    else:
        pool = ProcessPoolExecutor(max_workers=max(1, workers))
        list(pool.map(len, [b""] * max(1, workers)))    # spawn children eagerly
    print("sensor %d: pipeline encoder=%s workers=%d (%s)" % (
        sensor_id, rvl.encoder_name(), max(1, workers),
        "threads" if use_c_threads else "processes"))

    # Resolve persistent serial -> current USB device_id when requested so
    # unplug/replug or multiple USB cameras never swap sensor IDs.
    eff_device_id = int(device_id or 0)
    if device_serial:
        try:
            from node import k4a_ctypes
            found_idx = k4a_ctypes.find_device_by_serial(device_serial)
            if found_idx is not None:
                eff_device_id = int(found_idx)
                print("sensor %d: matched USB serial %s -> device_id=%d"
                      % (sensor_id, device_serial, eff_device_id))
        except Exception:
            pass

    # Pose worker: on Linux/Orin use a forked PoseProcess (TensorRT needs child
    # process); on Windows use GIL-releasing PoseWorker thread (instant startup,
    # zero spawn/pickle overhead, ~60+ FPS on desktop CPU).
    pose_proc = None
    pose_is_thread = False
    if pose_model:
        from node.pose import MINIMAL_JOINTS, PoseProcess, PoseWorker, MoveNetEstimator
        joint_sets = {"minimal": MINIMAL_JOINTS, "full": None}
        if pose_joints in joint_sets:
            jset = joint_sets[pose_joints]
        else:                                 # explicit "0,5,6,9,10" list
            jset = tuple(int(j) for j in pose_joints.split(","))
        if sys.platform.startswith("win"):
            try:
                est = MoveNetEstimator(pose_model, threads=pose_threads, trt=pose_trt)
                pose_proc = PoseWorker(
                    est, lambda _kps: None,
                    min_conf=pose_min_conf, gate_conf=pose_gate,
                    smooth=pose_smooth, joints=jset,
                    label="sensor %d pose" % sensor_id,
                )
                pose_is_thread = True
                print("sensor %d pose: model %s (input %dx%d) on %s (thread)"
                      % (sensor_id, pose_model, est.size, est.size,
                         getattr(est, "provider", "CPU")))
            except Exception as exc:
                print("sensor %d pose: load failed (%s) -- pose disabled"
                      % (sensor_id, exc))
                pose_proc = None
        else:
            pose_proc = PoseProcess(pose_model, threads=pose_threads,
                                    trt=pose_trt, min_conf=pose_min_conf,
                                    gate_conf=pose_gate, smooth=pose_smooth,
                                    joints=jset,
                                    label="sensor %d pose" % sensor_id)

    # Effective wired-sync mode, mutated in place by _start_camera when a lone
    # synced camera has to fall back to STANDALONE (so live restarts below stay
    # standalone instead of hanging on the missing master again).
    sync_state = {"mode": sync, "delay": sub_delay_us}
    k4a = _start_camera(cfg, sync_state, sensor_id, sync_timeout,
                        master_start_delay=master_start_delay,
                        device_id=eff_device_id)
    _apply_color_controls(k4a, exposure, powerline, sensor_id, wakeup_auto=True)
    sock = socket.create_connection((host, port))
    _configure_tcp_socket(sock)
    s = max(1, preview_stride)

    # We stream the full depth range — culling is background subtraction + the
    # speckle filter, not a near/far clip (the depth-mask UI/command was removed).
    # Plain dict + GIL = safe between the capture loop and the control reader.
    # erode: px of silhouette-rim trim while subtraction is active (set_erode) —
    # kills the wall-coloured mixed-pixel contour on the subject. Default 1.
    rng = {"denoise": 2, "erode": 1}
    bg = BackgroundSubtractor()
    # Plate-done ack, set where the plate completes (either capture path) and
    # enqueued from the normal (non-saturated) path only.
    bg_ack = {"pending": False}
    # Plate persistence (node/background.py): the plate used to die with the
    # process, so every systemd relaunch (WiFi stall killing the socket)
    # silently dropped subtraction. Saved on capture, reloaded on start
    # (shape-checked against the live grid), deleted by clear_bg.
    bg_path = os.path.join(tempfile.gettempdir(),
                           "kinect_bg_plate_%d.npz" % sensor_id)
    bg_persist = {"try_load": True}
    # Setup-rate throttle (the "never stream the environment in realtime"
    # workflow): until subtraction is active the stream is the FULL room,
    # which a slow link can't carry and nobody needs live — the viewer
    # freezes one frame per camera as the static reference. So without a
    # plate the node streams at `setup_fps` (default 2 — enough to aim
    # cameras and feed the env freeze); with the plate active it streams
    # every frame (the subject is tiny). 0 = unthrottled (old behaviour).
    setup = {"t": 0.0}
    # IMU orientation streaming + one-shot refresh (e.g. before calibration).
    imu = {"stream": False, "once": False}
    init_rot = camera_modes.parse_rotation_mode(rotation)
    if init_rot is None:
        init_rot = "auto"
    rot_state = {"mode": init_rot, "auto_deg": 0}

    def _sync_pose_rotation(reason=None):
        eff = (rot_state["auto_deg"] if rot_state["mode"] == "auto"
               else int(rot_state["mode"]))
        if pose_proc is not None:
            pose_proc.set_rotation(eff)
        if reason is not None:
            print("sensor %d: rotation -> %s (effective %d deg CW, %s)"
                  % (sensor_id, rot_state["mode"], eff, reason))

    def _note_gravity_rotation(g_opt):
        auto_deg = camera_modes.rotation_from_gravity_optical(g_opt)
        if auto_deg is not None and auto_deg != rot_state["auto_deg"]:
            rot_state["auto_deg"] = auto_deg
            if rot_state["mode"] == "auto":
                _sync_pose_rotation("imu")

    if init_rot != "auto":
        _sync_pose_rotation("cli")
    # Textured mesh (docs/textured_mesh.md): when on, ship the full-res colour
    # image as JPEG (CTEX) + colour calib (CCLR) so the relay can texture the
    # mesh. Off by default; only color_to_depth (the cheap-geometry path). Toggled
    # live by set_texture; resend_calib re-sends CCLR on (re)enable/reconfig.
    texture = {"stream": False, "resend_calib": False, "quality": 85}
    # IR colour mode (set_ir): ship tone-mapped active-IR grey as the point
    # colours instead of the camera colour (same payload/wire, see _ir_to_gray).
    # `scale` = the EMA-smoothed auto-gain (black, white) levels (None until
    # the first IR frame lands; reset on OFF->ON so a re-enable re-exposes
    # fresh — NOT on every set_ir, a live gamma tweak must not flicker the
    # gain). `gamma` = the live-tunable curve (viewer IR gamma slider).
    ir_mode = {"stream": False, "warned": False, "scale": None,
               "gamma": IR_DEFAULT_GAMMA}

    # Live camera reconfig (set_camera) + live colour controls
    # (set_color_controls): the reader thread only *records* the request under
    # a lock; the capture loop performs all pyk4a calls on one thread.
    cfg_lock = threading.Lock()
    color_ctrl = {
        "auto_exposure": False if exposure else None,
        "exposure": int(exposure) if exposure else None,
        "powerline": int(powerline) if powerline else None,
        "gain": None,
        "brightness": None,
        "backlight_compensation": None,
    }
    pending = {
        "reconfig": False, "restart": False, "color_ctrl": False,
        "admin_exit": False,
    }
    is_local_usb = bool(local_usb) or sys.platform.startswith("win")
    if local_usb:
        def _watch_supervisor_pipe():
            try:
                while sys.stdin and sys.stdin.read(1):
                    pass
            except Exception:
                pass
            with cfg_lock:
                pending["admin_exit"] = True
        threading.Thread(target=_watch_supervisor_pipe, daemon=True).start()

    # Remote node admin (node_admin, the viewer's per-camera ⚙ button):
    # queue a best-effort CSTA ack, give the sender a moment to flush it,
    # then act. "restart" just exits the process — systemd (Restart=always)
    # relaunches it and its ExecStartPre auto-update (deploy/update-node.sh)
    # pulls the latest code first, so restart == update+restart; systemd's
    # cgroup kill also reaps the worker processes os._exit leaves behind.
    # "reboot" needs the passwordless-sudo rule install-node-service.sh drops
    # in /etc/sudoers.d/ (the service runs unprivileged).
    def admin_ack_then(event, act):
        try:                               # send_q may not exist yet (a command
            send_q.put_ctrl(encode_status(sensor_id, event))
        except Exception:                  # in the first ms) — best-effort
            pass
        threading.Timer(1.5, act).start()

    def admin_reboot():
        try:
            rc = subprocess.call(["sudo", "-n", "reboot"])
        except OSError as exc:
            print("sensor %d: reboot spawn failed: %s" % (sensor_id, exc))
            return
        if rc != 0:
            print("sensor %d: reboot refused (rc=%d) — passwordless sudo "
                  "for reboot missing? re-run sudo "
                  "deploy/install-node-service.sh" % (sensor_id, rc))

    def on_command(cmd):
        c = cmd.get("cmd")
        if c == "node_admin":
            # Targeted per node: the relay broadcasts to every node, each
            # non-matching sensor ignores it (no `sensor` field = all nodes).
            target = cmd.get("sensor")
            if target is not None and int(target) != sensor_id:
                return
            action = cmd.get("action")
            if action == "restart":
                if is_local_usb:
                    print("sensor %d: node_admin restart (local USB) -- closing "
                          "camera cleanly for supervisor relaunch" % sensor_id)
                    try:
                        send_q.put_ctrl(encode_status(sensor_id, STATUS_ADMIN_RESTARTING))
                    except Exception:
                        pass
                    with cfg_lock:
                        pending["admin_exit"] = True
                else:
                    print("sensor %d: node_admin restart -- exiting; systemd "
                          "relaunches (auto-update pulls latest code)" % sensor_id)
                    admin_ack_then(STATUS_ADMIN_RESTARTING, lambda: os._exit(0))
            elif action == "reboot":
                if is_local_usb:
                    print("sensor %d: node_admin reboot on local USB node -- "
                          "restarting USB camera cleanly (host PC reboot disabled)"
                          % sensor_id)
                    try:
                        send_q.put_ctrl(encode_status(sensor_id, STATUS_ADMIN_RESTARTING))
                    except Exception:
                        pass
                    with cfg_lock:
                        pending["admin_exit"] = True
                else:
                    print("sensor %d: node_admin reboot -- sudo -n reboot"
                          % sensor_id)
                    admin_ack_then(STATUS_ADMIN_REBOOTING, admin_reboot)
            else:
                print("sensor %d: node_admin unknown action %r"
                      % (sensor_id, action))
        elif c == "set_denoise":
            rng["denoise"] = int(cmd.get("min_neighbors", 0))
            print("sensor %d: speckle filter -> min_neighbors=%d"
                  % (sensor_id, rng["denoise"]))
        elif c == "capture_bg":
            n = int(cmd.get("frames", 60))
            bg.start_capture(n)
            print("sensor %d: capturing background (%d frames)..." % (sensor_id, n))
        elif c == "clear_bg":
            bg.clear()
            try:                        # drop the persisted plate too — an
                os.remove(bg_path)      # explicit Clear must not resurrect
            except OSError:             # on the next restart
                pass
            print("sensor %d: background subtraction cleared" % sensor_id)
        elif c == "set_bg_margin":
            bg.margin = int(cmd.get("mm", bg.margin))
            print("sensor %d: bg margin -> %d mm" % (sensor_id, bg.margin))
        elif c == "set_erode":
            rng["erode"] = max(0, int(cmd.get("px", 0)))
            print("sensor %d: edge erode -> %d px" % (sensor_id, rng["erode"]))
        elif c == "set_imu":
            if "enabled" in cmd:
                imu["stream"] = bool(cmd.get("enabled", False))
                print("sensor %d: imu streaming -> %s"
                      % (sensor_id, imu["stream"]))
            if cmd.get("once"):
                imu["once"] = True
        elif c == "set_rotation":
            target = cmd.get("sensor")
            if target is not None and int(target) != sensor_id:
                return
            mode = camera_modes.parse_rotation_mode(cmd.get("rotation"))
            if mode is None:
                print("sensor %d: ignoring invalid set_rotation %r"
                      % (sensor_id, cmd.get("rotation")))
                return
            rot_state["mode"] = mode
            if mode == "auto":
                imu["once"] = True
            _sync_pose_rotation("cmd")
        elif c == "set_ir":
            on = bool(cmd.get("enabled", False))
            if on and not ir_mode["stream"]:
                ir_mode["scale"] = None        # re-expose fresh on OFF->ON only
            ir_mode["stream"] = on
            if "gamma" in cmd:                 # live curve tweak (no gain reset)
                try:
                    ir_mode["gamma"] = max(0.1, min(4.0, float(cmd["gamma"])))
                except (TypeError, ValueError):
                    pass
            print("sensor %d: IR colour -> %s (gamma %.2f)"
                  % (sensor_id, ir_mode["stream"], ir_mode["gamma"]))
        elif c == "set_texture":
            texture["stream"] = bool(cmd.get("enabled", False))
            if "quality" in cmd:
                try:
                    texture["quality"] = max(1, min(100, int(cmd["quality"])))
                except (TypeError, ValueError):
                    pass
            if texture["stream"]:
                texture["resend_calib"] = True     # (re)send CCLR before frames
            print("sensor %d: textured mesh -> %s (q=%d)"
                  % (sensor_id, texture["stream"], texture["quality"]))
        elif c == "set_color_controls":
            target = cmd.get("sensor")
            if target is not None and int(target) != sensor_id:
                return
            with cfg_lock:
                touched = False
                if "powerline" in cmd and cmd["powerline"] is not None:
                    try:
                        pl = int(cmd["powerline"])
                        if pl in (50, 60):
                            color_ctrl["powerline"] = pl
                            touched = True
                    except (TypeError, ValueError):
                        pass
                if "auto_exposure" in cmd and cmd["auto_exposure"] is not None:
                    color_ctrl["auto_exposure"] = bool(cmd["auto_exposure"])
                    touched = True
                if "exposure_us" in cmd and cmd["exposure_us"] is not None:
                    try:
                        exp = max(500, min(200000, int(cmd["exposure_us"])))
                        color_ctrl["exposure"] = exp
                        if "auto_exposure" not in cmd:
                            color_ctrl["auto_exposure"] = False
                        touched = True
                    except (TypeError, ValueError):
                        pass
                if "gain" in cmd and cmd["gain"] is not None:
                    try:
                        color_ctrl["gain"] = max(0, min(255, int(cmd["gain"])))
                        touched = True
                    except (TypeError, ValueError):
                        pass
                if "brightness" in cmd and cmd["brightness"] is not None:
                    try:
                        color_ctrl["brightness"] = max(
                            0, min(255, int(cmd["brightness"])))
                        touched = True
                    except (TypeError, ValueError):
                        pass
                if ("backlight_compensation" in cmd
                        and cmd["backlight_compensation"] is not None):
                    color_ctrl["backlight_compensation"] = bool(
                        cmd["backlight_compensation"])
                    touched = True
                if touched:
                    pending["color_ctrl"] = True
        elif c == "set_camera":
            with cfg_lock:
                changed = camera_modes.apply_camera_command(cfg, cmd)
                if changed.pop("restart", False):
                    pending["restart"] = True
                if changed:                         # any real field changed
                    pending["reconfig"] = True
                    print("sensor %d: set_camera %s -> mode=%s color=%s fps=%d "
                          "align=%s" % (
                              sensor_id, changed, cfg["depth_mode"],
                              cfg["color_resolution"],
                              camera_modes.clamp_fps(cfg["fps"], cfg["depth_mode"],
                                                     cfg["color_resolution"]),
                              cfg["align"]))

    control.start_reader(sock, on_command)

    # Read intrinsics for the active alignment; central keys them by sensor_id
    # (no manual calib files, scales to N cameras). (Re)sent before frames after
    # any reconfig via the calib_sent flag.
    align = cfg["align"]
    ifx, ify, icx, icy, idist = _read_intrinsics(k4a, align)
    calib_sent = False
    # Colour calib cached for the textured-mesh subject-crop projection
    # (_subject_color_bbox). Populated in the texture branch's resend_calib step
    # (which already reads it for CCLR) and refreshed on reconfig; None until
    # the first textured frame, so the crop falls back to the whole frame.
    tex_color_calib = None

    sent = 0
    t0 = time.time()
    acc = {"cap": 0.0, "depth": 0.0, "color": 0.0, "send": 0.0}  # profiling
    acc_lock = threading.Lock()

    # --- capture -> workers -> sender pipeline ------------------------------
    # The old serial loop ran cap + mask/RVL + color + send back-to-back on ONE
    # core, so per-frame wall time was the SUM of the stages (measured ~40 ms in
    # depth_to_color close-up -> 25 fps while 5 Orin cores idled). Now the
    # capture thread only talks to pyk4a (the SDK stays single-threaded) and
    # hands each frame's NumPy-heavy stage (_process_frame) to the worker
    # PROCESS pool created above; consecutive frames overlap on real cores with
    # no shared GIL. A dedicated sender drains results
    # IN SUBMISSION ORDER, so the wire is identical to the serial loop's.
    # Per-frame wall time becomes roughly max(stage)/workers, putting the
    # 30 fps sensor cap back in charge.
    # LIVE SEMANTICS: freshness beats completeness. When the workers can't keep
    # up (e.g. full unmasked room), any queued backlog is pure *latency* — every
    # frame waits behind it and the viewer plays the past (hand-wave lag,
    # observed on hardware with a deep queue). So the queue is shallow
    # (workers+1) and when it is full the capture thread PARKS in a short sleep
    # — it must NOT spin through get_capture/transforms (that GIL churn starved
    # the workers 30x on hardware). While parked the Kinect keeps running and
    # its shallow internal queue discards stale frames, so the next capture
    # after a park is fresh. Effective fps = worker throughput; what's on
    # screen is always ~now. Recording (M3) is a separate node-local full-rate
    # path, so preview frames skipped while parked cost nothing.
    send_q = _SendQueue(max_frames=max(1, workers) + 1)
    clock = CaptureClock()
    state = {"exc": None, "n": 0, "win_t0": t0, "park_s": 0.0}

    def sender():
        try:
            while True:
                item = send_q.get()
                if item is None:
                    return
                if item[0] == "raw":              # priority calib/imu/cpos/ctex
                    sock.sendall(item[1])
                    continue
                fut, fid, fstride, t_cap, ts_ns = item[1]
                (comp, color, color_aligned, w, h, pts, ms_d, ms_c,
                 ir_p, color_jpeg, ctex_info) = fut.result()
                # IR auto-gain: EMA the frame's measured (black, white) levels
                # (plain dict + GIL = safe; the capture thread reads it on
                # submit).
                if ir_p is not None:
                    prev = ir_mode["scale"]
                    if prev is None:
                        ir_mode["scale"] = ir_p
                    else:
                        ir_mode["scale"] = tuple(
                            p + IR_SCALE_EMA * (m - p)
                            for p, m in zip(prev, ir_p))
                t_send = time.time()
                # Emit shutter-locked CTEX(fid) immediately BEFORE Frame(fid)
                # on the same TCP stream so the relay attaches exact fid==fid
                # (0 ms shutter skew even during fast motion).
                if ctex_info is not None:
                    tjpeg, tw, th, tcrop = ctex_info
                    sock.sendall(encode_texture(
                        sensor_id, fid, tjpeg, tw, th, crop=tcrop))
                frame = Frame(
                    sensor_id=sensor_id, frame_id=fid,
                    timestamp_ns=ts_ns, width=w, height=h,
                    depth=comp, color=color, depth_rvl=True,
                    color_aligned=color_aligned, stride=fstride,
                    color_jpeg=color_jpeg,
                )
                sock.sendall(frame.encode())
                now = time.time()
                state["n"] += 1
                with acc_lock:
                    acc["cap"] += t_cap; acc["depth"] += ms_d
                    acc["color"] += ms_c; acc["send"] += now - t_send
                    if state["n"] % 30 == 0:
                        fps_meas = 30.0 / (now - state["win_t0"])
                        kb = (len(comp) + len(color)) / 1024.0
                        msg = ("sensor %d: %d frames | %.1f fps | %d pts | "
                               "%.0f KB/f | bg %s" % (
                                   sensor_id, state["n"], fps_meas, pts, kb,
                                   "ON" if bg.active else
                                   ("capturing" if bg.capturing
                                    else "off (setup rate)")))
                        win = now - state["win_t0"]
                        if state["park_s"] > 0.05 and win > 0:
                            # % of the window the capture thread sat parked =
                            # how saturated the workers are (frames skipped).
                            msg += " | sat %d%%" % min(
                                100, int(100 * state["park_s"] / win))
                        state["park_s"] = 0.0
                        if profile:
                            # NOTE: stages overlap now — their sum can exceed
                            # the frame period while fps still holds 30.
                            msg += ("  [cap %.0f depth %.0f color %.0f send "
                                    "%.0f ms/f | %d workers]" % (
                                        acc["cap"] / 30 * 1000,
                                        acc["depth"] / 30 * 1000,
                                        acc["color"] / 30 * 1000,
                                        acc["send"] / 30 * 1000, workers))
                        for k in acc:
                            acc[k] = 0.0
                        state["win_t0"] = now
                        print(msg)
        except Exception as exc:                  # dead socket / worker raised
            state["exc"] = exc
            send_q.abort()

    sender_t = threading.Thread(target=sender, daemon=True)
    sender_t.start()

    # Wire the pose child's keypoints into the priority control queue (drop if
    # backed up — another inference is moments away).
    if pose_proc is not None:
        def _emit_pose(kps):
            payload = encode_pose(sensor_id, int(time.time() * 1e9), kps)
            send_q.put_ctrl(payload, drop_limit=16)

        if pose_is_thread:
            pose_proc.emit = _emit_pose
        else:
            pose_proc.set_emit(_emit_pose)

    try:
        while frames <= 0 or sent < frames:
            if state["exc"] is not None:          # sender/worker died: stop
                break
            # Apply any pending live camera reconfig / colour controls before
            # grabbing a frame, so pyk4a is only ever touched on this thread.
            with cfg_lock:
                do_admin_exit = pending["admin_exit"]
                do_reconfig = pending["reconfig"]
                do_restart = pending["restart"]
                do_color_ctrl = pending["color_ctrl"]
                pending["reconfig"] = False
                pending["restart"] = False
                pending["color_ctrl"] = False
                cur = dict(cfg)
                cur_cc = dict(color_ctrl)
            if do_admin_exit:
                time.sleep(0.25)                  # let STATUS_ADMIN_RESTARTING flush
                break
            cur_fps = camera_modes.clamp_fps(
                cur["fps"], cur["depth_mode"], cur["color_resolution"])
            if do_reconfig:
                if do_restart:
                    k4a.stop()
                    k4a = _start_camera(cur, sync_state, sensor_id, sync_timeout,
                                        master_start_delay=min(2.5, float(master_start_delay)),
                                        device_id=eff_device_id)
                    # A restart resets the colour controls and HW timestamp.
                    _apply_color_controls(
                        k4a, cur_cc["exposure"], cur_cc["powerline"], sensor_id,
                        gain=cur_cc["gain"],
                        brightness=cur_cc["brightness"],
                        backlight_compensation=cur_cc["backlight_compensation"],
                        auto_exposure=cur_cc["auto_exposure"],
                        wakeup_auto=True)
                    do_color_ctrl = False
                    clock.reset()
                align = cur["align"]
                bg.clear()                          # plate is wrong-shaped now
                bg_persist["try_load"] = True       # re-check (shape-gated)
                ifx, ify, icx, icy, idist = _read_intrinsics(k4a, align)
                calib_sent = False
                texture["resend_calib"] = True      # colour intrinsics changed
                print("sensor %d: camera reconfigured (restart=%s) -> %s"
                      % (sensor_id, do_restart, cur))
            if do_color_ctrl:
                _apply_color_controls(
                    k4a, cur_cc["exposure"], cur_cc["powerline"], sensor_id,
                    gain=cur_cc["gain"],
                    brightness=cur_cc["brightness"],
                    backlight_compensation=cur_cc["backlight_compensation"],
                    auto_exposure=cur_cc["auto_exposure"])

            # Saturated? Park on Condition wakeup (zero busy-wait / no 4 ms
            # sleep jitter). Exception: keep feeding background-plate averaging
            # directly from the camera so WiFi stalls never slow plate capture.
            if send_q.frames_full():
                if bg.capturing:
                    cap = k4a.get_capture()
                    depth = (cap.transformed_depth
                             if align == "depth_to_color" else cap.depth)
                    if hasattr(cap, "close"):
                        cap.close()
                    if depth is not None and bg.feed(depth):
                        print("sensor %d: background captured" % sensor_id)
                        bg.save(bg_path)
                        bg_ack["pending"] = True
                    continue
                t_park = time.time()
                send_q.wait_frame_slot(timeout=0.05)
                with acc_lock:
                    state["park_s"] += time.time() - t_park
                continue

            # Setup-rate throttle: no plate and not averaging one -> the
            # stream is the FULL room, which nobody needs in realtime (the
            # env freeze grabs its one reference frame from this trickle) and
            # a slow link can't carry. Sleep between setup frames WITHOUT
            # touching the SDK (the camera's internal queue keeps discarding,
            # so the next capture is fresh). Full-rate streaming starts the
            # moment subtraction is active — the subject-only stream is tiny.
            if (setup_fps > 0 and not bg.capturing and not bg.active
                    and time.time() - setup["t"] < 1.0 / setup_fps):
                time.sleep(0.02)
                continue

            t_cap_start = time.time()
            cap = k4a.get_capture()
            tc = time.time()                        # AFTER get_capture returns
            setup["t"] = tc
            dev_ts_usec = getattr(cap, "depth_timestamp_usec", None)
            if not dev_ts_usec:
                dev_ts_usec = getattr(cap, "color_timestamp_usec", None)
            fid, ts_ns = clock.stamp(
                tc, dev_ts_usec=dev_ts_usec,
                sub_delay_us=sync_state["delay"], fps=cur_fps)
            # The streamed point grid is the depth image (color_to_depth) or the
            # depth warped into the color image (depth_to_color).
            if align == "depth_to_color":
                depth = cap.transformed_depth        # (Hc, Wc) uint16, mm
            else:
                depth = cap.depth                    # (Hd, Wd) uint16, mm
            if depth is None:
                continue
            if not calib_sent:                      # full-res grid dims + intrinsics
                send_q.put_ctrl(encode_calib(sensor_id, depth.shape[1],
                                             depth.shape[0], ifx, ify, icx,
                                             icy, idist))
                # grid->depth extrinsic so depth_to_color registers to the same
                # frame as color_to_depth (no tilt/shift when switching align).
                R, t = _grid_to_depth_extrinsic(k4a, align)
                send_q.put_ctrl(encode_extrinsic(sensor_id, R, t))
                # Report active wired-sync role (master / sub / standalone) so
                # the relay & viewer know whether hardware sync actually locked.
                _sync_ev = {
                    "master": STATUS_SYNC_MASTER,
                    "sub": STATUS_SYNC_SUB,
                }.get(sync_state["mode"], STATUS_SYNC_STANDALONE)
                send_q.put_ctrl(encode_status(sensor_id, _sync_ev))
                # Initial orientation: a gravity (down) vector from the IMU, sent
                # once per (re)connect/reconfig alongside the intrinsics so the
                # relay/viewer can level the cloud to the floor. The raw accel is
                # logged so a wrong floor can be diagnosed (and fixed via
                # --imu-axes) without guessing.
                g, raw, g_src = _read_gravity_optical_info(
                    k4a, imu_axes_fn, imu_extrinsic)
                if g is not None:
                    _note_gravity_rotation(g)
                    send_q.put_ctrl(encode_imu(sensor_id, g[0], g[1], g[2]))
                    print("sensor %d: accel raw=(%.2f, %.2f, %.2f) -> "
                          "gravity(optical)=(%.3f, %.3f, %.3f) [%s]"
                          % (sensor_id, raw[0], raw[1], raw[2],
                             g[0], g[1], g[2], g_src))
                calib_sent = True
            # Reload a persisted plate once the live grid shape is known (a
            # node restart used to silently drop subtraction; the rig is
            # static, so yesterday's empty-room plate is still the room).
            # Shape mismatch (camera mode changed since the save) = ignored.
            if bg_persist["try_load"] and not bg.capturing and not bg.active:
                bg_persist["try_load"] = False
                if bg.load(bg_path, expect_shape=depth.shape):
                    print("sensor %d: background plate reloaded (%dx%d) — "
                          "subtraction active" % (
                              sensor_id, depth.shape[1], depth.shape[0]))
                    bg_ack["pending"] = True
            if bg.capturing:                        # averaging the empty scene
                if bg.feed(depth):
                    print("sensor %d: background captured" % sensor_id)
                    bg.save(bg_path)
                    bg_ack["pending"] = True
            # Plate-done ack (CSTA): queued on priority ctrl queue.
            if bg_ack["pending"]:
                send_q.put_ctrl(encode_status(sensor_id, STATUS_BG_CAPTURED))
                bg_ack["pending"] = False

            # IR colour mode: the active-IR image in the SAME geometry as the
            # streamed depth grid (cap.ir IS the depth grid; depth_to_color
            # needs the SDK warp into the colour grid). Grabbed HERE because it
            # touches the SDK; the tone map happens in the worker.
            irsrc = None
            if ir_mode["stream"]:
                try:
                    irsrc = (cap.transformed_ir if align == "depth_to_color"
                             else cap.ir)            # (H, W) uint16
                except Exception:
                    irsrc = None
                if irsrc is None and not ir_mode["warned"]:
                    ir_mode["warned"] = True
                    print("sensor %d: IR image unavailable (depth_to_color "
                          "needs a pyk4a with transformed_ir) — staying on "
                          "camera colour" % sensor_id)

            # Aligned color source: the color image already in the SAME geometry
            # as the streamed depth grid (transformed_color for color_to_depth,
            # the raw color image for depth_to_color). Grabbed HERE because it
            # touches the SDK; the foreground pick happens in the worker. In IR
            # mode the wire doesn't use it, so skip the SDK warp unless the pose
            # worker still needs the colour image.
            csrc = None
            if irsrc is None or pose_proc is not None:
                try:
                    if align == "depth_to_color":
                        csrc = cap.color                 # (Hc, Wc, 4) BGRA
                    else:
                        csrc = cap.transformed_color     # (Hd, Wd, 4) BGRA
                except Exception:
                    csrc = None
            td = time.time()

            # Newest frame for the pose worker (stash refs — returns instantly;
            # the worker infers at its own rate on whatever is freshest).
            if pose_proc is not None and csrc is not None:
                pose_proc.submit(csrc, depth)

            # Textured mesh: crop the full-res colour and submit it into the
            # same worker-pool task as depth/RVL so all CPU cores encode CTEX
            # in parallel and sender() emits CTEX(fid) right before Frame(fid)
            # (0 ms shutter lag). CCLR colour calib is sent once from here.
            tex_color = None
            tex_crop = None
            if texture["stream"] and align == "color_to_depth" \
                    and irsrc is None:
                try:
                    full_color = cap.color            # (Hc, Wc, 4) BGRA full res
                except Exception:
                    full_color = None
                if full_color is not None:
                    if texture["resend_calib"]:
                        cw, ch = int(full_color.shape[1]), int(full_color.shape[0])
                        cfx, cfy, ccx, ccy, cdist = _read_color_intrinsics(k4a)
                        cR, ct = _depth_to_color_extrinsic(k4a)
                        send_q.put_ctrl(encode_color_calib(
                            sensor_id, cw, ch, cfx, cfy, ccx, ccy, cdist, cR, ct))
                        tex_color_calib = ((cfx, cfy, ccx, ccy, cdist),
                                           (cR, ct), cw, ch)
                        texture["resend_calib"] = False
                    Hc, Wc = int(full_color.shape[0]), int(full_color.shape[1])
                    crop = (0.0, 0.0, 1.0, 1.0)
                    if tex_color_calib is not None and bg.plate is not None:
                        try:
                            bb = _subject_color_bbox(
                                depth, bg.plate, bg.margin, (ifx, ify, icx, icy),
                                tex_color_calib[0], tex_color_calib[1],
                                tex_color_calib[2], tex_color_calib[3])
                            if bb is not None:
                                crop = bb
                        except Exception:
                            crop = (0.0, 0.0, 1.0, 1.0)
                    x0 = min(max(int(crop[0] * Wc), 0), Wc - 1)
                    y0 = min(max(int(crop[1] * Hc), 0), Hc - 1)
                    x1 = min(max(int(math.ceil(crop[2] * Wc)), x0 + 1), Wc)
                    y1 = min(max(int(math.ceil(crop[3] * Hc)), y0 + 1), Hc)
                    tex_color = full_color[y0:y1, x0:x1].copy()
                    tex_crop = (x0 / float(Wc), y0 / float(Hc),
                                x1 / float(Wc), y1 / float(Hc))

            # Snapshot the cached uint16 plate threshold (avoids pickling or
            # converting float32 plate every frame) and hand the stage to the
            # worker pool; sender emits results in submission order.
            p_thresh = bg.threshold_u16()
            if hasattr(cap, "close"):
                cap.close()
            fut = pool.submit(_process_frame_with_ctex, depth, csrc,
                              None, bg.margin, rng["denoise"], s, irsrc,
                              ir_mode["scale"], color_jpeg_quality,
                              rng["erode"], ir_mode["gamma"], p_thresh,
                              tex_color, tex_crop, texture_max_dim,
                              texture["quality"])
            send_q.put_frame((fut, fid, s, td - t_cap_start, ts_ns))
            sent += 1

            # Live orientation or one-shot refresh: re-read the IMU (freshest
            # sample, FIFO drained) and push a fresh gravity vector.
            do_imu_once = imu["once"]
            if do_imu_once or (imu["stream"] and sent % IMU_EVERY == 0):
                imu["once"] = False
                g, raw, g_src = _read_gravity_optical_info(
                    k4a, imu_axes_fn, imu_extrinsic)
                if g is not None:
                    _note_gravity_rotation(g)
                    send_q.put_ctrl(encode_imu(sensor_id, g[0], g[1], g[2]))
                    if do_imu_once or sent % 60 == 0:
                        print("sensor %d: gravity(optical)=(%.3f, %.3f, %.3f) "
                              "[accel raw=(%.2f, %.2f, %.2f), %s]"
                              % (sensor_id, g[0], g[1], g[2],
                                 raw[0], raw[1], raw[2], g_src))
            # (fps/pts stats + profile print now live in the sender thread.)
    finally:
        if pose_proc is not None:
            pose_proc.stop()
        send_q.close()                        # sender exits after the backlog
        sender_t.join(timeout=10.0)
        if sender_t.is_alive():               # wedged mid-sendall (peer stopped
            try:                              # reading): kill the socket under
                sock.shutdown(socket.SHUT_RDWR)   # it so this process can't
            except OSError:                   # hang forever holding the camera
                pass
            sender_t.join(timeout=2.0)
        pool.shutdown()
        try:
            sock.shutdown(socket.SHUT_RDWR)   # wake the control reader + send FIN
        except OSError:
            pass
        sock.close()
        k4a.stop()
    if state["exc"] is not None:
        raise state["exc"]                    # dead socket / worker bug: exit
                                              # nonzero so systemd relaunches
    print("sensor %d: streamed %d frames in %.1fs" % (sensor_id, sent, time.time() - t0))
    return sent


def main():
    ap = argparse.ArgumentParser(description="Azure Kinect capture node")
    ap.add_argument("--host", required=True,
                    help="central recorder IP, or 'auto' to find it on the LAN "
                         "by rig id (survives a changing central DHCP IP)")
    ap.add_argument("--port", type=int, default=9000,
                    help="central TCP port (ignored with --host auto; the "
                         "discovered relay supplies its own port)")
    ap.add_argument("--rig-id", default=discovery.DEFAULT_RIG_ID,
                    help="discovery rig id; must match the relay's --rig-id")
    ap.add_argument("--discovery-port", type=int,
                    default=discovery.DISCOVERY_PORT,
                    help="UDP port for --host auto discovery")
    ap.add_argument("--sensor", type=int, default=0, help="sensor_id 0..N-1")
    ap.add_argument("--device-id", type=int, default=0,
                    help="local USB Azure Kinect device index (default 0)")
    ap.add_argument("--device-serial", default=None,
                    help="match local USB Azure Kinect by hardware serial")
    ap.add_argument("--local-usb", action="store_true",
                    help="run in supervised local USB mode (clean handle close "
                         "on restart, host PC reboot disabled)")
    ap.add_argument("--frames", type=int, default=60, help="0 = until Ctrl-C")
    ap.add_argument("--sync", choices=["standalone", "master", "sub", "auto"],
                    default="standalone",
                    help="wired 3.5 mm sync mode: 'standalone', 'master', "
                         "'sub', or 'auto' (probe SYNC IN / SYNC OUT jacks: "
                         "OUT only=master, IN+OUT=sub 160us, IN only=sub "
                         "320us, none=standalone)")
    ap.add_argument("--sub-delay-us", type=int, default=0,
                    help="subordinate delay off master (stagger IR; e.g. 160*index)")
    ap.add_argument("--sync-timeout", type=float, default=45.0,
                    help="seconds to wait for the first HARDWARE-SYNCED frame "
                         "before falling back to STANDALONE (master/sub only). "
                         "A subordinate blocks on the master's trigger, so a "
                         "lone camera of a synced rig would hang forever — this "
                         "lets you power on just one camera for a bench test "
                         "and still get a stream. Generous by default so a "
                         "slow-booting master isn't dropped on a real rig")
    ap.add_argument("--master-start-delay", type=float, default=8.0,
                    help="seconds a wired-sync MASTER waits before starting "
                         "cameras on boot so simultaneously booting "
                         "subordinates finish arming on SYNC IN first")
    ap.add_argument("--preview-stride", type=int, default=1,
                    help="downsample the streamed cloud by this factor on the node "
                         "(2 = quarter the points; recommended for live preview)")
    ap.add_argument("--profile", action="store_true",
                    help="print per-stage timing (cap/depth/color/send)")
    ap.add_argument("--depth-mode", default="NFOV_UNBINNED",
                    choices=list(camera_modes.DEPTH_MODES),
                    help="initial depth FOV mode (live-changeable from the UI)")
    ap.add_argument("--color-resolution", default="720P",
                    choices=list(camera_modes.COLOR_RESOLUTIONS),
                    help="initial color resolution (live-changeable). Adds real "
                         "colour DETAIL only in depth_to_color (each colour pixel "
                         "is a streamed point) and the future textured mesh; in "
                         "color_to_depth the cloud is depth-grid sized so colour "
                         "is capped at the depth resolution (higher source only "
                         "marginally improves each point's colour — free on the "
                         "wire, no point/RVL change). 1536P (2048x1536, 4:3) "
                         "matches the depth FOV and holds 30 fps; it's the Orin "
                         "profile default so the better renderers have it.")
    ap.add_argument("--camera-fps", type=int, default=30,
                    choices=list(camera_modes.FPS_CHOICES),
                    help="initial fps (auto-clamped per mode)")
    ap.add_argument("--align", default="color_to_depth",
                    choices=list(camera_modes.ALIGN_MODES),
                    help="initial alignment direction (live-changeable)")
    ap.add_argument("--workers", type=int, default=2,
                    help="worker PROCESSES for the mask/RVL/color stage (the "
                         "capture->workers->sender pipeline; processes, not "
                         "threads — CPython's GIL convoys threaded NumPy). "
                         "Raise toward 4 for full-room/unmasked streaming.")
    ap.add_argument("--imu-axes", default=None,
                    help="override the IMU->depth axis map, e.g. '-y,z,-x' (the "
                         "fallback convention); use the logged 'accel raw' to "
                         "diagnose axis/sign if needed")
    ap.add_argument("--imu-extrinsic", dest="imu_extrinsic",
                    action="store_true",
                    help="use pyk4a's factory ACCEL->DEPTH extrinsic (default; "
                         "falls back to '-y,z,-x' if unavailable)")
    ap.add_argument("--no-imu-extrinsic", dest="imu_extrinsic",
                    action="store_false",
                    help="skip pyk4a's factory ACCEL->DEPTH extrinsic and use "
                         "the built-in '-y,z,-x' axis map")
    ap.set_defaults(imu_extrinsic=True)
    ap.add_argument("--rotation", default="auto",
                    choices=("auto", "0", "90", "180", "270"),
                    help="initial clockwise image rotation (deg) to make the "
                         "camera feed upright for pose inference, or 'auto' "
                         "from the IMU (default; live-changeable from the UI)")
    ap.add_argument("--pose-model", default=None,
                    help="single-person MoveNet .onnx: run 2D pose on the color "
                         "image and stream CPOS keypoints (skeletons in the "
                         "viewer + skeleton-tier Rough Align; needs "
                         "'pip install onnxruntime'; see docs/skeleton_pose.md)")
    ap.add_argument("--pose-threads", type=int, default=2,
                    help="onnxruntime intra-op CPU threads (bound so inference "
                         "coexists with the RVL/color workers)")
    ap.add_argument("--pose-min-conf", type=float, default=0.2,
                    help="drop keypoints below this model confidence")
    ap.add_argument("--pose-gate", type=float, default=0.35,
                    help="person gate: mean torso-joint (shoulders+hips) "
                         "confidence required to emit ANYTHING — stops "
                         "skeletons appearing on furniture (raise if ghosts "
                         "persist, lower if your real skeleton drops out)")
    ap.add_argument("--pose-no-smooth", action="store_true",
                    help="disable the One-Euro keypoint smoothing (raw, "
                         "shakier joints)")
    ap.add_argument("--pose-joints", default="minimal",
                    help="'minimal' (head+shoulders+wrists+hips, default), "
                         "'full' (all 17), or a comma list of COCO ids")
    ap.add_argument("--pose-trt", action="store_true",
                    help="run inference through the TensorRT provider with a "
                         "persistent engine cache (first start compiles for "
                         "~1-3 min; later starts are instant). Use when the "
                         "CUDA provider underperforms")
    ap.add_argument("--exposure", type=int, default=None,
                    help="MANUAL colour-camera exposure in µs. The firmware "
                         "snaps this to a step table that DEPENDS ON "
                         "--powerline: the longest 30 fps-safe step is 30000 "
                         "at 50 Hz mains, 33330 at 60 Hz (anything above "
                         "33.3 ms caps the whole synchronized capture below "
                         "30 fps — the node logs the actual value chosen). "
                         "Default = auto exposure, which in a dim view picks "
                         "a step above 33.3 ms and the camera wanders "
                         "24-30 fps. Manual exposure on every node also "
                         "equalises colour across cameras")
    ap.add_argument("--powerline", type=int, choices=(50, 60), default=None,
                    help="mains anti-flicker frequency for the colour camera "
                         "(Europe = 50; SDK default is 60). Sets which "
                         "exposure steps auto-exposure may pick")
    ap.add_argument("--color-jpeg-quality", type=int, default=80,
                    help="JPEG-compress the per-frame foreground colour on "
                         "the node->relay wire (bbox crop of the aligned "
                         "colour image; ~5-8x smaller than the raw RGB "
                         "triples, which are ~75%% of a subject frame). "
                         "Falls back to raw automatically without cv2/Pillow. "
                         "0 = raw triples (old wire). Relay needs cv2 or "
                         "Pillow to decode")
    ap.add_argument("--texture-max-dim", type=int, default=960,
                    help="cap the longest edge (px) of the textured-mesh JPEG "
                         "(the node also crops it to the subject bbox). Lower = "
                         "faster/lighter mesh texture at less facial detail; the "
                         "colour is sampled per-fragment so it stays above the "
                         "depth-grid resolution well below the colour-camera "
                         "res. 0 = crop only, no downscale. Needs cv2 or Pillow")
    ap.add_argument("--setup-fps", type=float, default=0.0,
                    help="OPT-IN throttle for the stream WITHOUT a background "
                         "plate (the full-room 'setup view'): e.g. 2 streams "
                         "the room at 2 fps until subtraction is active, then "
                         "full rate (subject-only = tiny frames) — saves a "
                         "slow link from carrying the full room it can't. "
                         "Default 0 = never throttle. NB first deployment "
                         "shipped default 2 and the pre-capture view read as "
                         "'the Kinects broke' — hence opt-in")
    args = ap.parse_args()
    run(args.host, args.port, args.sensor, args.frames,
        args.sync, args.sub_delay_us,
        args.preview_stride, args.profile,
        depth_mode=args.depth_mode, color_resolution=args.color_resolution,
        fps=args.camera_fps, align=args.align, imu_axes=args.imu_axes,
        imu_extrinsic=args.imu_extrinsic, rig_id=args.rig_id,
        discovery_port=args.discovery_port, workers=args.workers,
        pose_model=args.pose_model, pose_threads=args.pose_threads,
        pose_min_conf=args.pose_min_conf, pose_gate=args.pose_gate,
        pose_smooth=not args.pose_no_smooth, pose_joints=args.pose_joints,
        pose_trt=args.pose_trt, exposure=args.exposure,
        powerline=args.powerline, setup_fps=args.setup_fps,
        color_jpeg_quality=args.color_jpeg_quality,
        sync_timeout=args.sync_timeout,
        texture_max_dim=args.texture_max_dim,
        rotation=args.rotation,
        master_start_delay=args.master_start_delay,
        device_id=args.device_id,
        device_serial=args.device_serial,
        local_usb=args.local_usb)


if __name__ == "__main__":
    main()
