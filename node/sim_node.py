"""
Simulated capture node.

Stands in for a real Jetson/x86 node so the whole spine (protocol -> central
recorder -> web preview) can be built and tested WITHOUT any Azure Kinect
hardware. It synthesizes a masked depth frame (a moving human-ish blob on a
zero background) plus a placeholder color payload, RVL-compresses the depth,
and streams frames to the central recorder using the real wire protocol.

When real hardware lands, this module is replaced by a node that pulls frames
from the Azure Kinect SDK (pyk4a), applies per-view AI matting (RVM/BGMv2),
RVL-encodes the masked depth, and NVENC-encodes color — emitting the exact
same Frame messages, so nothing downstream changes.

Run standalone:
    python -m node.sim_node --host 127.0.0.1 --port 9000 --sensor 0 --frames 30
"""

import argparse
import gzip
import io
import json
import math
import os
import random
import socket
import struct
import threading
import time
from array import array

from protocol import control, discovery, rvl
from protocol.frame import (Frame, encode_calib, encode_imu, encode_extrinsic,
                            encode_pose, encode_color_calib, encode_texture,
                            encode_status, STATUS_BG_CAPTURED,
                            STATUS_ADMIN_RESTARTING, STATUS_ADMIN_REBOOTING)
from node import camera_modes

DEFAULT_W, DEFAULT_H = 640, 576   # Azure Kinect NFOV unbinned depth resolution

# Synthetic gravity (down) unit vector in the depth OPTICAL frame (x right,
# y down, z forward) — a slightly tilted, mostly-upright camera, so the viewer
# shows a non-trivial floor tilt (proving the IMU path end-to-end, no hardware).
SIM_GRAVITY_OPTICAL = (0.15, 0.98, 0.10)
# While IMU streaming is on, the sim wobbles the down vector so you can SEE the
# floor reorient live (mimics physically turning the camera). Cadence in frames.
IMU_EVERY = 10


def color_to_gray(color):
    """IR-colour-mode stand-in (set_ir): collapse each RGB triple to its
    luminance so the payload is grey (R==G==B) — the headless-verifiable
    signature that the browser->relay->node set_ir path ran (the real node
    ships tone-mapped active-IR grey the same way)."""
    out = bytearray(len(color))
    for i in range(0, len(color), 3):
        g = (color[i] * 30 + color[i + 1] * 59 + color[i + 2] * 11) // 100
        out[i] = out[i + 1] = out[i + 2] = g
    return bytes(out)


def synth_frame(width, height, frame_id, sensor_id, stride=1):
    """A moving elliptical blob of smooth valid depth on a zero background, plus
    a depth-aligned RGB payload (one triple per valid pixel, row-major) so the
    color path is exercisable without hardware. When stride>1 the grid is
    generated directly at the downsampled resolution; blob geometry still uses
    original pixel coords so the relay reconstructs the same cloud.

    Returns (depth_array, color_bytes, grid_w, grid_h)."""
    xs = list(range(0, width, stride))
    ys = list(range(0, height, stride))
    gw, gh = len(xs), len(ys)
    depth = array("H", bytes(2 * gw * gh))
    color = bytearray()
    phase = frame_id * 0.1
    cx = width / 2 + math.sin(phase) * width * 0.12
    cy = height / 2 + math.cos(phase) * height * 0.06
    base = 1100 + sensor_id * 40  # each sensor sees the subject at a slight offset
    jit = random.Random(frame_id * 131 + sensor_id)
    rx, ry = width * 0.25, height * 0.34
    for gy, y in enumerate(ys):
        for gx, x in enumerate(xs):
            nx, ny = (x - cx) / rx, (y - cy) / ry
            r2 = nx * nx + ny * ny
            if r2 < 1.0:
                z = base + int(260 * math.sqrt(r2)) + jit.randint(0, 3)
                depth[gy * gw + gx] = z
                # simple gradient so the cloud isn't a flat color
                color += bytes((int(255 * x / width),
                                int(255 * y / height),
                                int(255 * (1.0 - min(1.0, r2)))))
    return depth, bytes(color), gw, gh


# --- Ball mode (rig-calibration testing, no hardware) ----------------------
# With --ball R (+ --pose "yaw,x,y,z"), the sim stops emitting the blob and
# instead ray-renders a small sphere moving through a WORLD-frame trajectory,
# as seen from this sensor's known pose. Run several sim nodes with different
# poses against one relay and every rig-calibration stage is testable
# headlessly: the solved transforms must recover the poses. The trajectory is
# a function of WALL CLOCK time so separate node processes agree on where the
# ball is (like a real shared ball).

def parse_pose(spec):
    """'yaw_deg,x,y,z[,pitch_deg[,roll_cw_deg]]' -> (R (3x3 rows), t): this
    sensor's view->world pose (R = R_y(yaw)·R_x(pitch)·R_z(-roll_cw), position
    in metres). Optional pitch tips the camera; optional roll_cw rolls it
    clockwise as seen from behind (e.g. 90 or -90 for vertical mounting).
    Identity: '0,0,0,0'."""
    parts = [float(p) for p in spec.split(",")]
    if len(parts) not in (4, 5, 6):
        raise ValueError(
            "--pose wants 'yaw_deg,x,y,z[,pitch_deg[,roll_cw_deg]]', got %r"
            % (spec,))
    yaw, x, y, z = parts[:4]
    pitch = parts[4] if len(parts) >= 5 else 0.0
    roll_cw = parts[5] if len(parts) == 6 else 0.0
    a, b, g = math.radians(yaw), math.radians(pitch), math.radians(roll_cw)
    cy_, sy_ = math.cos(a), math.sin(a)
    cx_, sx_ = math.cos(b), math.sin(b)
    # R_yp = R_y(yaw) · R_x(pitch), rows.
    r00, r01, r02 = cy_, sy_ * sx_, sy_ * cx_
    r10, r11, r12 = 0.0, cx_, -sx_
    r20, r21, r22 = -sy_, cy_ * sx_, cy_ * cx_
    if roll_cw == 0.0:
        return ((r00, r01, r02), (r10, r11, r12), (r20, r21, r22)), (x, y, z)
    # Multiply on the right by R_z(-roll_cw) = [[cr, sr, 0], [-sr, cr, 0], [0, 0, 1]].
    cr, sr = math.cos(g), math.sin(g)
    return ((r00 * cr - r01 * sr, r00 * sr + r01 * cr, r02),
            (r10 * cr - r11 * sr, r10 * sr + r11 * cr, r12),
            (r20 * cr - r21 * sr, r20 * sr + r21 * cr, r22)), (x, y, z)


def world_to_view(R, t, p):
    """view = R^T · (p - t) for a view->world pose (R rows, t)."""
    dx, dy, dz = p[0] - t[0], p[1] - t[1], p[2] - t[2]
    return (R[0][0] * dx + R[1][0] * dy + R[2][0] * dz,
            R[0][1] * dx + R[1][1] * dy + R[2][1] * dz,
            R[0][2] * dx + R[1][2] * dy + R[2][2] * dz)


def ball_world_pos(now):
    """The shared ball trajectory (world frame, metres): a slow Lissajous wave
    through the capture volume around the subject spot (z ~ -1.3)."""
    return (0.55 * math.sin(2 * math.pi * now / 7.3),
            0.35 * math.sin(2 * math.pi * now / 11.9),
            -1.3 + 0.40 * math.sin(2 * math.pi * now / 9.1))


# COCO joint ids used by the synthetic skeleton (a subset is plenty).
_SKEL_NOSE, _SKEL_LSHO, _SKEL_RSHO = 0, 5, 6
_SKEL_LWRI, _SKEL_RWRI, _SKEL_LHIP, _SKEL_RHIP = 9, 10, 11, 12
_SKEL_LANK, _SKEL_RANK = 15, 16


def skeleton_world_joints(now):
    """A synthetic person (world frame, metres): pelvis wanders slowly through
    the volume while one arm waves — enough articulation that per-joint tracks
    are non-degenerate. Wall-clock-driven so all sim sensors agree.
    Returns {joint_id: (x, y, z)}."""
    cx = 0.45 * math.sin(2 * math.pi * now / 13.0)
    cz = -1.3 + 0.35 * math.sin(2 * math.pi * now / 17.0)
    cy = 0.95                                  # pelvis height over floor-ish
    wave = 0.25 * math.sin(2 * math.pi * now / 2.6)
    return {
        _SKEL_NOSE: (cx, cy + 0.65, cz),
        _SKEL_LSHO: (cx - 0.20, cy + 0.45, cz),
        _SKEL_RSHO: (cx + 0.20, cy + 0.45, cz),
        _SKEL_LWRI: (cx - 0.38, cy + 0.10 + wave, cz + 0.10),
        _SKEL_RWRI: (cx + 0.38, cy + 0.05, cz + 0.05),
        _SKEL_LHIP: (cx - 0.12, cy, cz),
        _SKEL_RHIP: (cx + 0.12, cy, cz),
        _SKEL_LANK: (cx - 0.15, cy - 0.90, cz),
        _SKEL_RANK: (cx + 0.15, cy - 0.90, cz),
    }


def project_keypoints(joints_world, pose, width, height):
    """World-frame joints -> CPOS keypoints for a sensor at `pose` (view->world
    R rows, t): (joint_id, u, v, z_m, conf), u/v in FULL-RES pixel coords on
    the synthetic pinhole grid, z the true optical depth in metres — exactly
    what a real node ships after 2D pose + a depth lookup. Off-frame joints
    are dropped (a real model wouldn't see them either)."""
    R, t = pose
    fx = (width / 2.0) / math.tan(math.radians(75.0) / 2.0)
    cx, cy = width / 2.0, height / 2.0
    out = []
    for jid, pw in joints_world.items():
        vx, vy, vz = world_to_view(R, t, pw)
        xo, yo, zo = vx, -vy, -vz              # view -> optical
        if zo <= 0.2:
            continue
        u = cx + fx * xo / zo
        v = cy + fx * yo / zo
        if not (0 <= u < width and 0 <= v < height):
            continue
        out.append((jid, u, v, zo, 0.9))
    return out


def synth_ball_frame(width, height, frame_id, ball_view, radius, stride=1,
                     pose=None, floor=None):
    """Ray-render a sphere (center `ball_view` in the VIEW frame: x right,
    y up, z toward viewer) into a strided depth grid + aligned color payload,
    using the same synthetic pinhole intrinsics send_calib() announces.

    With `pose` (view->world R,t) and `floor` (a world-frame floor height in
    metres), also renders the floor plane world_y = floor as seen from this
    pose — so a posed multi-sensor sim rig exercises per-sensor floor leveling
    (each camera sees the SAME world floor at its own tilt). The color payload
    is emitted in row-major valid-pixel order, matching the depth mask.
    Returns (depth_array, color_bytes, grid_w, grid_h)."""
    xs = list(range(0, width, stride))
    ys = list(range(0, height, stride))
    gw, gh = len(xs), len(ys)
    depth = array("H", bytes(2 * gw * gh))
    color = bytearray()
    fx = (width / 2.0) / math.tan(math.radians(75.0) / 2.0)
    cx, cy = width / 2.0, height / 2.0
    # view -> optical (x right, y down, z forward): the relay flips y,z back.
    cox, coy, coz = ball_view[0], -ball_view[1], -ball_view[2]
    ball_visible = coz > radius + 0.05          # else behind/on the camera
    # Ball projection bounds (pure Python: keep the sphere scan tight).
    if ball_visible:
        pr = fx * radius / (coz - radius) + 2 * stride
        u0, u1 = cx + fx * cox / coz - pr, cx + fx * cox / coz + pr
        v0, v1 = cy + fx * coy / coz - pr, cy + fx * coy / coz + pr
        c2r2 = cox * cox + coy * coy + coz * coz - radius * radius
    do_floor = pose is not None and floor is not None
    if do_floor:
        R, t = pose
        # The ray's world-y rate is linear in (rx, ry): (R·d_view)_y uses
        # R's row 1 (d_view = (rx, -ry, -1) for optical ray (rx, ry, 1)).
        r10, r11, r12 = R[1][0], R[1][1], R[1][2]
        ty = t[1]
    jit = random.Random(frame_id * 131)
    for gy, y in enumerate(ys):
        ry = (y - cy) / fx
        for gx, x in enumerate(xs):
            rx = (x - cx) / fx
            z_ball = None
            if ball_visible and v0 <= y <= v1 and u0 <= x <= u1:
                dc = rx * cox + ry * coy + coz     # d·c for ray d=(rx,ry,1)
                dd = rx * rx + ry * ry + 1.0       # |d|^2
                disc = dc * dc - dd * c2r2
                if disc > 0.0:
                    z_ball = (dc - math.sqrt(disc)) / dd  # nearest hit (m)
            z_floor = None
            if do_floor:
                # view dir for optical ray (rx,ry,1) is (rx,-ry,-1); its
                # world-y rate: (R·(rx,-ry,-1))_y = r10·rx - r11·ry - r12.
                dy = r10 * rx - r11 * ry - r12
                if dy < -1e-6:                     # ray heads downward
                    zf = (floor - ty) / dy
                    if 0.25 < zf < 6.0:
                        z_floor = zf
            z = z_ball if z_floor is None else (
                z_floor if z_ball is None else min(z_ball, z_floor))
            if z is None:
                continue
            depth[gy * gw + gx] = max(1, int(z * 1000) + jit.randint(0, 2))
            color += bytes((240, 240, 200) if z == z_ball
                           else (90, 90, 100))     # pale ball / grey floor
    return depth, bytes(color), gw, gh


# --- K4AS v1 replay mode (real/synthetic Azure Kinect dataset, no hardware) --
# Keeps numpy and Pillow lazily imported so plain synthetic sim_node stays
# stdlib-only and Python 3.6-safe on the Jetson Nano.

_K4AS_HEADER = struct.Struct("<4sIIIII")
_K4AS_FRAME_HEADER = struct.Struct("<IIHHHH")

# Active-IR tone-map constants matching node/kinect_node.py.
IR_BLACK_PERCENTILE = 5.0
IR_WHITE_PERCENTILE = 99.0
IR_SCALE_EMA = 0.1
IR_SCALE_FLOOR = 200.0
IR_MIN_SPAN = 64.0
IR_DEFAULT_GAMMA = 0.7

# Map Azure Kinect / calibration.json skeleton joint names onto COCO-17 ids.
# NOSE wins over HEAD when both exist.
_K4A_TO_COCO17 = {
    "HEAD": 0,
    "NOSE": 0,
    "EYE_LEFT": 1,
    "EYE_RIGHT": 2,
    "EAR_LEFT": 3,
    "EAR_RIGHT": 4,
    "SHOULDER_LEFT": 5,
    "SHOULDER_RIGHT": 6,
    "ELBOW_LEFT": 7,
    "ELBOW_RIGHT": 8,
    "WRIST_LEFT": 9,
    "WRIST_RIGHT": 10,
    "HIP_LEFT": 11,
    "HIP_RIGHT": 12,
    "KNEE_LEFT": 13,
    "KNEE_RIGHT": 14,
    "ANKLE_LEFT": 15,
    "ANKLE_RIGHT": 16,
}

_PIL_CACHE = {"tried": False, "Image": None, "warned": False}


def _get_pil_image():
    if not _PIL_CACHE["tried"]:
        _PIL_CACHE["tried"] = True
        try:
            from PIL import Image
            _PIL_CACHE["Image"] = Image
        except ImportError:
            _PIL_CACHE["Image"] = None
    return _PIL_CACHE["Image"]


def decode_k4as(data, cam_index=None):
    """Decode a K4AS v1 planar scanline-RLE binary buffer (matching
    k4a_data.js decodeK4as). Uses wrapping uint16 delta decoding
    `(prev + delta) & 0xFFFF` for `clean_mm` and `ir16`.

    When `cam_index` is given (0 <= cam_index < n_cams), only that camera is
    decoded and other camera slots in `frames[fi]` are None (saves time/RAM
    when running one sim_node process per sensor).
    """
    import numpy as np

    buf = bytes(data) if not isinstance(data, (bytes, bytearray, memoryview)) else data
    total = len(buf)
    if total < _K4AS_HEADER.size:
        raise ValueError("K4AS buffer too short (%d bytes)" % total)
    magic, version, n_cams, n_frames, width, height = _K4AS_HEADER.unpack_from(
        buf, 0)
    if magic != b"K4AS":
        raise ValueError("Invalid K4AS magic header: %r" % (magic,))
    if version != 1:
        raise ValueError("Unsupported K4AS version: %d" % version)
    if cam_index is not None and not (0 <= cam_index < n_cams):
        raise ValueError("cam_index %d out of range for %d cameras"
                         % (cam_index, n_cams))

    off = _K4AS_HEADER.size
    frames = []
    for fi in range(n_frames):
        cam_frames = []
        for ci in range(n_cams):
            if off + _K4AS_FRAME_HEADER.size > total:
                raise ValueError(
                    "Truncated K4AS frame header at frame=%d, cam=%d"
                    % (fi, ci))
            count, n_runs, umin, vmin, umax, vmax = (
                _K4AS_FRAME_HEADER.unpack_from(buf, off))
            off += _K4AS_FRAME_HEADER.size
            payload_bytes = n_runs * 6 + count * 10
            if off + payload_bytes > total:
                raise ValueError(
                    "Truncated K4AS payload at frame=%d, cam=%d" % (fi, ci))
            if cam_index is not None and ci != cam_index:
                off = (off + payload_bytes + 3) & ~3
                cam_frames.append(None)
                continue

            rv = np.frombuffer(buf, dtype="<u2", count=n_runs, offset=off)
            off += n_runs * 2
            ru0 = np.frombuffer(buf, dtype="<u2", count=n_runs, offset=off)
            off += n_runs * 2
            rlen = np.frombuffer(buf, dtype="<u2", count=n_runs, offset=off)
            off += n_runs * 2

            rlen_i = rlen.astype(np.int64)
            if n_runs > 0:
                if (np.any(rv >= height)
                        or np.any(ru0.astype(np.int64) + rlen_i > width)):
                    raise ValueError(
                        "Invalid K4AS scanline run at frame=%d, cam=%d"
                        % (fi, ci))
            got = int(rlen_i.sum())
            if got != count:
                raise ValueError(
                    "K4AS run length mismatch at frame=%d, cam=%d: "
                    "got %d, expected %d" % (fi, ci, got, count))

            if count > 0:
                v = np.repeat(rv, rlen_i).astype(np.uint16, copy=False)
                starts = np.cumsum(rlen_i) - rlen_i
                rel = np.arange(count, dtype=np.int64) - np.repeat(
                    starts, rlen_i)
                u = (np.repeat(ru0.astype(np.int64), rlen_i) + rel).astype(
                    np.uint16)
            else:
                u = np.empty(0, dtype=np.uint16)
                v = np.empty(0, dtype=np.uint16)

            d_clean = np.frombuffer(buf, dtype="<i2", count=count, offset=off)
            off += count * 2
            d_noise = np.frombuffer(buf, dtype="<i2", count=count, offset=off)
            off += count * 2
            d_ir = np.frombuffer(buf, dtype="<i2", count=count, offset=off)
            off += count * 2

            # Wrapping uint16 delta: (prev + delta) & 0xFFFF matches cumulative
            # sum in int64 masked to 16 bits (two's complement).
            clean_mm = (np.cumsum(d_clean, dtype=np.int64) & 0xFFFF).astype(
                np.uint16)
            noise_delta_mm = np.array(d_noise, dtype=np.int16, copy=True)
            ir16 = (np.cumsum(d_ir, dtype=np.int64) & 0xFFFF).astype(np.uint16)

            r = np.frombuffer(buf, dtype=np.uint8, count=count, offset=off)
            g = np.frombuffer(buf, dtype=np.uint8, count=count,
                              offset=off + count)
            b = np.frombuffer(buf, dtype=np.uint8, count=count,
                              offset=off + count * 2)
            flags = np.array(
                np.frombuffer(buf, dtype=np.uint8, count=count,
                              offset=off + count * 3),
                dtype=np.uint8, copy=True)
            off += count * 4
            rgb = np.stack((r, g, b), axis=-1).astype(np.uint8, copy=False)

            # Advance past 4-byte alignment padding.
            off = (off + 3) & ~3

            cam_frames.append({
                "width": width,
                "height": height,
                "count": count,
                "umin": umin,
                "vmin": vmin,
                "umax": umax,
                "vmax": vmax,
                "u": u,
                "v": v,
                "clean_mm": clean_mm,
                "noise_delta_mm": noise_delta_mm,
                "ir16": ir16,
                "rgb": rgb,
                "flags": flags,
            })
        frames.append(cam_frames)

    return {
        "version": version,
        "n_cams": n_cams,
        "n_frames": n_frames,
        "width": width,
        "height": height,
        "frames": frames,
    }


def load_k4as(path, cam_index=None, wrap_cam=False):
    """Read a gzipped or raw K4AS v1 file from disk and decode it."""
    with open(path, "rb") as f:
        raw = f.read()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    if cam_index is not None and wrap_cam and len(raw) >= _K4AS_HEADER.size:
        n_cams = _K4AS_HEADER.unpack_from(raw, 0)[2]
        if n_cams > 0:
            cam_index = int(cam_index) % n_cams
    return decode_k4as(raw, cam_index=cam_index)


def k4as_mode_intrinsics(cam_cfg, mode_name="NFOV_UNBINNED"):
    """Extract (w, h, fx, fy, cx, cy, dist8, metric_radius) from a camera entry
    in calibration.json. `dist8` is in OpenCV order
    (k1, k2, p1, p2, k3, k4, k5, k6), NOT k4a's p2-before-p1 order."""
    mode = cam_cfg["modes"][mode_name]
    p = mode["parameters"]
    dist = (
        float(p.get("k1", 0.0)),
        float(p.get("k2", 0.0)),
        float(p.get("p1", 0.0)),
        float(p.get("p2", 0.0)),
        float(p.get("k3", 0.0)),
        float(p.get("k4", 0.0)),
        float(p.get("k5", 0.0)),
        float(p.get("k6", 0.0)),
    )
    return (
        int(mode["resolution_width"]),
        int(mode["resolution_height"]),
        float(p["fx"]),
        float(p["fy"]),
        float(p["cx"]),
        float(p["cy"]),
        dist,
        float(mode.get("metric_radius", 1.74)),
    )


def k4as_calib_to_rig(calib_data, num_sensors=None):
    """Convert K4AS calibration.json `depth_to_world` extrinsics into a
    crypt-capture rig solution dict ({sid: {R, t, rms, pairs}}) where
    R_rig = R_d2w @ diag(1, -1, -1) and t_rig = t_d2w (view -> world)."""
    cameras = calib_data.get("cameras") or []
    if not cameras:
        raise ValueError("calibration.json contains no cameras")
    n = len(cameras) if num_sensors is None else int(num_sensors)
    sol = {}
    for sid in range(n):
        ext = cameras[sid % len(cameras)]["extrinsics"]
        r = [float(v) for v in ext["depth_to_world_R"]]
        t = [float(v) for v in ext["depth_to_world_t_m"]]
        # Right-multiplying by diag(1, -1, -1) negates columns 1 and 2.
        r_rig = [
            [r[0], -r[1], -r[2]],
            [r[3], -r[4], -r[5]],
            [r[6], -r[7], -r[8]],
        ]
        sol[sid] = {"R": r_rig, "t": t[:3], "rms": 0.0, "pairs": 0}
    return sol


def ir16_to_gray(vals, black, white, gamma=IR_DEFAULT_GAMMA):
    """Map uint16 active-IR samples to uint8 grey via p5/p99 stretch + gamma."""
    import numpy as np

    w = max(float(white), IR_SCALE_FLOOR)
    b = min(max(float(black), 0.0), w - IR_MIN_SPAN)
    t = np.clip((vals.astype(np.float32) - b) / (w - b), 0.0, 1.0)
    return (np.power(t, float(gamma)) * 255.0).astype(np.uint8)


def _bleed_rgb_edges(rgb, mask, iters=2):
    """Copy valid RGB outward by `iters` 4-neighbour pixels into invalid holes
    so bilinear texture sampling on mesh silhouettes avoids black fringes."""
    import numpy as np

    out = rgb.copy()
    m = mask.copy()
    for _ in range(iters):
        acc = np.zeros(out.shape, dtype=np.uint16)
        cnt = np.zeros(m.shape, dtype=np.uint8)
        m_u8 = m.astype(np.uint8)
        acc[1:, :] += out[:-1, :] * m_u8[:-1, :, None]
        cnt[1:, :] += m_u8[:-1, :]
        acc[:-1, :] += out[1:, :] * m_u8[1:, :, None]
        cnt[:-1, :] += m_u8[1:, :]
        acc[:, 1:] += out[:, :-1] * m_u8[:, :-1, None]
        cnt[:, 1:] += m_u8[:, :-1]
        acc[:, :-1] += out[:, 1:] * m_u8[:, 1:, None]
        cnt[:, :-1] += m_u8[:, 1:]
        fill = (~m) & (cnt > 0)
        if not fill.any():
            break
        out[fill] = (acc[fill] // cnt[fill, None]).astype(np.uint8)
        m |= fill
    return out


def encode_cropped_jpeg(rgb_grid, valid_mask, quality=85, pad=0.08):
    """Crop an aligned (H, W, 3) uint8 RGB image to `valid_mask`'s bounding box
    padded by `pad` (fraction of full image) and JPEG-encode it with Pillow.

    Returns (jpeg_bytes, crop_w, crop_h, (u0, v0, u1, v1)), or None when there
    are no valid pixels or Pillow is unavailable.
    """
    import numpy as np

    Image = _get_pil_image()
    if Image is None:
        if not _PIL_CACHE["warned"]:
            _PIL_CACHE["warned"] = True
            print("sim_node: Pillow not installed; skipping K4AS CTEX JPEG")
        return None
    vs, us = np.nonzero(valid_mask)
    if vs.size == 0:
        return None
    h, w = rgb_grid.shape[:2]
    u0 = max(0.0, float(us.min()) / float(w) - pad)
    v0 = max(0.0, float(vs.min()) / float(h) - pad)
    u1 = min(1.0, float(us.max() + 1) / float(w) + pad)
    v1 = min(1.0, float(vs.max() + 1) / float(h) + pad)
    x0 = min(max(int(u0 * w), 0), w - 1)
    y0 = min(max(int(v0 * h), 0), h - 1)
    x1 = min(max(int(math.ceil(u1 * w)), x0 + 1), w)
    y1 = min(max(int(math.ceil(v1 * h)), y0 + 1), h)
    sub_mask = valid_mask[y0:y1, x0:x1]
    sub_rgb = _bleed_mean_fill_rgb(
        rgb_grid[y0:y1, x0:x1], sub_mask, iters=2)
    buf = io.BytesIO()
    q = max(1, min(100, int(quality)))
    Image.fromarray(sub_rgb, "RGB").save(buf, format="JPEG", quality=q)
    crop = (x0 / float(w), y0 / float(h), x1 / float(w), y1 / float(h))
    return buf.getvalue(), x1 - x0, y1 - y0, crop


def _bleed_mean_fill_rgb(rgb_crop, mask_crop, iters=2):
    """Fill non-subject pixels in an RGB crop with `iters` passes of 4-neighbor
    edge bleed followed by the foreground mean RGB. Uses the GIL-releasing C
    fast-path (`protocol._fast_rvl.c:bleed_mean_fill_c`) when available so
    sim_node never needs to import pyk4a/kinect_node, with a pure-NumPy
    fallback otherwise."""
    import numpy as np

    h, w = int(rgb_crop.shape[0]), int(rgb_crop.shape[1])
    if h == 0 or w == 0:
        return np.zeros((h, w, 3), dtype=np.uint8)
    lib = rvl.get_fast_lib()
    if lib is not None:
        src = rgb_crop
        if src.dtype != np.uint8 or src.strides[0] < 0 or src.strides[1] < 0:
            src = np.ascontiguousarray(src, dtype=np.uint8)
        msk = (mask_crop.view(np.uint8) if mask_crop.dtype == np.bool_
               else mask_crop)
        if msk.dtype != np.uint8 or msk.strides[0] < 0 or msk.strides[1] < 0:
            msk = np.ascontiguousarray(msk, dtype=np.uint8)
        out = np.empty((h, w, 3), dtype=np.uint8)
        rc = lib.bleed_mean_fill_c(
            src.ctypes.data, int(src.strides[0]), int(src.strides[1]), 0,
            msk.ctypes.data, int(msk.strides[0]), int(msk.strides[1]),
            w, h, int(iters), 0, out.ctypes.data)
        if rc == 0:
            return out

    m = mask_crop.astype(np.bool_, copy=True)
    if not m.any():
        return np.zeros((h, w, 3), dtype=np.uint8)
    mean_c = np.rint(rgb_crop[m].mean(axis=0)).astype(np.uint8)
    base = np.where(m[:, :, None], rgb_crop, 0).astype(np.uint8)
    out = _bleed_rgb_edges(base, m, iters=iters)
    if not m.all():
        still = (~m) & (out[:, :, 0] == 0) & (out[:, :, 1] == 0) & (
            out[:, :, 2] == 0)
        if still.any():
            out[still] = mean_c
    return out


def encode_color_bbox_jpeg(rgb_grid, valid_mask, quality=80):
    """Encode an aligned (H, W, 3) uint8 RGB image cropped to `valid_mask`'s
    tight bounding box as `<HHHH> (x0, y0, bw, bh) + JPEG` (FLAG_COLOR_JPEG
    wire payload) using 2px edge-bleed + mean foreground fill.

    Returns bytes on success, or None if `valid_mask` is empty or Pillow is
    unavailable (caller falls back to raw RGB triples)."""
    import numpy as np

    Image = _get_pil_image()
    if Image is None:
        return None
    rows = np.flatnonzero(valid_mask.any(axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(valid_mask.any(axis=0))
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    filled = _bleed_mean_fill_rgb(
        rgb_grid[y0:y1, x0:x1], valid_mask[y0:y1, x0:x1], iters=2)
    buf = io.BytesIO()
    q = max(1, min(100, int(quality)))
    Image.fromarray(filled, "RGB").save(buf, format="JPEG", quality=q)
    return struct.pack("<HHHH", x0, y0, x1 - x0, y1 - y0) + buf.getvalue()


def _bin_2x2(depth, rgb, ir):
    """2x2 downsample aligned (depth, rgb, ir) grids, averaging only valid
    pixels within 40 mm of each block's nearest valid depth to avoid creating
    flying pixels across silhouette edges."""
    import numpy as np

    h, w = depth.shape
    bh, bw = h // 2, w // 2
    d4 = depth[:bh * 2, :bw * 2].reshape(bh, 2, bw, 2)
    valid = d4 > 0
    d_inf = np.where(valid, d4.astype(np.int32), 1 << 30)
    d_min = d_inf.min(axis=(1, 3), keepdims=True)
    keep = valid & (d_inf <= d_min + 40)
    cnt = keep.sum(axis=(1, 3))
    has = cnt > 0
    denom = np.maximum(cnt, 1).astype(np.uint32)
    k_u32 = keep.astype(np.uint32)
    d_out = np.where(
        has, (d4.astype(np.uint32) * k_u32).sum(axis=(1, 3)) // denom, 0
    ).astype(np.uint16)
    ir4 = ir[:bh * 2, :bw * 2].reshape(bh, 2, bw, 2)
    ir_out = np.where(
        has, (ir4.astype(np.uint32) * k_u32).sum(axis=(1, 3)) // denom, 0
    ).astype(np.uint16)
    rgb4 = rgb[:bh * 2, :bw * 2].reshape(bh, 2, bw, 2, 3)
    rgb_out = np.where(
        has[:, :, None],
        (rgb4.astype(np.uint32) * k_u32[:, :, :, :, None]).sum(axis=(1, 3))
        // denom[:, :, None],
        0,
    ).astype(np.uint8)
    return d_out, rgb_out, ir_out


def _build_k4as_floor(intr, r_d2w, t_d2w):
    """Precompute a synthetic flat y=0 floor plane (depth_mm, rgb, ir) in the
    camera's distorted depth grid using iterative Brown-Conrady undistortion."""
    import numpy as np

    w, h, fx, fy, cx, cy, dist, metric_radius = intr
    k1, k2, p1, p2, k3, k4, k5, k6 = dist
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float64),
                         np.arange(h, dtype=np.float64))
    xd = (uu - cx) / fx
    yd = (vv - cy) / fy
    rx, ry = xd.copy(), yd.copy()
    for _ in range(8):
        r2 = rx * rx + ry * ry
        radial = ((1.0 + r2 * (k1 + r2 * (k2 + r2 * k3)))
                  / (1.0 + r2 * (k4 + r2 * (k5 + r2 * k6))))
        dx = 2.0 * p1 * rx * ry + p2 * (r2 + 2.0 * rx * rx)
        dy_t = p1 * (r2 + 2.0 * ry * ry) + 2.0 * p2 * rx * ry
        rx = (xd - dx) / radial
        ry = (yd - dy_t) / radial

    r_mat = np.asarray(r_d2w, dtype=np.float64).reshape(3, 3)
    t_vec = np.asarray(t_d2w, dtype=np.float64).reshape(3)
    dy = r_mat[1, 0] * rx + r_mat[1, 1] * ry + r_mat[1, 2]
    ok = (np.isfinite(rx) & np.isfinite(ry)
          & (rx * rx + ry * ry <= metric_radius * metric_radius)
          & (dy < -1e-6))
    safe_dy = np.where(ok, dy, -1.0)
    z = -t_vec[1] / safe_dy
    ok &= (z >= 0.5) & (z <= 3.8)
    wx = t_vec[0] + z * (r_mat[0, 0] * rx + r_mat[0, 1] * ry + r_mat[0, 2])
    wz = t_vec[2] + z * (r_mat[2, 0] * rx + r_mat[2, 1] * ry + r_mat[2, 2])
    ok &= (wx * wx + wz * wz <= 3.0 * 3.0)

    depth_mm = np.zeros((h, w), dtype=np.uint16)
    depth_mm[ok] = np.clip(np.rint(z[ok] * 1000.0), 1, 65535).astype(np.uint16)
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    if ok.any():
        tile_ok = ((np.floor(wx[ok] * 2.0).astype(np.int32)
                    + np.floor(wz[ok] * 2.0).astype(np.int32)) & 1) == 0
        floor_rgb = np.empty((int(ok.sum()), 3), dtype=np.uint8)
        floor_rgb[tile_ok] = (72, 78, 88)
        floor_rgb[~tile_ok] = (88, 95, 108)
        rgb[ok] = floor_rgb
    ir = np.zeros((h, w), dtype=np.uint16)
    ir[ok] = np.clip(2800.0 / np.maximum(z[ok] * z[ok], 0.25),
                     250.0, 4000.0).astype(np.uint16)
    return depth_mm, rgb, ir


def project_k4as_keypoints(joints_world, r_d2w, t_d2w, intr, conf=0.92):
    """Project world-frame {coco_jid: (x, y, z)} joints into the distorted
    depth-camera grid via depth_to_world inverse + forward Brown-Conrady."""
    w, h, fx, fy, cx, cy, dist, _mr = intr
    k1, k2, p1, p2, k3, k4, k5, k6 = dist
    r00, r01, r02, r10, r11, r12, r20, r21, r22 = r_d2w
    tx, ty, tz = t_d2w
    out = []
    for jid in sorted(joints_world):
        pw = joints_world[jid]
        dx, dy, dz = pw[0] - tx, pw[1] - ty, pw[2] - tz
        # p_opt = R_d2w^T * (p_w - t_d2w)
        xo = r00 * dx + r10 * dy + r20 * dz
        yo = r01 * dx + r11 * dy + r21 * dz
        zo = r02 * dx + r12 * dy + r22 * dz
        if zo <= 0.2:
            continue
        x = xo / zo
        y = yo / zo
        r2 = x * x + y * y
        denom = 1.0 + r2 * (k4 + r2 * (k5 + r2 * k6))
        if abs(denom) < 1e-9:
            continue
        radial = (1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))) / denom
        xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        u = fx * xd + cx
        v = fy * yd + cy
        if 0.0 <= u < w and 0.0 <= v < h:
            out.append((int(jid), float(u), float(v), float(zo), float(conf)))
    return out


class K4asReplay(object):
    """Holds one camera's decoded K4AS v1 sequence and calibration metadata."""

    def __init__(self, k4as_path, calib_path, sensor_id, cam_index=None,
                 with_floor=False):
        with open(calib_path, "r", encoding="utf-8") as f:
            calib = json.load(f)
        cameras = calib.get("cameras") or []
        if not cameras:
            raise ValueError("no cameras in %s" % calib_path)
        req_idx = sensor_id if cam_index is None else int(cam_index)
        ds = load_k4as(k4as_path, cam_index=req_idx, wrap_cam=True)
        self.n_cams = ds["n_cams"]
        self.cam_index = req_idx % self.n_cams
        self.n_frames = ds["n_frames"]
        self.frames = [fr[self.cam_index] for fr in ds["frames"]]
        self.cam_cfg = cameras[self.cam_index % len(cameras)]
        ext = self.cam_cfg["extrinsics"]
        self.r_d2w = tuple(float(v) for v in ext["depth_to_world_R"])
        self.t_d2w = tuple(float(v) for v in ext["depth_to_world_t_m"])
        # Gravity (down) in depth optical frame: R_d2w^T @ [0, -1, 0].
        gx, gy, gz = -self.r_d2w[3], -self.r_d2w[4], -self.r_d2w[5]
        mag = math.sqrt(gx * gx + gy * gy + gz * gz) or 1.0
        self.gravity_optical = (gx / mag, gy / mag, gz / mag)
        self.with_floor = bool(with_floor)
        self._intr_cache = {}
        self._floor_cache = {}
        self._skel_frames = self._parse_skeleton(calib.get("skeleton"))
        self.ir_levels = None

    @staticmethod
    def _parse_skeleton(skel):
        if not isinstance(skel, dict):
            return None
        names = skel.get("joints")
        frames = skel.get("frames")
        if not names or not frames:
            return None
        # Prefer NOSE over HEAD if both appear in joint list.
        idx_to_coco = {}
        has_nose = "NOSE" in names
        for idx, name in enumerate(names):
            if name == "HEAD" and has_nose:
                continue
            jid = _K4A_TO_COCO17.get(name)
            if jid is not None:
                idx_to_coco[idx] = jid
        if not idx_to_coco:
            return None
        out = []
        for fr in frames:
            joints = {}
            for idx, jid in idx_to_coco.items():
                if idx < len(fr) and len(fr[idx]) >= 3:
                    p = fr[idx]
                    joints[jid] = (float(p[0]), float(p[1]), float(p[2]))
            out.append(joints)
        return out

    def resolve_mode(self, depth_mode):
        modes = self.cam_cfg.get("modes", {})
        if depth_mode in modes:
            return depth_mode
        if "2X2BINNED" in str(depth_mode) and "NFOV_2X2BINNED" in modes:
            return "NFOV_2X2BINNED"
        return "NFOV_UNBINNED"

    def intrinsics(self, mode_name="NFOV_UNBINNED"):
        mode_name = self.resolve_mode(mode_name)
        if mode_name not in self._intr_cache:
            self._intr_cache[mode_name] = k4as_mode_intrinsics(
                self.cam_cfg, mode_name)
        return self._intr_cache[mode_name]

    def _floor(self, mode_name):
        if mode_name not in self._floor_cache:
            self._floor_cache[mode_name] = _build_k4as_floor(
                self.intrinsics(mode_name), self.r_d2w, self.t_d2w)
        return self._floor_cache[mode_name]

    def build_frame(self, frame_idx, mode_name="NFOV_UNBINNED", stride=1,
                    bg_active=False, denoise=0, erode_px=0,
                    ir_on=False, ir_gamma=IR_DEFAULT_GAMMA,
                    want_texture=False, tex_quality=85):
        """Render one K4AS frame into (depth_u16, color_bytes, gw, gh, tex)."""
        import numpy as np
        from node.background import denoise_mask, erode_mask

        mode_name = self.resolve_mode(mode_name)
        raw = self.frames[frame_idx % self.n_frames]
        rw, rh = raw["width"], raw["height"]
        depth = np.zeros((rh, rw), dtype=np.uint16)
        rgb = np.zeros((rh, rw, 3), dtype=np.uint8)
        ir = np.zeros((rh, rw), dtype=np.uint16)
        if raw["count"] > 0:
            u, v = raw["u"], raw["v"]
            depth[v, u] = raw["clean_mm"]
            rgb[v, u] = raw["rgb"]
            ir[v, u] = raw["ir16"]

        if mode_name == "NFOV_2X2BINNED":
            depth, rgb, ir = _bin_2x2(depth, rgb, ir)

        if self.with_floor and not bg_active:
            fd, frgb, fir = self._floor(mode_name)
            use_floor = (fd > 0) & ((depth == 0) | (fd < depth))
            depth[use_floor] = fd[use_floor]
            rgb[use_floor] = frgb[use_floor]
            ir[use_floor] = fir[use_floor]

        keep = depth > 0
        if denoise > 0:
            keep = denoise_mask(keep, denoise)
        if erode_px > 0 and (bg_active or not self.with_floor):
            keep = erode_mask(keep, erode_px)
        if denoise > 0 or (erode_px > 0 and (bg_active or not self.with_floor)):
            depth = np.where(keep, depth, 0).astype(np.uint16)

        tex = None
        if want_texture and not ir_on:
            tex = encode_cropped_jpeg(rgb, keep, quality=tex_quality, pad=0.08)

        if stride > 1:
            depth_s = np.ascontiguousarray(depth[::stride, ::stride])
            rgb_s = rgb[::stride, ::stride]
            ir_s = ir[::stride, ::stride]
        else:
            depth_s = np.ascontiguousarray(depth)
            rgb_s = rgb
            ir_s = ir

        valid_s = depth_s != 0
        if ir_on:
            vals = ir_s[valid_s]
            if vals.size > 0:
                lo, hi = np.percentile(
                    vals, (IR_BLACK_PERCENTILE, IR_WHITE_PERCENTILE))
                if self.ir_levels is None:
                    self.ir_levels = (float(lo), float(hi))
                else:
                    a = IR_SCALE_EMA
                    self.ir_levels = (
                        (1.0 - a) * self.ir_levels[0] + a * float(lo),
                        (1.0 - a) * self.ir_levels[1] + a * float(hi),
                    )
                gray = ir16_to_gray(vals, self.ir_levels[0], self.ir_levels[1],
                                    ir_gamma)
                color_bytes = np.repeat(gray[:, None], 3, axis=1).tobytes()
            else:
                color_bytes = b""
        else:
            color_bytes = np.ascontiguousarray(rgb_s[valid_s]).tobytes()

        gh, gw = depth_s.shape
        return depth_s, color_bytes, gw, gh, tex

    def build_wire_frame(self, frame_idx, mode_name="NFOV_UNBINNED", stride=1,
                         bg_active=False, denoise=0, erode_px=0,
                         ir_on=False, ir_gamma=IR_DEFAULT_GAMMA,
                         want_texture=False, tex_quality=85,
                         color_jpeg_quality=80):
        """Build one K4AS wire frame into
        `(rvl_depth, color_bytes, color_jpeg, gw, gh, tex)`.

        When `color_jpeg_quality > 0` and not in IR mode, encodes foreground
        color as cropped bbox 2px-bleed+mean JPEG (`FLAG_COLOR_JPEG`) whenever
        smaller than raw RGB triples, matching real `kinect_node` (~24 KB/f vs
        ~90 KB/f raw)."""
        import numpy as np
        from node.background import denoise_mask, erode_mask

        mode_name = self.resolve_mode(mode_name)
        raw = self.frames[frame_idx % self.n_frames]
        rw, rh = raw["width"], raw["height"]
        depth = np.zeros((rh, rw), dtype=np.uint16)
        rgb = np.zeros((rh, rw, 3), dtype=np.uint8)
        ir = np.zeros((rh, rw), dtype=np.uint16)
        if raw["count"] > 0:
            u, v = raw["u"], raw["v"]
            depth[v, u] = raw["clean_mm"]
            rgb[v, u] = raw["rgb"]
            ir[v, u] = raw["ir16"]

        if mode_name == "NFOV_2X2BINNED":
            depth, rgb, ir = _bin_2x2(depth, rgb, ir)

        if self.with_floor and not bg_active:
            fd, frgb, fir = self._floor(mode_name)
            use_floor = (fd > 0) & ((depth == 0) | (fd < depth))
            depth[use_floor] = fd[use_floor]
            rgb[use_floor] = frgb[use_floor]
            ir[use_floor] = fir[use_floor]

        keep = depth > 0
        if denoise > 0:
            keep = denoise_mask(keep, denoise)
        if erode_px > 0 and (bg_active or not self.with_floor):
            keep = erode_mask(keep, erode_px)
        if denoise > 0 or (erode_px > 0 and (bg_active or not self.with_floor)):
            depth = np.where(keep, depth, 0).astype(np.uint16)

        tex = None
        if want_texture and not ir_on:
            tex = encode_cropped_jpeg(rgb, keep, quality=tex_quality, pad=0.08)

        if stride > 1:
            depth_s = np.ascontiguousarray(depth[::stride, ::stride])
            rgb_s = rgb[::stride, ::stride]
            ir_s = ir[::stride, ::stride]
        else:
            depth_s = np.ascontiguousarray(depth)
            rgb_s = rgb
            ir_s = ir

        valid_s = depth_s != 0
        color_jpeg = False
        if ir_on:
            vals = ir_s[valid_s]
            if vals.size > 0:
                lo, hi = np.percentile(
                    vals, (IR_BLACK_PERCENTILE, IR_WHITE_PERCENTILE))
                if self.ir_levels is None:
                    self.ir_levels = (float(lo), float(hi))
                else:
                    a = IR_SCALE_EMA
                    self.ir_levels = (
                        (1.0 - a) * self.ir_levels[0] + a * float(lo),
                        (1.0 - a) * self.ir_levels[1] + a * float(hi),
                    )
                gray = ir16_to_gray(vals, self.ir_levels[0], self.ir_levels[1],
                                    ir_gamma)
                color_bytes = np.repeat(gray[:, None], 3, axis=1).tobytes()
            else:
                color_bytes = b""
        else:
            pts = int(valid_s.sum())
            if color_jpeg_quality > 0 and pts > 0:
                payload = encode_color_bbox_jpeg(
                    rgb_s, valid_s, quality=color_jpeg_quality)
                if payload is not None and len(payload) < pts * 3:
                    color_bytes = payload
                    color_jpeg = True
            if not color_jpeg:
                color_bytes = np.ascontiguousarray(rgb_s[valid_s]).tobytes()

        comp = rvl.compress(depth_s)
        gh, gw = depth_s.shape
        return comp, color_bytes, color_jpeg, gw, gh, tex

    def build_texture(self, frame_idx, mode_name="NFOV_UNBINNED",
                      bg_active=False, denoise=0, erode_px=0,
                      tex_quality=85):
        """Encode only the cropped CTEX JPEG for one K4AS frame so toggling
        textured mesh does not invalidate or rebuild the RVL/color cache."""
        import numpy as np
        from node.background import denoise_mask, erode_mask

        mode_name = self.resolve_mode(mode_name)
        raw = self.frames[frame_idx % self.n_frames]
        rw, rh = raw["width"], raw["height"]
        depth = np.zeros((rh, rw), dtype=np.uint16)
        rgb = np.zeros((rh, rw, 3), dtype=np.uint8)
        if raw["count"] > 0:
            u, v = raw["u"], raw["v"]
            depth[v, u] = raw["clean_mm"]
            rgb[v, u] = raw["rgb"]

        if mode_name == "NFOV_2X2BINNED":
            ir_zero = np.zeros((rh, rw), dtype=np.uint16)
            depth, rgb, _ = _bin_2x2(depth, rgb, ir_zero)

        if self.with_floor and not bg_active:
            fd, frgb, _ = self._floor(mode_name)
            use_floor = (fd > 0) & ((depth == 0) | (fd < depth))
            depth[use_floor] = fd[use_floor]
            rgb[use_floor] = frgb[use_floor]

        keep = depth > 0
        if denoise > 0:
            keep = denoise_mask(keep, denoise)
        if erode_px > 0 and (bg_active or not self.with_floor):
            keep = erode_mask(keep, erode_px)
        return encode_cropped_jpeg(rgb, keep, quality=tex_quality, pad=0.08)

    def keypoints(self, frame_idx, mode_name="NFOV_UNBINNED", now=None):
        intr = self.intrinsics(mode_name)
        if self._skel_frames:
            joints = self._skel_frames[frame_idx % len(self._skel_frames)]
        else:
            joints = skeleton_world_joints(time.time() if now is None else now)
        return project_k4as_keypoints(joints, self.r_d2w, self.t_d2w, intr)


def run(host, port, sensor_id, frames, fps, width=DEFAULT_W, height=DEFAULT_H,
        preview_stride=1, rig_id=discovery.DEFAULT_RIG_ID,
        discovery_port=discovery.DISCOVERY_PORT, ball=0.0, pose=None,
        floor=None, skeleton=False, k4as=None, k4as_calib=None,
        k4as_cam=None, with_floor=False, raw_color=False,
        color_jpeg_quality=80):
    replay = None
    if k4as:
        if not k4as_calib:
            k4as_calib = os.path.join(
                os.path.dirname(os.path.abspath(k4as)), "calibration.json")
        replay = K4asReplay(k4as, k4as_calib, sensor_id,
                            cam_index=k4as_cam, with_floor=with_floor)
        iw, ih = replay.intrinsics("NFOV_UNBINNED")[:2]
        width, height = iw, ih
        print("sensor %d: loaded K4AS cam %d/%d (%d frames, %dx%d, floor=%s)"
              % (sensor_id, replay.cam_index, replay.n_cams,
                 replay.n_frames, width, height, replay.with_floor))
    if host == "auto":                          # find central by rig id (see discovery.py)
        found = discovery.discover_central(rig_id, port=discovery_port)
        if found is None:
            raise SystemExit("discovery: no central relay answered for rig '%s'"
                             % rig_id)
        host, port = found
        print("discovery: found central at %s:%d" % (host, port))
    sock = socket.create_connection((host, port))
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    s = max(1, preview_stride)

    # Ball mode: a known view->world pose per sensor + a pose-consistent IMU
    # vector (world down seen from this camera), so rig calibration AND the
    # rough IMU leveling are both testable against ground truth.
    pose_R, pose_t = parse_pose(pose) if pose else (
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)), (0.0, 0.0, 0.0))
    if replay is not None:
        gravity_optical = replay.gravity_optical
    elif ball > 0 or pose:
        gvx, gvy, gvz = world_to_view(pose_R, (0.0, 0.0, 0.0), (0.0, -1.0, 0.0))
        gravity_optical = (gvx, -gvy, -gvz)     # view -> optical flip
    else:
        gravity_optical = SIM_GRAVITY_OPTICAL

    # Mutable camera config + current grid, so set_camera is testable headless.
    cfg = dict(camera_modes.DEFAULTS)
    state = {
        "w": width, "h": height, "resend_calib": True,
        "k4as_mode": "NFOV_UNBINNED", "fps": max(0.1, float(fps)),
        "bg_active": False, "bg_margin": 50, "denoise": 0, "erode": 0,
    }
    imu_state = {"stream": False, "once": False}  # live orientation (set_imu)
    tex_state = {"stream": False, "resend": False, "quality": 85}
    ir_state = {"on": False, "gamma": IR_DEFAULT_GAMMA, "reset_levels": False}
    cfg_lock = threading.Lock()

    def on_command(cmd):
        c = cmd.get("cmd")
        if c == "set_camera":
            with cfg_lock:
                changed = camera_modes.apply_camera_command(cfg, cmd)
                changed.pop("restart", None)
                if changed:
                    if "fps" in changed:
                        state["fps"] = float(camera_modes.clamp_fps(
                            cfg["fps"], cfg["depth_mode"],
                            cfg["color_resolution"]))
                    grid_changed = any(
                        k in changed for k in (
                            "depth_mode", "color_resolution", "align"))
                    if replay is not None:
                        km = replay.resolve_mode(cfg["depth_mode"])
                        if cfg["depth_mode"] != km:
                            print("sensor %d: K4AS has no %s; using %s"
                                  % (sensor_id, cfg["depth_mode"], km))
                        if cfg["align"] != "color_to_depth":
                            print("sensor %d: K4AS replay stays on depth grid "
                                  "(identity CEXT) for align=%s"
                                  % (sensor_id, cfg["align"]))
                        w, h = replay.intrinsics(km)[:2]
                        state["k4as_mode"] = km
                    else:
                        w, h = camera_modes.grid_dims(
                            cfg["depth_mode"], cfg["color_resolution"],
                            cfg["align"])
                    state["w"], state["h"] = w, h
                    if grid_changed:
                        state["bg_active"] = False
                    state["resend_calib"] = True
                    tex_state["resend"] = True     # colour calib tracks the grid
                    print("sensor %d: set_camera %s -> grid %dx%d (align=%s)"
                          % (sensor_id, changed, w, h, cfg["align"]))
        elif c == "set_imu":
            if "enabled" in cmd:
                imu_state["stream"] = bool(cmd.get("enabled", False))
                print("sensor %d: imu streaming -> %s"
                      % (sensor_id, imu_state["stream"]))
            if cmd.get("once"):
                imu_state["once"] = True
        elif c == "set_rotation":
            target = cmd.get("sensor")
            if target is not None and int(target) != sensor_id:
                return
            mode = camera_modes.parse_rotation_mode(cmd.get("rotation"))
            if mode is None:
                return
            if mode == "auto":
                imu_state["once"] = True
            print("sensor %d: set_rotation -> %s" % (sensor_id, mode))
        elif c == "set_texture":
            with cfg_lock:
                tex_state["stream"] = bool(cmd.get("enabled", False))
                if "quality" in cmd and cmd["quality"] is not None:
                    try:
                        tex_state["quality"] = max(
                            1, min(100, int(cmd["quality"])))
                    except (TypeError, ValueError):
                        pass
                if tex_state["stream"]:
                    tex_state["resend"] = True
            print("sensor %d: textured mesh -> %s (q=%d)"
                  % (sensor_id, tex_state["stream"], tex_state["quality"]))
        elif c == "set_ir":
            with cfg_lock:
                on = bool(cmd.get("enabled", False))
                if on and not ir_state["on"]:
                    ir_state["reset_levels"] = True
                ir_state["on"] = on
                if "gamma" in cmd and cmd["gamma"] is not None:
                    try:
                        g = float(cmd["gamma"])
                        if math.isfinite(g):
                            ir_state["gamma"] = max(0.1, min(4.0, g))
                    except (TypeError, ValueError):
                        pass
            print("sensor %d: IR colour -> %s (gamma %.2f)"
                  % (sensor_id, ir_state["on"], ir_state["gamma"]))
        elif c == "set_color_controls":
            target = cmd.get("sensor")
            if target is not None and int(target) != sensor_id:
                return
            print("sensor %d: set_color_controls %s (no-op in sim)"
                  % (sensor_id, {k: v for k, v in cmd.items() if k != "cmd"}))
        elif c == "capture_bg":
            with cfg_lock:
                state["bg_active"] = True
                state["bg_ack"] = True
            print("sensor %d: received command %r (will ack CSTA)"
                  % (sensor_id, cmd))
        elif c == "clear_bg":
            with cfg_lock:
                state["bg_active"] = False
            print("sensor %d: background subtraction cleared" % sensor_id)
        elif c == "set_bg_margin":
            try:
                mm = int(cmd.get("mm", state["bg_margin"]))
                with cfg_lock:
                    state["bg_margin"] = mm
            except (TypeError, ValueError):
                pass
            print("sensor %d: bg margin -> %d mm"
                  % (sensor_id, state["bg_margin"]))
        elif c == "set_denoise":
            try:
                val = max(0, int(cmd.get("min_neighbors", 0)))
                with cfg_lock:
                    state["denoise"] = val
            except (TypeError, ValueError):
                pass
            print("sensor %d: speckle filter -> min_neighbors=%d"
                  % (sensor_id, state["denoise"]))
        elif c == "set_erode":
            try:
                px = max(0, int(cmd.get("px", 0)))
                with cfg_lock:
                    state["erode"] = px
            except (TypeError, ValueError):
                pass
            print("sensor %d: edge erode -> %d px"
                  % (sensor_id, state["erode"]))
        elif c == "node_admin":
            # Per-node admin (restart/reboot). Targeted: a non-matching
            # `sensor` is another node's command. Never executes a real reboot;
            # acks CSTA like the real node, then exits cleanly.
            if cmd.get("sensor") is not None and \
                    int(cmd["sensor"]) != sensor_id:
                return
            action = cmd.get("action")
            if action in ("restart", "reboot"):
                with cfg_lock:
                    state["admin_ack"] = (STATUS_ADMIN_RESTARTING
                                          if action == "restart"
                                          else STATUS_ADMIN_REBOOTING)
                print("sensor %d: node_admin %s: acking CSTA then exiting"
                      % (sensor_id, action))
            else:
                print("sensor %d: node_admin unknown action %r"
                      % (sensor_id, action))
        else:
            print("sensor %d: received command %r" % (sensor_id, cmd))

    control.start_reader(sock, on_command)

    identity_r = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    zero_t = (0.0, 0.0, 0.0)

    def send_calib(w, h, k4as_mode):
        if replay is not None:
            iw, ih, fx, fy, cx, cy, dist, _mr = replay.intrinsics(k4as_mode)
            sock.sendall(encode_calib(sensor_id, iw, ih, fx, fy, cx, cy, dist))
        else:
            fx = (w / 2.0) / math.tan(math.radians(75.0) / 2.0)
            sock.sendall(encode_calib(
                sensor_id, w, h, fx, fx, w / 2.0, h / 2.0))
        gx, gy, gz = gravity_optical
        mag = math.sqrt(gx * gx + gy * gy + gz * gz) or 1.0
        sock.sendall(encode_imu(sensor_id, gx / mag, gy / mag, gz / mag))
        sock.sendall(encode_extrinsic(sensor_id, identity_r, zero_t))
        if replay is not None:
            # CCLR matches the active depth grid with identity extrinsic because
            # K4AS CTEX JPEGs are cropped from the depth-aligned RGB grid,
            # giving exact UVs with zero parallax holes.
            sock.sendall(encode_color_calib(
                sensor_id, iw, ih, fx, fy, cx, cy, dist, identity_r, zero_t))

    sent = 0
    k4as_cache = {}
    k4as_cache_key = None
    k4as_tex_cache = {}
    k4as_tex_cache_key = None
    k4as_tick_idx = None
    k4as_last_fps = None
    try:
        while frames <= 0 or sent < frames:   # frames <= 0 => until Ctrl-C
            with cfg_lock:
                width, height = state["w"], state["h"]
                k4as_mode = state["k4as_mode"]
                cur_fps = state["fps"]
                resend = state["resend_calib"]
                state["resend_calib"] = False
                bg_ack = state.pop("bg_ack", False)
                ack = state.pop("admin_ack", None)
                bg_active = state["bg_active"]
                denoise = state["denoise"]
                erode_px = state["erode"]
                tex_on = tex_state["stream"]
                tex_resend = tex_state["resend"]
                tex_quality = tex_state["quality"]
                if tex_on and not ir_state["on"]:
                    tex_state["resend"] = False
                ir_on = ir_state["on"]
                ir_gamma = ir_state["gamma"]
                reset_ir = ir_state["reset_levels"]
                ir_state["reset_levels"] = False
            period = 1.0 / cur_fps
            if resend:
                send_calib(width, height, k4as_mode)
            if bg_ack:
                sock.sendall(encode_status(sensor_id, STATUS_BG_CAPTURED))
            if ack is not None:
                sock.sendall(encode_status(sensor_id, ack))
                print("sensor %d: exiting on node_admin" % sensor_id)
                return sent

            # Shared wall-clock phase grid for continuous K4AS live replay so
            # independent sim_node processes wake on the same tick, sample the
            # same walk-cycle frame index, and emit identical frame_id and
            # timestamp_ns into SceneBundler / CPV4.
            if replay is not None and frames <= 0:
                t_now = time.time()
                if k4as_tick_idx is None or cur_fps != k4as_last_fps:
                    k4as_tick_idx = int(math.floor(t_now * cur_fps)) + 1
                    k4as_last_fps = cur_fps
                else:
                    k4as_tick_idx += 1
                    if (k4as_tick_idx / cur_fps) < t_now - period:
                        k4as_tick_idx = int(math.floor(t_now * cur_fps)) + 1
                tick_s = k4as_tick_idx / cur_fps
                wait_s = tick_s - t_now
                if wait_s > 0.0:
                    time.sleep(wait_s)
                now = tick_s
                fi = k4as_tick_idx % replay.n_frames
                frame_id = k4as_tick_idx & 0xFFFFFFFF
            else:
                now = time.time()
                fi = sent % replay.n_frames if replay is not None else sent
                frame_id = sent

            color_jpeg = False
            if replay is not None:
                if reset_ir:
                    replay.ir_levels = None
                eff_cq = 0 if raw_color else int(color_jpeg_quality)
                cache_cfg = (k4as_mode, s, denoise, erode_px, eff_cq)
                if ir_on:
                    k4as_cache.clear()
                    k4as_cache_key = None
                    k4as_tex_cache.clear()
                    k4as_tex_cache_key = None
                    comp, color, color_jpeg, gw, gh, tex = (
                        replay.build_wire_frame(
                            fi, mode_name=k4as_mode, stride=s,
                            bg_active=bg_active, denoise=denoise,
                            erode_px=erode_px, ir_on=True, ir_gamma=ir_gamma,
                            want_texture=False, tex_quality=tex_quality,
                            color_jpeg_quality=0))
                else:
                    if cache_cfg != k4as_cache_key:
                        k4as_cache.clear()
                        k4as_cache_key = cache_cfg
                    # Cache per (frame_idx, floor_flag) so the walk loop runs
                    # at ~0 ms/frame encode overhead and toggling textured mesh
                    # or bg does not evict pre-encoded RVL/color frames.
                    slot_key = (fi, bool(bg_active))
                    cached = k4as_cache.get(slot_key)
                    if cached is None:
                        cached = replay.build_wire_frame(
                            fi, mode_name=k4as_mode, stride=s,
                            bg_active=bg_active, denoise=denoise,
                            erode_px=erode_px, ir_on=False, ir_gamma=ir_gamma,
                            want_texture=False, tex_quality=tex_quality,
                            color_jpeg_quality=eff_cq)
                        k4as_cache[slot_key] = cached
                    comp, color, color_jpeg, gw, gh, _ = cached
                    tex = None
                    if tex_on:
                        tex_cfg = (k4as_mode, denoise, erode_px, tex_quality)
                        if tex_cfg != k4as_tex_cache_key:
                            k4as_tex_cache.clear()
                            k4as_tex_cache_key = tex_cfg
                        if slot_key not in k4as_tex_cache:
                            k4as_tex_cache[slot_key] = replay.build_texture(
                                fi, mode_name=k4as_mode, bg_active=bg_active,
                                denoise=denoise, erode_px=erode_px,
                                tex_quality=tex_quality)
                        tex = k4as_tex_cache[slot_key]
                if tex_on and not ir_on:
                    if tex_resend and not resend:
                        iw, ih, fx, fy, cx, cy, dist, _mr = replay.intrinsics(
                            k4as_mode)
                        sock.sendall(encode_color_calib(
                            sensor_id, iw, ih, fx, fy, cx, cy, dist,
                            identity_r, zero_t))
                    if tex is not None:
                        jpeg, tw, th, crop = tex
                        sock.sendall(encode_texture(
                            sensor_id, frame_id, jpeg, tw, th, crop=crop))
            else:
                if ball > 0:
                    bv = world_to_view(pose_R, pose_t, ball_world_pos(now))
                    depth, color, gw, gh = synth_ball_frame(
                        width, height, sent, bv, ball, s,
                        pose=(pose_R, pose_t), floor=floor)
                else:
                    depth, color, gw, gh = synth_frame(
                        width, height, sent, sensor_id, s)
                if ir_on and color:
                    color = color_to_gray(color)
                comp = rvl.compress(depth)
                if tex_on and not ir_on:
                    if tex_resend or resend:
                        fx = (width / 2.0) / math.tan(math.radians(75.0) / 2.0)
                        sock.sendall(encode_color_calib(
                            sensor_id, width, height, fx, fx, width / 2.0,
                            height / 2.0, (0.0,) * 8, identity_r, zero_t))
                    fake_jpeg = (b"\xff\xd8SIMTEX"
                                 + bytes((sent & 0xFF,) * 32) + b"\xff\xd9")
                    sock.sendall(encode_texture(
                        sensor_id, sent, fake_jpeg, width, height))

            frame = Frame(
                sensor_id=sensor_id, frame_id=frame_id,
                timestamp_ns=int(round(now * 1e9)), width=gw, height=gh,
                depth=comp, color=color, depth_rvl=True, color_aligned=True,
                stride=s, color_jpeg=color_jpeg,
            )
            sock.sendall(frame.encode())
            sent += 1

            if skeleton:
                if replay is not None:
                    kps = replay.keypoints(fi, mode_name=k4as_mode, now=now)
                else:
                    kps = project_keypoints(skeleton_world_joints(time.time()),
                                            (pose_R, pose_t), width, height)
                if kps:
                    sock.sendall(encode_pose(
                        sensor_id, int(time.time() * 1e9), kps))

            if imu_state["once"]:
                imu_state["once"] = False
                gx, gy, gz = gravity_optical
                mag = math.sqrt(gx * gx + gy * gy + gz * gz) or 1.0
                sock.sendall(encode_imu(sensor_id, gx / mag, gy / mag, gz / mag))
            elif imu_state["stream"] and sent % IMU_EVERY == 0 and \
                    not (ball > 0 or pose or replay is not None):
                t = sent * 0.05
                gx, gy, gz = math.sin(t) * 0.3, 1.0, math.cos(t) * 0.3
                mag = math.sqrt(gx * gx + gy * gy + gz * gz)
                sock.sendall(encode_imu(sensor_id, gx / mag, gy / mag, gz / mag))

            if replay is None or frames > 0:
                time.sleep(period)
    finally:
        # shutdown (not just close) so the control-reader thread's recv wakes
        # and the peer gets a clean FIN even with another thread on the socket.
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        sock.close()
    return sent


def main():
    ap = argparse.ArgumentParser(description="Simulated crypt-capture node")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9000)
    ap.add_argument("--sensor", type=int, default=0, help="sensor_id 0..N-1")
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--preview-stride", type=int, default=1,
                    help="downsample the streamed cloud by this factor on the node")
    ap.add_argument("--rig-id", default=discovery.DEFAULT_RIG_ID,
                    help="discovery rig id (with --host auto)")
    ap.add_argument("--discovery-port", type=int,
                    default=discovery.DISCOVERY_PORT)
    ap.add_argument("--ball", type=float, default=0.0,
                    help="rig-calibration test mode: emit a moving sphere of "
                         "this radius (m) instead of the blob (0 = off)")
    ap.add_argument("--pose", default=None,
                    help="this sensor's view->world pose 'yaw_deg,x,y,z' "
                         "(ball mode; default identity)")
    ap.add_argument("--floor", type=float, default=None,
                    help="ball mode: also render the world floor plane at "
                         "this world-frame height (m), e.g. -1.2")
    ap.add_argument("--skeleton", action="store_true",
                    help="emit CPOS pose keypoints (from calibration.json in "
                         "--k4as mode, else a shared synthetic skeleton)")
    ap.add_argument("--k4as", default=None,
                    help="replay a K4AS v1 dataset (.k4as or .k4as.gz)")
    ap.add_argument("--k4as-calib", default=None,
                    help="calibration.json for --k4as (default: sibling "
                         "calibration.json next to --k4as)")
    ap.add_argument("--k4as-cam", type=int, default=None,
                    help="camera index inside --k4as (default: sensor %% n_cams)")
    ap.add_argument("--with-floor", action="store_true",
                    help="--k4as mode: add a synthetic flat floor plane at "
                         "y=0 while background subtraction is inactive")
    ap.add_argument("--raw-color", action="store_true",
                    help="--k4as mode: disable FLAG_COLOR_JPEG bbox JPEG "
                         "compression and send raw RGB triples instead")
    ap.add_argument("--color-jpeg-quality", type=int, default=80,
                    help="--k4as mode: JPEG quality for FLAG_COLOR_JPEG "
                         "bbox color (default 80; 0 = raw RGB)")
    args = ap.parse_args()
    n = run(args.host, args.port, args.sensor, args.frames, args.fps,
            preview_stride=args.preview_stride, rig_id=args.rig_id,
            discovery_port=args.discovery_port, ball=args.ball,
            pose=args.pose, floor=args.floor, skeleton=args.skeleton,
            k4as=args.k4as, k4as_calib=args.k4as_calib,
            k4as_cam=args.k4as_cam, with_floor=args.with_floor,
            raw_color=args.raw_color,
            color_jpeg_quality=args.color_jpeg_quality)
    print("sensor %d: streamed %d frames" % (args.sensor, n))


if __name__ == "__main__":
    main()
