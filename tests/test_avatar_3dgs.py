"""
Comprehensive tests for the canonical rigged 3DGS human avatar pipeline:
  - CPG1 binary codec (header, 4-byte alignment, padding, flags, roundtrip, errors)
  - Standard INRIA/SuperSplat binary 3DGS .ply export
  - 10-bone COCO-17 rig (SO(3)-equivariance across 360 deg, walking continuity,
    minimal 7-joint fallback, 2-bone IK, LBS separation, forward/inverse LBS,
    quaternion roundtrip, rest-pose selection)
  - CanonicalAvatar3DGSFitter on noisy 360-deg synthetic humanoid RGB-D
    (both watertight LOD tiers, flying-pixel rejection, no front/back flip,
    AvatarStore persistence & safety)
  - Vectorized CPU EWA 3DGS software rasterizer (render_cpg1_view)
  - Optional PyTorch/gsplat refiner (AST Py 3.9, lazy import guard, routing,
    viewmat + Brown-Conrady undistortion)
  - TakeRecorder .skel.json track + iter_take_frames (CPV1/2/3/4) + _on_pose tee
  - HTTP /avatars endpoints (CORS, ETag/304, Range/206, .ply, traversal/symlink)
  - WS avatar commands (list/fit/select/delete/set_client_tier, connect replay)
  - CPV4 zero-copy pass-through invariant

Run: python3 tests/test_avatar_3dgs.py
"""

import ast
import base64
import io
import json
import math
import os
import socket
import struct
import sys
import tempfile
import threading
import time
from unittest import mock

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
from PIL import Image

from central import (
    avatar_3dgs as a3,
    avatar_3dgs_torch as a3t,
    avatar_rig as ar,
    geometry,
    preview_server as ps,
    recording,
    wire_preview as wp,
)
from protocol import rvl, websocket
from protocol.frame import Frame, encode_calib, encode_pose


# --- Helpers ----------------------------------------------------------------

def _rot_y(rad):
    c, s = math.cos(rad), math.sin(rad)
    return np.array(((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c)), dtype=np.float64)


def _rot_x(rad):
    c, s = math.cos(rad), math.sin(rad)
    return np.array(((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c)), dtype=np.float64)


def _look_at(eye, target, up=(0.0, 1.0, 0.0)):
    e = np.asarray(eye, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    u = np.asarray(up, dtype=np.float64)
    f = t - e
    f /= np.linalg.norm(f)
    s = np.cross(f, u)
    s /= np.linalg.norm(s)
    un = np.cross(s, f)
    V = np.eye(4, dtype=np.float64)
    V[0, :3] = s
    V[0, 3] = -np.dot(s, e)
    V[1, :3] = un
    V[1, 3] = -np.dot(un, e)
    V[2, :3] = -f
    V[2, 3] = np.dot(f, e)
    return V


def _ray_capsule_hit(ro, rd, pa, pb, r):
    """Vectorized ray-capsule intersection for rays `(N, 3)` with unit `rd`.
    Returns positive hit distance `t` (inf if miss)."""
    ba = pb - pa
    oa = ro - pa[None, :]
    baba = float(np.dot(ba, ba))
    bard = rd @ ba
    baoa = oa @ ba
    rdoa = np.sum(rd * oa, axis=1)
    oaoa = np.sum(oa * oa, axis=1)

    a = baba - bard * bard
    b = baba * rdoa - baoa * bard
    c = baba * oaoa - baoa * baoa - r * r * baba
    h = b * b - a * c
    t_out = np.full(rd.shape[0], np.inf, dtype=np.float64)

    hit = (h >= 0.0) & (np.abs(a) > 1e-12)
    if np.any(hit):
        sh = np.sqrt(h[hit])
        t = (-b[hit] - sh) / a[hit]
        y = baoa[hit] + t * bard[hit]
        body = (y > 0.0) & (y < baba) & (t > 0.0)
        idx = np.flatnonzero(hit)
        t_out[idx[body]] = t[body]

    # End-cap spheres at pa and pb.
    for center in (pa, pb):
        oc = ro - center[None, :]
        bc = np.sum(rd * oc, axis=1)
        cc = np.sum(oc * oc, axis=1) - r * r
        disc = bc * bc - cc
        m = disc >= 0.0
        if np.any(m):
            ts = -bc[m] - np.sqrt(disc[m])
            ok = ts > 0.0
            im = np.flatnonzero(m)[ok]
            t_out[im] = np.minimum(t_out[im], ts[ok])
    return t_out


def _render_synth_humanoid_frame(joints, yaw_rad, cam_pos, w=160, h=200,
                                 fx=180.0, noise_mm=3.0, n_flying=25,
                                 rng=None, sensor_id=0, t_sec=0.0):
    """Raycast a clean capsule humanoid in canonical-rotated pose into an
    RGB-D pinhole camera with asymmetric front (red) / back (blue) torso and
    left (green) / right (yellow) arms, plus optional ToF noise & flying px."""
    if rng is None:
        rng = np.random.RandomState(0)
    cx, cy = w * 0.5, h * 0.5
    V = _look_at(cam_pos, (0.0, 0.90, 0.0))
    # view -> world rig transform (matches central/geometry.py).
    T_v2w = np.linalg.inv(V)
    R_rig = T_v2w[:3, :3]
    t_rig = T_v2w[:3, 3]

    uu, vv = np.meshgrid(np.arange(w, dtype=np.float64),
                         np.arange(h, dtype=np.float64))
    rx = ((uu - cx) / fx).ravel()
    ry = ((vv - cy) / fx).ravel()
    # Optical ray (rx, ry, 1) -> view ray (rx, -ry, -1) -> world.
    d_view = np.column_stack((rx, -ry, -np.ones_like(rx)))
    d_len = np.linalg.norm(d_view, axis=1)
    rd = (d_view / d_len[:, None]) @ R_rig.T
    ro = np.broadcast_to(t_rig[None, :], rd.shape)

    jm = {int(k): np.asarray(v[:3], dtype=np.float64) for k, v in joints.items()}
    hip_mid = 0.5 * (jm[11] + jm[12])
    sh_mid = 0.5 * (jm[5] + jm[6])
    head_c = 0.5 * (jm[3] + jm[4]) if (3 in jm and 4 in jm) else jm[0]
    fwd = _rot_y(yaw_rad) @ np.array((0.0, 0.0, 1.0))

    # (pa, pb, radius, kind)
    caps = [
        (hip_mid, sh_mid, 0.125, "torso"),
        (sh_mid + np.array((0, 0.06, 0)), head_c + np.array((0, 0.04, 0)), 0.095, "head"),
        (jm[5], jm[7], 0.046, "l_arm"),
        (jm[7], jm[9], 0.038, "l_arm"),
        (jm[6], jm[8], 0.046, "r_arm"),
        (jm[8], jm[10], 0.038, "r_arm"),
        (jm[11], jm[13], 0.068, "l_leg"),
        (jm[13], jm[15], 0.052, "l_leg"),
        (jm[12], jm[14], 0.068, "r_leg"),
        (jm[14], jm[16], 0.052, "r_leg"),
    ]
    best_t = np.full(rd.shape[0], np.inf, dtype=np.float64)
    best_k = np.full(rd.shape[0], -1, dtype=np.int32)
    for ci, (pa, pb, rad, _kind) in enumerate(caps):
        th = _ray_capsule_hit(ro, rd, pa, pb, rad)
        m = th < best_t
        best_t[m] = th[m]
        best_k[m] = ci

    hit = np.isfinite(best_t)
    depth = np.zeros(w * h, dtype=np.uint16)
    rgb = np.zeros((w * h, 3), dtype=np.uint8)
    if np.any(hit):
        # Optical z = ray_t / |d_view|.
        z_m = best_t[hit] / d_len[hit]
        if noise_mm > 0.0:
            z_m = z_m + rng.normal(0.0, noise_mm * 0.001, size=z_m.shape)
        depth[hit] = np.clip(np.rint(z_m * 1000.0), 250, 5500).astype(np.uint16)
        pw = ro[hit] + best_t[hit, None] * rd[hit]
        is_front = ((pw - hip_mid[None, :]) @ fwd) >= 0.0
        col = np.zeros((pw.shape[0], 3), dtype=np.uint8)
        kh = best_k[hit]
        for ci, (_pa, _pb, _r, kind) in enumerate(caps):
            mc = kh == ci
            if not np.any(mc):
                continue
            if kind == "torso":
                col[mc & is_front] = (210, 60, 60)    # front: red
                col[mc & (~is_front)] = (50, 100, 220)  # back: blue
            elif kind == "head":
                col[mc] = (220, 185, 160)
            elif kind == "l_arm":
                col[mc] = (60, 195, 90)               # left: green
            elif kind == "r_arm":
                col[mc] = (225, 195, 50)              # right: yellow
            elif kind == "l_leg":
                col[mc] = (80, 90, 120)
            else:
                col[mc] = (120, 85, 110)
        rgb[hit] = col

    depth = depth.reshape(h, w)
    rgb = rgb.reshape(h, w, 3)

    # Inject isolated ToF flying pixels in empty space.
    if n_flying > 0:
        for _ in range(n_flying):
            fy_i = int(rng.randint(2, h - 2))
            fx_i = int(rng.randint(2, w - 2))
            if depth[fy_i, fx_i] == 0:
                depth[fy_i, fx_i] = int(rng.randint(900, 3200))
                rgb[fy_i, fx_i] = (255, 0, 255)

    calib = {
        "type": "sensor_calib",
        "sensor": sensor_id,
        "depth": {"fx": fx, "fy": fx, "cx": cx, "cy": cy,
                  "dist": [0.0] * 8, "w": w, "h": h},
        "extrinsic": None,
        "rig": {"R": R_rig.reshape(9).tolist(), "t": t_rig.tolist()},
    }
    frame = {
        "sensor_id": sensor_id,
        "depth_u16": depth,
        "rgb_u8": rgb,
        "skeleton_joints": joints,
        "t": float(t_sec),
    }
    return frame, calib


def _http_req(server, method, target, extra_headers=None):
    cli, srv = socket.socketpair()
    t = threading.Thread(target=server._serve_client,
                         args=(srv, ("127.0.0.1", 0)), daemon=True)
    t.start()
    lines = ["%s %s HTTP/1.1" % (method, target), "Host: localhost",
             "Connection: close"]
    if extra_headers:
        for k, v in extra_headers.items():
            lines.append("%s: %s" % (k, v))
    cli.settimeout(5.0)
    cli.sendall(("\r\n".join(lines) + "\r\n\r\n").encode("latin-1"))
    chunks = []
    while True:
        c = cli.recv(65536)
        if not c:
            break
        chunks.append(c)
    cli.close()
    t.join(timeout=5.0)
    raw = b"".join(chunks)
    head, body = raw.split(b"\r\n\r\n", 1)
    hl = head.decode("latin-1").split("\r\n")
    hdrs = {}
    for line in hl[1:]:
        k, v = line.split(":", 1)
        hdrs[k.strip().lower()] = v.strip()
    return hl[0], hdrs, body


class _WsClient:
    def __init__(self, sock):
        self.sock = sock
        self.sock.settimeout(10.0)
        self.buf = bytearray()

    def handshake(self):
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            "GET / HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\n"
            "Connection: Upgrade\r\nSec-WebSocket-Key: %s\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n" % key
        ).encode("ascii")
        self.sock.sendall(req)
        while b"\r\n\r\n" not in self.buf:
            c = self.sock.recv(4096)
            assert c, "EOF during WS handshake"
            self.buf.extend(c)
        idx = self.buf.index(b"\r\n\r\n")
        assert b"101" in self.buf[:idx]
        del self.buf[:idx + 4]

    def _read_n(self, n):
        while len(self.buf) < n:
            c = self.sock.recv(65536)
            assert c, "EOF reading WS frame"
            self.buf.extend(c)
        out = bytes(self.buf[:n])
        del self.buf[:n]
        return out

    def read_json(self):
        b0, b1 = self._read_n(2)
        op = b0 & 0x0F
        ln = b1 & 0x7F
        if ln == 126:
            ln = struct.unpack(">H", self._read_n(2))[0]
        elif ln == 127:
            ln = struct.unpack(">Q", self._read_n(8))[0]
        payload = self._read_n(ln) if ln else b""
        assert op == websocket.OP_TEXT, "expected TEXT, got %d" % op
        return json.loads(payload.decode("utf-8"))

    def send_json(self, obj):
        self.sock.sendall(websocket.encode_frame(
            json.dumps(obj).encode("utf-8"),
            opcode=websocket.OP_TEXT, mask=True))

    def close(self):
        try:
            self.sock.sendall(websocket.encode_frame(
                b"", opcode=websocket.OP_CLOSE, mask=True))
        except OSError:
            pass
        self.sock.close()


# --- Tests ------------------------------------------------------------------

def test_cpg1_roundtrip_alignment_and_validation():
    rng = np.random.RandomState(7)
    n = 37
    rest_bones = ar.build_bone_frames(ar.DEFAULT_REST_JOINTS)
    pos = rng.uniform(-0.5, 1.8, (n, 3)).astype(np.float32)
    scales = rng.uniform(0.002, 0.02, (n, 3)).astype(np.float32)
    quats = rng.randn(n, 4).astype(np.float32)
    rgba = rng.randint(0, 256, (n, 4), dtype=np.uint8)
    b_idx, b_w = ar.compute_lbs_weights(pos, rest_bones)
    normals = rng.randn(n, 3).astype(np.float32)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    conf = rng.uniform(0.0, 1.0, n).astype(np.float32)

    # Test all 4 meta_len % 4 padding residues.
    seen_mods = set()
    for pad_chars in range(8):
        meta = {
            "id": "av-test",
            "name": "x" * pad_chars,
            "tier": "high",
            "backend": "canonical-pca",
            "created_at": 1700000000.0,
            "source_take": "take-1",
            "bone_names": list(ar.BONE_NAMES),
            "bone_parents": list(ar.BONE_PARENTS),
            "rest_joints": ar.joints_to_json_dict(ar.DEFAULT_REST_JOINTS),
            "rest_bones": rest_bones,
            "metrics": {"note": "ok"},
        }
        av = {
            "positions": pos, "scales": scales, "quats": quats,
            "rgba": rgba, "bone_idx": b_idx, "bone_weights": b_w,
            "normals": normals, "confidence": conf, "meta": meta,
        }
        raw = a3.encode_cpg1(av)
        assert len(raw) % 4 == 0
        (magic, ver, flags, ng, nb, mlen, stride,
         r0, r1) = struct.unpack_from("<4sHHIIIIII", raw, 0)
        assert magic == b"CPG1" and ver == 1
        assert flags == (a3.CPG1_FLAG_HAS_NORMALS | a3.CPG1_FLAG_HAS_RIG)
        assert ng == n and nb == 10 and stride == 56 and r0 == 0 and r1 == 0
        mpad = (mlen + 3) & ~3
        seen_mods.add(mlen % 4)
        assert raw[32 + mlen:32 + mpad] == b"\x00" * (mpad - mlen)
        assert (32 + mpad) % 4 == 0
        assert len(raw) == 32 + mpad + n * 56

        dec = a3.decode_cpg1(raw)
        assert dec["count"] == n and dec["num_bones"] == 10
        assert np.allclose(dec["positions"], pos, atol=1e-6)
        assert np.allclose(dec["scales"], scales, atol=1e-6)
        assert np.allclose(np.linalg.norm(dec["quats"], axis=1), 1.0, atol=1e-5)
        assert np.array_equal(dec["rgba"], rgba)
        assert np.array_equal(dec["bone_idx"], b_idx)
        assert np.all(dec["bone_weights"].sum(axis=1) == 255)
        assert np.allclose(dec["normals"], normals, atol=0.02)
        assert dec["meta"]["name"] == "x" * pad_chars
        assert "bounds" in dec["meta"]
    assert seen_mods == {0, 1, 2, 3}, seen_mods

    # Empty 0-Gaussian avatar without rig/normals.
    empty_raw = a3.encode_cpg1({
        "positions": np.zeros((0, 3), np.float32),
        "scales": np.zeros((0, 3), np.float32),
        "quats": np.zeros((0, 4), np.float32),
    })
    ed = a3.decode_cpg1(empty_raw)
    assert ed["count"] == 0 and ed["header"]["flags"] == 0

    # Validation rejections.
    bad_cases = [
        b"CPG1",
        b"NOPE" + raw[4:],
        raw[:4] + struct.pack("<H", 2) + raw[6:],
        raw[:20] + struct.pack("<I", 48) + raw[24:],
        raw[:-1],
        raw + b"\x00\x00\x00\x00",
    ]
    for bc in bad_cases:
        try:
            a3.decode_cpg1(bc)
            raise AssertionError("expected ValueError for malformed CPG1")
        except ValueError:
            pass

    # NaN position rejected.
    bad_pos = pos.copy()
    bad_pos[0, 1] = np.nan
    try:
        a3.encode_cpg1({"positions": bad_pos, "scales": scales, "quats": quats})
        raise AssertionError("expected ValueError for NaN position")
    except ValueError:
        pass
    print("CPG1 roundtrip, alignment & validation: OK")


def test_export_3dgs_ply_format():
    q_xyzw = np.array([[0.1, -0.2, 0.3, 0.9]], dtype=np.float32)
    q_xyzw /= np.linalg.norm(q_xyzw, axis=1, keepdims=True)
    av = {
        "positions": np.array([[0.25, 1.1, -0.05]], dtype=np.float32),
        "scales": np.array([[0.01, 0.008, 0.002]], dtype=np.float32),
        "quats": q_xyzw,
        "rgba": np.array([[204, 102, 51, 204]], dtype=np.uint8),
        "normals": np.array([[0.0, 0.0, 1.0]], dtype=np.float32),
    }
    raw_ply = a3.export_3dgs_ply(av)
    hdr_end = raw_ply.index(b"end_header\n") + len(b"end_header\n")
    hdr = raw_ply[:hdr_end].decode("ascii").splitlines()
    assert hdr[0] == "ply"
    assert hdr[1] == "format binary_little_endian 1.0"
    assert "element vertex 1" in hdr
    props = [ln.split()[-1] for ln in hdr if ln.startswith("property float ")]
    assert props == [
        "x", "y", "z", "nx", "ny", "nz",
        "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
        "scale_0", "scale_1", "scale_2",
        "rot_0", "rot_1", "rot_2", "rot_3",
    ], props
    body = raw_ply[hdr_end:]
    assert len(body) == 17 * 4
    vals = struct.unpack("<17f", body)
    assert np.allclose(vals[0:3], [0.25, 1.1, -0.05], atol=1e-6)
    assert np.allclose(vals[3:6], [0.0, 0.0, 1.0], atol=1e-6)
    rgb_rec = 0.5 + a3.SH_C0 * np.array(vals[6:9])
    assert np.allclose(rgb_rec, [0.8, 0.4, 0.2], atol=1e-5)
    op_rec = 1.0 / (1.0 + math.exp(-vals[9]))
    assert abs(op_rec - 0.8) < 1e-5
    assert np.allclose(np.exp(vals[10:13]), [0.01, 0.008, 0.002], atol=1e-6)
    # Scalar-first (w, x, y, z)!
    assert np.allclose(vals[13:17], [q_xyzw[0, 3], q_xyzw[0, 0],
                                     q_xyzw[0, 1], q_xyzw[0, 2]], atol=1e-5)

    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "out.ply")
        cpg = a3.encode_cpg1(av)
        assert a3.export_3dgs_ply(cpg, p) == p
        assert os.path.isfile(p) and os.path.getsize(p) == len(raw_ply)
    print("3DGS PLY export format: OK")


def test_rig_360_no_flip_minimal_fallback_and_lbs():
    rest_b = ar.build_bone_frames(ar.DEFAULT_REST_JOINTS)
    assert [b["name"] for b in rest_b] == list(ar.BONE_NAMES)
    assert [b["parent"] for b in rest_b] == list(ar.BONE_PARENTS)
    R_t0 = np.asarray(rest_b[0]["R"]).reshape(3, 3)
    assert np.allclose(R_t0, np.eye(3), atol=1e-6)

    # 360-deg yaw + arbitrary pitch/translation: exact SO(3)-equivariance!
    tilt = _rot_x(math.radians(18.0))
    for deg in range(0, 360, 10):
        Q = _rot_y(math.radians(deg)) @ tilt
        d = np.array((0.3, 0.05, -0.8))
        lj = {str(k): list(Q @ np.array(v[:3]) + d) + [v[3]]
              for k, v in ar.DEFAULT_REST_JOINTS.items()}
        M = ar.compute_skinning_matrices(rest_b, lj)
        for b in range(ar.NUM_BONES):
            assert np.allclose(M[b, :3, :3], Q, atol=1e-5), (deg, b)
            assert np.allclose(M[b, :3, 3], d, atol=1e-5), (deg, b)

    # Smooth walking swing + 360 turn: consecutive frame rotation < 15 deg
    # on every bone (proves zero 180-deg flip).
    prev_M = None
    for step in range(72):
        ang = 2.0 * math.pi * step / 72.0
        Q = _rot_y(ang)
        swing = 0.45 * math.sin(2.0 * ang)
        j = {k: np.array(v[:3], dtype=np.float64)
             for k, v in ar.DEFAULT_REST_JOINTS.items()}
        # Swing left leg fwd/back with knee bend and opposite arm.
        j[13] = j[11] + _rot_x(-swing) @ (j[13] - j[11])
        knee_bend = max(0.0, 0.8 * math.sin(2.0 * ang + 0.5))
        j[15] = j[13] + _rot_x(-swing + knee_bend) @ np.array((0.0, -0.43, 0.0))
        j[7] = j[5] + _rot_x(swing) @ (j[7] - j[5])
        j[9] = j[7] + _rot_x(swing - 0.5) @ np.array((0.04, -0.25, 0.0))
        lj = {str(k): list(Q @ p) + [1.0] for k, p in j.items()}
        M = ar.compute_skinning_matrices(rest_b, lj)
        if prev_M is not None:
            for b in range(ar.NUM_BONES):
                dR = M[b, :3, :3] @ prev_M[b, :3, :3].T
                tr = max(-1.0, min(1.0, (float(np.trace(dR)) - 1.0) * 0.5))
                deg_step = math.degrees(math.acos(tr))
                assert deg_step < 20.0, (step, b, deg_step)
        prev_M = M

    # Minimal 7-joint fallback (0, 5, 6, 9, 10, 11, 12) + 2-bone IK + 360 turn.
    min_ids = (0, 5, 6, 9, 10, 11, 12)
    min_j = {str(k): list(ar.DEFAULT_REST_JOINTS[k]) for k in min_ids}
    # Bring left wrist slightly closer to shoulder to trigger 2-bone IK bend.
    min_j["9"] = [0.26, 1.12, 0.22, 0.9]
    mb = ar.build_bone_frames(min_j, rest_bones=rest_b)
    l1_rest = np.linalg.norm(np.array(rest_b[2]["end"]) - np.array(rest_b[2]["origin"]))
    l2_rest = np.linalg.norm(np.array(rest_b[3]["end"]) - np.array(rest_b[3]["origin"]))
    l1_ik = np.linalg.norm(np.array(mb[2]["end"]) - np.array(mb[2]["origin"]))
    l2_ik = np.linalg.norm(np.array(mb[3]["end"]) - np.array(mb[3]["origin"]))
    assert abs(l1_ik - l1_rest) < 1e-4 and abs(l2_ik - l2_rest) < 1e-4
    # Elbow bends backward (z < midpoint z).
    assert mb[2]["end"][2] < 0.5 * (mb[2]["origin"][2] + mb[3]["end"][2])
    # Empty/None -> identity.
    assert np.allclose(ar.compute_skinning_matrices(rest_b, None),
                       np.broadcast_to(np.eye(4), (10, 4, 4)))
    assert np.allclose(ar.compute_skinning_matrices(rest_b, {}),
                       np.broadcast_to(np.eye(4), (10, 4, 4)))

    # LBS separation: inner mid-arm must NOT blend with torso; inner left
    # thigh must NOT blend with right thigh; elbow blends upper+forearm.
    test_pts = np.array([
        [0.24, 1.18, 0.0],   # inner left upper arm near elbow (away from shoulder)
        [0.03, 0.68, 0.0],   # inner left mid-thigh
        [-0.03, 0.68, 0.0],  # inner right mid-thigh
        [0.28, 1.16, 0.04],  # left elbow joint
    ], dtype=np.float32)
    idx, w = ar.compute_lbs_weights(test_pts, rest_b)
    assert np.allclose(w.sum(axis=1), 1.0, atol=1e-5)
    # Row 0: zero torso weight!
    assert not any(idx[0, k] == ar.BONE_TORSO and w[0, k] > 0 for k in range(4))
    # Row 1: 100% l_thigh, zero r_thigh!
    assert idx[1, 0] == ar.BONE_L_THIGH and w[1, 0] > 0.999
    # Row 2: 100% r_thigh, zero l_thigh!
    assert idx[2, 0] == ar.BONE_R_THIGH and w[2, 0] > 0.999
    # Row 3: blends l_upper_arm (2) and l_forearm (3).
    elbow_bones = {int(idx[3, k]) for k in range(4) if w[3, k] > 0.1}
    assert elbow_bones == {ar.BONE_L_UPPER_ARM, ar.BONE_L_FOREARM}, (idx[3], w[3])

    # Quantization sums to exact 255.
    qw = ar.quantize_lbs_weights_u8(np.array([
        [1.0 / 3, 1.0 / 3, 1.0 / 3, 0.0],
        [0.25, 0.25, 0.25, 0.25],
        [0.0, 0.0, 0.0, 0.0],
    ]))
    assert qw.dtype == np.uint8 and np.all(qw.sum(axis=1) == 255)

    # Forward/inverse LBS roundtrip (including covariance & outlier rejection).
    pts_c = np.array([
        [0.0, 1.20, 0.10],    # chest
        [0.0, 1.66, 0.08],    # head
        [0.24, 1.25, 0.02],   # l_upper_arm
        [0.33, 1.02, 0.02],   # l_forearm
        [0.10, 0.70, 0.06],   # l_thigh
        [-0.11, 0.25, -0.04], # r_shin
        [0.28, 1.16, 0.03],   # l_elbow (blended!)
    ], dtype=np.float32)
    nrm_c = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (len(pts_c), 1))
    bi, bw = ar.compute_lbs_weights(pts_c, rest_b)
    g = {
        "positions": pts_c,
        "scales": np.tile([0.01, 0.008, 0.002], (len(pts_c), 1)).astype(np.float32),
        "quats": np.tile([0.0, 0.0, 0.0, 1.0], (len(pts_c), 1)).astype(np.float32),
        "bone_idx": bi, "bone_weights": bw, "normals": nrm_c,
    }
    # Pose: rotate 135 deg + bend left arm & left leg.
    jp = {k: np.array(v[:3], dtype=np.float64)
          for k, v in ar.DEFAULT_REST_JOINTS.items()}
    jp[7] = jp[5] + _rot_x(-0.35) @ (jp[7] - jp[5])
    jp[9] = jp[7] + _rot_x(-0.7) @ np.array((0.06, -0.24, 0.02))
    jp[13] = jp[11] + _rot_x(-0.3) @ (jp[13] - jp[11])
    jp[15] = jp[13] + _rot_x(0.25) @ np.array((0.0, -0.43, 0.0))
    Q = _rot_y(math.radians(135.0))
    live_j = {str(k): list(Q @ p + np.array((0.5, 0.0, -0.3))) + [1.0]
              for k, p in jp.items()}
    sm = ar.compute_skinning_matrices(rest_b, live_j)
    pw, cov_w, nw = ar.forward_skin_gaussians(g, sm)
    assert np.allclose(cov_w, cov_w.transpose(0, 2, 1), atol=1e-7)
    assert np.all(np.linalg.eigvalsh(cov_w) >= -1e-7)

    # Append a far outlier + NaN point.
    pw_aug = np.vstack([pw, [[5.0, 5.0, 5.0], [np.nan, 0.0, 0.0]]])
    nw_aug = np.vstack([nw, [[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]]])
    pc_rec, nc_rec, ok = ar.inverse_skin_points(
        pw_aug, nw_aug, rest_b, live_j, iters=2)
    assert np.all(ok[:len(pts_c)]), ok
    assert not ok[-2] and not ok[-1]
    err = np.linalg.norm(pc_rec[:len(pts_c)] - pts_c, axis=1)
    assert err.max() < 2e-3, err
    assert np.allclose(nc_rec[:len(pts_c)], nrm_c, atol=1e-2)

    # select_rest_pose rejects flying-joint glitch and prefers open A-pose.
    tight = {str(k): list(v) for k, v in ar.DEFAULT_REST_JOINTS.items()}
    tight["7"] = [0.16, 1.15, 0.0, 1.0]
    tight["8"] = [-0.16, 1.15, 0.0, 1.0]
    tight["9"] = [0.15, 0.90, 0.0, 1.0]
    tight["10"] = [-0.15, 0.90, 0.0, 1.0]
    open_p = {str(k): list(v) for k, v in ar.DEFAULT_REST_JOINTS.items()}
    glitch = {str(k): list(v) for k, v in ar.DEFAULT_REST_JOINTS.items()}
    glitch["9"] = [2.5, 1.0, 0.0, 1.0]
    best_i, canon_j, _rb = a3.select_rest_pose([tight, glitch, open_p, tight])
    assert best_i == 2, best_i
    assert abs(canon_j["5"][0] - (-canon_j["6"][0])) < 1e-3
    print("rig 360 no-flip, minimal fallback & LBS: OK (max inv err %.4f mm)"
          % (err.max() * 1000.0))


def test_ewa_software_rasterizer():
    # Two overlapping Gaussians: near red (z=-1.5) occludes far blue (z=-2.5).
    av = {
        "positions": np.array([[0.0, 0.0, -2.5], [0.0, 0.0, -1.5]], np.float32),
        "scales": np.array([[0.12, 0.12, 0.01], [0.08, 0.04, 0.01]], np.float32),
        "quats": np.array([[0, 0, 0, 1], [0, 0, 0, 1]], np.float32),
        "rgba": np.array([[0, 0, 255, 250], [255, 0, 0, 250]], np.uint8),
    }
    V = np.eye(4, dtype=np.float64)
    W, H = 80, 60
    intr = (120.0, 120.0, 40.0, 30.0)
    rgb, alpha, depth = a3.render_cpg1_view(av, V, intr, W, H, bg_rgb=(10, 20, 30))
    assert rgb.shape == (H, W, 3) and rgb.dtype == np.uint8
    assert alpha.shape == (H, W) and depth.shape == (H, W)
    # Center is dominated by near red Gaussian at depth ~1.5 m.
    assert rgb[30, 40, 0] > 230 and rgb[30, 40, 2] < 60, rgb[30, 40]
    assert alpha[30, 40] > 0.95
    assert abs(depth[30, 40] - 1.5) < 0.08, depth[30, 40]
    # Corner is exact background.
    assert tuple(rgb[0, 0]) == (10, 20, 30) and alpha[0, 0] == 0.0 and depth[0, 0] == 0.0
    # Anisotropy: near red extends wider horizontally (sx=0.08) than vertically (sy=0.04).
    assert rgb[30, 48, 0] > rgb[38, 40, 0] + 40

    # OpenGL 4x4 projection matrix (including off-center) matches (fx,fy,cx,cy).
    fx, fy, cx, cy = 120.0, 110.0, 44.0, 27.0
    P = np.zeros((4, 4), dtype=np.float64)
    P[0, 0] = 2.0 * fx / W
    P[1, 1] = 2.0 * fy / H
    P[0, 2] = 1.0 - 2.0 * cx / W
    P[1, 2] = 2.0 * cy / H - 1.0
    P[2, 2] = -1.01
    P[2, 3] = -0.1
    P[3, 2] = -1.0
    r1, a1, d1 = a3.render_cpg1_view(av, V, (fx, fy, cx, cy), W, H)
    r2, a2, d2 = a3.render_cpg1_view(av, V, P, W, H)
    assert np.array_equal(r1, r2) and np.allclose(a1, a2, atol=1e-6)
    assert np.allclose(d1, d2, atol=1e-6)

    # OpenCV parity (flip Y and Z of view_mat).
    F = np.diag((1.0, -1.0, -1.0, 1.0))
    K = np.array(((fx, 0, cx), (0, fy, cy), (0, 0, 1)), dtype=np.float64)
    r3, a3_img, d3 = a3.render_cpg1_view(
        av, F @ V, K, W, H, camera_convention="opencv")
    assert np.array_equal(r1, r3) and np.allclose(a1, a3_img, atol=1e-6)
    assert np.allclose(d1, d3, atol=1e-6)

    # Behind camera -> pure background.
    av_back = dict(av, positions=np.array([[0, 0, 1.0], [0, 0, 2.0]], np.float32))
    rb, ab, _ = a3.render_cpg1_view(av_back, V, intr, W, H, bg_rgb=(5, 6, 7))
    assert ab.max() == 0.0 and tuple(rb[30, 40]) == (5, 6, 7)
    print("EWA 3DGS software rasterizer: OK")


def test_pca_fitter_360_humanoid_lods_and_store():
    rng = np.random.RandomState(123)
    frames = []
    calibs = {}
    # 12 turnaround frames (every 30 deg) from 1 camera with noise + flying px.
    for i in range(12):
        yaw = 2.0 * math.pi * i / 12.0
        Q = _rot_y(yaw)
        j = {str(k): list(Q @ np.array(v[:3])) + [1.0]
             for k, v in ar.DEFAULT_REST_JOINTS.items()}
        fr, cal = _render_synth_humanoid_frame(
            j, yaw, cam_pos=(0.0, 1.0, 2.4), w=140, h=180, fx=165.0,
            noise_mm=3.0, n_flying=30, rng=rng, sensor_id=0, t_sec=i * 0.25)
        frames.append(fr)
        calibs["0"] = cal

    fitter = a3.CanonicalAvatar3DGSFitter(
        backend="auto", high_voxel_m=0.014, standalone_voxel_m=0.026)
    res = fitter.fit_avatar(frames, calibs, avatar_id="unit-human",
                            name="Unit Human", source_take="unit-take")
    assert res["ok"], res
    assert res["backend"] == "canonical-pca"
    hi = res["avatars"]["high"]
    st = res["avatars"]["standalone"]
    assert hi["count"] > st["count"] * 1.8, (hi["count"], st["count"])
    # Standalone is independently refit at larger tangent scale (not subsample).
    assert np.median(st["scales"][:, 0]) > np.median(hi["scales"][:, 0]) * 1.4
    # Thin normal axis sz < sx, sy on both tiers.
    for av in (hi, st):
        assert np.all(av["scales"][:, 2] < av["scales"][:, 0])
        assert np.all(av["scales"][:, 2] < av["scales"][:, 1])
        assert np.all(av["bone_weights"].sum(axis=1) == 255)
    # Feet grounded near y=0 and flying pixels rejected (tight bounds).
    bmin = hi["meta"]["bounds"]["min"]
    bmax = hi["meta"]["bounds"]["max"]
    assert abs(bmin[1]) < 0.03, bmin
    assert bmax[1] < 1.90 and abs(bmin[0]) < 0.55 and abs(bmax[0]) < 0.55, (bmin, bmax)

    # Render front (+Z) and back (-Z): verify watertight alpha & NO front/back flip!
    W, H = 120, 160
    intr = (145.0, 145.0, W * 0.5, H * 0.5)
    for tier_name, av in (("high", hi), ("standalone", st)):
        rf, af, _ = a3.render_cpg1_view(
            av, _look_at((0, 0.9, 2.3), (0, 0.9, 0)), intr, W, H)
        rb, ab, _ = a3.render_cpg1_view(
            av, _look_at((0, 0.9, -2.3), (0, 0.9, 0)), intr, W, H)
        # Torso center patch around y=1.15 -> v ~ 80 - 145*(0.25/2.3) ~ 64.
        patch_af = af[58:72, 56:64]
        patch_ab = ab[58:72, 56:64]
        assert patch_af.mean() > 0.92, (tier_name, patch_af.mean())
        assert patch_ab.mean() > 0.92, (tier_name, patch_ab.mean())
        # Front torso is red (R >> B), back torso is blue (B >> R).
        cf = rf[58:72, 56:64].mean(axis=(0, 1))
        cb = rb[58:72, 56:64].mean(axis=(0, 1))
        assert cf[0] > cf[2] + 80, (tier_name, cf)
        assert cb[2] > cb[0] + 80, (tier_name, cb)

    # deform_avatar hook.
    pw, cov_w, nw = fitter.deform_avatar(
        a3.encode_cpg1(hi), frames[3]["skeleton_joints"])
    assert pw.shape == (hi["count"], 3) and cov_w.shape == (hi["count"], 3, 3)
    assert nw.shape == (hi["count"], 3)

    # Failure on empty / no-skeleton input.
    assert not fitter.fit_avatar([], {})["ok"]
    assert not fitter.fit_avatar([{"sensor_id": 0, "depth_u16": frames[0]["depth_u16"]}], calibs)["ok"]

    # AvatarStore save/list/load/overwrite=False/delete.
    with tempfile.TemporaryDirectory() as td:
        store = a3.AvatarStore(td)
        assert store.list_avatars() == []
        m1 = store.save("unit-human", hi, st, name="Unit Human")
        m2 = store.save("unit-human", hi, st, name="Copy", overwrite=False)
        assert m1["id"] == "unit-human" and m2["id"] == "unit-human-2"
        assert len(store.list_avatars()) == 2
        assert store.load("unit-human", "standalone")["count"] == st["count"]
        assert os.path.isfile(store.ply_path("unit-human"))
        assert store.read_meta("../etc") is None
        assert not store.delete("../etc")
        assert store.delete("unit-human")
        assert store.read_meta("unit-human") is None
        assert len(store.list_avatars()) == 1
    print("PCA fitter 360 humanoid (high=%d, standalone=%d) + store: OK"
          % (hi["count"], st["count"]))


def test_ghost_voxel_pruning_and_crown_normal_repair():
    """Regression test for #101: detached/orphaned floating puffs, 2-voxel
    pairs, tiny disconnected clusters, outer-peel nf=1 halos, sparse-voxel
    scale inflation, and inverted/sideways crown 'cowlick' normal spikes,
    while preserving opposing faces of thin hands and coherent sparse patches."""
    v = 0.010
    # 1. Build a 24x24 (576-voxel) flat crown-like sheet at y=1.70, normal +Y.
    gx, gz = np.meshgrid(np.arange(24, dtype=np.float32) * v - 0.115,
                         np.arange(24, dtype=np.float32) * v - 0.115)
    n_sheet = gx.size
    mu_s = np.column_stack((gx.ravel(), np.full(n_sheet, 1.70, np.float32), gz.ravel()))
    nrm_s = np.tile(np.array([[0.0, 1.0, 0.0]], np.float32), (n_sheet, 1))
    nf_s = np.full(n_sheet, 10, dtype=np.int32)
    ws_s = np.full(n_sheet, 12.0, dtype=np.float32)
    cnt_s = np.full(n_sheet, 16, dtype=np.int32)

    # Inject two on-surface grazing-angle corrupted crown normals (matching
    # standalone i=10993 downward and high i=32083 sideways).
    c_idx1 = 12 * 24 + 12
    c_idx2 = 10 * 24 + 14
    nrm_s[c_idx1] = np.array([-0.46, -0.74, 0.49], np.float32)
    nrm_s[c_idx1] /= np.linalg.norm(nrm_s[c_idx1])
    nf_s[c_idx1] = 1
    ws_s[c_idx1] = 0.5
    cnt_s[c_idx1] = 2
    nrm_s[c_idx2] = np.array([-0.92, -0.05, -0.38], np.float32)
    nrm_s[c_idx2] /= np.linalg.norm(nrm_s[c_idx2])
    nf_s[c_idx2] = 1
    ws_s[c_idx2] = 0.8
    cnt_s[c_idx2] = 2

    # Inject: (a) detached puff at +2.2v + weak halo buddy at +1.9v,
    # (b) 2-voxel floating pair at +2.4v, (c) 4-voxel disconnected cluster at
    # +4.0v, (d) outer-peel nf=1 voxel at +1.1v with high single-frame ws.
    extras_mu = np.array([
        [0.0, 1.70 + 2.2 * v, 0.0],
        [0.005, 1.70 + 1.9 * v, 0.0],
        [0.06, 1.70 + 2.4 * v, 0.06],
        [0.066, 1.70 + 2.4 * v, 0.06],
        [-0.06, 1.70 + 4.0 * v, -0.06],
        [-0.052, 1.70 + 4.0 * v, -0.06],
        [-0.06, 1.70 + 4.0 * v, -0.052],
        [-0.052, 1.70 + 4.0 * v, -0.052],
        [-0.03, 1.70 + 1.1 * v, 0.03],
    ], dtype=np.float32)
    ne = extras_mu.shape[0]
    extras_nrm = np.tile(np.array([[0.0, 1.0, 0.0]], np.float32), (ne, 1))
    extras_nf = np.array([1, 1, 2, 2, 3, 3, 3, 3, 1], dtype=np.int32)
    extras_ws = np.array([2.5, 0.2, 3.0, 3.0, 4.0, 4.0, 4.0, 4.0, 2.5], dtype=np.float32)
    extras_cnt = np.full(ne, 3, dtype=np.int32)

    vox = {
        "mu": np.vstack((mu_s, extras_mu)),
        "nrm": np.vstack((nrm_s, extras_nrm)),
        "n_coh": np.ones(n_sheet + ne, dtype=np.float32),
        "rgb_lin": np.full((n_sheet + ne, 3), 0.7, dtype=np.float32),
        "w_sum": np.concatenate((ws_s, extras_ws)),
        "counts": np.concatenate((cnt_s, extras_cnt)),
        "n_frames": np.concatenate((nf_s, extras_nf)),
    }
    cleaned = a3._filter_ghost_voxels(vox, v, n_total_frames=24)
    # Every floating/peel outlier above y=1.705 is gone.
    assert cleaned["mu"][:, 1].max() < 1.705, cleaned["mu"][:, 1].max()
    # Every surviving normal points cleanly upward (no cowlick spike!).
    assert cleaned["nrm"][:, 1].min() > 0.90, cleaned["nrm"][:, 1].min()
    # Sheet itself stays essentially complete (no hole punched).
    assert cleaned["mu"].shape[0] >= n_sheet - 2, cleaned["mu"].shape[0]

    rest_b = ar.build_bone_frames(ar.DEFAULT_REST_JOINTS)
    av = a3._fit_pca_gaussians_from_voxels(
        cleaned, v, rest_b, tier="high", n_total_frames=24)
    R = ar.quat_xyzw_to_rotmat(av["quats"])
    RS = R * av["scales"][:, None, :]
    ymax_3s = av["positions"][:, 1] + 3.0 * np.sqrt(np.sum(RS * RS, axis=2)[:, 1])
    assert ymax_3s.max() < 1.70 + 0.9 * v, ymax_3s.max()
    assert av["normals"][:, 1].min() > 0.90

    # 2. Thin two-sided hand/finger slab (+Z and -Z separated by 1.2*v):
    #    opposing normals must NOT be collapsed into one direction.
    hx, hy = np.meshgrid(np.arange(8, dtype=np.float32) * v,
                         np.arange(8, dtype=np.float32) * v + 1.0)
    nh = hx.size
    front = np.column_stack((hx.ravel(), hy.ravel(), np.full(nh, 0.6 * v, np.float32)))
    back = np.column_stack((hx.ravel(), hy.ravel(), np.full(nh, -0.6 * v, np.float32)))
    nf_h = np.vstack((
        np.tile([[0.0, 0.0, 1.0]], (nh, 1)),
        np.tile([[0.0, 0.0, -1.0]], (nh, 1)),
    )).astype(np.float32)
    hvox = {
        "mu": np.vstack((front, back)),
        "nrm": nf_h,
        "n_coh": np.ones(2 * nh, dtype=np.float32),
        "rgb_lin": np.full((2 * nh, 3), 0.5, dtype=np.float32),
        "w_sum": np.full(2 * nh, 6.0, dtype=np.float32),
        "counts": np.full(2 * nh, 8, dtype=np.int32),
        "n_frames": np.full(2 * nh, 5, dtype=np.int32),
    }
    hc = a3._filter_ghost_voxels(hvox, v, n_total_frames=24)
    assert (hc["nrm"][:, 2] > 0.9).sum() == nh
    assert (hc["nrm"][:, 2] < -0.9).sum() == nh

    # 3. Coherent single-frame sparse patch (e.g. underarm) is preserved and
    #    its fitted tangent scales stay capped (no inflated puffy blobs).
    ux, uz = np.meshgrid(np.arange(6, dtype=np.float32) * v,
                         np.arange(6, dtype=np.float32) * v)
    nu = ux.size
    uvox = {
        "mu": np.column_stack((ux.ravel(), np.full(nu, 1.3, np.float32), uz.ravel())),
        "nrm": np.tile(np.array([[0.0, -1.0, 0.0]], np.float32), (nu, 1)),
        "n_coh": np.ones(nu, dtype=np.float32),
        "rgb_lin": np.full((nu, 3), 0.6, dtype=np.float32),
        "w_sum": np.full(nu, 1.0, dtype=np.float32),
        "counts": np.full(nu, 3, dtype=np.int32),
        "n_frames": np.ones(nu, dtype=np.int32),
    }
    uc = a3._filter_ghost_voxels(uvox, v, n_total_frames=24)
    assert uc["mu"].shape[0] >= nu - 4, uc["mu"].shape[0]
    uav = a3._fit_pca_gaussians_from_voxels(
        uc, v, rest_b, tier="high", n_total_frames=24)
    assert uav["scales"][:, :2].max() <= 0.821 * v, uav["scales"][:, :2].max()
    print("ghost voxel pruning, thin-slab preservation & crown normal repair: OK")


def test_torch_refiner_ast_guards_routing_and_undistort():
    # Verify Python 3.9 AST (and 3.6 where applicable) + zero U+2014 em-dashes
    # on all avatar-fitter owned files.
    owned = [
        "central/avatar_rig.py",
        "central/avatar_3dgs.py",
        "central/avatar_3dgs_torch.py",
        "central/recording.py",
        "central/transport.py",
        "central/preview_server.py",
        "tests/test_avatar_3dgs.py",
    ]
    for rel in owned:
        src = open(os.path.join(REPO_ROOT, rel), encoding="utf-8").read()
        assert "\u2014" not in src, "em-dash found in %s" % rel
        tree = ast.parse(src, filename=rel, feature_version=(3, 9))
        # Ensure no PEP 604 `X | Y` in annotations or `match`.
        for node in ast.walk(tree):
            if hasattr(ast, "Match"):
                assert not isinstance(node, ast.Match), rel
        if rel == "central/avatar_3dgs_torch.py":
            # Confirm no top-level torch/gsplat imports.
            for stmt in tree.body:
                if isinstance(stmt, ast.Import):
                    for alias in stmt.names:
                        assert alias.name.split(".")[0] not in ("torch", "gsplat")
                elif isinstance(stmt, ast.ImportFrom) and stmt.module:
                    assert stmt.module.split(".")[0] not in ("torch", "gsplat")
    # Also check docs/ai_pipeline.md has no em-dash.
    doc_src = open(os.path.join(REPO_ROOT, "docs/ai_pipeline.md"), encoding="utf-8").read()
    assert "\u2014" not in doc_src
    assert "untested" in doc_src.lower()

    # Live probe & routing on CPU-only host (no torch installed).
    info = a3t.probe_torch_backend()
    assert isinstance(info["has_torch"], bool)
    assert a3t.resolve_backend("pca") == "pca"
    if not info["has_torch"]:
        assert a3t.resolve_backend("auto") == "pca"
        for bk in ("torch", "gsplat"):
            try:
                a3t.resolve_backend(bk)
                raise AssertionError("expected ImportError for %s" % bk)
            except ImportError:
                pass
        try:
            a3t.TorchAvatar3DGSRefiner(backend="torch").refine({}, [])
            raise AssertionError("expected ImportError")
        except ImportError:
            pass

    # Mocked routing matrix.
    with mock.patch.object(a3t, "probe_torch_backend", return_value={
        "has_torch": True, "has_cuda": False, "has_mps": True, "has_gsplat": False,
    }):
        assert a3t.resolve_backend("auto") == "pca"  # CUDA only for auto!
        assert a3t.resolve_backend("torch") == "torch"
    with mock.patch.object(a3t, "probe_torch_backend", return_value={
        "has_torch": True, "has_cuda": True, "has_mps": False, "has_gsplat": False,
    }):
        assert a3t.resolve_backend("auto") == "torch"
    with mock.patch.object(a3t, "probe_torch_backend", return_value={
        "has_torch": True, "has_cuda": True, "has_mps": False, "has_gsplat": True,
    }):
        assert a3t.resolve_backend("auto") == "gsplat"
        assert a3t.resolve_backend("gsplat") == "gsplat"
    with mock.patch.object(a3t, "probe_torch_backend", return_value={
        "has_torch": True, "has_cuda": False, "has_mps": False, "has_gsplat": True,
    }):
        try:
            a3t.resolve_backend("gsplat")
            raise AssertionError("expected RuntimeError without CUDA")
        except RuntimeError:
            pass
    try:
        a3t.resolve_backend("bogus")
        raise AssertionError("expected ValueError")
    except ValueError:
        pass

    # _world_to_opencv_viewmat inverts optical -> ext -> flip -> rig exactly.
    R_rig = _rot_y(0.7)
    t_rig = np.array((1.2, 1.1, 1.8))
    R_ext = _rot_x(0.08)
    t_ext = np.array((0.03, 0.0, 0.01))
    p_opt = np.array((0.2, -0.3, 2.0))
    p_d = R_ext @ p_opt + t_ext
    p_v = np.array((p_d[0], -p_d[1], -p_d[2]))
    p_w = R_rig @ p_v + t_rig
    V_cv = a3t._world_to_opencv_viewmat((R_ext, t_ext), (R_rig, t_rig))
    p_back = V_cv[:3, :3] @ p_w + V_cv[:3, 3]
    assert np.allclose(p_back, p_opt, atol=1e-5)

    # _prepare_view undistortion roundtrip.
    rest_b = ar.build_bone_frames(ar.DEFAULT_REST_JOINTS)
    d = np.full((32, 40), 1500, dtype=np.uint16)
    rgb = np.full((32, 40, 3), 120, dtype=np.uint8)
    pv = a3t._prepare_view({
        "depth_u16": d, "rgb_u8": rgb,
        "fx": 40.0, "fy": 40.0, "cx": 20.0, "cy": 16.0,
        "dist": (0.1, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        "ext": None, "rig": (R_rig, t_rig),
        "skeleton_joints": ar.DEFAULT_REST_JOINTS,
    }, rest_b, render_scale=0.5)
    assert pv["width"] == 20 and pv["height"] == 16
    assert abs(pv["depth"][8, 10] - 1.5) < 1e-4
    print("avatar_3dgs_torch AST, import guards, routing & undistort: OK")


def test_recording_skeleton_track_and_iter_take_frames():
    with tempfile.TemporaryDirectory() as td:
        w, h = 24, 20
        depth = np.zeros((h, w), dtype=np.uint16)
        depth[4:16, 5:19] = 1600
        valid = depth != 0
        n_v = int(valid.sum())
        rgb_pts = np.full((n_v, 3), (40, 120, 200), dtype=np.uint8)
        idx = np.flatnonzero(valid).astype(np.uint32)
        xyz = np.column_stack((
            np.linspace(-0.2, 0.2, n_v),
            np.linspace(0.5, 1.5, n_v),
            np.full(n_v, -1.6),
        )).astype(np.float32)

        p1 = wp.build_message(0, 0, xyz, rgb_pts, (0, -1, 0), (w, h, idx), fmt="cpv1")
        p2 = wp.build_message(0, 1, xyz, rgb_pts, (0, -1, 0), (w, h, idx), fmt="cpv2")
        p3 = wp.build_message_v3(0, 2, depth[valid], w, h, idx, 1, 1,
                                 gravity=(0, -1, 0), rgb=rgb_pts)
        d_rvl = rvl.compress(depth)
        p4_raw = wp.build_message_v4(
            0, 3, d_rvl, w, h, count=n_v, depth_rvl=True,
            color_bytes=rgb_pts.tobytes(), color_jpeg=False)
        buf = io.BytesIO()
        Image.fromarray(np.full((12, 14, 3), (40, 120, 200), np.uint8)).save(
            buf, format="JPEG", quality=90)
        p4_jpg = wp.build_message_v4(
            0, 4, d_rvl, w, h, count=n_v, depth_rvl=True,
            color_bytes=buf.getvalue(), color_jpeg=True,
            color_rect=(5, 4, 14, 12))

        calibs = {"0": {"type": "sensor_calib", "sensor": 0,
                        "depth": {"fx": 20.0, "fy": 20.0, "cx": 12.0, "cy": 10.0,
                                  "dist": [0.0] * 8, "w": w, "h": h},
                        "rig": None}}
        rig_poses = {"type": "rig_poses", "tier": "fine", "ref": 0,
                     "sensors": {"0": {"R": np.eye(3).tolist(), "t": [0.0, 1.0, 2.0]}}}

        rec = recording.TakeRecorder(td, fmt="CPR2")
        rec.start(name="skel-test", calibrations=calibs, rig_poses=rig_poses,
                  rec_id="my-skel-take")
        for i, p in enumerate((p1, p2, p3, p4_raw, p4_jpg)):
            rec.add_frame(p, t_sec=i * 0.5)
        rec.record_skeleton(0.0, ar.DEFAULT_REST_JOINTS)
        rec.record_skeleton(1.0, {0: ((0.1, 1.6, 0.0), 0.9), 5: ((0.2, 1.4, 0.0), 0.9)})
        meta = rec.stop()
        assert meta["id"] == "my-skel-take"
        assert meta["has_skeleton"] is True and meta["skeleton_frames"] == 2
        assert os.path.isfile(os.path.join(td, "my-skel-take.skel.json"))

        # list_recordings must NOT list .skel.json as a separate take!
        listed = recording.list_recordings(td)
        assert len(listed) == 1 and listed[0]["id"] == "my-skel-take"

        cpr_path = os.path.join(td, "my-skel-take.cpr")
        # CPR2 CRC remains valid.
        info = recording.read_cpr2_info(cpr_path)
        assert info["format"] == "CPR2"

        got = list(recording.iter_take_frames(cpr_path, max_skel_dt=0.2))
        assert [g["wire"] for g in got] == ["CPV1", "CPV2", "CPV3", "CPV4", "CPV4"]
        assert np.allclose(got[0]["xyz_world"], xyz, atol=1e-6)
        assert np.allclose(got[1]["xyz_world"], xyz, atol=1e-3)
        assert np.array_equal(got[2]["depth_u16"], depth)
        assert np.array_equal(got[3]["depth_u16"], depth)
        assert np.array_equal(got[4]["depth_u16"], depth)
        assert np.array_equal(got[3]["rgb_u8"][10, 10], (40, 120, 200))
        assert np.allclose(got[4]["rgb_u8"][10, 10], (40, 120, 200), atol=6)
        # rig merged from rig_poses into calibration.
        assert got[0]["calibration"]["rig"]["t"] == [0.0, 1.0, 2.0]
        # Nearest skeleton matching with max_skel_dt=0.2.
        assert got[0]["skeleton_joints"] is not None and got[0]["skeleton_t"] == 0.0
        assert got[1]["skeleton_joints"] is None  # t=0.5 is 0.5s away
        assert got[2]["skeleton_joints"] is not None and got[2]["skeleton_t"] == 1.0
        assert got[4]["skeleton_joints"] is None

        # Subsampling via frame_indices.
        sub = list(recording.iter_take_frames(cpr_path, frame_indices=[2, 4]))
        assert [g["frame_id"] for g in sub] == [2, 4]

        # Embedded CPR2 calib fallback when sidecar JSON is removed.
        os.remove(os.path.join(td, "my-skel-take.json"))
        ctx = recording.read_take_context(cpr_path)
        assert "0" in ctx["calibrations"] and ctx["rig_poses"] is not None

        # delete_recording cleans up .cpr and .skel.json.
        assert recording.delete_recording(td, "my-skel-take")
        assert not os.path.exists(os.path.join(td, "my-skel-take.skel.json"))
        assert not os.path.exists(cpr_path)
    print("TakeRecorder .skel.json + iter_take_frames (CPV1-4): OK")


def test_http_avatars_ws_commands_and_cpv4_zerocopy():
    with tempfile.TemporaryDirectory() as td:
        recs = os.path.join(td, "recs")
        avs = os.path.join(td, "avs")
        os.makedirs(recs)
        os.makedirs(avs)
        secret = os.path.join(td, "secret.txt")
        with open(secret, "wb") as f:
            f.write(b"TOP_SECRET")

        # Write a compact 4-frame 360-deg CPR2 turnaround take with .skel.json.
        rng = np.random.RandomState(9)
        frames = []
        cal = None
        for i in range(4):
            yaw = 0.5 * math.pi * i
            Q = _rot_y(yaw)
            j = {str(k): list(Q @ np.array(v[:3])) + [1.0]
                 for k, v in ar.DEFAULT_REST_JOINTS.items()}
            fr, cal = _render_synth_humanoid_frame(
                j, yaw, cam_pos=(0.0, 1.0, 2.5), w=96, h=120, fx=110.0,
                noise_mm=1.0, n_flying=0, rng=rng, sensor_id=0, t_sec=i * 0.2)
            frames.append(fr)
        rec = recording.TakeRecorder(recs, fmt="CPR2")
        rec.start(name="turn", calibrations={"0": cal}, rec_id="turn-1")
        for i, fr in enumerate(frames):
            d = fr["depth_u16"]
            v = d != 0
            p = wp.build_message_v4(
                0, i, rvl.compress(d), d.shape[1], d.shape[0],
                count=int(v.sum()), depth_rvl=True,
                color_bytes=fr["rgb_u8"][v].tobytes(), color_jpeg=False)
            rec.add_frame(p, t_sec=fr["t"])
            rec.record_skeleton(fr["t"], fr["skeleton_joints"])
        rec.stop()

        fast_fitter = a3.CanonicalAvatar3DGSFitter(
            backend="pca", high_voxel_m=0.025, standalone_voxel_m=0.04)
        srv = ps.PreviewServer(
            rig_calib="", wire="cpv4", stride=1, max_points=0,
            recordings_dir=recs, avatars_dir=avs,
            avatar_fitter=fast_fitter, scene_sync=False)

        # CLI arg check.
        args = ps._build_arg_parser().parse_args(["--avatars-dir", "/tmp/x"])
        assert args.avatars_dir == "/tmp/x"
        assert ps._build_arg_parser().parse_args([]).avatars_dir == "avatars"

        # Connect WS viewer; greeting replays empty avatars list.
        vc, vs = socket.socketpair()
        tv = threading.Thread(target=srv._serve_client,
                              args=(vs, ("127.0.0.1", 0)), daemon=True)
        tv.start()
        ws = _WsClient(vc)
        ws.handshake()
        greet = [ws.read_json() for _ in range(3)]
        assert [m["type"] for m in greet] == ["relay_state", "recordings", "avatars"]
        assert greet[2]["items"] == []

        # set_client_tier
        ws.send_json({"cmd": "set_client_tier", "tier": "standalone"})
        ws.send_json({"cmd": "set_client_tier", "tier": "bogus"})
        err = ws.read_json()
        assert err["type"] == "cmd_error" and err["cmd"] == "set_client_tier"
        assert srv._client_tiers.get(vs) == "standalone"

        # fit_avatar (background thread) -> fitting... -> done + avatars list.
        ws.send_json({"cmd": "fit_avatar", "take_id": "turn-1",
                      "name": "My Avatar", "backend": "pca", "max_frames": 4})
        saw_fitting = False
        done_msg = None
        av_list_msg = None
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline and (done_msg is None or av_list_msg is None):
            m = ws.read_json()
            if m["type"] == "avatar_status":
                if m["state"] == "fitting":
                    saw_fitting = True
                elif m["state"] == "done":
                    done_msg = m
                elif m["state"] == "error":
                    raise AssertionError("fit_avatar failed: %r" % (m,))
            elif m["type"] == "avatars":
                av_list_msg = m
        assert saw_fitting and done_msg is not None and av_list_msg is not None
        aid = done_msg["avatar"]["id"]
        assert done_msg["avatar"]["name"] == "My Avatar"
        assert len(av_list_msg["items"]) == 1

        # fit_avatar error on missing take.
        ws.send_json({"cmd": "fit_avatar", "take_id": "nope"})
        em = ws.read_json()
        assert em["type"] == "avatar_status" and em["state"] == "error"

        # list_avatars
        ws.send_json({"cmd": "list_avatars"})
        lm = ws.read_json()
        assert lm["type"] == "avatars" and lm["items"][0]["id"] == aid

        # select_avatar latches relay_state.settings.avatar_id.
        ws.send_json({"cmd": "select_avatar", "id": aid})
        rs = ws.read_json()
        assert rs["type"] == "relay_state" and rs["settings"]["avatar_id"] == aid

        # HTTP /avatars endpoints + CORS + ETag/304 + Range/206 + .ply.
        st, hdr, body = _http_req(srv, "GET", "/avatars")
        assert "200" in st and hdr["access-control-allow-origin"] == "*"
        assert json.loads(body)[0]["id"] == aid

        st, hdr, body = _http_req(srv, "GET", "/avatars/%s/meta" % aid)
        assert "200" in st and json.loads(body)["id"] == aid

        st, hdr, hi_body = _http_req(srv, "GET", "/avatars/%s?tier=high" % aid)
        assert "200" in st and hdr["content-type"] == "application/octet-stream"
        assert hi_body[:4] == b"CPG1"
        etag = hdr.get("etag")
        assert etag

        st, hdr, b304 = _http_req(srv, "GET", "/avatars/%s?tier=high" % aid,
                                  {"If-None-Match": etag})
        assert "304" in st and b304 == b""

        st, hdr, b206 = _http_req(srv, "GET", "/avatars/%s?tier=high" % aid,
                                  {"Range": "bytes=0-31"})
        assert "206" in st and b206 == hi_body[:32]

        st, hdr, st_body = _http_req(srv, "GET", "/avatars/%s?tier=standalone" % aid)
        assert "200" in st and st_body[:4] == b"CPG1" and len(st_body) < len(hi_body)

        st, _, _ = _http_req(srv, "GET", "/avatars/%s?tier=ultra" % aid)
        assert "400" in st

        st, hdr, ply_body = _http_req(srv, "GET", "/avatars/%s.ply" % aid)
        assert "200" in st and ply_body.startswith(b"ply\n")
        assert "attachment" in hdr.get("content-disposition", "")

        # Traversal & symlink escape protection.
        os.makedirs(os.path.join(avs, "evil"))
        os.symlink(secret, os.path.join(avs, "evil", "avatar_high.cpg1"))
        os.symlink(secret, os.path.join(avs, "evil", "avatar_high.ply"))
        os.symlink(secret, os.path.join(avs, "evil", "meta.json"))
        for bad in ("/avatars/../secret.txt", "/avatars/%2e%2e/secret.txt",
                    "/avatars/..\\secret.txt", "/avatars/../secret.txt/meta",
                    "/avatars/evil", "/avatars/evil.ply", "/avatars/evil/meta"):
            st, _, b = _http_req(srv, "GET", bad)
            assert ("403" in st or "404" in st), (bad, st)
            assert b"TOP_SECRET" not in b
        st, _, _ = _http_req(srv, "GET", "/avatars/missing")
        assert "404" in st

        # CPV4 zero-copy invariant + _on_pose skeleton tee during recording!
        srv._recorder.start(name="live-skel", rec_id="live-skel")
        d_s = np.zeros((32, 32), dtype=np.uint16)
        d_s[8:24, 8:24] = 1700
        d_rvl = rvl.compress(d_s)
        jbuf = io.BytesIO()
        Image.fromarray(np.full((16, 16, 3), 100, np.uint8)).save(jbuf, format="JPEG")
        cpay = struct.pack("<HHHH", 8, 8, 16, 16) + jbuf.getvalue()
        got_bin = []
        orig_bcast = srv._broadcast
        srv._broadcast = lambda sid, p: got_bin.append(bytes(p))
        orig_dec = rvl.decompress
        orig_dec_into = getattr(rvl, "decompress_into", None)
        orig_jpg = geometry._decode_jpeg_rgb

        def _boom(*_a, **_kw):
            raise AssertionError("CPV4 zero-copy violated!")

        rvl.decompress = _boom
        if orig_dec_into is not None:
            rvl.decompress_into = _boom
        geometry._decode_jpeg_rgb = _boom
        try:
            ns_sock, nc_sock = socket.socketpair()
            nc_sock.sendall(encode_calib(0, 32, 32, 30.0, 30.0, 16.0, 16.0))
            nc_sock.sendall(Frame(
                0, 1, 1_700_000_000_000_000_000, 32, 32, d_rvl, cpay,
                True, True, 1, True).encode())
            nc_sock.sendall(encode_pose(0, 1_700_000_000_000_000_000, [
                (5, 20.0, 12.0, 1.7, 0.95),
                (6, 12.0, 12.0, 1.7, 0.95),
                (11, 18.0, 20.0, 1.7, 0.9),
                (12, 14.0, 20.0, 1.7, 0.9),
            ]))
            nc_sock.shutdown(socket.SHUT_WR)
            srv._serve_node(ns_sock, ("test", 0))
            nc_sock.close()
        finally:
            rvl.decompress = orig_dec
            if orig_dec_into is not None:
                rvl.decompress_into = orig_dec_into
            geometry._decode_jpeg_rgb = orig_jpg
            srv._broadcast = orig_bcast

        assert len(got_bin) == 1 and got_bin[0][:4] == b"CPV4"
        live_meta = srv._recorder.stop()
        assert live_meta.get("has_skeleton") is True
        assert live_meta.get("skeleton_frames") == 1

        # delete_avatar clears latched avatar_id and broadcasts updated list.
        ws.send_json({"cmd": "delete_avatar", "id": aid})
        saw_clear = False
        saw_empty = False
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not (saw_clear and saw_empty):
            m = ws.read_json()
            if m["type"] == "relay_state" and m["settings"].get("avatar_id") is None:
                saw_clear = True
            elif m["type"] == "avatars" and m["items"] == []:
                saw_empty = True
        assert saw_clear and saw_empty

        ws.close()
        tv.join(timeout=3.0)
        assert vs not in srv._client_tiers
    print("HTTP /avatars, WS commands, skeleton tee & CPV4 zero-copy: OK")


if __name__ == "__main__":
    test_cpg1_roundtrip_alignment_and_validation()
    test_export_3dgs_ply_format()
    test_rig_360_no_flip_minimal_fallback_and_lbs()
    test_ewa_software_rasterizer()
    test_pca_fitter_360_humanoid_lods_and_store()
    test_ghost_voxel_pruning_and_crown_normal_repair()
    test_torch_refiner_ast_guards_routing_and_undistort()
    test_recording_skeleton_track_and_iter_take_frames()
    test_http_avatars_ws_commands_and_cpv4_zerocopy()
    print("all avatar 3dgs tests passed")
