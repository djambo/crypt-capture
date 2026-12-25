"""
Canonical rigged 3D Gaussian Splatting (3DGS) human avatar fitter, `CPG1`
binary codec, standard INRIA/SuperSplat `.ply` exporter, vectorized CPU EWA
3DGS software rasterizer, and `AvatarStore`.

Pipeline (`CanonicalAvatar3DGSFitter`, subclass of `Avatar3DGSBackend`):
  1. Select the cleanest, most open, upright canonical rest pose from the
     multi-view RGB-D + COCO-17 skeleton turnaround sequence (rejecting
     flying-joint frames via median bone-length consistency), yaw-aligned to
     face +Z and grounded at y = 0.
  2. Per frame: reject ToF flying pixels & grazing-angle edges on the cropped
     depth grid, unproject via distortion-aware Brown-Conrady ray tables into
     world space, compute outward camera-ray-aligned surface normals, and
     inverse-skin into canonical space via `central.avatar_rig.inverse_skin_points`.
  3. Filter low-support ghost/halo voxels using multi-frame and relative local
     neighborhood consistency, apply 1-pass normal-aligned MLS denoising to
     collapse ToF axial noise without merging opposing thin surfaces, and fit
     oriented anisotropic 3D Gaussians via `scipy.spatial.cKDTree` local PCA
     (`sx, sy` tangent plane, thin `sz` along outward normal), view-angle-
     weighted linear-space RGB fusion, and calibrated solid opacity.
  4. Emit BOTH LOD tiers with independently refit voxel-scale covariances so
     `standalone` stays watertight (never a holey subsample):
       - `high`: ~35k-65k Gaussians (PCVR / Vision Pro / Desktop, ~9 mm voxel)
       - `standalone`: ~10k-20k Gaussians (Quest 3 / Pixel Fold, ~15 mm voxel)
  5. Optional PyTorch / `gsplat` CUDA differentiable refinement via
     `central/avatar_3dgs_torch.py` when `backend` is `"torch"`, `"gsplat"`,
     or `"auto"` with a CUDA GPU available. (CUDA execution is untested on
     CPU-only hosts.)
"""

import copy
import json
import math
import os
import re
import shutil
import struct
import threading
import time

import numpy as np

from central import avatar_rig, geometry, recording
from central.depth_enhance import Avatar3DGSBackend

# --- CPG1 binary format (little-endian, 4-byte aligned) --------------------

CPG1_MAGIC = b"CPG1"
CPG1_VERSION = 1
CPG1_HEADER_BYTES = 32
CPG1_RECORD_STRIDE = 56
CPG1_FLAG_HAS_NORMALS = 0x01
CPG1_FLAG_HAS_RIG = 0x02

_CPG1_HEADER = struct.Struct("<4sHHIIIIII")
assert _CPG1_HEADER.size == CPG1_HEADER_BYTES

CPG1_RECORD_DTYPE = np.dtype([
    ("pos", "<f4", (3,)),       # 0..11: canonical Y-up metres
    ("scale", "<f4", (3,)),     # 12..23: linear std-dev (m), sz = normal axis
    ("quat", "<f4", (4,)),      # 24..39: unit quat (qx, qy, qz, qw) local->canon
    ("rgba", "u1", (4,)),       # 40..43: sRGB r,g,b + linear alpha opacity
    ("bone_idx", "u1", (4,)),   # 44..47: top-4 LBS bone indices
    ("bone_w", "u1", (4,)),     # 48..51: top-4 LBS weights summing to 255
    ("normal", "i1", (3,)),     # 52..54: canonical unit normal * 127
    ("conf", "u1"),             # 55: confidence 0..255
])
assert CPG1_RECORD_DTYPE.itemsize == CPG1_RECORD_STRIDE

# Standard 0th-order spherical harmonic constant for INRIA/SuperSplat 3DGS PLY.
SH_C0 = 0.28209479177387814

VALID_TIERS = ("high", "standalone")
VALID_BACKENDS = ("auto", "pca", "torch", "gsplat")

_AVATAR_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_TIER_FILES = {
    "high": "avatar_high.cpg1",
    "standalone": "avatar_standalone.cpg1",
}
_PLY_FILE = "avatar_high.ply"
_META_FILE = "meta.json"


def safe_avatar_id(avatar_id):
    """Return `avatar_id` if safe as a single directory/file name, else None."""
    if (isinstance(avatar_id, str) and avatar_id and avatar_id != "."
            and ".." not in avatar_id and "\x00" not in avatar_id
            and _AVATAR_ID_RE.match(avatar_id)):
        return avatar_id
    return None


def srgb_to_linear(c):
    """Convert sRGB float array in [0, 1] to linear RGB (IEC 61966-2-1)."""
    x = np.clip(np.asarray(c, dtype=np.float32), 0.0, 1.0)
    return np.where(
        x <= 0.04045,
        x / np.float32(12.92),
        np.power((x + np.float32(0.055)) / np.float32(1.055), np.float32(2.4)),
    ).astype(np.float32)


def linear_to_srgb(c):
    """Convert linear RGB float array in [0, 1] to sRGB (IEC 61966-2-1)."""
    x = np.clip(np.asarray(c, dtype=np.float32), 0.0, 1.0)
    return np.where(
        x <= 0.0031308,
        x * np.float32(12.92),
        np.float32(1.055) * np.power(np.maximum(x, np.float32(0.0)),
                                     np.float32(1.0 / 2.4)) - np.float32(0.055),
    ).astype(np.float32)


def _extract_rgba_u8(avatar, n):
    if avatar.get("rgba") is not None:
        rgba = np.asarray(avatar["rgba"])
        if rgba.shape != (n, 4):
            raise ValueError("rgba must have shape (%d, 4), got %s" % (n, rgba.shape))
        if np.issubdtype(rgba.dtype, np.floating):
            return np.clip(np.rint(rgba * 255.0), 0, 255).astype(np.uint8)
        return np.clip(rgba, 0, 255).astype(np.uint8)
    rgba = np.empty((n, 4), dtype=np.uint8)
    rgb = avatar.get("rgb")
    if rgb is None:
        rgba[:, :3] = 200
    else:
        ra = np.asarray(rgb)
        if ra.shape != (n, 3):
            raise ValueError("rgb must have shape (%d, 3), got %s" % (n, ra.shape))
        if np.issubdtype(ra.dtype, np.floating):
            rgba[:, :3] = np.clip(np.rint(ra * 255.0), 0, 255).astype(np.uint8)
        else:
            rgba[:, :3] = np.clip(ra, 0, 255).astype(np.uint8)
    op = avatar.get("opacity")
    if op is None:
        rgba[:, 3] = 242
    else:
        oa = np.asarray(op).reshape(n)
        if np.issubdtype(oa.dtype, np.floating):
            rgba[:, 3] = np.clip(np.rint(oa * 255.0), 0, 255).astype(np.uint8)
        else:
            rgba[:, 3] = np.clip(oa, 0, 255).astype(np.uint8)
    return rgba


def encode_cpg1(avatar, meta=None):
    """Serialize a canonical 3DGS avatar dict into little-endian `CPG1` bytes.

    Args:
        avatar: dict with `positions (N,3)`, `scales (N,3)`, `quats (N,4)`
            (qx, qy, qz, qw), `rgba (N,4)` (or `rgb` + `opacity`), optional
            `bone_idx (N,4)`, `bone_weights (N,4)`, `normals (N,3)`,
            `confidence (N,)`, and optional `meta`.
        meta: optional metadata dict overriding `avatar.get("meta")`.

    Returns:
        `bytes` of length `32 + ((meta_len + 3) & ~3) + N * 56`.
    """
    pos = np.asarray(avatar["positions"], dtype=np.float32).reshape(-1, 3)
    n = int(pos.shape[0])
    scales = np.asarray(avatar["scales"], dtype=np.float32).reshape(n, 3)
    quats = np.asarray(avatar["quats"], dtype=np.float32).reshape(n, 4)

    if n > 0:
        if not np.all(np.isfinite(pos)):
            raise ValueError("CPG1 positions contain NaN/Inf")
        scales = np.where(np.isfinite(scales), np.maximum(scales, 1e-5), 1e-3).astype(np.float32)
        qn = np.linalg.norm(quats.astype(np.float64), axis=1, keepdims=True)
        q_ok = (qn[:, 0] > 1e-12) & np.isfinite(qn[:, 0])
        quats_n = np.empty((n, 4), dtype=np.float32)
        if np.any(q_ok):
            quats_n[q_ok] = (quats[q_ok] / qn[q_ok]).astype(np.float32)
        if np.any(~q_ok):
            quats_n[~q_ok] = (0.0, 0.0, 0.0, 1.0)
        quats = quats_n

    rgba = _extract_rgba_u8(avatar, n)

    meta_obj = copy.deepcopy(meta if meta is not None else (avatar.get("meta") or {}))
    if "bounds" not in meta_obj:
        if n > 0:
            meta_obj["bounds"] = {
                "min": [round(float(v), 5) for v in pos.min(axis=0)],
                "max": [round(float(v), 5) for v in pos.max(axis=0)],
            }
        else:
            meta_obj["bounds"] = {"min": [0.0, 0.0, 0.0], "max": [0.0, 0.0, 0.0]}

    flags = 0
    normals_in = avatar.get("normals")
    normals_i8 = np.zeros((n, 3), dtype=np.int8)
    if normals_in is not None:
        flags |= CPG1_FLAG_HAS_NORMALS
        na = np.asarray(normals_in).reshape(n, 3)
        if na.dtype == np.int8:
            normals_i8 = np.clip(na, -127, 127).astype(np.int8)
        elif n > 0:
            nf = na.astype(np.float64)
            nn = np.linalg.norm(nf, axis=1, keepdims=True)
            nf = np.where(nn > 1e-8, nf / np.maximum(nn, 1e-8), 0.0)
            normals_i8 = np.clip(np.rint(nf * 127.0), -127, 127).astype(np.int8)

    b_idx_in = avatar.get("bone_idx")
    b_w_in = avatar.get("bone_weights")
    rest_bones = meta_obj.get("rest_bones") or []
    bone_names = meta_obj.get("bone_names") or []
    num_bones = int(len(rest_bones) or len(bone_names) or 0)
    b_idx = np.zeros((n, 4), dtype=np.uint8)
    b_w = np.zeros((n, 4), dtype=np.uint8)
    if b_idx_in is not None and b_w_in is not None:
        flags |= CPG1_FLAG_HAS_RIG
        if num_bones == 0:
            num_bones = avatar_rig.NUM_BONES
        bi = np.asarray(b_idx_in).reshape(n, 4)
        b_idx = np.clip(bi, 0, max(0, num_bones - 1)).astype(np.uint8)
        bw = np.asarray(b_w_in).reshape(n, 4)
        if bw.dtype == np.uint8 and (n == 0 or np.all(bw.sum(axis=1) == 255)):
            b_w = bw.copy()
        else:
            b_w = avatar_rig.quantize_lbs_weights_u8(bw)
    elif n > 0:
        b_w[:, 0] = 255

    conf_in = avatar.get("confidence")
    if conf_in is None:
        conf_u8 = np.full(n, 255, dtype=np.uint8)
    else:
        ca = np.asarray(conf_in).reshape(n)
        if np.issubdtype(ca.dtype, np.floating):
            conf_u8 = np.clip(np.rint(ca * 255.0), 0, 255).astype(np.uint8)
        else:
            conf_u8 = np.clip(ca, 0, 255).astype(np.uint8)

    meta_bytes = json.dumps(
        meta_obj, separators=(",", ":"), sort_keys=False).encode("utf-8")
    meta_len = len(meta_bytes)
    meta_padded = (meta_len + 3) & ~3
    pad_len = meta_padded - meta_len

    recs = np.empty(n, dtype=CPG1_RECORD_DTYPE)
    if n > 0:
        recs["pos"] = pos
        recs["scale"] = scales
        recs["quat"] = quats
        recs["rgba"] = rgba
        recs["bone_idx"] = b_idx
        recs["bone_w"] = b_w
        recs["normal"] = normals_i8
        recs["conf"] = conf_u8

    header = _CPG1_HEADER.pack(
        CPG1_MAGIC, CPG1_VERSION, flags, n, num_bones,
        meta_len, CPG1_RECORD_STRIDE, 0, 0)
    return b"".join((header, meta_bytes, b"\x00" * pad_len, recs.tobytes()))


def decode_cpg1(data):
    """Parse and validate a `CPG1` binary buffer into an avatar dict of
    contiguous NumPy arrays. Raises `ValueError` on malformed input."""
    mv = memoryview(data)
    total = len(mv)
    if total < CPG1_HEADER_BYTES:
        raise ValueError("CPG1 buffer too short (%d < %d)"
                         % (total, CPG1_HEADER_BYTES))
    (magic, ver, flags, n, num_bones, meta_len,
     stride, res0, res1) = _CPG1_HEADER.unpack_from(mv, 0)
    if magic != CPG1_MAGIC:
        raise ValueError("bad CPG1 magic: %r" % (magic,))
    if ver != CPG1_VERSION:
        raise ValueError("unsupported CPG1 version: %d" % ver)
    if stride != CPG1_RECORD_STRIDE:
        raise ValueError("unsupported CPG1 record_stride: %d (expected %d)"
                         % (stride, CPG1_RECORD_STRIDE))
    meta_padded = (meta_len + 3) & ~3
    rec_off = CPG1_HEADER_BYTES + meta_padded
    if rec_off > total:
        raise ValueError("truncated CPG1 metadata section")
    expected = rec_off + n * stride
    if total != expected:
        raise ValueError("CPG1 length mismatch: got %d, expected %d"
                         % (total, expected))

    meta_raw = bytes(mv[CPG1_HEADER_BYTES:CPG1_HEADER_BYTES + meta_len])
    try:
        meta = json.loads(meta_raw.decode("utf-8")) if meta_len else {}
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError("invalid CPG1 metadata JSON: %s" % exc) from exc
    if not isinstance(meta, dict):
        raise ValueError("CPG1 metadata JSON must be an object")

    recs = np.frombuffer(mv, dtype=CPG1_RECORD_DTYPE, count=n, offset=rec_off)
    pos = np.array(recs["pos"], dtype=np.float32, copy=True)
    scales = np.array(recs["scale"], dtype=np.float32, copy=True)
    quats = np.array(recs["quat"], dtype=np.float32, copy=True)
    rgba = np.array(recs["rgba"], dtype=np.uint8, copy=True)
    bone_idx = np.array(recs["bone_idx"], dtype=np.uint8, copy=True)
    bone_w = np.array(recs["bone_w"], dtype=np.uint8, copy=True)
    normals_i8 = np.array(recs["normal"], dtype=np.int8, copy=True)
    conf = np.array(recs["conf"], dtype=np.uint8, copy=True)

    nf = normals_i8.astype(np.float32) / np.float32(127.0)
    if n > 0:
        nn = np.linalg.norm(nf, axis=1, keepdims=True)
        nf = np.where(nn > 1e-6, nf / np.maximum(nn, 1e-6), 0.0).astype(np.float32)

    return {
        "header": {
            "magic": "CPG1",
            "version": int(ver),
            "flags": int(flags),
            "num_gaussians": int(n),
            "num_bones": int(num_bones),
            "meta_len": int(meta_len),
            "meta_padded": int(meta_padded),
            "record_stride": int(stride),
            "reserved0": int(res0),
            "reserved1": int(res1),
        },
        "meta": meta,
        "count": int(n),
        "num_bones": int(num_bones),
        "positions": pos,
        "scales": scales,
        "quats": quats,
        "rgba": rgba,
        "rgb": rgba[:, :3].copy(),
        "opacity": (rgba[:, 3].astype(np.float32) / np.float32(255.0)),
        "bone_idx": bone_idx,
        "bone_weights": bone_w,
        "normals": nf,
        "normals_i8": normals_i8,
        "confidence": conf,
    }


def export_3dgs_ply(avatar, path=None):
    """Export a 3DGS avatar (decoded dict or raw `CPG1` bytes) as a standard
    INRIA / SuperSplat binary little-endian `.ply`:
      `x, y, z, nx, ny, nz, f_dc_0..2, opacity (logit), scale_0..2 (log),
       rot_0..3 (w, x, y, z)`.

    If `path` is provided, writes atomically and returns `path`; otherwise
    returns the raw PLY `bytes`.
    """
    if isinstance(avatar, (bytes, bytearray, memoryview)):
        avatar = decode_cpg1(avatar)
    pos = np.asarray(avatar["positions"], dtype=np.float32).reshape(-1, 3)
    n = int(pos.shape[0])
    scales = np.maximum(
        np.asarray(avatar["scales"], dtype=np.float32).reshape(n, 3), 1e-6)
    quats = np.asarray(avatar["quats"], dtype=np.float64).reshape(n, 4)
    if n > 0:
        qn = np.linalg.norm(quats, axis=1, keepdims=True)
        quats = np.where(qn > 1e-12, quats / np.maximum(qn, 1e-12),
                         np.array((0.0, 0.0, 0.0, 1.0)))
    normals = avatar.get("normals")
    if normals is None:
        nrm = np.zeros((n, 3), dtype=np.float32)
    else:
        nrm = np.asarray(normals, dtype=np.float32).reshape(n, 3)
    rgba = _extract_rgba_u8(avatar, n)
    rgb01 = rgba[:, :3].astype(np.float32) / np.float32(255.0)
    f_dc = (rgb01 - np.float32(0.5)) / np.float32(SH_C0)
    op = np.clip(rgba[:, 3].astype(np.float64) / 255.0, 1e-4, 1.0 - 1e-4)
    op_logit = np.log(op / (1.0 - op)).astype(np.float32)
    log_scale = np.log(scales).astype(np.float32)

    # Pack 17 float32 columns: note rot_0..3 is (w, x, y, z) scalar-first!
    buf = np.empty((n, 17), dtype="<f4")
    if n > 0:
        buf[:, 0:3] = pos
        buf[:, 3:6] = nrm
        buf[:, 6:9] = f_dc
        buf[:, 9] = op_logit
        buf[:, 10:13] = log_scale
        buf[:, 13] = quats[:, 3].astype(np.float32)
        buf[:, 14] = quats[:, 0].astype(np.float32)
        buf[:, 15] = quats[:, 1].astype(np.float32)
        buf[:, 16] = quats[:, 2].astype(np.float32)

    props = (
        "x", "y", "z",
        "nx", "ny", "nz",
        "f_dc_0", "f_dc_1", "f_dc_2",
        "opacity",
        "scale_0", "scale_1", "scale_2",
        "rot_0", "rot_1", "rot_2", "rot_3",
    )
    hdr_lines = [
        "ply",
        "format binary_little_endian 1.0",
        "comment generated by crypt-capture central.avatar_3dgs",
        "element vertex %d" % n,
    ] + ["property float %s" % p for p in props] + ["end_header\n"]
    payload = "\n".join(hdr_lines).encode("ascii") + buf.tobytes()

    if path is None:
        return payload
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = "%s.tmp.%d.%d" % (path, os.getpid(), threading.get_ident())
    try:
        with open(tmp, "wb") as f:
            f.write(payload)
            f.flush()
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    return path


# --- Rest-pose selection & calibration helpers ------------------------------

_CORE_LIMB_JIDS = (0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)
_SEG_PAIRS = (
    (5, 6), (11, 12), (5, 7), (7, 9), (6, 8), (8, 10),
    (11, 13), (13, 15), (12, 14), (14, 16),
)


def _has_torso_anchor(joints, min_conf=avatar_rig.DEFAULT_MIN_CONF):
    jmap = avatar_rig.normalize_joints(joints, min_conf=min_conf)
    has_sh = (5 in jmap) and (6 in jmap)
    has_hip = (11 in jmap) and (12 in jmap)
    return has_sh or has_hip or (len(jmap) >= 4 and any(j in jmap for j in (5, 6, 11, 12)))


def select_rest_pose(skeleton_list, min_conf=avatar_rig.DEFAULT_MIN_CONF):
    """Choose the cleanest, most open, upright skeleton from a turnaround
    sequence (widest arm-torso & leg-leg separation, planted feet, consistent
    with median bone lengths so flying-joint glitches never win).

    Returns `(best_index, canon_joints_dict, rest_bones)`.
    """
    parsed = []
    for i, sk in enumerate(skeleton_list):
        jm = avatar_rig.normalize_joints(sk, min_conf=min_conf)
        if any(j in jm for j in (5, 6, 11, 12)):
            parsed.append((i, jm))
    if not parsed:
        canon, _T = avatar_rig.canonicalize_rest_pose(avatar_rig.DEFAULT_REST_JOINTS)
        return -1, canon, avatar_rig.build_bone_frames(canon)

    # Median segment lengths across all valid frames to penalize glitch frames.
    seg_med = {}
    for a, b in _SEG_PAIRS:
        vals = [float(np.linalg.norm(jm[a][0] - jm[b][0]))
                for _i, jm in parsed if a in jm and b in jm]
        if vals:
            seg_med[(a, b)] = float(np.median(vals))

    best_idx = parsed[0][0]
    best_jm = parsed[0][1]
    best_score = -1e18

    for idx, jm in parsed:
        bones = avatar_rig.build_bone_frames(jm, min_conf=0.0)
        t_o = np.asarray(bones[0]["origin"], dtype=np.float64)
        t_e = np.asarray(bones[0]["end"], dtype=np.float64)
        R_t = np.asarray(bones[0]["R"], dtype=np.float64).reshape(3, 3)
        x_t, y_t, z_t = R_t[:, 0], R_t[:, 1], R_t[:, 2]

        # 1. Joint completeness + confidence.
        n_valid = sum(1 for j in _CORE_LIMB_JIDS if j in jm)
        has_full_torso = all(j in jm for j in (5, 6, 11, 12))
        mean_conf = float(np.mean([jm[j][1] for j in jm]))
        score = 2.0 * n_valid + (8.0 if has_full_torso else 0.0) + 2.0 * mean_conf

        # 2. Uprightness (y_t aligned with world +Y).
        score += 6.0 * max(-1.0, float(y_t[1]))

        # 3. Bone-length consistency against sequence median.
        dev_pen = 0.0
        for (a, b), med in seg_med.items():
            if a in jm and b in jm and med > 0.04:
                ln = float(np.linalg.norm(jm[a][0] - jm[b][0]))
                rel = abs(ln - med) / med
                if rel > 0.35:
                    dev_pen += 12.0 * rel
                else:
                    dev_pen += 3.0 * rel
        score -= dev_pen

        # 4. Arm-torso lateral separation (rewards relaxed A-pose, capped so
        #    outliers or extreme overhead poses do not dominate).
        def _lat(p):
            return float(np.dot(p - t_o, x_t))

        for jid, sign in ((7, +1.0), (8, -1.0), (9, +1.0), (10, -1.0)):
            if jid in jm:
                p = jm[jid][0]
                lat = sign * _lat(p)
                score += 4.0 * max(-0.2, min(0.42, lat))
                # Prefer arms comfortably below shoulder (A-pose, not overhead).
                if p[1] > t_e[1] + 0.08:
                    score -= 1.5

        # 5. Leg-leg separation (uncrossed, both feet planted, neutral stance).
        if 13 in jm and 14 in jm:
            k_lat = float(np.dot(jm[13][0] - jm[14][0], x_t))
            k_dist = float(np.linalg.norm(jm[13][0] - jm[14][0]))
            score += 6.0 * max(-0.2, min(0.32, k_lat))
            score += 2.0 * min(0.35, k_dist)
        if 15 in jm and 16 in jm:
            a_lat = float(np.dot(jm[15][0] - jm[16][0], x_t))
            a_dy = abs(float(jm[15][0][1] - jm[16][0][1]))
            a_dz = abs(float(np.dot(jm[15][0] - jm[16][0], z_t)))
            score += 6.0 * max(-0.2, min(0.36, a_lat))
            score -= 8.0 * min(0.4, a_dy)     # both feet planted on floor
            score -= 2.5 * min(0.6, a_dz)     # prefer neutral side-by-side stance

        # Slight symmetry bonus on wrists.
        if 9 in jm and 10 in jm:
            sym_y = abs(float(jm[9][0][1] - jm[10][0][1]))
            score -= 2.0 * min(0.5, sym_y)

        if score > best_score:
            best_score = score
            best_idx = idx
            best_jm = jm

    canon, _T = avatar_rig.canonicalize_rest_pose(best_jm, min_conf=0.0)
    rest_bones = avatar_rig.build_bone_frames(canon, min_conf=0.0)
    return best_idx, canon, rest_bones


def parse_sensor_calibration(calib_dict, grid_w, grid_h, step_u=1, step_v=1,
                             rig_poses=None, sensor_id=0):
    """Extract `(fx, fy, cx, cy, dist8, full_w, full_h, ext, rig)` from a
    `sensor_calib` dict (or flat intrinsics dict), with sensible defaults."""
    c = calib_dict if isinstance(calib_dict, dict) else {}
    d = c.get("depth") if isinstance(c.get("depth"), dict) else c
    full_w = int(d.get("w") or d.get("width") or (grid_w * step_u))
    full_h = int(d.get("h") or d.get("height") or (grid_h * step_v))
    if full_w < grid_w * step_u:
        full_w = grid_w * step_u
    if full_h < grid_h * step_v:
        full_h = grid_h * step_v
    if "fx" in d and "fy" in d:
        fx = float(d["fx"])
        fy = float(d["fy"])
        cx = float(d.get("cx", full_w * 0.5))
        cy = float(d.get("cy", full_h * 0.5))
        dist = tuple((list(d.get("dist") or ()) + [0.0] * 8)[:8])
    else:
        fx, fy, cx, cy = geometry.default_intrinsics(full_w, full_h)
        dist = (0.0,) * 8

    ext = None
    e_obj = c.get("extrinsic")
    if isinstance(e_obj, dict) and "R" in e_obj and "t" in e_obj:
        Re = np.asarray(e_obj["R"], dtype=np.float64).reshape(3, 3)
        te = np.asarray(e_obj["t"], dtype=np.float64).reshape(3)
        if not (np.allclose(Re, np.eye(3), atol=1e-6)
                and np.allclose(te, 0.0, atol=1e-6)):
            ext = (Re, te)

    rig = None
    r_obj = c.get("rig")
    if r_obj is None and isinstance(rig_poses, dict):
        rs = rig_poses.get("sensors")
        if isinstance(rs, dict):
            r_obj = rs.get(str(sensor_id)) or rs.get(sensor_id)
    if isinstance(r_obj, dict) and "R" in r_obj and "t" in r_obj:
        Rr = np.asarray(r_obj["R"], dtype=np.float64).reshape(3, 3)
        tr = np.asarray(r_obj["t"], dtype=np.float64).reshape(3)
        rig = (Rr, tr)
    return fx, fy, cx, cy, dist, full_w, full_h, ext, rig


def _camera_center_world(ext, rig):
    c = np.zeros(3, dtype=np.float64)
    if ext is not None:
        c = ext[1].copy()
    # Optical -> view flip.
    c = np.array((c[0], -c[1], -c[2]), dtype=np.float64)
    if rig is not None:
        c = rig[0] @ c + rig[1]
    return c


def _unproject_and_filter_depth_frame(depth_u16, rgb_u8, rx_grid, ry_grid,
                                     ext, rig, min_depth_mm=200,
                                     max_depth_mm=6000, disc_mm=45.0,
                                     min_neighbors=3, min_cos_theta=0.18):
    """Filter ToF flying pixels on a cropped depth grid, unproject to world
    space, estimate outward camera-ray-aligned normals, and compute per-point
    view-angle weights.

    Returns `(pts_w, nrm_w, rgb_lin, w_pos, w_col)` or None if empty.
    """
    d_full = np.asarray(depth_u16, dtype=np.uint16)
    gh, gw = d_full.shape
    valid_full = (d_full >= int(min_depth_mm)) & (d_full <= int(max_depth_mm))
    rows = np.flatnonzero(valid_full.any(axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(valid_full.any(axis=0))
    pad = 2
    r0 = max(0, int(rows[0]) - pad)
    r1 = min(gh, int(rows[-1]) + 1 + pad)
    c0 = max(0, int(cols[0]) - pad)
    c1 = min(gw, int(cols[-1]) + 1 + pad)

    d = d_full[r0:r1, c0:c1].astype(np.float32)
    v = valid_full[r0:r1, c0:c1]
    ch, cw = d.shape

    # 8-neighbor depth consistency (kills isolated ToF flying pixels and
    # 1-px stretched mixed-pixel streaks at depth discontinuities).
    dp = np.pad(d, 1, mode="constant", constant_values=0.0)
    vp = np.pad(v, 1, mode="constant", constant_values=False)
    thresh = np.maximum(np.float32(disc_mm), d * np.float32(0.022))
    consistent = np.zeros((ch, cw), dtype=np.uint8)
    edge_4 = np.zeros((ch, cw), dtype=bool)
    # Also accumulate a lightly smoothed depth ONLY for cleaner normal
    # estimation (positions keep unsmoothed depth to avoid curvature shrink).
    d_sum = d.copy()
    d_cnt = v.astype(np.float32)
    nrm_thresh = np.float32(min(disc_mm, 35.0))
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            nd = dp[1 + dy:1 + dy + ch, 1 + dx:1 + dx + cw]
            nv = vp[1 + dy:1 + dy + ch, 1 + dx:1 + dx + cw]
            ad = np.abs(nd - d)
            ok = nv & (ad <= thresh)
            consistent += ok
            if (dy == 0) != (dx == 0):
                edge_4 |= ~ok
            ok_s = nv & (ad <= nrm_thresh)
            d_sum += np.where(ok_s, nd, np.float32(0.0))
            d_cnt += ok_s

    keep = v & (consistent >= int(min_neighbors))
    if not np.any(keep):
        return None
    d_smooth = np.where(v, d_sum / np.maximum(d_cnt, 1.0), 0.0)

    rx = rx_grid[r0:r1, c0:c1].astype(np.float32)
    ry = ry_grid[r0:r1, c0:c1].astype(np.float32)

    def _to_world_grid(z_mm):
        z = z_mm * np.float32(0.001)
        xo = rx * z
        yo = ry * z
        zo = z
        if ext is not None:
            Re = ext[0].astype(np.float32)
            te = ext[1].astype(np.float32)
            nxo = Re[0, 0] * xo + Re[0, 1] * yo + Re[0, 2] * zo + te[0]
            nyo = Re[1, 0] * xo + Re[1, 1] * yo + Re[1, 2] * zo + te[1]
            nzo = Re[2, 0] * xo + Re[2, 1] * yo + Re[2, 2] * zo + te[2]
            xo, yo, zo = nxo, nyo, nzo
        # Optical -> view (+X right, +Y up, -Z forward).
        vx, vy, vz = xo, -yo, -zo
        if rig is not None:
            Rr = rig[0].astype(np.float32)
            tr = rig[1].astype(np.float32)
            wx = Rr[0, 0] * vx + Rr[0, 1] * vy + Rr[0, 2] * vz + tr[0]
            wy = Rr[1, 0] * vx + Rr[1, 1] * vy + Rr[1, 2] * vz + tr[1]
            wz = Rr[2, 0] * vx + Rr[2, 1] * vy + Rr[2, 2] * vz + tr[2]
            return np.stack((wx, wy, wz), axis=-1)
        return np.stack((vx, vy, vz), axis=-1)

    P_raw = _to_world_grid(d)
    P_sm = _to_world_grid(d_smooth)

    # Discontinuity-gated finite differences for surface normals (prefer +-2 px
    # baseline to suppress 5 mm ToF axial noise, fallback to +-1 px / 1-sided).
    def _axis_tangent(axis):
        tang = np.zeros_like(P_sm)
        has = np.zeros((ch, cw), dtype=bool)
        for step in (2, 1):
            if (ch if axis == 0 else cw) <= 2 * step:
                continue
            pp = np.pad(P_sm, ((step, step), (step, step), (0, 0)),
                        mode="constant")
            kp = np.pad(keep, step, mode="constant", constant_values=False)
            dsp = np.pad(d_smooth, step, mode="constant", constant_values=0.0)
            if axis == 1:
                p_pos = pp[step:step + ch, 2 * step:2 * step + cw]
                p_neg = pp[step:step + ch, 0:cw]
                k_pos = kp[step:step + ch, 2 * step:2 * step + cw]
                k_neg = kp[step:step + ch, 0:cw]
                d_pos = dsp[step:step + ch, 2 * step:2 * step + cw]
                d_neg = dsp[step:step + ch, 0:cw]
            else:
                p_pos = pp[2 * step:2 * step + ch, step:step + cw]
                p_neg = pp[0:ch, step:step + cw]
                k_pos = kp[2 * step:2 * step + ch, step:step + cw]
                k_neg = kp[0:ch, step:step + cw]
                d_pos = dsp[2 * step:2 * step + ch, step:step + cw]
                d_neg = dsp[0:ch, step:step + cw]
            gate = thresh * np.float32(1.0 if step == 1 else 1.4)
            ok_p = k_pos & (np.abs(d_pos - d_smooth) <= gate)
            ok_n = k_neg & (np.abs(d_neg - d_smooth) <= gate)
            both = (~has) & ok_p & ok_n
            if np.any(both):
                tang[both] = p_pos[both] - p_neg[both]
                has[both] = True
            if step == 1:
                only_p = (~has) & ok_p
                if np.any(only_p):
                    tang[only_p] = p_pos[only_p] - P_sm[only_p]
                    has[only_p] = True
                only_n = (~has) & ok_n
                if np.any(only_n):
                    tang[only_n] = P_sm[only_n] - p_neg[only_n]
                    has[only_n] = True
        return tang, has

    du, has_u = _axis_tangent(1)
    dv, has_v = _axis_tangent(0)
    pts = P_raw[keep]
    cam_c = _camera_center_world(ext, rig).astype(np.float32)
    to_cam = cam_c[None, :] - pts
    tc_len = np.linalg.norm(to_cam, axis=1, keepdims=True)
    to_cam = to_cam / np.maximum(tc_len, np.float32(1e-6))

    nrm = np.cross(dv[keep], du[keep])
    nlen = np.linalg.norm(nrm, axis=1, keepdims=True)
    has_n = (has_u[keep] & has_v[keep]) & (nlen[:, 0] > 1e-8)
    nrm = np.where(has_n[:, None], nrm / np.maximum(nlen, np.float32(1e-8)),
                   to_cam)
    # Orient strictly outward (toward observing camera).
    dots = np.sum(nrm * to_cam, axis=1)
    flip = dots < 0.0
    if np.any(flip):
        nrm[flip] = -nrm[flip]
        dots[flip] = -dots[flip]

    # Reject extreme grazing-angle pixels (ToF multipath + silhouette streaks).
    good = (~has_n) | (dots >= float(min_cos_theta))
    if not np.any(good):
        return None

    pts = pts[good]
    nrm = nrm[good]
    dots = np.clip(dots[good], 0.15, 1.0)
    has_n = has_n[good]
    is_edge = edge_4[keep][good]

    w_pos = np.where(has_n, dots * dots, np.float32(0.15)).astype(np.float32)
    w_pos = np.where(is_edge, w_pos * np.float32(0.35), w_pos)
    w_col = np.where(is_edge, w_pos * np.float32(0.25), w_pos).astype(np.float32)

    if rgb_u8 is not None:
        ra = np.asarray(rgb_u8)
        if ra.ndim == 3 and ra.shape[:2] == (gh, gw):
            rgb_pts = ra[r0:r1, c0:c1][keep][good]
        else:
            rgb_pts = np.full((pts.shape[0], 3), 200, dtype=np.uint8)
        # Downweight exact (0,0,0) unmapped/RGB-occluded Kinect pixels when
        # the frame actually contains non-black foreground color.
        is_black = (rgb_pts[:, 0] == 0) & (rgb_pts[:, 1] == 0) & (rgb_pts[:, 2] == 0)
        if np.any(is_black) and not np.all(is_black):
            w_col = np.where(is_black, w_col * np.float32(0.02), w_col)
        rgb_lin = srgb_to_linear(rgb_pts.astype(np.float32) / np.float32(255.0))
    else:
        rgb_lin = np.full((pts.shape[0], 3), 0.58, dtype=np.float32)

    return pts.astype(np.float32), nrm.astype(np.float32), rgb_lin, w_pos, w_col


# --- Canonical voxel clustering, ghost pruning, and PCA Gaussian fitting ----

def _voxel_aggregate(pts, nrm, rgb_lin, w_pos, w_col, frame_ids, voxel_m,
                     n_total_frames):
    """Aggregate canonical points into cubic voxels of edge `voxel_m` using
    vectorized 64-bit packed integer keys and `np.bincount`."""
    n = pts.shape[0]
    if n == 0:
        return None
    inv_v = 1.0 / float(voxel_m)
    coords = np.floor(pts.astype(np.float64) * inv_v).astype(np.int64)
    cmin = coords.min(axis=0)
    rel = coords - cmin[None, :]
    span = rel.max(axis=0) + 1
    if int(span[0]) < (1 << 20) and int(span[1]) < (1 << 20) and int(span[2]) < (1 << 20):
        keys = rel[:, 0] | (rel[:, 1] << 20) | (rel[:, 2] << 40)
        _uk, inv = np.unique(keys, return_inverse=True)
    else:
        _uk, inv = np.unique(rel, axis=0, return_inverse=True)
    m = int(_uk.shape[0])

    wp = np.maximum(w_pos.astype(np.float64), 1e-6)
    wc = np.maximum(w_col.astype(np.float64), 1e-6)
    counts = np.bincount(inv, minlength=m).astype(np.int32)
    w_sum = np.bincount(inv, weights=wp, minlength=m)
    wc_sum = np.bincount(inv, weights=wc, minlength=m)

    mu = np.empty((m, 3), dtype=np.float64)
    n_acc = np.empty((m, 3), dtype=np.float64)
    c_acc = np.empty((m, 3), dtype=np.float64)
    for ax in range(3):
        mu[:, ax] = np.bincount(inv, weights=wp * pts[:, ax], minlength=m) / w_sum
        n_acc[:, ax] = np.bincount(inv, weights=wp * nrm[:, ax], minlength=m) / w_sum
        c_acc[:, ax] = np.bincount(inv, weights=wc * rgb_lin[:, ax], minlength=m) / wc_sum

    n_len = np.linalg.norm(n_acc, axis=1)
    n_coh = np.clip(n_len, 0.0, 1.0)
    n_avg = np.where(n_len[:, None] > 1e-6,
                     n_acc / np.maximum(n_len[:, None], 1e-6),
                     np.array((0.0, 0.0, 1.0)))

    # Distinct frame count per voxel.
    nf_stride = max(1, int(n_total_frames))
    pair_keys = inv.astype(np.int64) * nf_stride + frame_ids.astype(np.int64)
    u_pairs = np.unique(pair_keys)
    n_frames = np.bincount(u_pairs // nf_stride, minlength=m).astype(np.int32)

    return {
        "mu": mu.astype(np.float32),
        "nrm": n_avg.astype(np.float32),
        "n_coh": n_coh.astype(np.float32),
        "rgb_lin": np.clip(c_acc, 0.0, 1.0).astype(np.float32),
        "w_sum": w_sum.astype(np.float32),
        "counts": counts,
        "n_frames": n_frames,
    }


def _neighbor_normal_stats(mu, nrm, ws, d_nb, i_nb, radius):
    """Compute neighbor-count, weighted mean normal `(mean_u, mean_len)`,
    weighted tangent-plane offset `plane_off`, and `agree_05` count (excluding
    self) for each voxel within `radius`."""
    m = mu.shape[0]
    in_r = d_nb <= float(radius)
    cnt_r = in_r.sum(axis=1)
    nb_n = nrm[i_nb]
    nb_p = mu[i_nb]
    nb_w = np.where(in_r, np.sqrt(np.maximum(ws[i_nb], np.float32(1e-4))),
                    np.float32(0.0))
    wsum = np.maximum(nb_w.sum(axis=1, keepdims=True), np.float32(1e-8))
    mean_n = np.einsum("mk,mkc->mc", nb_w, nb_n) / wsum
    mean_len = np.linalg.norm(mean_n, axis=1)
    mean_u = np.where(
        mean_len[:, None] > np.float32(1e-6),
        mean_n / np.maximum(mean_len[:, None], np.float32(1e-6)),
        nrm,
    )
    mean_p = np.einsum("mk,mkc->mc", nb_w, nb_p) / wsum
    dot_mean = np.sum(nrm * mean_u, axis=1)
    plane_off = np.sum((mu - mean_p) * mean_u, axis=1)
    nb_dot = np.sum(nrm[:, None, :] * nb_n, axis=2)
    agree_05 = (in_r & (nb_dot > np.float32(0.5))).sum(axis=1)
    return cnt_r, mean_u, mean_len, dot_mean, plane_off, agree_05


def _filter_ghost_voxels(vox, voxel_m, n_total_frames):
    """Remove isolated flying-pixel voxels, low-support outer-peel ghost/halo
    voxels, orphaned post-peel puffs, tiny floating clusters, and conflicting
    grazing-angle normal spikes while preserving coherent rarely-seen patches
    (e.g., underarms or crown in a 1-cam turnaround) and opposing faces of
    thin hands/fingers."""
    mu = vox["mu"]
    m = mu.shape[0]
    if m < 32:
        return vox

    from scipy.spatial import cKDTree
    v = float(voxel_m)
    tree = cKDTree(mu)
    k = min(25, m)
    dists, idxs = tree.query(mu, k=k)
    if k == 1:
        return vox
    # Exclude self (col 0).
    d_nb = dists[:, 1:].astype(np.float32)
    i_nb = idxs[:, 1:]
    r_close = 2.6 * v
    r_ctx = 3.8 * v
    in_close = d_nb <= r_close
    in_ctx = d_nb <= r_ctx
    local_nbrs = in_close.sum(axis=1)

    nf = vox["n_frames"]
    ws = vox["w_sum"]
    cnt = vox["counts"]
    nrm = vox["nrm"]

    # Always reject completely isolated floating specks.
    keep = local_nbrs >= 2

    if n_total_frames >= 6:
        # Compare each voxel's frame/weight support against the 75th percentile
        # (and median) of its local neighborhood so an outer-peel voxel whose
        # nearest neighbors are also sparse peel voxels still sees the dense
        # true surface right underneath it, while a 1-2 frame underarm
        # surrounded only by 1-2 frame neighbors stays intact.
        ctx_cnt = in_ctx.sum(axis=1)
        has_ctx = ctx_cnt > 0
        med_nf = np.zeros(m, dtype=np.float32)
        med_ws = np.zeros(m, dtype=np.float32)
        p75_nf = np.zeros(m, dtype=np.float32)
        p75_ws = np.zeros(m, dtype=np.float32)
        if np.any(has_ctx):
            hi_s = np.flatnonzero(has_ctx)
            mid = (ctx_cnt[hi_s] - 1) // 2
            q75 = ((ctx_cnt[hi_s] - 1) * 3) // 4
            r_idx = np.arange(hi_s.size)
            nf_s = np.sort(np.where(in_ctx[hi_s], nf[i_nb[hi_s]].astype(np.float32),
                                    np.float32(np.inf)), axis=1)
            ws_s = np.sort(np.where(in_ctx[hi_s], ws[i_nb[hi_s]].astype(np.float32),
                                    np.float32(np.inf)), axis=1)
            med_nf[hi_s] = nf_s[r_idx, mid]
            med_ws[hi_s] = ws_s[r_idx, mid]
            p75_nf[hi_s] = nf_s[r_idx, q75]
            p75_ws[hi_s] = ws_s[r_idx, q75]

        nf_f = nf.astype(np.float32)
        # Halo peel: weak support right beside a much stronger surface.
        is_halo = (
            (p75_nf >= 5.0)
            & (nf_f <= np.maximum(1.0, 0.16 * p75_nf))
            & (ws < 0.12 * p75_ws)
        ) | (
            (med_nf >= 5.0)
            & (nf_f <= np.maximum(1.0, 0.16 * med_nf))
            & (ws < 0.10 * med_ws)
        )

        # Outer-peel check: low-support voxels displaced off the weighted
        # local tangent plane of a coherent, well-observed surface.
        cnt_c, _mu_n, m_len, _dm, p_off, agree_05 = _neighbor_normal_stats(
            mu, nrm, ws, d_nb, i_nb, r_close)
        is_peel = (
            (cnt_c >= 4)
            & (m_len > 0.75)
            & (p75_nf >= 4.0)
            & (nf_f <= np.maximum(1.0, 0.22 * p75_nf))
            & (np.abs(p_off) > 0.75 * v)
        )
        # Also catch 1-frame voxels floating > 1.1*v off even moderately
        # observed coherent sheets.
        if n_total_frames >= 12:
            is_peel |= (
                (nf == 1) & (cnt_c >= 3) & (m_len > 0.70)
                & (p75_nf >= 2.0) & (np.abs(p_off) > 1.10 * v)
            )
            is_stray = (nf == 1) & (cnt < 2) & (local_nbrs < 5)
            is_stray |= (nf == 1) & (agree_05 < 3) & (
                (m_len <= 0.75) | (np.abs(p_off) > 0.60 * v)
            )
        else:
            is_stray = (nf == 1) & (cnt < 2) & (local_nbrs < 3)

        keep &= (~is_halo) & (~is_peel) & (~is_stray)

    # Also prune strongly conflicting-normal tiny speckles.
    if n_total_frames >= 4:
        keep &= ~((cnt <= 2) & (local_nbrs < 3) & (vox["n_coh"] < 0.25))

    if int(np.count_nonzero(keep)) < max(8, m // 20):
        # Never over-prune a genuinely tiny/sparse synthetic cloud.
        keep = local_nbrs >= 1
        if not np.any(keep):
            return vox
        return {key: val[keep] for key, val in vox.items()}

    cur = {key: val[keep].copy() for key, val in vox.items()}

    # Pass 2: Iterative post-peel tight connectivity check so detached voxels,
    # orphans left behind by halo peeling, and 2-voxel floating pairs vanish.
    r_tight = 1.80 * v
    max_nn1 = 1.75 * v
    for _it in range(2):
        mc = cur["mu"].shape[0]
        if mc < 64:
            break
        tc = cKDTree(cur["mu"])
        kc = min(9, mc)
        dc, _ic = tc.query(cur["mu"], k=kc)
        d_c = dc[:, 1:]
        nn1 = d_c[:, 0]
        nbr_t = (d_c <= r_tight).sum(axis=1)
        keep2 = (nn1 <= max_nn1) & (nbr_t >= 2)
        if n_total_frames >= 12:
            keep2 &= ~((cur["n_frames"] == 1) & (nbr_t < 4))
        nk2 = int(np.count_nonzero(keep2))
        if nk2 == mc:
            break
        if nk2 < max(8, mc // 2):
            break
        cur = {key: val[keep2] for key, val in cur.items()}

    # Pass 3: Drop tiny disconnected floating clusters (e.g. 3-7 flying-pixel
    # voxels clustered together off a limb) when a large main body exists.
    mc = cur["mu"].shape[0]
    if mc >= 500:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        tc = cKDTree(cur["mu"])
        pairs = tc.query_pairs(r=1.85 * v, output_type="ndarray")
        if pairs.shape[0] > 0:
            ones = np.ones(pairs.shape[0], dtype=np.int8)
            adj = coo_matrix((ones, (pairs[:, 0], pairs[:, 1])), shape=(mc, mc))
            n_comp, labels = connected_components(adj, directed=False)
            if n_comp > 1:
                sizes = np.bincount(labels, minlength=n_comp)
                if int(sizes.max()) >= 400:
                    min_comp = 8 if n_total_frames >= 12 else 4
                    keep3 = sizes[labels] >= min_comp
                    if int(np.count_nonzero(keep3)) >= mc // 2:
                        cur = {key: val[keep3] for key, val in cur.items()}

    # Pass 4: Repair or prune inverted/sideways grazing-angle normals embedded
    # in a coherent surface (e.g. crown of head viewed from below by a 1.24 m
    # camera, where `dot(n, to_cam) < 0` flips a noisy grazing normal downward
    # and creates a vertical "cowlick" fin). Requiring `mean_len > 0.75`
    # protects opposing faces of thin hands/fingers (where `mean_len` is low).
    mc = cur["mu"].shape[0]
    if mc >= 32:
        tc = cKDTree(cur["mu"])
        kc = min(17, mc)
        dc, ic = tc.query(cur["mu"], k=kc)
        cnt_c, mean_u, m_len, dot_m, p_off, ag05 = _neighbor_normal_stats(
            cur["mu"], cur["nrm"], cur["w_sum"],
            dc[:, 1:].astype(np.float32), ic[:, 1:], r_close)
        nf_c = cur["n_frames"]
        # Strongly conflicting normal inside a coherent single-sided sheet:
        # preserve well-supported sharp creases (e.g. shoulder-pad undercut)
        # that have both multi-frame support and >= 4 agreeing neighbors.
        low_sup = (nf_c <= 2) | (ag05 < 3)
        bad_coh = (cnt_c >= 4) & (m_len > 0.75) & (dot_m < 0.55) & (
            low_sup | (dot_m < 0.20)
        )
        # On-surface bad normals snap cleanly to the coherent neighbor normal
        # (no hole at the crown!); off-surface ones or isolated conflicting
        # specks with < 2 agreeing neighbors are dropped.
        on_surf = np.abs(p_off) <= 0.65 * v
        snap = bad_coh & on_surf
        drop_n = (bad_coh & (~on_surf)) | (
            (cnt_c >= 4) & (ag05 < 2) & (~snap) & (
                (m_len > 0.60) | (nf_c == 1)
            )
        )
        if np.any(snap):
            n_fixed = cur["nrm"].copy()
            n_fixed[snap] = mean_u[snap].astype(np.float32)
            cur["nrm"] = n_fixed
        if np.any(drop_n) and int(np.count_nonzero(~drop_n)) >= max(8, mc // 2):
            keep4 = ~drop_n
            cur = {key: val[keep4] for key, val in cur.items()}

    return cur


def _mls_smooth_voxels(vox, voxel_m, max_shift_frac=0.55, sigma_frac=1.35):
    """One-pass normal-consistent Moving-Least-Squares (MLS) projection along
    each voxel's normal to collapse ToF axial noise into a crisp thin shell
    without merging opposing faces of thin limbs/hands."""
    mu = vox["mu"].astype(np.float64)
    nrm = vox["nrm"].astype(np.float64)
    ws = vox["w_sum"].astype(np.float64)
    m = mu.shape[0]
    if m < 12:
        return vox

    from scipy.spatial import cKDTree
    tree = cKDTree(mu)
    k = min(16, m)
    dists, idxs = tree.query(mu, k=k)
    r_max = 2.6 * float(voxel_m)
    sig = max(1e-4, float(sigma_frac) * float(voxel_m))
    inv2s2 = 0.5 / (sig * sig)

    nb_mu = mu[idxs]       # (M, k, 3)
    nb_n = nrm[idxs]       # (M, k, 3)
    nb_w = np.sqrt(np.maximum(ws[idxs], 1e-4))
    ndot = np.sum(nrm[:, None, :] * nb_n, axis=2)
    ok = (dists <= r_max) & (ndot > 0.40)
    wt = np.where(ok, nb_w * np.exp(-(dists * dists) * inv2s2) * (ndot * ndot), 0.0)
    wt[:, 0] = np.maximum(wt[:, 0], 1e-4)
    wsum = wt.sum(axis=1, keepdims=True)
    mean_p = np.einsum("mk,mkc->mc", wt, nb_mu) / wsum
    mean_n = np.einsum("mk,mkc->mc", wt, nb_n)
    mn_len = np.linalg.norm(mean_n, axis=1, keepdims=True)
    n_new = np.where(mn_len > 1e-6, mean_n / np.maximum(mn_len, 1e-6), nrm)

    shift = np.sum((mean_p - mu) * n_new, axis=1)
    lim = float(max_shift_frac) * float(voxel_m)
    shift = np.clip(shift, -lim, lim)
    mu_new = mu + shift[:, None] * n_new

    out = dict(vox)
    out["mu"] = mu_new.astype(np.float32)
    out["nrm"] = n_new.astype(np.float32)
    return out


def _fit_pca_gaussians_from_voxels(vox, voxel_m, rest_bones, tier="high",
                                   n_total_frames=1):
    """Fit oriented anisotropic 3D Gaussians to cleaned voxel centroids using
    local `cKDTree` PCA (`eigh` on 3x3 weighted covariance)."""
    mu = vox["mu"].astype(np.float64)
    n_ref = vox["nrm"].astype(np.float64)
    m = mu.shape[0]
    v = float(voxel_m)

    if m == 0:
        return {
            "positions": np.zeros((0, 3), dtype=np.float32),
            "scales": np.zeros((0, 3), dtype=np.float32),
            "quats": np.zeros((0, 4), dtype=np.float32),
            "rgba": np.zeros((0, 4), dtype=np.uint8),
            "bone_idx": np.zeros((0, 4), dtype=np.uint8),
            "bone_weights": np.zeros((0, 4), dtype=np.uint8),
            "normals": np.zeros((0, 3), dtype=np.float32),
            "confidence": np.zeros(0, dtype=np.uint8),
        }

    from scipy.spatial import cKDTree
    tree = cKDTree(mu)
    k = min(20, m)
    dists, idxs = tree.query(mu, k=k)
    if k == 1:
        dists = dists.reshape(m, 1)
        idxs = idxs.reshape(m, 1)

    r_pca = 3.2 * v
    sig_pca = 1.45 * v
    inv2s2 = 0.5 / (sig_pca * sig_pca)

    nb_mu = mu[idxs]
    nb_n = n_ref[idxs]
    ndot = np.sum(n_ref[:, None, :] * nb_n, axis=2)
    ok = (dists <= r_pca) & (ndot > 0.35)
    ok[:, 0] = True
    n_ok = ok.sum(axis=1)

    wt = np.where(ok, np.exp(-(dists * dists) * inv2s2) * np.maximum(ndot, 0.35), 0.0)
    wsum = np.maximum(wt.sum(axis=1, keepdims=True), 1e-12)
    wn = wt / wsum

    center = np.einsum("mk,mkc->mc", wn, nb_mu)
    diff = nb_mu - center[:, None, :]
    cov = np.einsum("mk,mki,mkj->mij", wn, diff, diff)
    # Small isotropic jitter for numerical stability of degenerate patches.
    cov[:, 0, 0] += 1e-10
    cov[:, 1, 1] += 1e-10
    cov[:, 2, 2] += 1e-10

    evals, evecs = np.linalg.eigh(cov)   # ascending: 0=normal, 1=minor, 2=major
    evals = np.maximum(evals, 0.0)

    # Normal axis (local Z) oriented outward to match camera-ray-aligned n_ref.
    nz = evecs[:, :, 0].copy()
    align = np.sum(nz * n_ref, axis=1)
    flip = align < 0.0
    nz[flip] = -nz[flip]
    align = np.abs(align)

    # If too few compatible neighbors or PCA normal tilted > ~45 deg away from
    # the fused camera-aligned normal (e.g. 1D rim/edge or crown), trust n_ref
    # so tangent disks never stand upright like fins/spikes.
    use_ref = (n_ok < 5) | (align < 0.70)
    if np.any(use_ref):
        nz[use_ref] = n_ref[use_ref]
    nz_len = np.linalg.norm(nz, axis=1, keepdims=True)
    nz = np.where(nz_len > 1e-8, nz / np.maximum(nz_len, 1e-8),
                  np.array((0.0, 0.0, 1.0)))

    # Final coherence guard: if a voxel sits in a strongly single-sided
    # neighborhood (mean_len > 0.80) yet its PCA normal still flips sideways,
    # snap to the coherent neighbor normal (keeps sharp multi-frame creases
    # with >= 4 agreeing neighbors intact).
    if k >= 5:
        in_26 = dists[:, 1:] <= (2.6 * v)
        cnt_26 = in_26.sum(axis=1)
        nb_nr = n_ref[idxs[:, 1:]]
        mn = np.sum(np.where(in_26[:, :, None], nb_nr, 0.0), axis=1) / np.maximum(cnt_26[:, None], 1)
        ml = np.linalg.norm(mn, axis=1)
        mu_n = mn / np.maximum(ml[:, None], 1e-8)
        dm = np.sum(nz * mu_n, axis=1)
        ag = (in_26 & (np.sum(nz[:, None, :] * nb_nr, axis=2) > 0.5)).sum(axis=1)
        snap_pca = (cnt_26 >= 4) & (ml > 0.80) & (dm < 0.55) & (
            (vox["n_frames"] <= 2) | (ag < 4) | (dm < 0.25)
        )
        if np.any(snap_pca):
            nz[snap_pca] = mu_n[snap_pca]

    # Major tangent axis (local X), orthogonalized against nz.
    tx_raw = evecs[:, :, 2]
    tx = tx_raw - np.sum(tx_raw * nz, axis=1, keepdims=True) * nz
    tx_len = np.linalg.norm(tx, axis=1)
    bad_tx = tx_len < 1e-6
    if np.any(bad_tx):
        fb = np.where(np.abs(nz[bad_tx, 0:1]) < 0.9,
                      np.array((1.0, 0.0, 0.0)),
                      np.array((0.0, 0.0, 1.0)))
        tx_b = fb - np.sum(fb * nz[bad_tx], axis=1, keepdims=True) * nz[bad_tx]
        tx[bad_tx] = tx_b
        tx_len[bad_tx] = np.linalg.norm(tx_b, axis=1)
    tx = tx / np.maximum(tx_len[:, None], 1e-12)
    ty = np.cross(nz, tx)
    ty = ty / np.maximum(np.linalg.norm(ty, axis=1, keepdims=True), 1e-12)

    R = np.stack((tx, ty, nz), axis=-1)  # det(R) == +1
    quats = avatar_rig.rotmat_to_quat_xyzw(R)

    # Local spacing to 3rd..6th nearest compatible neighbor so slightly sparser
    # patches gently widen to stay watertight without creating giant pancakes.
    if k >= 5:
        d_compat = np.where(ok[:, 1:], dists[:, 1:], r_pca)
        d_sorted = np.sort(d_compat, axis=1)
        d_nn = np.mean(d_sorted[:, 1:min(5, d_sorted.shape[1])], axis=1)
    else:
        d_nn = np.full(m, v, dtype=np.float64)

    s_major = np.sqrt(evals[:, 2])
    s_minor = np.sqrt(evals[:, 1])
    s_norm = np.sqrt(evals[:, 0])

    v_per = vox.get("v_local")
    if v_per is not None and v_per.shape[0] == m:
        v_arr = v_per.astype(np.float64)
    else:
        v_arr = np.full(m, v, dtype=np.float64)

    if tier == "standalone":
        s_lo_base = 0.76 * v_arr
        s_hi = 1.18 * v_arr
        sz_lo, sz_hi = 0.16 * v_arr, 0.28 * v_arr
    else:
        s_lo_base = 0.52 * v_arr
        s_hi = 0.92 * v_arr
        sz_lo, sz_hi = 0.18 * v_arr, 0.30 * v_arr

    # Only widen s_lo from local spacing on well-supported surface patches so
    # sparse/single-frame edge voxels never inflate into oversized puffs.
    nf_arr = vox["n_frames"]
    can_widen = (n_ok >= 6) & ((n_total_frames < 8) | (nf_arr >= 2))
    s_lo = np.where(
        can_widen,
        np.clip(0.58 * d_nn, s_lo_base, s_hi * 0.88),
        s_lo_base,
    )
    sx = np.clip(0.96 * s_major, s_lo, s_hi)
    sy = np.clip(0.96 * s_minor, s_lo, s_hi)
    # Keep low-support or sparse-neighbor voxels compact (never puffy blobs).
    if np.any(~can_widen):
        cap_sparse = 0.80 * v_arr[~can_widen]
        sx[~can_widen] = np.minimum(sx[~can_widen], cap_sparse)
        sy[~can_widen] = np.minimum(sy[~can_widen], cap_sparse)
    if np.any(n_ok < 4):
        sx[n_ok < 4] = 0.66 * v_arr[n_ok < 4]
        sy[n_ok < 4] = 0.66 * v_arr[n_ok < 4]
    # Cap tangent anisotropy so no skinny needle splats appear.
    sy = np.maximum(sy, sx / 2.0)
    sz = np.clip(0.60 * s_norm, sz_lo, sz_hi)
    scales = np.stack((sx, sy, sz), axis=-1).astype(np.float32)

    # Confidence from multi-frame support, normal coherence, and neighbor count.
    nf = vox["n_frames"].astype(np.float64)
    ref_f = max(1.0, min(6.0, 0.25 * float(n_total_frames)))
    f_score = np.clip(nf / ref_f, 0.0, 1.0)
    nb_score = np.clip((n_ok - 1).astype(np.float64) / 8.0, 0.0, 1.0)
    coh_score = np.clip(vox["n_coh"].astype(np.float64), 0.0, 1.0)
    conf = np.clip(0.45 * f_score + 0.35 * nb_score + 0.20 * coh_score, 0.05, 1.0)

    # Calibrated solid opacity: overlapping 0.78*v Gaussians at alpha ~0.95
    # yield >98% opaque surfaces at cell centers while staying crisp at edges.
    op = np.clip(0.80 + 0.17 * conf, 0.78, 0.97)
    rgb_srgb = linear_to_srgb(vox["rgb_lin"])
    rgba = np.empty((m, 4), dtype=np.uint8)
    rgba[:, :3] = np.clip(np.rint(rgb_srgb * 255.0), 0, 255).astype(np.uint8)
    rgba[:, 3] = np.clip(np.rint(op * 255.0), 0, 255).astype(np.uint8)

    b_idx, b_w_f = avatar_rig.compute_lbs_weights(mu, rest_bones)
    b_w_u8 = avatar_rig.quantize_lbs_weights_u8(b_w_f)

    return {
        "positions": mu.astype(np.float32),
        "scales": scales,
        "quats": quats,
        "rgba": rgba,
        "rgb": rgba[:, :3].copy(),
        "opacity": (rgba[:, 3].astype(np.float32) / np.float32(255.0)),
        "bone_idx": b_idx,
        "bone_weights": b_w_u8,
        "normals": nz.astype(np.float32),
        "confidence": np.clip(np.rint(conf * 255.0), 0, 255).astype(np.uint8),
    }


def _harmonize_camera_colors(pts_c, nrm_c, rgb_c, sid_c, vox_m=0.015):
    """Solve smooth per-camera scalar exposure gain `g` from overlapping
    same-normal canonical voxels so auto-exposure differences between Kinects
    never leave dark back seams -- while preserving each camera's natural neutral
    white balance (no per-channel purple/green color cast from grazing overlap).

    Returns `{sid: np.ndarray(3, float32)}` anchored to the brightest
    well-observed reference sensor (identity `[1, 1, 1]` if < 2 sensors or
    insufficient overlap).
    """
    uniq_s = sorted(int(s) for s in np.unique(sid_c))
    gains = {s: np.ones(3, dtype=np.float32) for s in uniq_s}
    if len(uniq_s) < 2 or pts_c.shape[0] < 500:
        return gains

    vox_by_s = {}
    med_lum = {}
    inv_v = 1.0 / max(float(vox_m), 1e-3)
    for s in uniq_s:
        m = (sid_c == s)
        if int(np.count_nonzero(m)) < 200:
            continue
        p = pts_c[m]
        c = rgb_c[m]
        n = nrm_c[m]
        k = np.floor(p * inv_v).astype(np.int64)
        key1d = ((k[:, 0] + 50000) * 10000000000
                 + (k[:, 1] + 50000) * 100000
                 + (k[:, 2] + 50000))
        uk, inv = np.unique(key1d, return_inverse=True)
        cnt = np.bincount(inv).astype(np.float64)
        cm = np.column_stack([
            np.bincount(inv, weights=c[:, j].astype(np.float64)) / cnt
            for j in range(3)
        ])
        nm = np.column_stack([
            np.bincount(inv, weights=n[:, j].astype(np.float64)) / cnt
            for j in range(3)
        ])
        nm /= np.maximum(np.linalg.norm(nm, axis=1, keepdims=True), 1e-6)
        lum = 0.2126 * cm[:, 0] + 0.7152 * cm[:, 1] + 0.0722 * cm[:, 2]
        vox_by_s[s] = (uk, lum, nm)
        med_lum[s] = float(np.median(lum)) if lum.size > 0 else 0.0

    active = sorted(vox_by_s.keys())
    if len(active) < 2:
        return gains

    # Anchor to the brightest well-observed camera (typically front-lit).
    ref_s = max(active, key=lambda s: med_lum.get(s, 0.0))
    idx_map = {s: i for i, s in enumerate(active)}
    ns = len(active)

    pairs = []
    for i_a in range(ns):
        for i_b in range(i_a + 1, ns):
            sa, sb = active[i_a], active[i_b]
            uka, luma, nma = vox_by_s[sa]
            ukb, lumb, nmb = vox_by_s[sb]
            common, ia, ib = np.intersect1d(uka, ukb, assume_unique=True,
                                            return_indices=True)
            if common.size < 25:
                continue
            nd = np.sum(nma[ia] * nmb[ib], axis=1)
            la = luma[ia]
            lb = lumb[ib]
            ok = (nd > 0.55) & (la > 0.025) & (lb > 0.025) & (la < 0.80) & (lb < 0.80)
            n_ok = int(np.count_nonzero(ok))
            if n_ok < 25:
                continue
            log_ratio = float(np.median(np.log(lb[ok] / la[ok])))
            w_pair = math.sqrt(float(n_ok))
            pairs.append((i_a, i_b, w_pair, log_ratio))

    if not pairs:
        return gains

    ref_i = idx_map[ref_s]
    A = np.zeros((ns, ns), dtype=np.float64)
    rhs = np.zeros(ns, dtype=np.float64)
    for i in range(ns):
        A[i, i] += 1.0
    for i_a, i_b, w_p, lr in pairs:
        A[i_a, i_a] += w_p
        A[i_b, i_b] += w_p
        A[i_a, i_b] -= w_p
        A[i_b, i_a] -= w_p
        rhs[i_a] += w_p * lr
        rhs[i_b] -= w_p * lr
    A[ref_i, ref_i] += 1e6
    try:
        sol = np.linalg.solve(A, rhs)
    except np.linalg.LinAlgError:
        sol = np.zeros(ns, dtype=np.float64)

    for i, s in enumerate(active):
        g_val = float(np.clip(math.exp(float(sol[i])), 0.85, 1.32))
        gains[s] = np.full(3, g_val, dtype=np.float32)
    return gains


def _compute_detail_point_mask(pts, rest_bones):
    """Identify high-detail facial/head and hand points in canonical space for
    adaptive super-resolution voxelization."""
    if pts.shape[0] == 0 or not rest_bones or len(rest_bones) < avatar_rig.NUM_BONES:
        return np.zeros(pts.shape[0], dtype=bool)
    sdfs = avatar_rig.compute_bone_sdfs(pts, rest_bones)
    winner = np.argmin(sdfs, axis=1)
    is_det = (winner == avatar_rig.BONE_HEAD)
    for b_idx in (avatar_rig.BONE_L_FOREARM, avatar_rig.BONE_R_FOREARM):
        wrist = np.asarray(rest_bones[b_idx]["end"], dtype=np.float32)
        d2 = np.sum((pts - wrist[None, :]) ** 2, axis=1)
        is_det |= (d2 <= np.float32(0.16 * 0.16))
    return is_det


def _concat_voxel_dicts(v1, v2):
    if v1 is None:
        return v2
    if v2 is None:
        return v1
    out = {}
    for k in v1:
        if k in v2:
            out[k] = np.concatenate((v1[k], v2[k]), axis=0)
    return out


def _fit_tier_with_budget(pts, nrm, rgb_lin, w_pos, w_col, frame_ids,
                          n_total_frames, rest_bones, tier, init_voxel_m,
                          max_gaussians, do_mls=True):
    """Aggregate, prune ghosts, optionally MLS-smooth, and fit PCA Gaussians,
    adaptively coarsening `voxel_m` only if the count exceeds `max_gaussians`.

    For the `high` tier with a generous Gaussian budget, applies adaptive
    super-resolution (~0.58x finer voxels) on the head/face and hands so eyes,
    glasses, facial features, and fingers stay crisp alongside watertight body
    coverage.
    """
    v = float(init_voxel_m)
    vox = None
    raw_vox = None
    use_adaptive = (
        tier == "high"
        and max_gaussians >= 60000
        and pts.shape[0] >= 40000
        and rest_bones is not None
    )
    det_mask = _compute_detail_point_mask(pts, rest_bones) if use_adaptive else None
    if det_mask is not None and (int(np.count_nonzero(det_mask)) < 500
                                 or int(np.count_nonzero(~det_mask)) < 500):
        use_adaptive = False
        det_mask = None
    det_scale = 0.58

    for _attempt in range(5):
        if use_adaptive:
            v_det = max(0.0020, round(v * det_scale, 5))
            vd = _voxel_aggregate(
                pts[det_mask], nrm[det_mask], rgb_lin[det_mask],
                w_pos[det_mask], w_col[det_mask], frame_ids[det_mask],
                v_det, n_total_frames,
            )
            vb = _voxel_aggregate(
                pts[~det_mask], nrm[~det_mask], rgb_lin[~det_mask],
                w_pos[~det_mask], w_col[~det_mask], frame_ids[~det_mask],
                v, n_total_frames,
            )
            if vd is not None:
                vd["v_local"] = np.full(vd["mu"].shape[0], v_det, dtype=np.float32)
            if vb is not None:
                vb["v_local"] = np.full(vb["mu"].shape[0], v, dtype=np.float32)
            raw_vox = _concat_voxel_dicts(vd, vb)
            v_eff_filt = 0.85 * v
        else:
            raw_vox = _voxel_aggregate(
                pts, nrm, rgb_lin, w_pos, w_col, frame_ids, v, n_total_frames)
            v_eff_filt = v
        if raw_vox is None:
            return None, v, 0
        vox = _filter_ghost_voxels(raw_vox, v_eff_filt, n_total_frames)
        cnt = int(vox["mu"].shape[0])
        if max_gaussians <= 0 or cnt <= max_gaussians:
            break
        # Surface voxel count scales ~ 1 / v^2; aim slightly below cap.
        target = 0.90 * float(max_gaussians)
        scale = math.sqrt(float(cnt) / max(target, 1.0))
        v = round(v * max(1.06, min(1.8, scale)), 5)

    raw_cnt = int(raw_vox["mu"].shape[0]) if raw_vox is not None else 0
    if do_mls and vox["mu"].shape[0] >= 12:
        vox = _mls_smooth_voxels(
            vox, v * (0.85 if use_adaptive else 1.0),
            max_shift_frac=0.45 if tier == "high" else 0.35,
            sigma_frac=1.25 if tier == "high" else 1.15,
        )
    avatar = _fit_pca_gaussians_from_voxels(
        vox, v, rest_bones, tier=tier, n_total_frames=n_total_frames)
    return avatar, v, raw_cnt


def _shift_avatar_and_rig_y(avatars, rest_joints, rest_bones, dy):
    """Shift canonical Y by `-dy` identically across all LOD avatars,
    `rest_joints`, and `rest_bones` (preserves `M_b @ p_c` identically!)."""
    if abs(dy) < 1e-6:
        return rest_joints, rest_bones
    for av in avatars:
        if av is not None and av["positions"].shape[0] > 0:
            av["positions"][:, 1] -= np.float32(dy)
    rj = {}
    for k, val in rest_joints.items():
        rj[str(k)] = [
            float(val[0]),
            round(float(val[1]) - dy, 5),
            float(val[2]),
            float(val[3]) if len(val) >= 4 else 1.0,
        ]
    rb = copy.deepcopy(rest_bones)
    for b in rb:
        b["origin"][1] = float(b["origin"][1]) - dy
        b["end"][1] = float(b["end"][1]) - dy
    return rj, rb


def _make_cpg1_meta(avatar_id, name, tier, backend, created_at, source_take,
                    rest_joints, rest_bones, positions, metrics):
    if positions.shape[0] > 0:
        bmin = [round(float(v), 5) for v in positions.min(axis=0)]
        bmax = [round(float(v), 5) for v in positions.max(axis=0)]
    else:
        bmin, bmax = [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    return {
        "id": avatar_id,
        "name": name,
        "tier": tier,
        "backend": backend,
        "created_at": round(float(created_at), 3),
        "source_take": source_take,
        "bone_names": list(avatar_rig.BONE_NAMES),
        "bone_parents": list(avatar_rig.BONE_PARENTS),
        "rest_joints": copy.deepcopy(rest_joints),
        "rest_bones": copy.deepcopy(rest_bones),
        "bounds": {"min": bmin, "max": bmax},
        "metrics": copy.deepcopy(metrics),
    }


def _select_uniform_per_sensor(entries, max_frames):
    """Given `[(idx, t, sid), ...]`, pick up to `max_frames` entries spread
    uniformly across time for each sensor so multi-cam turnarounds preserve
    even 360-deg coverage from every camera."""
    if not max_frames or max_frames <= 0 or len(entries) <= max_frames:
        return [e[0] for e in entries]
    by_sid = {}
    for e in entries:
        by_sid.setdefault(e[2], []).append(e)
    sids = sorted(by_sid.keys())
    n_s = len(sids)
    per_s = max(1, max_frames // n_s)
    rem = max(0, max_frames - per_s * n_s)
    chosen = []
    for si, sid in enumerate(sids):
        lst = sorted(by_sid[sid], key=lambda x: x[1])
        quota = per_s + (1 if si < rem else 0)
        if len(lst) <= quota:
            chosen.extend(x[0] for x in lst)
        else:
            picks = np.linspace(0, len(lst) - 1, quota)
            idxs = sorted(set(int(round(p)) for p in picks))
            chosen.extend(lst[k][0] for k in idxs)
    return sorted(set(chosen))


class CanonicalAvatar3DGSFitter(Avatar3DGSBackend):
    """Fast CPU/NumPy/SciPy canonical rigged 3DGS human avatar fitter with
    optional PyTorch / `gsplat` CUDA differentiable refinement."""

    name = "canonical-pca"

    def __init__(self, backend="auto", high_voxel_m=0.0040,
                 standalone_voxel_m=0.013, high_max_gaussians=145000,
                 standalone_max_gaussians=20000, max_points_per_frame=150000,
                 max_total_points=1800000, max_residual_m=0.038,
                 max_sdf_m=0.22, min_cos_theta=0.18, disc_mm=45.0,
                 min_conf=avatar_rig.DEFAULT_MIN_CONF, refiner_kwargs=None):
        bl = str(backend).strip().lower()
        if bl not in VALID_BACKENDS:
            raise ValueError("unknown backend %r (expected one of %s)"
                             % (backend, VALID_BACKENDS))
        self.backend = bl
        self.high_voxel_m = float(high_voxel_m)
        self.standalone_voxel_m = float(standalone_voxel_m)
        self.high_max_gaussians = int(high_max_gaussians)
        self.standalone_max_gaussians = int(standalone_max_gaussians)
        self.max_points_per_frame = int(max_points_per_frame)
        self.max_total_points = int(max_total_points)
        self.max_residual_m = float(max_residual_m)
        self.max_sdf_m = float(max_sdf_m)
        self.min_cos_theta = float(min_cos_theta)
        self.disc_mm = float(disc_mm)
        self.min_conf = float(min_conf)
        self.refiner_kwargs = dict(refiner_kwargs or {})
        self._ray_cache = {}

    def _get_ray_table(self, full_w, full_h, fx, fy, cx, cy, dist):
        key = (full_w, full_h, round(fx, 4), round(fy, 4),
               round(cx, 4), round(cy, 4), tuple(round(float(x), 6) for x in dist))
        cached = self._ray_cache.get(key)
        if cached is None:
            cached = geometry.compute_ray_table(
                full_w, full_h, fx, fy, cx, cy, dist)
            if len(self._ray_cache) > 16:
                self._ray_cache.clear()
            self._ray_cache[key] = cached
        return cached

    def _resolve_backend(self, backend_override=None):
        from central import avatar_3dgs_torch
        req = (str(backend_override).strip().lower()
               if backend_override is not None else self.backend)
        return avatar_3dgs_torch.resolve_backend(req)

    def fit_avatar(self, frames, calibrations=None, output_path=None,
                   timeout_s=60.0, rig_poses=None, avatar_id=None, name=None,
                   source_take=None, backend=None, progress_cb=None,
                   rest_joints=None, emit_standalone=True):
        """Fit a canonical rigged 3DGS avatar (`high` + `standalone` LODs)
        from multi-view RGB-D + COCO-17 skeleton frames.

        Args:
            frames: iterable of dicts `{sensor_id, depth_u16, rgb_u8,
                skeleton_joints, t, [step_u, step_v, xyz_world, calibration]}`.
            calibrations: dict mapping `str(sensor_id)` -> `sensor_calib` dict.
            output_path: optional `.cpg1` or `.ply` destination path.
            timeout_s: wall-clock budget (forwarded to optional torch refiner).
            rig_poses: optional `rig_poses` dict (fallback if `sensor_calib`
                lacks `rig`).
            avatar_id, name, source_take: metadata labels.
            backend: optional override `"auto"|"pca"|"torch"|"gsplat"`.
            progress_cb: optional `fn(progress_0_1, message)`.
            rest_joints: optional explicit canonical/world rest-pose COCO-17
                joints; otherwise selected automatically via `select_rest_pose`.
            emit_standalone: when True (default), also fits the watertight
                `standalone` LOD tier independently.

        Returns:
            dict matching `Avatar3DGSBackend.fit_avatar` plus `avatars`
            (`{"high": dict, "standalone": dict}`), `meta`, and `cpg1_path`.
        """
        t_start = time.perf_counter()
        created_at = time.time()
        calibs = calibrations or {}

        def _prog(p, msg):
            if progress_cb is not None:
                try:
                    progress_cb(float(max(0.0, min(1.0, p))), str(msg))
                except Exception:
                    pass

        resolved_backend = self._resolve_backend(backend)
        frame_list = list(frames or ())
        if not frame_list:
            return self._fail("no input frames provided", t_start, 0)

        # Filter to frames with a usable COCO-17 skeleton.
        valid_frames = [
            fr for fr in frame_list
            if isinstance(fr, dict)
            and _has_torso_anchor(fr.get("skeleton_joints"), self.min_conf)
        ]
        if not valid_frames:
            return self._fail(
                "no frames with valid COCO-17 skeleton joints "
                "(record with --skeleton / --pose-joints full)",
                t_start, len(frame_list),
            )

        # If the take is a stationary pose (e.g. multi-camera A-pose hold with
        # low yaw & hip spread), lock all frames to the per-joint median
        # skeleton so MoveNet jitter never smears multi-view fusion.
        if len(valid_frames) >= 4:
            hips, yaws = [], []
            for fr in valid_frames:
                jm = avatar_rig.normalize_joints(fr["skeleton_joints"], self.min_conf)
                if 5 in jm and 6 in jm and 11 in jm and 12 in jm:
                    hips.append(0.5 * (jm[11][0] + jm[12][0]))
                    d = jm[5][0] - jm[6][0]
                    if float(np.hypot(d[0], d[2])) > 0.08:
                        yaws.append(float(np.arctan2(-d[2], d[0])))
            if len(hips) >= 4 and len(yaws) >= 4:
                hips_arr = np.asarray(hips, dtype=np.float64)
                med_hip = np.median(hips_arr, axis=0)
                hip_rad = float(np.percentile(
                    np.linalg.norm(hips_arr[:, [0, 2]] - med_hip[[0, 2]], axis=1), 90))
                y0 = yaws[0]
                dy = np.array([((y - y0 + np.pi) % (2.0 * np.pi)) - np.pi for y in yaws])
                yaw_span = float(np.percentile(dy, 90) - np.percentile(dy, 10))
                if hip_rad < 0.12 and yaw_span < np.radians(18.0):
                    by_jid = {}
                    for fr in valid_frames:
                        for k, v in (fr["skeleton_joints"] or {}).items():
                            if isinstance(v, (list, tuple)) and len(v) >= 3:
                                by_jid.setdefault(str(k), []).append(
                                    [float(v[0]), float(v[1]), float(v[2]),
                                     float(v[3]) if len(v) >= 4 else 1.0])
                    med_skel = {
                        k: np.median(np.asarray(vs, dtype=np.float64), axis=0).tolist()
                        for k, vs in by_jid.items() if len(vs) >= 2
                    }
                    if med_skel:
                        valid_frames = [dict(fr, skeleton_joints=med_skel)
                                        for fr in valid_frames]

        _prog(0.08, "Selecting canonical rest pose (%d frames)" % len(valid_frames))
        if rest_joints is not None:
            canon_joints, _T = avatar_rig.canonicalize_rest_pose(
                rest_joints, min_conf=self.min_conf)
            rest_bones = avatar_rig.build_bone_frames(canon_joints, min_conf=0.0)
            rest_idx = -1
        else:
            rest_idx, canon_joints, rest_bones = select_rest_pose(
                [fr["skeleton_joints"] for fr in valid_frames],
                min_conf=self.min_conf,
            )

        n_vf = len(valid_frames)
        amb_margin = 0.008 if n_vf >= 4 else 0.0
        per_frame_cap = self.max_points_per_frame
        if self.max_total_points > 0:
            per_frame_cap = min(
                per_frame_cap,
                max(2000, self.max_total_points // max(1, n_vf)),
            )

        pts_all = []
        nrm_all = []
        rgb_all = []
        wp_all = []
        wc_all = []
        fid_all = []
        sid_all = []
        torch_views = []
        raw_pts_total = 0
        kept_pts_total = 0
        used_frames = 0
        sensors_seen = set()

        for fi, fr in enumerate(valid_frames):
            sid = int(fr.get("sensor_id", 0))
            sensors_seen.add(sid)
            cdict = (fr.get("calibration")
                     or calibs.get(str(sid))
                     or calibs.get(sid))
            rp = fr.get("rig_poses") if fr.get("rig_poses") is not None else rig_poses
            depth = fr.get("depth_u16")
            rgb = fr.get("rgb_u8")
            xyz_w = fr.get("xyz_world")

            if depth is not None:
                d_arr = np.asarray(depth, dtype=np.uint16)
                if d_arr.ndim != 2 or d_arr.size == 0:
                    continue
                gh, gw = d_arr.shape
                su = max(1, int(fr.get("step_u", 1)))
                sv = max(1, int(fr.get("step_v", 1)))
                fx, fy, cx, cy, dist, fw, fh, ext, rig = parse_sensor_calibration(
                    cdict, gw, gh, su, sv, rig_poses=rp, sensor_id=sid)
                rx_full, ry_full = self._get_ray_table(fw, fh, fx, fy, cx, cy, dist)
                rx_g = rx_full[::sv, ::su][:gh, :gw]
                ry_g = ry_full[::sv, ::su][:gh, :gw]
                if rx_g.shape != (gh, gw):
                    continue
                res = _unproject_and_filter_depth_frame(
                    d_arr, rgb, rx_g, ry_g, ext, rig,
                    disc_mm=self.disc_mm, min_cos_theta=self.min_cos_theta,
                )
                if res is None:
                    continue
                pw, nw, rlin, wp, wc = res
                if resolved_backend in ("torch", "gsplat") and rgb is not None:
                    torch_views.append({
                        "sensor_id": sid,
                        "depth_u16": d_arr,
                        "rgb_u8": np.asarray(rgb, dtype=np.uint8),
                        "fx": fx / su, "fy": fy / sv,
                        "cx": cx / su, "cy": cy / sv,
                        "dist": dist,
                        "ext": ext, "rig": rig,
                        "skeleton_joints": fr["skeleton_joints"],
                    })
            elif xyz_w is not None:
                pw = np.asarray(xyz_w, dtype=np.float32).reshape(-1, 3)
                if pw.shape[0] == 0:
                    continue
                _fx, _fy, _cx, _cy, _dist, _fw, _fh, ext, rig = (
                    parse_sensor_calibration(cdict, 1, 1, 1, 1,
                                             rig_poses=rp, sensor_id=sid))
                cam_c = _camera_center_world(ext, rig).astype(np.float32)
                to_cam = cam_c[None, :] - pw
                tc_n = np.linalg.norm(to_cam, axis=1, keepdims=True)
                nw = to_cam / np.maximum(tc_n, np.float32(1e-6))
                if rgb is not None and np.asarray(rgb).shape == (pw.shape[0], 3):
                    rlin = srgb_to_linear(
                        np.asarray(rgb, dtype=np.float32) / np.float32(255.0))
                else:
                    rlin = np.full((pw.shape[0], 3), 0.58, dtype=np.float32)
                wp = np.ones(pw.shape[0], dtype=np.float32)
                wc = np.ones(pw.shape[0], dtype=np.float32)
            else:
                continue

            raw_pts_total += int(pw.shape[0])
            if per_frame_cap > 0 and pw.shape[0] > per_frame_cap:
                # Deterministic strided subsample (preserves spatial uniformity).
                sel = np.linspace(0, pw.shape[0] - 1, per_frame_cap).astype(np.int64)
                pw, nw, rlin, wp, wc = pw[sel], nw[sel], rlin[sel], wp[sel], wc[sel]

            # Keep ambiguity margin off on the chosen rest frame itself so its
            # full silhouette is always represented.
            am = 0.0 if fi == rest_idx else amb_margin
            pc, nc, ok = avatar_rig.inverse_skin_points(
                pw, nw, rest_bones, fr["skeleton_joints"],
                iters=2,
                max_residual_m=self.max_residual_m,
                max_sdf_m=self.max_sdf_m,
                ambiguity_margin_m=am,
                min_conf=self.min_conf,
            )
            nk = int(np.count_nonzero(ok))
            if nk == 0:
                continue
            pts_all.append(pc[ok])
            nrm_all.append(nc[ok])
            rgb_all.append(rlin[ok])
            wp_all.append(wp[ok])
            wc_all.append(wc[ok])
            fid_all.append(np.full(nk, used_frames, dtype=np.int32))
            sid_all.append(np.full(nk, sid, dtype=np.int32))
            kept_pts_total += nk
            used_frames += 1

            if (fi + 1) % max(1, n_vf // 6) == 0:
                _prog(0.10 + 0.45 * ((fi + 1) / float(n_vf)),
                      "Inverse-skinning frame %d/%d" % (fi + 1, n_vf))

        if used_frames == 0 or kept_pts_total < 8:
            return self._fail(
                "insufficient valid canonical points after inverse skinning (%d)"
                % kept_pts_total,
                t_start, len(frame_list),
            )

        pts_c = np.concatenate(pts_all, axis=0)
        nrm_c = np.concatenate(nrm_all, axis=0)
        rgb_c = np.concatenate(rgb_all, axis=0)
        wp_c = np.concatenate(wp_all, axis=0)
        wc_c = np.concatenate(wc_all, axis=0)
        fid_c = np.concatenate(fid_all, axis=0)
        sid_c = np.concatenate(sid_all, axis=0)

        # Harmonize per-camera exposure & white balance on overlapping voxels
        # so multi-Kinect auto-exposure jumps never create blotchy seams.
        cam_gains = _harmonize_camera_colors(pts_c, nrm_c, rgb_c, sid_c)
        if any(not np.allclose(g, 1.0, atol=1e-3) for g in cam_gains.values()):
            for s_k, g_k in cam_gains.items():
                ms = (sid_c == s_k)
                if np.any(ms):
                    rgb_c[ms] = np.clip(rgb_c[ms] * g_k[None, :], 0.0, 1.0)
            for tv in torch_views:
                g_k = cam_gains.get(int(tv.get("sensor_id", -1)))
                if g_k is not None and not np.allclose(g_k, 1.0, atol=1e-3):
                    lin_v = srgb_to_linear(
                        tv["rgb_u8"].astype(np.float32) / np.float32(255.0))
                    lin_v = np.clip(lin_v * g_k[None, None, :], 0.0, 1.0)
                    tv["rgb_u8"] = np.clip(
                        np.rint(linear_to_srgb(lin_v) * 255.0), 0, 255).astype(np.uint8)

        _prog(0.60, "Fitting high LOD 3D Gaussians (%dk pts)"
              % max(1, kept_pts_total // 1000))
        high_av, high_v, high_raw_vox = _fit_tier_with_budget(
            pts_c, nrm_c, rgb_c, wp_c, wc_c, fid_c, used_frames,
            rest_bones, "high", self.high_voxel_m, self.high_max_gaussians,
            do_mls=True,
        )
        if high_av is None or high_av["positions"].shape[0] == 0:
            return self._fail("high LOD produced 0 Gaussians",
                              t_start, len(frame_list))

        stand_av = None
        stand_v = self.standalone_voxel_m
        stand_raw_vox = 0
        if emit_standalone:
            _prog(0.78, "Fitting standalone LOD 3D Gaussians")
            # Independently refit standalone directly from the canonical point
            # pool at the coarser voxel scale (watertight, not a subsample).
            stand_av, stand_v, stand_raw_vox = _fit_tier_with_budget(
                pts_c, nrm_c, rgb_c, wp_c, wc_c, fid_c, used_frames,
                rest_bones, "standalone", self.standalone_voxel_m,
                self.standalone_max_gaussians, do_mls=True,
            )

        # Ground canonical feet cleanly at y = 0 (shared shift across both LODs
        # and rest_joints/rest_bones so M_b @ p_c stays invariant).
        y_floor = float(np.percentile(high_av["positions"][:, 1], 0.2))
        canon_joints, rest_bones = _shift_avatar_and_rig_y(
            (high_av, stand_av), canon_joints, rest_bones, y_floor)

        aid = safe_avatar_id(avatar_id) if avatar_id else None
        if aid is None:
            aid = time.strftime("avatar-%Y%m%d-%H%M%S",
                                time.localtime(created_at))
        disp_name = str(name).strip() if name else aid
        backend_label = "canonical-pca"

        base_metrics = {
            "frames_received": len(frame_list),
            "frames_used": int(used_frames),
            "sensors": sorted(sensors_seen),
            "raw_points": int(raw_pts_total),
            "canonical_points": int(kept_pts_total),
            "rest_frame_index": int(rest_idx),
            "high_voxel_m": round(float(high_v), 5),
            "high_raw_voxels": int(high_raw_vox),
            "high_gaussians": int(high_av["positions"].shape[0]),
        }
        if stand_av is not None:
            base_metrics["standalone_voxel_m"] = round(float(stand_v), 5)
            base_metrics["standalone_raw_voxels"] = int(stand_raw_vox)
            base_metrics["standalone_gaussians"] = int(stand_av["positions"].shape[0])

        high_av["meta"] = _make_cpg1_meta(
            aid, disp_name, "high", backend_label, created_at, source_take,
            canon_joints, rest_bones, high_av["positions"], base_metrics)
        high_av["count"] = int(high_av["positions"].shape[0])
        high_av["num_bones"] = avatar_rig.NUM_BONES

        # Optional PyTorch / gsplat differentiable refinement on high LOD.
        if resolved_backend in ("torch", "gsplat") and torch_views:
            from central import avatar_3dgs_torch
            _prog(0.84, "Running %s differentiable 3DGS refinement"
                  % resolved_backend)
            rem_s = (max(1.0, float(timeout_s) - (time.perf_counter() - t_start))
                     if timeout_s else None)
            ref_kw = dict(self.refiner_kwargs)
            ref_kw.setdefault("max_gaussians", int(self.high_max_gaussians * 1.12))
            refiner = avatar_3dgs_torch.TorchAvatar3DGSRefiner(
                backend=resolved_backend, **ref_kw)
            high_av = refiner.refine(
                high_av, torch_views,
                progress_cb=lambda p, m: _prog(0.84 + 0.12 * p, m),
                timeout_s=rem_s,
            )
            backend_label = high_av["meta"].get(
                "backend", "canonical-pca+" + resolved_backend)
            base_metrics["high_gaussians"] = int(high_av["positions"].shape[0])
            if "refiner" in high_av["meta"].get("metrics", {}):
                base_metrics["refiner"] = high_av["meta"]["metrics"]["refiner"]

        fit_s = round(time.perf_counter() - t_start, 3)
        base_metrics["fit_s"] = fit_s
        high_av["meta"]["backend"] = backend_label
        high_av["meta"]["metrics"] = copy.deepcopy(base_metrics)

        avatars = {"high": high_av}
        if stand_av is not None:
            stand_av["meta"] = _make_cpg1_meta(
                aid, disp_name, "standalone", backend_label, created_at,
                source_take, canon_joints, rest_bones, stand_av["positions"],
                base_metrics)
            stand_av["count"] = int(stand_av["positions"].shape[0])
            stand_av["num_bones"] = avatar_rig.NUM_BONES
            avatars["standalone"] = stand_av

        ply_path = None
        cpg1_path = None
        if output_path:
            out_l = str(output_path).lower()
            if out_l.endswith(".ply"):
                ply_path = export_3dgs_ply(high_av, output_path)
            else:
                parent = os.path.dirname(os.path.abspath(output_path))
                if parent:
                    os.makedirs(parent, exist_ok=True)
                with open(output_path, "wb") as f:
                    f.write(encode_cpg1(high_av))
                cpg1_path = output_path

        _prog(0.98, "Avatar fit complete (%d high / %d standalone splats)"
              % (high_av["count"],
                 stand_av["count"] if stand_av is not None else 0))

        return {
            "ok": True,
            "id": aid,
            "name": disp_name,
            "ply_path": ply_path,
            "cpg1_path": cpg1_path,
            "num_gaussians": int(high_av["count"]),
            "fit_s": fit_s,
            "backend": backend_label,
            "avatars": avatars,
            "metadata": copy.deepcopy(high_av["meta"]),
        }

    def fit_from_recording(self, cpr_path, max_frames=72, max_skel_dt=0.25,
                           avatar_id=None, name=None, backend=None,
                           timeout_s=90.0, progress_cb=None,
                           output_path=None, store=None, overwrite=True):
        """Fit a canonical rigged 3DGS avatar directly from a `CPR1`/`CPR2`
        recording (with companion `.skel.json` track).

        Optionally persists both LOD tiers + `.ply` + `meta.json` into `store`
        (`AvatarStore`), returning the `fit_avatar` result dict with
        `"stored_meta"` populated.
        """
        if not os.path.isfile(cpr_path):
            raise FileNotFoundError("recording not found: %s" % cpr_path)
        if progress_cb is not None:
            progress_cb(0.02, "Scanning recording %s" % os.path.basename(cpr_path))

        ctx = recording.read_take_context(cpr_path)
        skeletons = ctx["skeletons"]
        skel_ts = [s["t"] for s in skeletons]
        take_id = (ctx["meta"].get("id")
                   or os.path.splitext(os.path.basename(cpr_path))[0])

        # Cheap header-only scan so we only RVL/JPEG-decode sampled frames.
        candidates = []
        for idx, (t, payload) in enumerate(recording.read_take(cpr_path)):
            _magic, sid, _cnt = recording._peek_cpv_meta(payload)
            if skeletons:
                j, _st, _dt = recording._nearest_skeleton(
                    skeletons, skel_ts, t, max_skel_dt)
                if j is None:
                    continue
            candidates.append((idx, float(t), int(sid) if sid is not None else 0))

        if not candidates:
            return self._fail(
                "recording '%s' has no frames paired with a skeleton track "
                "(.skel.json)" % take_id,
                time.perf_counter(), 0,
            )

        # On a >=3-camera calibrated rig, a tight synchronized burst around the
        # cleanest A-pose frame already spans 360 deg with zero multi-second
        # body sway or MoveNet yaw drift.
        unique_sensors = sorted({sid for _, _, sid in candidates})
        rig_tier = (ctx.get("rig_poses") or {}).get("tier")
        if (len(unique_sensors) >= 3 and skeletons
                and rig_tier in ("fine", "skeleton", "rough", "floor")
                and len(candidates) > len(unique_sensors) * 3):
            best_si, _cj, _rb = select_rest_pose(
                [s["joints"] for s in skeletons], min_conf=self.min_conf)
            anchor_t = float(skeletons[best_si]["t"]) if best_si >= 0 else float(candidates[0][1])
            burst = []
            for sid in unique_sensors:
                s_cands = [(abs(t - anchor_t), idx) for idx, t, s in candidates if s == sid]
                s_cands.sort(key=lambda x: x[0])
                burst.extend(idx for _, idx in s_cands[:2])
            chosen = sorted(burst)
        else:
            chosen = _select_uniform_per_sensor(candidates, max_frames)
        if progress_cb is not None:
            progress_cb(0.05, "Decoding %d/%d frames" % (len(chosen), len(candidates)))
        frames = list(recording.iter_take_frames(
            cpr_path, max_skel_dt=max_skel_dt, decode_color=True,
            frame_indices=chosen))

        disp_name = name or ctx["meta"].get("name") or take_id
        res = self.fit_avatar(
            frames,
            calibrations=ctx["calibrations"],
            rig_poses=ctx["rig_poses"],
            output_path=output_path,
            timeout_s=timeout_s,
            avatar_id=avatar_id,
            name=disp_name,
            source_take=take_id,
            backend=backend,
            progress_cb=progress_cb,
        )
        if res.get("ok") and store is not None:
            stored = store.save(
                res["id"],
                res["avatars"]["high"],
                standalone_avatar=res["avatars"].get("standalone"),
                name=res["name"],
                source_take=take_id,
                backend=res["backend"],
                metrics=res["metadata"].get("metrics"),
                export_ply=True,
                overwrite=overwrite,
            )
            res["stored_meta"] = stored
            res["id"] = stored["id"]
            res["ply_path"] = store.ply_path(stored["id"])
            res["cpg1_path"] = store.cpg1_path(stored["id"], "high")
        return res

    def deform_avatar(self, avatar_handle, skeleton_joints):
        """Drive a fitted avatar (dict or `CPG1` bytes) with live COCO-17
        joints. Returns `(pos_world, cov3d_world, normals_world)`."""
        av = (decode_cpg1(avatar_handle)
              if isinstance(avatar_handle, (bytes, bytearray, memoryview))
              else avatar_handle)
        rest_bones = (av.get("meta") or {}).get("rest_bones")
        skin_mats = (avatar_rig.compute_skinning_matrices(
            rest_bones, skeleton_joints, min_conf=self.min_conf)
            if rest_bones else None)
        return avatar_rig.forward_skin_gaussians(av, skin_mats)

    def _fail(self, reason, t_start, n_frames):
        return {
            "ok": False,
            "ply_path": None,
            "cpg1_path": None,
            "num_gaussians": 0,
            "fit_s": round(time.perf_counter() - t_start, 3),
            "backend": self.name,
            "avatars": {},
            "metadata": {
                "frames_received": int(n_frames),
                "reason": str(reason),
            },
        }


# --- Vectorized CPU EWA 3DGS software rasterizer ----------------------------

def _parse_proj_or_intr(proj_or_intr, width, height):
    """Extract `(fx, fy, cx, cy)` from a dict, 4-tuple, 3x3 `K`, or 4x4
    row-major OpenGL/WebGL projection matrix."""
    if isinstance(proj_or_intr, dict):
        fx = float(proj_or_intr["fx"])
        fy = float(proj_or_intr["fy"])
        cx = float(proj_or_intr.get("cx", width * 0.5))
        cy = float(proj_or_intr.get("cy", height * 0.5))
        return fx, fy, cx, cy
    arr = np.asarray(proj_or_intr, dtype=np.float64)
    if arr.shape == (4,):
        return float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3])
    if arr.shape == (3, 3):
        return float(arr[0, 0]), float(arr[1, 1]), float(arr[0, 2]), float(arr[1, 2])
    if arr.shape == (4, 4):
        fx = 0.5 * float(arr[0, 0]) * float(width)
        fy = 0.5 * float(arr[1, 1]) * float(height)
        cx = 0.5 * (1.0 - float(arr[0, 2])) * float(width)
        cy = 0.5 * (1.0 + float(arr[1, 2])) * float(height)
        return fx, fy, cx, cy
    raise ValueError("unsupported proj_or_intr shape: %s" % (arr.shape,))


def render_cpg1_view(avatar, view_mat, proj_or_intr, width, height,
                     skin_mats=None, bg_rgb=(0, 0, 0), tile_size=16,
                     near=0.05, splat_scale=1.0, eps2d=0.3,
                     linear_blend=True, camera_convention="opengl",
                     max_radius_px=256):
    """Exact vectorized tile-based CPU EWA 3DGS software rasterizer.

    Args:
        avatar: decoded `CPG1` dict (or raw `CPG1` bytes).
        view_mat: `(4, 4)` row-major world-to-camera matrix.
        proj_or_intr: `(fx, fy, cx, cy)`, `{"fx","fy","cx","cy"}`, `(3, 3)` `K`,
            or `(4, 4)` row-major OpenGL projection matrix.
        width, height: output image resolution in pixels.
        skin_mats: optional `(B, 4, 4)` row-major LBS matrices from
            `avatar_rig.compute_skinning_matrices`.
        bg_rgb: background sRGB tuple in `0..255` (or floats in `0..1` if all
            `<= 1.0` and float).
        tile_size: rasterization tile edge in pixels (default 16).
        near: near-plane clip distance in metres.
        splat_scale: multiplier on Gaussian linear std-devs.
        eps2d: EWA 2D low-pass filter variance in px^2 (default 0.3).
        linear_blend: composite in linear RGB and encode back to sRGB (matches
            WebGL2 HDR pipeline).
        camera_convention: `"opengl"` (default: +X right, +Y up, -Z forward,
            matching `crypt-capture` view frame) or `"opencv"` (+X right,
            +Y down, +Z forward).

    Returns:
        `(rgb_u8, alpha_f32, depth_f32)` with shapes `(H, W, 3)`, `(H, W)`,
        `(H, W)`. `depth_f32` is alpha-normalized expected positive depth in
        metres (`0.0` on uncovered background pixels).
    """
    if isinstance(avatar, (bytes, bytearray, memoryview)):
        avatar = decode_cpg1(avatar)
    w = int(width)
    h = int(height)
    bg_arr = np.asarray(bg_rgb, dtype=np.float32).reshape(3)
    if np.issubdtype(np.asarray(bg_rgb).dtype, np.floating) and bg_arr.max() <= 1.0:
        bg_srgb = np.clip(bg_arr, 0.0, 1.0)
    else:
        bg_srgb = np.clip(bg_arr / np.float32(255.0), 0.0, 1.0)
    bg_work = srgb_to_linear(bg_srgb) if linear_blend else bg_srgb

    alpha_out = np.zeros((h, w), dtype=np.float32)
    depth_out = np.zeros((h, w), dtype=np.float32)
    if w <= 0 or h <= 0 or len(avatar["positions"]) == 0:
        rgb_bg = np.clip(np.rint(bg_srgb * 255.0), 0, 255).astype(np.uint8)
        rgb_out = np.broadcast_to(rgb_bg[None, None, :], (h, w, 3)).copy()
        return rgb_out, alpha_out, depth_out

    pos_w, cov_w, _nrm_w = avatar_rig.forward_skin_gaussians(avatar, skin_mats)
    if splat_scale != 1.0:
        cov_w = cov_w * np.float32(float(splat_scale) ** 2)

    V = np.asarray(view_mat, dtype=np.float64).reshape(4, 4)
    W_rot = V[:3, :3]
    t_v = V[:3, 3]
    fx, fy, cx, cy = _parse_proj_or_intr(proj_or_intr, w, h)

    p_cam = pos_w.astype(np.float64) @ W_rot.T + t_v[None, :]
    conv = str(camera_convention).lower()
    if conv == "opengl":
        tz = -p_cam[:, 2]
    elif conv == "opencv":
        tz = p_cam[:, 2]
    else:
        raise ValueError("camera_convention must be 'opengl' or 'opencv'")

    rgba = _extract_rgba_u8(avatar, pos_w.shape[0])
    op_all = rgba[:, 3].astype(np.float32) / np.float32(255.0)
    vis = (tz > float(near)) & np.isfinite(tz) & (op_all >= (1.0 / 255.0))
    if not np.any(vis):
        rgb_bg = np.clip(np.rint(bg_srgb * 255.0), 0, 255).astype(np.uint8)
        return (np.broadcast_to(rgb_bg[None, None, :], (h, w, 3)).copy(),
                alpha_out, depth_out)

    p_cam = p_cam[vis]
    tz = tz[vis]
    cov_w_v = cov_w[vis].astype(np.float64)
    op = op_all[vis]
    rgb_srgb = rgba[vis, :3].astype(np.float32) / np.float32(255.0)
    cols = srgb_to_linear(rgb_srgb) if linear_blend else rgb_srgb

    inv_z = 1.0 / tz
    xn = p_cam[:, 0] * inv_z
    yn = p_cam[:, 1] * inv_z
    u = fx * xn + cx
    if conv == "opengl":
        v = cy - fy * yn
    else:
        v = fy * yn + cy

    # Clamp normalized coordinates in Jacobian to avoid frustum-edge blowup.
    lim_x = 1.3 * max(abs(cx), abs(w - cx), 1.0) / max(abs(fx), 1e-6)
    lim_y = 1.3 * max(abs(cy), abs(h - cy), 1.0) / max(abs(fy), 1e-6)
    xnc = np.clip(xn, -lim_x, lim_x)
    ync = np.clip(yn, -lim_y, lim_y)

    # Sigma_c = W @ Sigma_w @ W^T.
    cov_c = np.einsum("ij,njk,lk->nil", W_rot, cov_w_v, W_rot)

    # Exact 2x3 perspective Jacobian J mapping d(p_cam) -> d(u, v) (v down).
    nv = p_cam.shape[0]
    J = np.zeros((nv, 2, 3), dtype=np.float64)
    J[:, 0, 0] = fx * inv_z
    if conv == "opengl":
        J[:, 0, 2] = fx * xnc * inv_z
        J[:, 1, 1] = -fy * inv_z
        J[:, 1, 2] = -fy * ync * inv_z
    else:
        J[:, 0, 2] = -fx * xnc * inv_z
        J[:, 1, 1] = fy * inv_z
        J[:, 1, 2] = -fy * ync * inv_z

    cov2 = np.einsum("nij,njk,nlk->nil", J, cov_c, J)
    a = cov2[:, 0, 0] + float(eps2d)
    b = cov2[:, 0, 1]
    c = cov2[:, 1, 1] + float(eps2d)
    det = a * c - b * b

    rx = np.ceil(3.0 * np.sqrt(np.maximum(a, 1e-4)))
    ry = np.ceil(3.0 * np.sqrt(np.maximum(c, 1e-4)))
    rx = np.minimum(rx, float(max_radius_px))
    ry = np.minimum(ry, float(max_radius_px))

    in_scr = (
        (det > 1e-10)
        & np.isfinite(det)
        & (u + rx >= 0.0) & (u - rx < float(w))
        & (v + ry >= 0.0) & (v - ry < float(h))
    )
    if not np.any(in_scr):
        rgb_bg = np.clip(np.rint(bg_srgb * 255.0), 0, 255).astype(np.uint8)
        return (np.broadcast_to(rgb_bg[None, None, :], (h, w, 3)).copy(),
                alpha_out, depth_out)

    # Sort surviving Gaussians front-to-back by positive depth tz.
    idx_scr = np.flatnonzero(in_scr)
    order = idx_scr[np.argsort(tz[idx_scr], kind="mergesort")]
    u = u[order].astype(np.float32)
    v = v[order].astype(np.float32)
    tz_s = tz[order].astype(np.float32)
    inv_det = 1.0 / det[order]
    c0 = (c[order] * inv_det).astype(np.float32)
    c1 = (-b[order] * inv_det).astype(np.float32)
    c2 = (a[order] * inv_det).astype(np.float32)
    rx_i = rx[order].astype(np.int32)
    ry_i = ry[order].astype(np.int32)
    op_s = op[order].astype(np.float32)
    col_s = cols[order].astype(np.float32)

    ts = max(4, int(tile_size))
    ntx = (w + ts - 1) // ts
    nty = (h + ts - 1) // ts

    x0_t = np.clip(np.floor(u - rx_i).astype(np.int32) // ts, 0, ntx - 1)
    x1_t = np.clip(np.floor(u + rx_i).astype(np.int32) // ts, 0, ntx - 1)
    y0_t = np.clip(np.floor(v - ry_i).astype(np.int32) // ts, 0, nty - 1)
    y1_t = np.clip(np.floor(v + ry_i).astype(np.int32) // ts, 0, nty - 1)

    # Vectorized tile binning preserving front-to-back Gaussian order.
    nx_span = (x1_t - x0_t + 1).astype(np.int64)
    ny_span = (y1_t - y0_t + 1).astype(np.int64)
    n_tiles_each = nx_span * ny_span
    total_pairs = int(n_tiles_each.sum())
    ns = u.shape[0]

    g_ids = np.repeat(np.arange(ns, dtype=np.int32), n_tiles_each)
    starts = np.zeros(ns, dtype=np.int64)
    if ns > 1:
        np.cumsum(n_tiles_each[:-1], out=starts[1:])
    local = np.arange(total_pairs, dtype=np.int64) - starts[g_ids]
    nxs = nx_span[g_ids]
    tx = x0_t[g_ids] + (local % nxs).astype(np.int32)
    ty = y0_t[g_ids] + (local // nxs).astype(np.int32)
    t_id = ty * ntx + tx

    # Stable sort by tile_id preserves ascending front-to-back g_ids per tile.
    t_order = np.argsort(t_id, kind="mergesort")
    t_id_s = t_id[t_order]
    g_id_s = g_ids[t_order]
    uniq_t, t_starts, t_counts = np.unique(
        t_id_s, return_index=True, return_counts=True)

    rgb_acc = np.zeros((h, w, 3), dtype=np.float32)
    T_img = np.ones((h, w), dtype=np.float32)
    d_acc = np.zeros((h, w), dtype=np.float32)
    chunk_sz = 64
    min_a = np.float32(1.0 / 255.0)
    max_a = np.float32(0.99)

    for tid, st, cnt in zip(uniq_t.tolist(), t_starts.tolist(), t_counts.tolist()):
        ty_i = tid // ntx
        tx_i = tid % ntx
        py0 = ty_i * ts
        py1 = min(h, py0 + ts)
        px0 = tx_i * ts
        px1 = min(w, px0 + ts)
        th = py1 - py0
        tw = px1 - px0
        px = np.arange(px0, px1, dtype=np.float32)[None, None, :]
        py = np.arange(py0, py1, dtype=np.float32)[None, :, None]

        T_tile = np.ones((th, tw), dtype=np.float32)
        c_tile = np.zeros((th, tw, 3), dtype=np.float32)
        d_tile = np.zeros((th, tw), dtype=np.float32)

        tile_g = g_id_s[st:st + cnt]
        for off in range(0, cnt, chunk_sz):
            gi = tile_g[off:off + chunk_sz]
            dx = px - u[gi, None, None]
            dy = py - v[gi, None, None]
            power = np.float32(-0.5) * (
                c0[gi, None, None] * dx * dx
                + (np.float32(2.0) * c1[gi, None, None]) * dx * dy
                + c2[gi, None, None] * dy * dy
            )
            inside = (power >= np.float32(-4.5)) & (power <= np.float32(0.0))
            if not np.any(inside):
                continue
            alpha = np.zeros_like(power)
            op_b = np.broadcast_to(op_s[gi, None, None], power.shape)
            a_in = np.minimum(max_a, op_b[inside] * np.exp(power[inside]))
            a_in = np.where(a_in >= min_a, a_in, np.float32(0.0))
            if not np.any(a_in > 0.0):
                continue
            alpha[inside] = a_in
            cp = np.cumprod(np.float32(1.0) - alpha, axis=0)
            T_bef = np.empty_like(cp)
            T_bef[0] = T_tile
            if gi.shape[0] > 1:
                T_bef[1:] = T_tile[None, :, :] * cp[:-1]
            wt_2d = (T_bef * alpha).reshape(gi.shape[0], th * tw)
            c_tile += (wt_2d.T @ col_s[gi]).reshape(th, tw, 3)
            d_tile += (wt_2d.T @ tz_s[gi]).reshape(th, tw)
            T_tile = T_tile * cp[-1]
            if float(T_tile.max()) < 1e-3:
                break

        rgb_acc[py0:py1, px0:px1] = c_tile
        d_acc[py0:py1, px0:px1] = d_tile
        T_img[py0:py1, px0:px1] = T_tile

    alpha_out = np.clip(np.float32(1.0) - T_img, 0.0, 1.0)
    depth_out = np.where(
        alpha_out > np.float32(1e-4),
        d_acc / np.maximum(alpha_out, np.float32(1e-4)),
        np.float32(0.0),
    ).astype(np.float32)
    rgb_comp = rgb_acc + T_img[:, :, None] * bg_work[None, None, :]
    rgb_final = linear_to_srgb(rgb_comp) if linear_blend else np.clip(rgb_comp, 0.0, 1.0)
    rgb_u8 = np.clip(np.rint(rgb_final * 255.0), 0, 255).astype(np.uint8)
    return rgb_u8, alpha_out, depth_out


# --- AvatarStore (on-disk persistence) --------------------------------------

def _write_atomic(path, data_bytes):
    tmp = "%s.tmp.%d.%d" % (path, os.getpid(), threading.get_ident())
    try:
        with open(tmp, "wb") as f:
            f.write(data_bytes)
            f.flush()
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


class AvatarStore:
    """Path-traversal-safe on-disk store for fitted 3DGS avatars:

        `<avatars_dir>/<id>/`
            `meta.json`
            `avatar_high.cpg1`
            `avatar_standalone.cpg1`
            `avatar_high.ply`
    """

    def __init__(self, avatars_dir="avatars"):
        self.directory = avatars_dir
        self._lock = threading.Lock()

    def _safe_child_file(self, avatar_id, filename):
        aid = safe_avatar_id(avatar_id)
        if aid is None or not self.directory:
            return None
        root_real = os.path.realpath(self.directory)
        cand = os.path.join(root_real, aid, filename)
        cand_real = os.path.realpath(cand)
        try:
            inside = os.path.commonpath([root_real, cand_real]) == root_real
        except ValueError:
            return None
        if not inside or cand_real == root_real:
            return None
        return cand_real

    def save(self, avatar_id, high_avatar, standalone_avatar=None, name=None,
             source_take=None, backend=None, metrics=None, export_ply=True,
             overwrite=True):
        """Persist `high` (and optional `standalone`) `CPG1` + `.ply` +
        `meta.json` atomically. Returns the saved `meta.json` dict."""
        with self._lock:
            os.makedirs(self.directory, exist_ok=True)
            root_real = os.path.realpath(self.directory)
            aid = safe_avatar_id(avatar_id)
            if aid is None:
                raise ValueError("invalid avatar id: %r" % (avatar_id,))
            target_dir = os.path.join(root_real, aid)
            if not overwrite and os.path.exists(target_dir):
                n = 2
                while os.path.exists(os.path.join(root_real, "%s-%d" % (aid, n))):
                    n += 1
                aid = "%s-%d" % (aid, n)
                target_dir = os.path.join(root_real, aid)

            # Reject symlinked target directory escaping root.
            if os.path.islink(target_dir):
                raise ValueError("refusing to write through symlink: %s" % aid)
            os.makedirs(target_dir, exist_ok=True)

            high_dec = (decode_cpg1(high_avatar)
                        if isinstance(high_avatar, (bytes, bytearray, memoryview))
                        else high_avatar)
            h_meta = copy.deepcopy(high_dec.get("meta") or {})
            created_at = float(h_meta.get("created_at") or time.time())
            disp_name = str(name or h_meta.get("name") or aid)
            bk = str(backend or h_meta.get("backend") or "canonical-pca")
            src_take = source_take if source_take is not None else h_meta.get("source_take")
            met = copy.deepcopy(metrics if metrics is not None else (h_meta.get("metrics") or {}))

            h_meta.update({
                "id": aid, "name": disp_name, "tier": "high",
                "backend": bk, "created_at": round(created_at, 3),
                "source_take": src_take, "metrics": met,
            })
            high_bytes = encode_cpg1(high_dec, meta=h_meta)
            high_path = os.path.join(target_dir, _TIER_FILES["high"])
            _write_atomic(high_path, high_bytes)

            tiers = {
                "high": {
                    "file": _TIER_FILES["high"],
                    "num_gaussians": int(len(high_dec["positions"])),
                    "bytes": len(high_bytes),
                    "voxel_m": met.get("high_voxel_m"),
                }
            }

            if standalone_avatar is not None:
                st_dec = (decode_cpg1(standalone_avatar)
                          if isinstance(standalone_avatar, (bytes, bytearray, memoryview))
                          else standalone_avatar)
                s_meta = copy.deepcopy(st_dec.get("meta") or h_meta)
                s_meta.update({
                    "id": aid, "name": disp_name, "tier": "standalone",
                    "backend": bk, "created_at": round(created_at, 3),
                    "source_take": src_take, "metrics": met,
                })
                st_bytes = encode_cpg1(st_dec, meta=s_meta)
                st_path = os.path.join(target_dir, _TIER_FILES["standalone"])
                _write_atomic(st_path, st_bytes)
                tiers["standalone"] = {
                    "file": _TIER_FILES["standalone"],
                    "num_gaussians": int(len(st_dec["positions"])),
                    "bytes": len(st_bytes),
                    "voxel_m": met.get("standalone_voxel_m"),
                }

            ply_bytes_len = 0
            has_ply = False
            if export_ply:
                ply_data = export_3dgs_ply(high_dec, path=None)
                _write_atomic(os.path.join(target_dir, _PLY_FILE), ply_data)
                ply_bytes_len = len(ply_data)
                has_ply = True

            pos = np.asarray(high_dec["positions"], dtype=np.float32).reshape(-1, 3)
            if pos.shape[0] > 0:
                bounds = {
                    "min": [round(float(v), 5) for v in pos.min(axis=0)],
                    "max": [round(float(v), 5) for v in pos.max(axis=0)],
                }
            else:
                bounds = {"min": [0.0, 0.0, 0.0], "max": [0.0, 0.0, 0.0]}

            bone_names = list(h_meta.get("bone_names") or avatar_rig.BONE_NAMES)
            bone_parents = list(h_meta.get("bone_parents") or avatar_rig.BONE_PARENTS)
            summary = {
                "id": aid,
                "name": disp_name,
                "backend": bk,
                "created_at": round(created_at, 3),
                "source_take": src_take,
                "num_bones": len(bone_names),
                "bone_names": bone_names,
                "bone_parents": bone_parents,
                "bounds": bounds,
                "has_ply": has_ply,
                "ply_bytes": ply_bytes_len,
                "num_gaussians": int(pos.shape[0]),
                "tiers": tiers,
                "metrics": met,
            }
            meta_bytes = json.dumps(summary, indent=2, sort_keys=True).encode("utf-8")
            _write_atomic(os.path.join(target_dir, _META_FILE), meta_bytes)
            return copy.deepcopy(summary)

    def read_meta(self, avatar_id):
        """Return `meta.json` dict for `avatar_id`, or None if missing/invalid."""
        path = self._safe_child_file(avatar_id, _META_FILE)
        if path is None or not os.path.isfile(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                obj = json.load(f)
        except (OSError, ValueError):
            return None
        if isinstance(obj, dict) and obj.get("id"):
            return obj
        return None

    def list_avatars(self):
        """Return all saved avatar `meta.json` summaries, newest first.
        Never creates `self.directory` if it does not exist."""
        if not self.directory or not os.path.isdir(self.directory):
            return []
        try:
            names = os.listdir(self.directory)
        except OSError:
            return []
        items = []
        for name in names:
            if safe_avatar_id(name) is None:
                continue
            meta = self.read_meta(name)
            if meta is not None:
                items.append(meta)
        items.sort(key=lambda m: (float(m.get("created_at") or 0.0),
                                  str(m.get("id") or "")), reverse=True)
        return items

    def cpg1_path(self, avatar_id, tier="high"):
        """Return verified absolute path to `avatar_<tier>.cpg1`, or None."""
        fname = _TIER_FILES.get(str(tier).lower())
        if fname is None:
            return None
        path = self._safe_child_file(avatar_id, fname)
        if path is not None and os.path.isfile(path):
            return path
        return None

    def ply_path(self, avatar_id):
        """Return verified absolute path to `avatar_high.ply`, or None."""
        path = self._safe_child_file(avatar_id, _PLY_FILE)
        if path is not None and os.path.isfile(path):
            return path
        return None

    def load(self, avatar_id, tier="high"):
        """Load and decode `avatar_<tier>.cpg1` (raises FileNotFoundError)."""
        path = self.cpg1_path(avatar_id, tier=tier)
        if path is None:
            raise FileNotFoundError("avatar %r (tier=%r) not found"
                                    % (avatar_id, tier))
        with open(path, "rb") as f:
            return decode_cpg1(f.read())

    def delete(self, avatar_id):
        """Delete `avatars/<id>` safely. Returns True if removed."""
        aid = safe_avatar_id(avatar_id)
        if aid is None or not self.directory or not os.path.isdir(self.directory):
            return False
        with self._lock:
            root_real = os.path.realpath(self.directory)
            cand = os.path.join(root_real, aid)
            if os.path.islink(cand):
                try:
                    os.unlink(cand)
                    return True
                except OSError:
                    return False
            cand_real = os.path.realpath(cand)
            try:
                inside = os.path.commonpath([root_real, cand_real]) == root_real
            except ValueError:
                return False
            if not inside or cand_real == root_real or not os.path.isdir(cand_real):
                return False
            shutil.rmtree(cand_real, ignore_errors=False)
            return True
