"""
Deterministic 10-bone COCO-17 kinematic rig and LBS skinning for 3DGS avatars.

Coordinate convention (matches `central/geometry.py` view/world frame and
`central/skeleton_fusion.py`):
  - Right-handed Y-up metres.
  - A subject standing upright facing +Z has:
      +X = subject's anatomical LEFT (COCO 5/7/9/11/13/15, viewer's right)
      +Y = UP (hip midpoint -> shoulder midpoint)
      +Z = FORWARD (cross(X, Y), toward nose/toes)
  - All 3x3 bone rotation matrices `R` have orthonormal columns `[x, y, z]`
    with `det(R) = +1`, stored row-major as 9 floats in `rest_bones` metadata.
  - Bone frames are strictly SO(3)-equivariant (computed purely from joint
    positions and parent/torso frames, with shortest-arc swing and no
    world-axis twist reference outside degenerate zero-length fallbacks), so
    limbs never flip 180 deg across 360-deg turns or walking cycles.

The 10-bone math in `build_bone_frames` and `compute_skinning_matrices` is
mirrored in `web/js/engine/avatar_rig.js` (keep both in sync).
"""

import math

import numpy as np

# COCO-17 joint indices.
J_NOSE = 0
J_L_EYE = 1
J_R_EYE = 2
J_L_EAR = 3
J_R_EAR = 4
J_L_SHOULDER = 5
J_R_SHOULDER = 6
J_L_ELBOW = 7
J_R_ELBOW = 8
J_L_WRIST = 9
J_R_WRIST = 10
J_L_HIP = 11
J_R_HIP = 12
J_L_KNEE = 13
J_R_KNEE = 14
J_L_ANKLE = 15
J_R_ANKLE = 16

BONE_NAMES = (
    "torso",        # 0
    "head",         # 1
    "l_upper_arm",  # 2
    "l_forearm",    # 3
    "r_upper_arm",  # 4
    "r_forearm",    # 5
    "l_thigh",      # 6
    "l_shin",       # 7
    "r_thigh",      # 8
    "r_shin",       # 9
)
BONE_PARENTS = (-1, 0, 0, 2, 0, 4, 0, 6, 0, 8)
NUM_BONES = 10

BONE_TORSO = 0
BONE_HEAD = 1
BONE_L_UPPER_ARM = 2
BONE_L_FOREARM = 3
BONE_R_UPPER_ARM = 4
BONE_R_FOREARM = 5
BONE_L_THIGH = 6
BONE_L_SHIN = 7
BONE_R_THIGH = 8
BONE_R_SHIN = 9

DEFAULT_MIN_CONF = 0.05

# Reference adult segment lengths (metres) used only when joints are missing
# and no `rest_bones` are supplied.
_REF_TORSO_LEN = 0.48
_REF_HEAD_LEN = 0.20
_REF_UPPER_ARM_LEN = 0.28
_REF_FOREARM_LEN = 0.25
_REF_THIGH_LEN = 0.44
_REF_SHIN_LEN = 0.43
_REF_SHOULDER_HALF_W = 0.17
_REF_HIP_HALF_W = 0.095

# Default upright neutral A-pose COCO-17 joints (facing +Z, feet near y=0).
DEFAULT_REST_JOINTS = {
    0: (0.00, 1.62, 0.06, 1.0),
    1: (0.03, 1.65, 0.05, 1.0),
    2: (-0.03, 1.65, 0.05, 1.0),
    3: (0.07, 1.63, 0.00, 1.0),
    4: (-0.07, 1.63, 0.00, 1.0),
    5: (0.17, 1.42, 0.00, 1.0),
    6: (-0.17, 1.42, 0.00, 1.0),
    7: (0.28, 1.16, 0.00, 1.0),
    8: (-0.28, 1.16, 0.00, 1.0),
    9: (0.36, 0.92, 0.02, 1.0),
    10: (-0.36, 0.92, 0.02, 1.0),
    11: (0.095, 0.94, 0.00, 1.0),
    12: (-0.095, 0.94, 0.00, 1.0),
    13: (0.105, 0.50, 0.00, 1.0),
    14: (-0.105, 0.50, 0.00, 1.0),
    15: (0.11, 0.07, 0.00, 1.0),
    16: (-0.11, 0.07, 0.00, 1.0),
}

# Kinematic-tree adjacency and shared-joint blend radii (at _REF_TORSO_LEN).
# Each entry maps (parent, child) -> base blend radius in metres.
_JOINT_BLEND_RADII = {
    (BONE_TORSO, BONE_HEAD): 0.10,
    (BONE_TORSO, BONE_L_UPPER_ARM): 0.11,
    (BONE_TORSO, BONE_R_UPPER_ARM): 0.11,
    (BONE_L_UPPER_ARM, BONE_L_FOREARM): 0.09,
    (BONE_R_UPPER_ARM, BONE_R_FOREARM): 0.09,
    (BONE_TORSO, BONE_L_THIGH): 0.13,
    (BONE_TORSO, BONE_R_THIGH): 0.13,
    (BONE_L_THIGH, BONE_L_SHIN): 0.11,
    (BONE_R_THIGH, BONE_R_SHIN): 0.11,
}

_BONE_NEIGHBORS = tuple(
    tuple(
        sorted(
            ([BONE_PARENTS[b]] if BONE_PARENTS[b] >= 0 else [])
            + [c for c in range(NUM_BONES) if BONE_PARENTS[c] == b]
        )
    )
    for b in range(NUM_BONES)
)


def _v3(x, y, z):
    return np.array((float(x), float(y), float(z)), dtype=np.float64)


def _norm(v):
    return float(math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]))


def _normalize(v, fallback=None, eps=1e-8):
    n = _norm(v)
    if n > eps and math.isfinite(n):
        return v / n
    if fallback is not None:
        return np.array(fallback, dtype=np.float64, copy=True)
    return _v3(0.0, 1.0, 0.0)


def _ortho_unit(vec, axis, fallback=None):
    """Project `vec` orthogonal to unit `axis` and normalize."""
    p = vec - float(np.dot(vec, axis)) * axis
    n = _norm(p)
    if n > 1e-6 and math.isfinite(n):
        return p / n
    if fallback is not None:
        fb = np.asarray(fallback, dtype=np.float64)
        p = fb - float(np.dot(fb, axis)) * axis
        n = _norm(p)
        if n > 1e-6 and math.isfinite(n):
            return p / n
    basis = _v3(1.0, 0.0, 0.0) if abs(float(axis[0])) < 0.9 else _v3(0.0, 0.0, 1.0)
    p = basis - float(np.dot(basis, axis)) * axis
    return p / max(_norm(p), 1e-12)


def _cols_to_rot(x_axis, y_axis, z_axis):
    """Build 3x3 rotation matrix whose columns are x_axis, y_axis, z_axis."""
    return np.column_stack((x_axis, y_axis, z_axis)).astype(np.float64)


def shortest_arc_rotation(u, v, fallback_axis=None):
    """Return 3x3 SO(3) matrix rotating unit vector `u` onto unit vector `v`
    via the minimal-angle Rodrigues rotation (no twist).

    When `u` and `v` are nearly antiparallel (`dot(u, v) < -1 + 1e-6`),
    rotates by pi around `fallback_axis` orthogonalized against `u` so the
    result stays deterministic and SO(3)-equivariant.
    """
    u = _normalize(np.asarray(u, dtype=np.float64))
    v = _normalize(np.asarray(v, dtype=np.float64), fallback=u)
    c = float(np.dot(u, v))
    if c > 1.0 - 1e-8:
        return np.eye(3, dtype=np.float64)
    if c < -1.0 + 1e-6:
        a = _ortho_unit(
            np.asarray(fallback_axis, dtype=np.float64)
            if fallback_axis is not None else _v3(1.0, 0.0, 0.0),
            u,
        )
        return 2.0 * np.outer(a, a) - np.eye(3, dtype=np.float64)
    kx = u[1] * v[2] - u[2] * v[1]
    ky = u[2] * v[0] - u[0] * v[2]
    kz = u[0] * v[1] - u[1] * v[0]
    K = np.array((
        (0.0, -kz, ky),
        (kz, 0.0, -kx),
        (-ky, kx, 0.0),
    ), dtype=np.float64)
    return np.eye(3, dtype=np.float64) + K + (K @ K) * (1.0 / (1.0 + c))


def normalize_joints(joints, min_conf=DEFAULT_MIN_CONF):
    """Normalize COCO-17 joints into `{int_jid: (np.ndarray(3, f64), float_conf)}`.

    Accepts:
      - `{str_or_int: [x, y, z, conf]}` (WS JSON / CPG1 `rest_joints`)
      - `{str_or_int: [x, y, z]}` (assumes conf=1.0)
      - `{str_or_int: ((x, y, z), conf)}` (`SkeletonFuser` output)
      - sequence/ndarray of length <= 17 with rows `[x, y, z]` or `[x, y, z, conf]`
        (None entries skipped)
    Drops entries with non-finite coordinates, jid outside 0..16, or
    `conf < min_conf`.
    """
    out = {}
    if joints is None:
        return out
    if isinstance(joints, dict):
        items = joints.items()
    elif isinstance(joints, (list, tuple, np.ndarray)):
        items = enumerate(joints)
    else:
        return out
    for k, val in items:
        if val is None:
            continue
        try:
            jid = int(k)
        except (TypeError, ValueError):
            continue
        if jid < 0 or jid > 16:
            continue
        try:
            if (isinstance(val, (tuple, list)) and len(val) == 2
                    and isinstance(val[0], (tuple, list, np.ndarray))):
                p = val[0]
                if len(p) < 3:
                    continue
                x, y, z = float(p[0]), float(p[1]), float(p[2])
                conf = float(val[1])
            elif hasattr(val, "__len__") and len(val) >= 3:
                x, y, z = float(val[0]), float(val[1]), float(val[2])
                conf = float(val[3]) if len(val) >= 4 else 1.0
            else:
                continue
        except (TypeError, ValueError, IndexError):
            continue
        if not (math.isfinite(x) and math.isfinite(y)
                and math.isfinite(z) and math.isfinite(conf)):
            continue
        if conf < min_conf:
            continue
        out[jid] = (_v3(x, y, z), conf)
    return out


def joints_to_json_dict(joints, min_conf=0.0, decimals=5):
    """Serialize COCO-17 joints to `{str(jid): [x, y, z, conf]}`."""
    norm = normalize_joints(joints, min_conf=min_conf)
    out = {}
    for jid in sorted(norm):
        p, c = norm[jid]
        out[str(jid)] = [
            round(float(p[0]), decimals),
            round(float(p[1]), decimals),
            round(float(p[2]), decimals),
            round(float(c), 4),
        ]
    return out


def _parse_rest_bones(rest_bones):
    """Convert serialized `rest_bones` list into `[(origin, end, R), ...]`."""
    if not rest_bones or len(rest_bones) != NUM_BONES:
        return None
    parsed = []
    for b in rest_bones:
        o = np.asarray(b["origin"], dtype=np.float64).reshape(3)
        e = np.asarray(b["end"], dtype=np.float64).reshape(3)
        R = np.asarray(b["R"], dtype=np.float64).reshape(3, 3)
        parsed.append((o, e, R))
    return parsed


def _solve_two_bone_mid(start, end, l1, l2, pole, fallback_pole):
    """Deterministic SO(3)-equivariant 2-bone IK midpoint for missing
    elbow/knee when both proximal and distal joints are observed.

    Reduces smoothly to `start + (l1 / (l1 + l2)) * (end - start)` when the
    limb is fully extended (`d >= l1 + l2`) or folded past `|l1 - l2|`.
    """
    diff = end - start
    d = _norm(diff)
    total = max(l1 + l2, 1e-4)
    ratio = l1 / total
    if d < 1e-4 or d >= total - 1e-6 or d <= abs(l1 - l2) + 1e-4:
        return start + ratio * diff
    u = diff / d
    a = (l1 * l1 - l2 * l2 + d * d) / (2.0 * d)
    h2 = l1 * l1 - a * a
    if h2 <= 0.0:
        return start + ratio * diff
    h = math.sqrt(h2)
    bend_dir = _ortho_unit(pole, u, fallback=fallback_pole)
    return start + a * u + h * bend_dir


def _make_bone_dict(idx, origin, end, R):
    return {
        "name": BONE_NAMES[idx],
        "parent": int(BONE_PARENTS[idx]),
        "origin": [float(origin[0]), float(origin[1]), float(origin[2])],
        "end": [float(end[0]), float(end[1]), float(end[2])],
        "R": [float(v) for v in R.reshape(9)],
    }


def _swing_limb_frame(origin, end, R_ref):
    """Swing `R_ref` (whose column 1 is the reference bone direction) onto
    `normalize(end - origin)` with minimal-angle rotation."""
    diff = end - origin
    n = _norm(diff)
    if n < 1e-4:
        return R_ref.copy()
    d = diff / n
    y_ref = R_ref[:, 1]
    x_ref = R_ref[:, 0]
    Q = shortest_arc_rotation(y_ref, d, fallback_axis=x_ref)
    R = Q @ R_ref
    # Re-orthonormalize tightly against floating-point drift.
    y_b = d
    x_b = _ortho_unit(R[:, 0], y_b, fallback=x_ref)
    z_b = _normalize(np.cross(x_b, y_b))
    return _cols_to_rot(x_b, y_b, z_b)


def build_bone_frames(joints, rest_bones=None, min_conf=DEFAULT_MIN_CONF):
    """Compute the 10 deterministic orthonormal bone frames from COCO-17
    Y-up metre joints.

    Returns a list of 10 dicts:
        `{"name": str, "parent": int, "origin": [x,y,z], "end": [x,y,z],
          "R": [9 row-major floats]}`
    where columns of `R` are `(x_axis, y_axis, z_axis)` with `det(R) = +1` and
    `y_axis` points from `origin` toward `end`.

    Gracefully handles missing elbows/knees/ankles/face joints (including
    MoveNet's `minimal` 7-joint set: 0, 5, 6, 9, 10, 11, 12). When
    `rest_bones` is provided, missing limbs inherit their rest pose relative
    to the live torso frame and 2-bone IK uses rest segment lengths.
    """
    rest = _parse_rest_bones(rest_bones)
    jmap = normalize_joints(joints, min_conf=min_conf)

    def _get(jid):
        item = jmap.get(jid)
        return item[0] if item is not None else None

    has_anchor = any(j in jmap for j in (J_L_SHOULDER, J_R_SHOULDER,
                                         J_L_HIP, J_R_HIP))
    if not has_anchor:
        if rest is not None:
            return [_make_bone_dict(i, o, e, R) for i, (o, e, R) in enumerate(rest)]
        return build_bone_frames(DEFAULT_REST_JOINTS, rest_bones=None,
                                 min_conf=0.0)

    def _rest_len(b_idx, default_val):
        if rest is None:
            return default_val
        ln = _norm(rest[b_idx][1] - rest[b_idx][0])
        return ln if ln > 0.02 else default_val

    def _rest_vec_in_live_torso(vec_world, R_torso):
        R_rt = rest[BONE_TORSO][2]
        return R_torso @ (R_rt.T @ vec_world)

    torso_len_ref = _rest_len(BONE_TORSO, _REF_TORSO_LEN)
    sh_hw_ref = (
        0.5 * _norm(rest[BONE_L_UPPER_ARM][0] - rest[BONE_R_UPPER_ARM][0])
        if rest is not None else _REF_SHOULDER_HALF_W
    )
    if sh_hw_ref < 0.04:
        sh_hw_ref = _REF_SHOULDER_HALF_W
    hip_hw_ref = (
        0.5 * _norm(rest[BONE_L_THIGH][0] - rest[BONE_R_THIGH][0])
        if rest is not None else _REF_HIP_HALF_W
    )
    if hip_hw_ref < 0.03:
        hip_hw_ref = _REF_HIP_HALF_W

    j_ls = _get(J_L_SHOULDER)
    j_rs = _get(J_R_SHOULDER)
    j_lh = _get(J_L_HIP)
    j_rh = _get(J_R_HIP)

    rest_x = rest[BONE_TORSO][2][:, 0] if rest is not None else _v3(1.0, 0.0, 0.0)
    rest_y = rest[BONE_TORSO][2][:, 1] if rest is not None else _v3(0.0, 1.0, 0.0)

    if j_ls is not None and j_rs is not None:
        sh_mid = 0.5 * (j_ls + j_rs)
    elif j_ls is not None:
        xh = (_normalize(j_lh - j_rh, rest_x)
              if (j_lh is not None and j_rh is not None) else rest_x)
        sh_mid = j_ls - sh_hw_ref * xh
    elif j_rs is not None:
        xh = (_normalize(j_lh - j_rh, rest_x)
              if (j_lh is not None and j_rh is not None) else rest_x)
        sh_mid = j_rs + sh_hw_ref * xh
    else:
        sh_mid = None

    if j_lh is not None and j_rh is not None:
        hip_mid = 0.5 * (j_lh + j_rh)
    elif j_lh is not None:
        xh = (_normalize(j_ls - j_rs, rest_x)
              if (j_ls is not None and j_rs is not None) else rest_x)
        hip_mid = j_lh - hip_hw_ref * xh
    elif j_rh is not None:
        xh = (_normalize(j_ls - j_rs, rest_x)
              if (j_ls is not None and j_rs is not None) else rest_x)
        hip_mid = j_rh + hip_hw_ref * xh
    else:
        hip_mid = sh_mid - torso_len_ref * rest_y

    if sh_mid is None:
        sh_mid = hip_mid + torso_len_ref * rest_y

    # 0. Torso frame: y = up (hip_mid -> sh_mid), x = anatomical left (L - R),
    #    z = forward (x cross y). Upright facing +Z => R_torso == I_3.
    y_t = _normalize(sh_mid - hip_mid, fallback=rest_y, eps=1e-4)
    left_raw = _v3(0.0, 0.0, 0.0)
    if j_ls is not None and j_rs is not None:
        left_raw = left_raw + (j_ls - j_rs)
    if j_lh is not None and j_rh is not None:
        left_raw = left_raw + (j_lh - j_rh)
    if _norm(left_raw) < 1e-4:
        if j_ls is not None and j_rs is not None and _norm(j_ls - j_rs) >= 1e-4:
            left_raw = j_ls - j_rs
        elif j_lh is not None and j_rh is not None and _norm(j_lh - j_rh) >= 1e-4:
            left_raw = j_lh - j_rh
        else:
            left_raw = rest_x
    x_t = _ortho_unit(left_raw, y_t, fallback=rest_x)
    z_t = _normalize(np.cross(x_t, y_t))
    R_torso = _cols_to_rot(x_t, y_t, z_t)

    # Downward-pointing torso-referenced frame for proximal limbs (det = +1):
    #   col0 = +x_t (left), col1 = -y_t (down), col2 = -z_t (back).
    R_down = _cols_to_rot(x_t, -y_t, -z_t)

    # 1. Head frame: origin = sh_mid, end = ear_mid | eye_mid | skull center.
    # When ears/eyes are absent and ONLY the nose (joint 0) is observed (7-joint
    # MoveNet), the nose sits ~8-15 cm forward of the neck axis: treating
    # (nose - sh_mid) as the vertical head axis tilts the skull ~45 deg forward
    # and turns horizontal head yaw into grotesque sideways ear-to-shoulder roll!
    # Instead, derive an upright yaw-aligned head frame from the nose's horizontal
    # offset (clamped within +/-65 deg of torso forward so back-facing depth
    # glitches never snap the head backward) and center `head_end` inside the
    # cranium directly above `sh_mid`.
    j_nose = _get(J_NOSE)
    j_le = _get(J_L_EYE)
    j_re = _get(J_R_EYE)
    j_la = _get(J_L_EAR)
    j_ra = _get(J_R_EAR)
    nose_only = (
        j_nose is not None
        and j_la is None and j_ra is None
        and j_le is None and j_re is None
    )
    if nose_only:
        nd = j_nose - sh_mid
        y_proj = float(np.dot(nd, y_t))
        h_len_ref = _rest_len(BONE_HEAD, _REF_HEAD_LEN)
        head_h = max(0.12, min(0.32, y_proj if y_proj >= 0.08 else h_len_ref))
        fwd_raw = nd - y_proj * y_t
        fwd_x = float(np.dot(fwd_raw, x_t))
        fwd_z = float(np.dot(fwd_raw, z_t))
        fwd_n = math.hypot(fwd_x, fwd_z)
        if fwd_n > 0.03 and fwd_z > -0.02:
            yaw_h = math.atan2(fwd_x, max(fwd_z, 0.03))
            max_yaw = math.radians(65.0)
            yaw_h = max(-max_yaw, min(max_yaw, yaw_h))
            cy_h, sy_h = math.cos(yaw_h), math.sin(yaw_h)
            z_h = _normalize(cy_h * z_t + sy_h * x_t, fallback=z_t)
            x_h = _normalize(np.cross(y_t, z_h), fallback=x_t)
            y_h = y_t.copy()
            R_head = _cols_to_rot(x_h, y_h, z_h)
        else:
            y_h = y_t.copy()
            R_head = R_torso.copy()
        head_end = sh_mid + head_h * y_h
    else:
        if j_la is not None and j_ra is not None:
            head_end = 0.5 * (j_la + j_ra)
        elif j_le is not None and j_re is not None:
            head_end = 0.5 * (j_le + j_re)
        else:
            face_pts = [p for p in (j_nose, j_le, j_re, j_la, j_ra) if p is not None]
            if face_pts:
                head_end = sum(face_pts) / float(len(face_pts))
            elif rest is not None:
                head_end = sh_mid + _rest_vec_in_live_torso(
                    rest[BONE_HEAD][1] - rest[BONE_HEAD][0], R_torso)
            else:
                head_end = sh_mid + _REF_HEAD_LEN * y_t

        head_diff = head_end - sh_mid
        if _norm(head_diff) >= 0.02:
            y_h = head_diff / _norm(head_diff)
        else:
            y_h = y_t.copy()
            head_end = sh_mid + _rest_len(BONE_HEAD, _REF_HEAD_LEN) * y_t
        R_h_swing = shortest_arc_rotation(y_t, y_h, fallback_axis=x_t) @ R_torso
        h_left = None
        if j_la is not None and j_ra is not None and _norm(j_la - j_ra) > 0.04:
            h_left = j_la - j_ra
        elif j_le is not None and j_re is not None and _norm(j_le - j_re) > 0.02:
            h_left = j_le - j_re
        if h_left is not None:
            hl_p = h_left - float(np.dot(h_left, y_h)) * y_h
            if _norm(hl_p) > 1e-4 and float(np.dot(hl_p, R_h_swing[:, 0])) > 0.0:
                x_h = hl_p / _norm(hl_p)
                z_h = _normalize(np.cross(x_h, y_h))
                R_head = _cols_to_rot(x_h, y_h, z_h)
            else:
                x_h = _ortho_unit(R_h_swing[:, 0], y_h, fallback=x_t)
                z_h = _normalize(np.cross(x_h, y_h))
                R_head = _cols_to_rot(x_h, y_h, z_h)
        else:
            x_h = _ortho_unit(R_h_swing[:, 0], y_h, fallback=x_t)
            z_h = _normalize(np.cross(x_h, y_h))
            R_head = _cols_to_rot(x_h, y_h, z_h)

    # Helper for 2-segment limbs (arms and legs).
    def _build_limb(b_upper, b_lower, j_root, j_mid, j_end,
                    side_sign, is_arm):
        if is_arm:
            l1 = _rest_len(b_upper, _REF_UPPER_ARM_LEN)
            l2 = _rest_len(b_lower, _REF_FOREARM_LEN)
            if j_root is None:
                if rest is not None:
                    j_root = hip_mid + _rest_vec_in_live_torso(
                        rest[b_upper][0] - rest[BONE_TORSO][0], R_torso)
                else:
                    j_root = sh_mid + (side_sign * sh_hw_ref) * x_t
            pole = (side_sign * 0.35) * x_t - z_t
            fb_pole = side_sign * x_t
            def_u = _normalize(-y_t + (side_sign * 0.25) * x_t)
            def_l = _normalize(-y_t + (side_sign * 0.20) * x_t)
        else:
            l1 = _rest_len(b_upper, _REF_THIGH_LEN)
            l2 = _rest_len(b_lower, _REF_SHIN_LEN)
            if j_root is None:
                if rest is not None:
                    j_root = hip_mid + _rest_vec_in_live_torso(
                        rest[b_upper][0] - rest[BONE_TORSO][0], R_torso)
                else:
                    j_root = hip_mid + (side_sign * hip_hw_ref) * x_t
            pole = z_t
            fb_pole = side_sign * x_t
            def_u = -y_t
            def_l = -y_t

        if j_mid is not None and j_end is not None:
            p_mid, p_end = j_mid, j_end
        elif j_mid is None and j_end is not None:
            p_mid = _solve_two_bone_mid(j_root, j_end, l1, l2, pole, fb_pole)
            p_end = j_end
        elif j_mid is not None and j_end is None:
            p_mid = j_mid
            d_u = _normalize(p_mid - j_root, fallback=def_u, eps=1e-4)
            p_end = p_mid + l2 * d_u
        else:
            if rest is not None:
                p_mid = j_root + _rest_vec_in_live_torso(
                    rest[b_upper][1] - rest[b_upper][0], R_torso)
                p_end = p_mid + _rest_vec_in_live_torso(
                    rest[b_lower][1] - rest[b_lower][0], R_torso)
            else:
                p_mid = j_root + l1 * def_u
                p_end = p_mid + l2 * def_l

        R_upper = _swing_limb_frame(j_root, p_mid, R_down)
        R_lower = _swing_limb_frame(p_mid, p_end, R_upper)
        return (j_root, p_mid, R_upper), (p_mid, p_end, R_lower)

    lu, lf = _build_limb(
        BONE_L_UPPER_ARM, BONE_L_FOREARM,
        j_ls, _get(J_L_ELBOW), _get(J_L_WRIST), +1.0, True)
    ru, rf = _build_limb(
        BONE_R_UPPER_ARM, BONE_R_FOREARM,
        j_rs, _get(J_R_ELBOW), _get(J_R_WRIST), -1.0, True)
    lt, lsh = _build_limb(
        BONE_L_THIGH, BONE_L_SHIN,
        j_lh, _get(J_L_KNEE), _get(J_L_ANKLE), +1.0, False)
    rt, rsh = _build_limb(
        BONE_R_THIGH, BONE_R_SHIN,
        j_rh, _get(J_R_KNEE), _get(J_R_ANKLE), -1.0, False)

    raw = (
        (hip_mid, sh_mid, R_torso),
        (sh_mid, head_end, R_head),
        lu, lf, ru, rf, lt, lsh, rt, rsh,
    )
    return [_make_bone_dict(i, o, e, R) for i, (o, e, R) in enumerate(raw)]


def compute_skinning_matrices(rest_bones, live_joints,
                              min_conf=DEFAULT_MIN_CONF):
    """Compute `(B, 4, 4)` float32 row-major LBS skinning matrices
    `M_b = T_live_b @ inv(T_rest_b)`.

    Returns identity matrices when `live_joints` is None/empty or lacks any
    torso anchor joint.
    """
    n_bones = len(rest_bones) if rest_bones else NUM_BONES
    mats = np.broadcast_to(
        np.eye(4, dtype=np.float32), (n_bones, 4, 4)).copy()
    if not rest_bones or live_joints is None:
        return mats
    live_bones = build_bone_frames(
        live_joints, rest_bones=rest_bones, min_conf=min_conf)
    for i in range(min(n_bones, len(live_bones))):
        rb = rest_bones[i]
        lb = live_bones[i]
        R_r = np.asarray(rb["R"], dtype=np.float64).reshape(3, 3)
        o_r = np.asarray(rb["origin"], dtype=np.float64).reshape(3)
        R_l = np.asarray(lb["R"], dtype=np.float64).reshape(3, 3)
        o_l = np.asarray(lb["origin"], dtype=np.float64).reshape(3)
        R_m = R_l @ R_r.T
        t_m = o_l - R_m @ o_r
        mats[i, :3, :3] = R_m.astype(np.float32)
        mats[i, :3, 3] = t_m.astype(np.float32)
    return mats


def canonicalize_rest_pose(joints, min_conf=DEFAULT_MIN_CONF, floor_y=None):
    """Yaw-align a COCO-17 skeleton to face +Z, centered horizontally at
    `hip_mid = (0, *, 0)`, with feet grounded at `y = 0`.

    Returns `(canon_joints_dict, T_world_to_canon_4x4)`.
    """
    jmap = normalize_joints(joints, min_conf=min_conf)
    if not jmap:
        jmap = normalize_joints(DEFAULT_REST_JOINTS, min_conf=0.0)
    bones = build_bone_frames(jmap, min_conf=0.0)
    torso = bones[BONE_TORSO]
    origin = np.asarray(torso["origin"], dtype=np.float64)
    R_t = np.asarray(torso["R"], dtype=np.float64).reshape(3, 3)
    fwd = R_t[:, 2]
    fwd_xz = math.hypot(float(fwd[0]), float(fwd[2]))
    if fwd_xz > 1e-4:
        yaw = math.atan2(float(fwd[0]), float(fwd[2]))
    else:
        yaw = 0.0
    # Rotate around Y by -yaw so (sin yaw, 0, cos yaw) -> (0, 0, 1).
    cy = math.cos(-yaw)
    sy = math.sin(-yaw)
    R_yaw = np.array((
        (cy, 0.0, sy),
        (0.0, 1.0, 0.0),
        (-sy, 0.0, cy),
    ), dtype=np.float64)

    if floor_y is not None and math.isfinite(float(floor_y)):
        y_shift = float(floor_y)
    else:
        ankles = [jmap[j][0][1] for j in (J_L_ANKLE, J_R_ANKLE) if j in jmap]
        if ankles:
            # Typical ankle joint sits ~0.075 m above the sole of the foot.
            y_shift = min(ankles) - 0.075
        else:
            y_shift = float(origin[1]) - 0.94

    pivot = _v3(origin[0], y_shift, origin[2])
    t_w2c = -(R_yaw @ pivot)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_yaw
    T[:3, 3] = t_w2c

    canon = {}
    for jid, (p, conf) in jmap.items():
        pc = R_yaw @ p + t_w2c
        canon[str(jid)] = [
            round(float(pc[0]), 5),
            round(float(pc[1]), 5),
            round(float(pc[2]), 5),
            round(float(conf), 4),
        ]
    return canon, T


def _tapered_capsule_sdf(pts, a, b, r_a, r_b):
    """Approximate signed distance (metres) from `(N, 3)` float32 points to a
    tapered capsule from `a` (radius `r_a`) to `b` (radius `r_b`)."""
    ax, ay, az = float(a[0]), float(a[1]), float(a[2])
    abx = float(b[0]) - ax
    aby = float(b[1]) - ay
    abz = float(b[2]) - az
    ab2 = abx * abx + aby * aby + abz * abz
    px = pts[:, 0] - np.float32(ax)
    py = pts[:, 1] - np.float32(ay)
    pz = pts[:, 2] - np.float32(az)
    if ab2 < 1e-10:
        return np.sqrt(px * px + py * py + pz * pz) - np.float32(0.5 * (r_a + r_b))
    inv_ab2 = np.float32(1.0 / ab2)
    t = (px * np.float32(abx) + py * np.float32(aby) + pz * np.float32(abz)) * inv_ab2
    np.clip(t, np.float32(0.0), np.float32(1.0), out=t)
    dx = px - t * np.float32(abx)
    dy = py - t * np.float32(aby)
    dz = pz - t * np.float32(abz)
    dist = np.sqrt(dx * dx + dy * dy + dz * dz)
    rad = np.float32(r_a) + t * np.float32(r_b - r_a)
    return dist - rad


def compute_bone_sdfs(points, bones):
    """Compute `(N, 10)` float32 approximate signed surface distances (metres)
    from `points` `(N, 3)` to the 10 anatomical bone primitives.

    Scales radii proportionally to torso length so short/tall subjects and
    synthetic figures partition cleanly without hardcoded height assumptions.
    """
    pts = np.ascontiguousarray(points, dtype=np.float32).reshape(-1, 3)
    n = pts.shape[0]
    sdfs = np.empty((n, NUM_BONES), dtype=np.float32)
    if n == 0:
        return sdfs

    parsed = _parse_rest_bones(bones)
    if parsed is None:
        raise ValueError("bones must be a 10-element bone frame list")

    t_o, t_e, R_t = parsed[BONE_TORSO]
    torso_len = max(_norm(t_e - t_o), 0.15)
    s = max(0.45, min(1.8, torso_len / _REF_TORSO_LEN))

    hw_sh = 0.5 * _norm(parsed[BONE_L_UPPER_ARM][0] - parsed[BONE_R_UPPER_ARM][0])
    hw_hip = 0.5 * _norm(parsed[BONE_L_THIGH][0] - parsed[BONE_R_THIGH][0])

    # 0. Torso: tapered elliptical capsule in torso-local frame.
    # Keep lateral half-width slightly inside the shoulder joints so inner
    # upper arms stay cleanly separated from the ribcage.
    q = (pts - t_o.astype(np.float32)[None, :]) @ R_t.astype(np.float32)
    y_lo = np.float32(-0.045 * s)
    y_hi = np.float32(torso_len + 0.025 * s)
    qy_c = np.clip(q[:, 1], y_lo, y_hi)
    u = np.clip(qy_c * np.float32(1.0 / torso_len), np.float32(0.0), np.float32(1.0))
    hip_rx = np.float32(max(0.115 * s, min(0.165 * s, hw_hip + 0.040 * s)))
    sh_rx = np.float32(max(0.125 * s, min(0.195 * s, hw_sh * 0.88)))
    rx = hip_rx + u * (sh_rx - hip_rx)
    rz = (np.float32(0.095) + np.float32(0.015) * u) * np.float32(s)
    # Slightly narrower at waist (u ~ 0.35) for natural arm clearance.
    wu = (u - np.float32(0.35)) * np.float32(1.0 / 0.22)
    rx = rx * (np.float32(1.0) - np.float32(0.08) * np.exp(-(wu * wu)))
    nx = q[:, 0] / rx
    nz = q[:, 2] / rz
    rho = np.sqrt(nx * nx + nz * nz)
    r_xy = np.sqrt(q[:, 0] * q[:, 0] + q[:, 2] * q[:, 2])
    r_eff = np.where(rho > np.float32(1e-6),
                     r_xy / np.maximum(rho, np.float32(1e-6)),
                     np.minimum(rx, rz))
    d_rad = (rho - np.float32(1.0)) * r_eff
    d_ax = np.abs(q[:, 1] - qy_c)
    sdfs[:, BONE_TORSO] = np.where(
        (d_rad < np.float32(0.0)) & (d_ax == np.float32(0.0)),
        d_rad,
        np.hypot(np.maximum(d_rad, np.float32(0.0)), d_ax),
    )

    # 1. Head + neck: neck capsule + cranium capsule extending to crown.
    h_o, h_e, R_h = parsed[BONE_HEAD]
    y_h = R_h[:, 1]
    h_len = max(_norm(h_e - h_o), 0.12 * s)
    neck_a = h_o + 0.04 * s * y_h
    neck_b = h_o + min(h_len, 0.14 * s) * y_h
    skull_a = h_e - 0.02 * s * y_h
    skull_b = h_e + 0.10 * s * y_h
    d_neck = _tapered_capsule_sdf(pts, neck_a, neck_b, 0.055 * s, 0.060 * s)
    d_skull = _tapered_capsule_sdf(pts, skull_a, skull_b, 0.095 * s, 0.098 * s)
    sdfs[:, BONE_HEAD] = np.minimum(d_neck, d_skull)

    # 2, 4. Upper arms.
    for b_idx in (BONE_L_UPPER_ARM, BONE_R_UPPER_ARM):
        o, e, _R = parsed[b_idx]
        sdfs[:, b_idx] = _tapered_capsule_sdf(pts, o, e, 0.056 * s, 0.045 * s)

    # 3, 5. Forearms + hands (extend past wrist along forearm axis).
    for b_idx in (BONE_L_FOREARM, BONE_R_FOREARM):
        o, e, R_b = parsed[b_idx]
        y_b = R_b[:, 1]
        d_fa = _tapered_capsule_sdf(pts, o, e, 0.044 * s, 0.036 * s)
        d_hand = _tapered_capsule_sdf(
            pts, e, e + 0.15 * s * y_b, 0.040 * s, 0.035 * s)
        sdfs[:, b_idx] = np.minimum(d_fa, d_hand)

    # 6, 8. Thighs.
    thigh_r0 = min(0.080 * s, max(0.055 * s, hw_hip * 0.92))
    thigh_r1 = 0.058 * s
    for b_idx in (BONE_L_THIGH, BONE_R_THIGH):
        o, e, _R = parsed[b_idx]
        sdfs[:, b_idx] = _tapered_capsule_sdf(pts, o, e, thigh_r0, thigh_r1)

    # 7, 9. Shins + feet (note -R_b[:, 2] is anatomical forward since R_down
    # has col2 = -z_torso).
    for b_idx in (BONE_L_SHIN, BONE_R_SHIN):
        o, e, R_b = parsed[b_idx]
        y_b = R_b[:, 1]
        fwd_b = -R_b[:, 2]
        d_shin = _tapered_capsule_sdf(
            pts, o, e + 0.04 * s * y_b, 0.056 * s, 0.044 * s)
        foot_a = e + 0.03 * s * y_b - 0.03 * s * fwd_b
        foot_b = e + 0.04 * s * y_b + 0.16 * s * fwd_b
        d_foot = _tapered_capsule_sdf(pts, foot_a, foot_b, 0.048 * s, 0.045 * s)
        sdfs[:, b_idx] = np.minimum(d_shin, d_foot)

    return sdfs.astype(np.float32)


def _smoothstep_arr(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def compute_lbs_weights(points, bones, sigma_m=0.028, return_sdfs=False):
    """Compute top-4 LBS skinning weights `(idx, weights)` for `(N, 3)` points.

    Uses anatomical capsule SDFs with **kinematic-tree-localized** blending:
    a point only blends between its winning bone `b*` and `b*`'s direct
    parent/children, and only within a smooth radius of their shared joint.
    This guarantees:
      - inner arms never stick to the torso away from the shoulder,
      - inner thighs never glue together across the gap,
      - forearms/hands never glue to hips/thighs when passing nearby,
      - shoulders, elbows, hips, knees, and neck blend smoothly and
        continuously across the joint boundary.

    Returns:
        idx: `(N, 4)` uint8 bone indices (sorted descending by weight; `idx[:, 0]`
             is always the dominant bone).
        weights: `(N, 4)` float32 weights summing to 1.0 per row.
        (plus `sdfs` `(N, 10)` float32 if `return_sdfs=True`).
    """
    pts = np.ascontiguousarray(points, dtype=np.float32).reshape(-1, 3)
    n = pts.shape[0]
    if n == 0:
        empty_i = np.zeros((0, 4), dtype=np.uint8)
        empty_w = np.zeros((0, 4), dtype=np.float32)
        if return_sdfs:
            return empty_i, empty_w, np.zeros((0, NUM_BONES), dtype=np.float32)
        return empty_i, empty_w

    sdfs = compute_bone_sdfs(pts, bones)
    parsed = _parse_rest_bones(bones)
    torso_len = max(_norm(parsed[BONE_TORSO][1] - parsed[BONE_TORSO][0]), 0.15)
    s = max(0.45, min(1.8, torso_len / _REF_TORSO_LEN))
    sigma_base = max(1e-4, float(sigma_m) * s)

    winner = np.argmin(sdfs, axis=1)
    ar_n = np.arange(n)
    min_sdf = sdfs[ar_n, winner]

    raw_w = np.zeros((n, NUM_BONES), dtype=np.float32)
    raw_w[ar_n, winner] = np.float32(1.0)
    is_blended = np.zeros(n, dtype=bool)

    # Blend each winning bone only with its direct parent/children near the
    # shared joint. Scaling sigma by the joint gate keeps the blend symmetric
    # (0.5/0.5) on the `sdf[b] == sdf[c]` boundary inside the joint sphere and
    # strictly zero outside it.
    for b in range(NUM_BONES):
        b_idx_arr = np.flatnonzero(winner == b)
        if b_idx_arr.size == 0:
            continue
        p_sub = pts[b_idx_arr]
        d_win = min_sdf[b_idx_arr]
        for c in _BONE_NEIGHBORS[b]:
            if BONE_PARENTS[c] == b:
                key = (b, c)
                joint_pos = parsed[c][0]
            else:
                key = (c, b)
                joint_pos = parsed[b][0]
            j_rad = _JOINT_BLEND_RADII[key] * s
            r_hi = 1.4 * j_rad
            dx = p_sub[:, 0] - np.float32(joint_pos[0])
            dy = p_sub[:, 1] - np.float32(joint_pos[1])
            dz = p_sub[:, 2] - np.float32(joint_pos[2])
            d2 = dx * dx + dy * dy + dz * dz
            near = d2 < np.float32(r_hi * r_hi)
            if not np.any(near):
                continue
            d_joint = np.sqrt(d2[near])
            gate = np.float32(1.0) - _smoothstep_arr(
                np.float32(0.35 * j_rad), np.float32(r_hi), d_joint)
            act = gate > np.float32(1e-3)
            if not np.any(act):
                continue
            near_idx = np.flatnonzero(near)[act]
            sub_idx = b_idx_arr[near_idx]
            delta = np.maximum(np.float32(0.0), sdfs[sub_idx, c] - d_win[near_idx])
            sig_eff = np.maximum(np.float32(1e-5), np.float32(sigma_base) * gate[act])
            w_c = np.exp(-delta / sig_eff)
            nz_m = w_c > np.float32(1e-7)
            if np.any(nz_m):
                si = sub_idx[nz_m]
                raw_w[si, c] = w_c[nz_m]
                is_blended[si] = True

    # Fast path: ~85% of points are rigidly bound to a single bone; only sort
    # the blended subset near joints.
    top_idx = np.zeros((n, 4), dtype=np.uint8)
    top_w = np.zeros((n, 4), dtype=np.float32)
    top_idx[:, 0] = winner.astype(np.uint8)
    top_w[:, 0] = np.float32(1.0)
    if np.any(is_blended):
        bi = np.flatnonzero(is_blended)
        rw = raw_w[bi]
        order = np.argsort(-rw, axis=1)[:, :4]
        rows = np.arange(bi.size)[:, None]
        tw = rw[rows, order]
        wsum = tw.sum(axis=1, keepdims=True)
        tw = np.where(wsum > np.float32(1e-12),
                      tw / np.maximum(wsum, np.float32(1e-12)), np.float32(0.0))
        top_idx[bi] = np.where(tw > np.float32(0.0), order, 0).astype(np.uint8)
        top_w[bi] = tw
    if return_sdfs:
        return top_idx, top_w, sdfs
    return top_idx, top_w


def quantize_lbs_weights_u8(weights):
    """Quantize `(N, 4)` non-negative LBS weights to `uint8` summing to
    EXACTLY 255 on every row (largest-remainder method)."""
    w = np.asarray(weights, dtype=np.float64).reshape(-1, 4)
    n = w.shape[0]
    if n == 0:
        return np.zeros((0, 4), dtype=np.uint8)
    w = np.maximum(w, 0.0)
    s = w.sum(axis=1, keepdims=True)
    bad = s[:, 0] <= 1e-12
    wn = np.divide(w, np.maximum(s, 1e-12))
    if np.any(bad):
        wn[bad] = (1.0, 0.0, 0.0, 0.0)
    scaled = wn * 255.0
    floored = np.floor(scaled).astype(np.int32)
    rem = 255 - floored.sum(axis=1)
    frac = scaled - floored
    order = np.argsort(-frac, axis=1)
    rows = np.arange(n)
    for k in range(4):
        need = rem > k
        if not np.any(need):
            break
        floored[rows[need], order[need, k]] += 1
    return np.clip(floored, 0, 255).astype(np.uint8)


def _blend_skin_mats(skin_mats, bone_idx, bone_weights):
    """Compute blended `(N, 3, 3)` linear part `A` and `(N, 3)` translation `t`."""
    mats = np.asarray(skin_mats, dtype=np.float64)
    idx = np.asarray(bone_idx, dtype=np.int64)
    w = np.asarray(bone_weights, dtype=np.float64)
    wsum = w.sum(axis=1, keepdims=True)
    wn = np.where(wsum > 1e-12, w / np.maximum(wsum, 1e-12), 0.0)
    bad = wsum[:, 0] <= 1e-12
    if np.any(bad):
        wn[bad, 0] = 1.0
    # Gather (N, 4, 4, 4) -> weighted sum over k=0..3.
    M = (
        wn[:, 0, None, None] * mats[idx[:, 0]]
        + wn[:, 1, None, None] * mats[idx[:, 1]]
        + wn[:, 2, None, None] * mats[idx[:, 2]]
        + wn[:, 3, None, None] * mats[idx[:, 3]]
    )
    return M[:, :3, :3], M[:, :3, 3]


def inverse_skin_points(points_world, normals_world, rest_bones, live_joints,
                        iters=2, max_residual_m=0.04, max_sdf_m=0.25,
                        ambiguity_margin_m=0.0, min_conf=DEFAULT_MIN_CONF):
    """Map observed world-frame points (and optional normals) into canonical
    rest-pose space by inverting 4-bone LBS with fixed-point refinement.

    Args:
        points_world: `(N, 3)` float array in Y-up world metres.
        normals_world: optional `(N, 3)` float array of world-frame normals.
        rest_bones: 10-element canonical bone list from `build_bone_frames`.
        live_joints: COCO-17 joints for this frame.
        iters: number of canonical-space fixed-point weight refinements (1-2).
        max_residual_m: discard points whose forward-LBS reprojection error
            exceeds this threshold (catches mis-assigned limb/torso points).
        max_sdf_m: discard points farther than this from all bone capsules
            (rejects background, floor, and far ToF flying pixels).
        ambiguity_margin_m: if > 0, discard points where two non-adjacent
            bones are within this SDF margin in live space.

    Returns:
        `(points_canon, normals_canon, valid_mask)` with shapes `(N, 3)` f32,
        `(N, 3)` f32 (or `None`), and `(N,)` bool.
    """
    pw = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
    n = pw.shape[0]
    has_n = normals_world is not None
    if n == 0:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32) if has_n else None,
            np.zeros(0, dtype=bool),
        )

    live_bones = build_bone_frames(
        live_joints, rest_bones=rest_bones, min_conf=min_conf)
    skin_mats = compute_skinning_matrices(
        rest_bones, live_joints, min_conf=min_conf).astype(np.float64)

    finite = np.all(np.isfinite(pw), axis=1)
    pw_safe = np.where(finite[:, None], pw, 0.0)

    idx, w, live_sdfs = compute_lbs_weights(
        pw_safe, live_bones, return_sdfs=True)
    min_live_sdf = live_sdfs.min(axis=1)
    valid = finite & (min_live_sdf <= float(max_sdf_m))

    if ambiguity_margin_m > 0.0:
        # Check if the 2nd-closest bone is non-adjacent and nearly tied.
        part = np.argsort(live_sdfs, axis=1)
        b0 = part[:, 0]
        b1 = part[:, 1]
        gap = live_sdfs[np.arange(n), b1] - live_sdfs[np.arange(n), b0]
        adj = np.zeros(n, dtype=bool)
        for b in range(NUM_BONES):
            mb = b0 == b
            if np.any(mb):
                adj[mb] = np.isin(b1[mb], _BONE_NEIGHBORS[b])
        valid &= adj | (gap >= float(ambiguity_margin_m))

    def _invert_subset(pw_sub, idx_sub, w_sub):
        """Exact LBS inverse: orthogonal transpose for single-bone rigid
        points (fast BLAS per bone), `np.linalg.solve` only for blended ones."""
        m_sub = pw_sub.shape[0]
        out = np.empty((m_sub, 3), dtype=np.float64)
        ok_s = np.ones(m_sub, dtype=bool)
        rigid = w_sub[:, 0] >= np.float32(0.999999)
        if np.any(rigid):
            b0 = idx_sub[:, 0]
            for b in range(NUM_BONES):
                mb = rigid & (b0 == b)
                if np.any(mb):
                    Rb = skin_mats[b, :3, :3]
                    tb = skin_mats[b, :3, 3]
                    # R_b is orthonormal: R_b^-1 (p - t) = (p - t) @ R_b.
                    out[mb] = (pw_sub[mb] - tb[None, :]) @ Rb
        blend_i = np.flatnonzero(~rigid)
        if blend_i.size > 0:
            A_b, t_b = _blend_skin_mats(
                skin_mats, idx_sub[blend_i], w_sub[blend_i])
            det = np.linalg.det(A_b)
            good = (np.abs(det) > 0.05) & np.isfinite(det)
            if np.any(good):
                gi = blend_i[good]
                rhs = (pw_sub[gi] - t_b[good])[:, :, None]
                out[gi] = np.linalg.solve(A_b[good], rhs)[:, :, 0]
            if np.any(~good):
                bi_bad = blend_i[~good]
                out[bi_bad] = 0.0
                ok_s[bi_bad] = False
        return out, ok_s

    pc, ok0 = _invert_subset(pw_safe, idx, w)
    valid &= ok0 & np.all(np.isfinite(pc), axis=1)

    # Evaluate canonical weights once for all points; single-bone points whose
    # canonical winner matches their live winner and stays rigid are already
    # exact fixed points (residual == 0).
    idx_f, w_f, rest_sdfs = compute_lbs_weights(
        pc, rest_bones, return_sdfs=True)
    min_rest_sdf = rest_sdfs.min(axis=1)

    n_refine = max(0, int(iters))
    if n_refine > 0 and np.any(valid):
        need = valid & ~(
            (w[:, 0] >= np.float32(0.999999))
            & (w_f[:, 0] >= np.float32(0.999999))
            & (idx[:, 0] == idx_f[:, 0])
        )
        for _step in range(n_refine):
            ni = np.flatnonzero(need)
            if ni.size == 0:
                break
            sol, ok_n = _invert_subset(pw_safe[ni], idx_f[ni], w_f[ni])
            fin_n = ok_n & np.all(np.isfinite(sol), axis=1)
            pc[ni[fin_n]] = sol[fin_n]
            valid[ni[~fin_n]] = False
            need[ni[~fin_n]] = False
            ni_ok = ni[fin_n]
            if ni_ok.size == 0:
                break
            prev_i = idx_f[ni_ok]
            prev_w = w_f[ni_ok]
            ni_idx, ni_w, ni_sdf = compute_lbs_weights(
                pc[ni_ok], rest_bones, return_sdfs=True)
            idx_f[ni_ok] = ni_idx
            w_f[ni_ok] = ni_w
            min_rest_sdf[ni_ok] = ni_sdf.min(axis=1)
            converged = (
                (prev_w[:, 0] >= np.float32(0.999999))
                & (ni_w[:, 0] >= np.float32(0.999999))
                & (prev_i[:, 0] == ni_idx[:, 0])
            )
            need[ni_ok[converged]] = False

    # Final forward-LBS consistency check using canonical weights (exact 0 for
    # already-converged rigid points, check all remaining valid points).
    resid = np.zeros(n, dtype=np.float64)
    rigid_f = w_f[:, 0] >= np.float32(0.999999)
    chk_rigid = valid & rigid_f & ~(
        (w[:, 0] >= np.float32(0.999999)) & (idx[:, 0] == idx_f[:, 0])
    )
    if np.any(chk_rigid):
        for b in range(NUM_BONES):
            mb = chk_rigid & (idx_f[:, 0] == b)
            if np.any(mb):
                rp = pc[mb] @ skin_mats[b, :3, :3].T + skin_mats[b, :3, 3][None, :]
                resid[mb] = np.linalg.norm(rp - pw_safe[mb], axis=1)
    chk_blend = np.flatnonzero(valid & (~rigid_f))
    A_blend = None
    if chk_blend.size > 0:
        A_blend, t_blend = _blend_skin_mats(
            skin_mats, idx_f[chk_blend], w_f[chk_blend])
        rp = np.einsum("nij,nj->ni", A_blend, pc[chk_blend]) + t_blend
        resid[chk_blend] = np.linalg.norm(rp - pw_safe[chk_blend], axis=1)

    valid &= (resid <= float(max_residual_m)) & (min_rest_sdf <= float(max_sdf_m))

    nc_out = None
    if has_n:
        nw = np.asarray(normals_world, dtype=np.float64).reshape(-1, 3)
        nc = np.zeros((n, 3), dtype=np.float64)
        # Forward normal: n_w ~ (A^-1)^T n_c  =>  inverse: n_c ~ A^T n_w.
        if np.any(rigid_f):
            for b in range(NUM_BONES):
                mb = rigid_f & (idx_f[:, 0] == b)
                if np.any(mb):
                    nc[mb] = nw[mb] @ skin_mats[b, :3, :3]
        if chk_blend.size > 0:
            nc[chk_blend] = np.einsum("nji,nj->ni", A_blend, nw[chk_blend])
        nn = np.sqrt(nc[:, 0] ** 2 + nc[:, 1] ** 2 + nc[:, 2] ** 2)
        ok_nn = nn > 1e-8
        nc[ok_nn] /= nn[ok_nn, None]
        nc[~ok_nn] = 0.0
        nc_out = nc.astype(np.float32)

    return pc.astype(np.float32), nc_out, valid


def quat_xyzw_to_rotmat(quats):
    """Convert `(N, 4)` unit quaternions `(qx, qy, qz, qw)` (local -> canonical)
    into `(N, 3, 3)` float32 rotation matrices."""
    q = np.asarray(quats, dtype=np.float64).reshape(-1, 4)
    n = q.shape[0]
    if n == 0:
        return np.zeros((0, 3, 3), dtype=np.float32)
    qn = np.linalg.norm(q, axis=1, keepdims=True)
    q = np.where(qn > 1e-12, q / np.maximum(qn, 1e-12),
                 np.array((0.0, 0.0, 0.0, 1.0)))
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    R = np.empty((n, 3, 3), dtype=np.float64)
    R[:, 0, 0] = 1.0 - 2.0 * (yy + zz)
    R[:, 0, 1] = 2.0 * (xy - wz)
    R[:, 0, 2] = 2.0 * (xz + wy)
    R[:, 1, 0] = 2.0 * (xy + wz)
    R[:, 1, 1] = 1.0 - 2.0 * (xx + zz)
    R[:, 1, 2] = 2.0 * (yz - wx)
    R[:, 2, 0] = 2.0 * (xz - wy)
    R[:, 2, 1] = 2.0 * (yz + wx)
    R[:, 2, 2] = 1.0 - 2.0 * (xx + yy)
    return R.astype(np.float32)


def rotmat_to_quat_xyzw(R):
    """Convert `(N, 3, 3)` proper rotation matrices (`det = +1`) into `(N, 4)`
    float32 unit quaternions `(qx, qy, qz, qw)` with `qw >= 0` (Shepperd's
    4-branch numerically stable method)."""
    M = np.asarray(R, dtype=np.float64).reshape(-1, 3, 3)
    n = M.shape[0]
    if n == 0:
        return np.zeros((0, 4), dtype=np.float32)
    m00, m11, m22 = M[:, 0, 0], M[:, 1, 1], M[:, 2, 2]
    tr = m00 + m11 + m22
    q = np.empty((n, 4), dtype=np.float64)

    c0 = tr > 0.0
    c1 = (~c0) & (m00 >= m11) & (m00 >= m22)
    c2 = (~c0) & (~c1) & (m11 >= m22)
    c3 = (~c0) & (~c1) & (~c2)

    if np.any(c0):
        s = np.sqrt(np.maximum(tr[c0] + 1.0, 1e-12)) * 2.0
        q[c0, 3] = 0.25 * s
        q[c0, 0] = (M[c0, 2, 1] - M[c0, 1, 2]) / s
        q[c0, 1] = (M[c0, 0, 2] - M[c0, 2, 0]) / s
        q[c0, 2] = (M[c0, 1, 0] - M[c0, 0, 1]) / s
    if np.any(c1):
        s = np.sqrt(np.maximum(1.0 + m00[c1] - m11[c1] - m22[c1], 1e-12)) * 2.0
        q[c1, 3] = (M[c1, 2, 1] - M[c1, 1, 2]) / s
        q[c1, 0] = 0.25 * s
        q[c1, 1] = (M[c1, 0, 1] + M[c1, 1, 0]) / s
        q[c1, 2] = (M[c1, 0, 2] + M[c1, 2, 0]) / s
    if np.any(c2):
        s = np.sqrt(np.maximum(1.0 + m11[c2] - m00[c2] - m22[c2], 1e-12)) * 2.0
        q[c2, 3] = (M[c2, 0, 2] - M[c2, 2, 0]) / s
        q[c2, 0] = (M[c2, 0, 1] + M[c2, 1, 0]) / s
        q[c2, 1] = 0.25 * s
        q[c2, 2] = (M[c2, 1, 2] + M[c2, 2, 1]) / s
    if np.any(c3):
        s = np.sqrt(np.maximum(1.0 + m22[c3] - m00[c3] - m11[c3], 1e-12)) * 2.0
        q[c3, 3] = (M[c3, 1, 0] - M[c3, 0, 1]) / s
        q[c3, 0] = (M[c3, 0, 2] + M[c3, 2, 0]) / s
        q[c3, 1] = (M[c3, 1, 2] + M[c3, 2, 1]) / s
        q[c3, 2] = 0.25 * s

    qn = np.linalg.norm(q, axis=1, keepdims=True)
    q = q / np.maximum(qn, 1e-12)
    flip = q[:, 3] < 0.0
    if np.any(flip):
        q[flip] = -q[flip]
    return q.astype(np.float32)


def forward_skin_gaussians(gaussians, skin_mats=None):
    """Apply 4-bone LBS to canonical 3D Gaussians.

    Args:
        gaussians: dict with `positions (N,3)`, `scales (N,3)`, `quats (N,4)`
            (xyzw), optional `bone_idx (N,4)`, `bone_weights (N,4)` (uint8
            0..255 or float, renormalized), optional `normals (N,3)`.
        skin_mats: optional `(B, 4, 4)` row-major skinning matrices from
            `compute_skinning_matrices`. If None, returns rest-pose outputs.

    Returns:
        `(pos_world, cov3d_world, normals_world)` as float32 arrays of shapes
        `(N, 3)`, `(N, 3, 3)`, and `(N, 3)` (or `None` if no normals present).
    """
    pos = np.asarray(gaussians["positions"], dtype=np.float64).reshape(-1, 3)
    scales = np.asarray(gaussians["scales"], dtype=np.float64).reshape(-1, 3)
    quats = np.asarray(gaussians["quats"], dtype=np.float64).reshape(-1, 4)
    normals = gaussians.get("normals")
    n = pos.shape[0]
    if n == 0:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32) if normals is not None else None,
        )

    R_loc = quat_xyzw_to_rotmat(quats).astype(np.float64)
    RS = R_loc * scales[:, None, :]

    if skin_mats is None or gaussians.get("bone_idx") is None or gaussians.get("bone_weights") is None:
        cov = RS @ RS.transpose(0, 2, 1)
        n_out = None
        if normals is not None:
            na = np.asarray(normals, dtype=np.float64).reshape(-1, 3)
            nn = np.linalg.norm(na, axis=1, keepdims=True)
            n_out = np.where(nn > 1e-8, na / np.maximum(nn, 1e-8), 0.0).astype(np.float32)
        return pos.astype(np.float32), cov.astype(np.float32), n_out

    A, t = _blend_skin_mats(
        skin_mats, gaussians["bone_idx"], gaussians["bone_weights"])
    pos_w = np.einsum("nij,nj->ni", A, pos) + t
    ARS = A @ RS
    cov_w = ARS @ ARS.transpose(0, 2, 1)

    n_out = None
    if normals is not None:
        na = np.asarray(normals, dtype=np.float64).reshape(-1, 3)
        det = np.linalg.det(A)
        ok = np.abs(det) > 1e-4
        nw = np.empty_like(na)
        if np.any(ok):
            nw[ok] = np.linalg.solve(
                A[ok].transpose(0, 2, 1), na[ok, :, None])[:, :, 0]
        if np.any(~ok):
            nw[~ok] = np.einsum("nij,nj->ni", A[~ok], na[~ok])
        nn = np.linalg.norm(nw, axis=1, keepdims=True)
        n_out = np.where(nn > 1e-8, nw / np.maximum(nn, 1e-8), 0.0).astype(np.float32)

    return pos_w.astype(np.float32), cov_w.astype(np.float32), n_out
