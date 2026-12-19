"""
Counterfactual 3D skeleton motion branching engine + pluggable MDM backend.

Maintains a rolling buffer of recent fused world-frame 3D skeletons (COCO-17,
Y-up metres, matching `central/skeleton_fusion.py`), estimates per-joint
positions and velocities, and spawns smooth, floor-grounded counterfactual
3D trajectories ("parallel paths") with exact C1 continuity at t=0.

A local ONNX or PyTorch Human Motion Diffusion Model (MDM) can override the
procedural kinematic generator by subclassing `MotionDiffusionBackend`.
"""

import abc
import collections
import math
import threading
import time

# COCO-17 joint indices:
# 0 nose, 1/2 eyes, 3/4 ears, 5/6 shoulders, 7/8 elbows, 9/10 wrists,
# 11/12 hips, 13/14 knees, 15/16 ankles.
LEFT_ARM = (5, 7, 9)
RIGHT_ARM = (6, 8, 10)
LEFT_LEG = (11, 13, 15)
RIGHT_LEG = (12, 14, 16)
HEAD_JOINTS = (0, 1, 2, 3, 4)

VALID_STYLES = (
    "diverge",
    "diverge_left",
    "diverge_right",
    "pause_look_back",
    "walk_past",
    "step_reach",
)

# Default standing COCO-17 template (Y-up metres, facing +Z, feet at y=0.06)
# used only if spawn_branch is invoked before any live skeleton arrives.
_DEFAULT_POSE = {
    0: (0.00, 1.62, 0.06),
    1: (0.03, 1.65, 0.05),
    2: (-0.03, 1.65, 0.05),
    3: (0.07, 1.63, 0.00),
    4: (-0.07, 1.63, 0.00),
    5: (0.18, 1.42, 0.00),
    6: (-0.18, 1.42, 0.00),
    7: (0.22, 1.14, 0.02),
    8: (-0.22, 1.14, 0.02),
    9: (0.20, 0.88, 0.06),
    10: (-0.20, 0.88, 0.06),
    11: (0.10, 0.94, 0.00),
    12: (-0.10, 0.94, 0.00),
    13: (0.10, 0.50, 0.02),
    14: (-0.10, 0.50, 0.02),
    15: (0.10, 0.06, 0.00),
    16: (-0.10, 0.06, 0.00),
}


def _smoothstep(u):
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    return u * u * (3.0 - 2.0 * u)


def _rot_y(vec, yaw):
    c = math.cos(yaw)
    s = math.sin(yaw)
    x, y, z = vec
    return (c * x + s * z, y, -s * x + c * z)


def _normalize_joints(joints):
    """Accept either `{int_jid: ((x,y,z), conf)}` (SkeletonFuser output) or
    `{str_jid: [x,y,z,conf]}` (WS JSON format). Returns `{int: ((x,y,z), float)}`."""
    out = {}
    if not isinstance(joints, dict):
        return out
    for k, v in joints.items():
        try:
            jid = int(k)
        except (TypeError, ValueError):
            continue
        if isinstance(v, (tuple, list)) and len(v) == 2 and isinstance(v[0], (tuple, list)):
            p, conf = v
            if len(p) >= 3:
                out[jid] = ((float(p[0]), float(p[1]), float(p[2])), float(conf))
        elif isinstance(v, (tuple, list)) and len(v) >= 3:
            conf = float(v[3]) if len(v) >= 4 else 1.0
            out[jid] = ((float(v[0]), float(v[1]), float(v[2])), conf)
    return out


def _root_position(joints):
    """Pelvis midpoint (hips 11/12) if present, else mean of all joints."""
    if 11 in joints and 12 in joints:
        p1, _ = joints[11]
        p2, _ = joints[12]
        return (0.5 * (p1[0] + p2[0]),
                0.5 * (p1[1] + p2[1]),
                0.5 * (p1[2] + p2[2]))
    if not joints:
        return (0.0, 0.94, 0.0)
    n = float(len(joints))
    return (
        sum(p[0] for p, _ in joints.values()) / n,
        sum(p[1] for p, _ in joints.values()) / n,
        sum(p[2] for p, _ in joints.values()) / n,
    )


def _infer_heading(joints, vx0, vz0):
    """Horizontal heading in radians (0 = +Z, +pi/2 = +X)."""
    if math.hypot(vx0, vz0) > 0.15:
        return math.atan2(vx0, vz0)
    # Infer forward vector perpendicular to shoulder line (L=5, R=6).
    if 5 in joints and 6 in joints:
        lx, _, lz = joints[5][0]
        rx, _, rz = joints[6][0]
        # Left-to-right vector across torso: (rx-lx, 0, rz-lz).
        # Forward = cross(up=(0,1,0), right_to_left) = (lz-rz, 0, rx-lx)
        # Wait: in Y-up right-handed coords, if facing +Z, left shoulder is +X,
        # right shoulder is -X, so (lx - rx) > 0 => forward = (-(lz-rz), 0, lx-rx).
        fx = -(lz - rz)
        fz = lx - rx
        if math.hypot(fx, fz) > 1e-4:
            return math.atan2(fx, fz)
    return 0.0


class MotionDiffusionBackend(abc.ABC):
    """Pluggable Human Motion Diffusion Model (MDM) backend interface.

    Drop in a local ONNX or PyTorch MDM on a GPU PC to replace the built-in
    procedural kinematic branch generator without changing `preview_server.py`.
    """

    name = "custom-mdm"

    @abc.abstractmethod
    def generate_branches(self, history, count, style, horizon_s, fps, floor_y):
        """Return a list of `count` branch dicts matching the `motion_branch`
        wire schema (or None to fall back to procedural generation).

        Args:
            history: list of `(t_s, {jid: ((x,y,z), conf)})` oldest -> newest
            count: number of counterfactual branches (1..3)
            style: requested style string
            horizon_s: rollout duration in seconds
            fps: output frame rate (default 30)
            floor_y: floor plane height in world Y metres
        """


class OnnxMotionDiffusionBackend(MotionDiffusionBackend):
    """Optional ONNX Runtime MDM wrapper (lazy-imports `onnxruntime`).

    Expects an ONNX graph taking history `[1, T_hist, 17, 3]` float32 and
    returning `[count, T_fut, 17, 3]` float32 world-space joints.
    """

    name = "onnx-mdm"

    def __init__(self, model_path, hist_frames=15, providers=None):
        try:
            import onnxruntime as ort
            import numpy as np
        except ImportError as exc:
            raise ImportError(
                "OnnxMotionDiffusionBackend requires onnxruntime and numpy"
            ) from exc
        if providers is None:
            avail = set(ort.get_available_providers())
            preferred = [
                "CUDAExecutionProvider",
                "DmlExecutionProvider",
                "CPUExecutionProvider",
            ]
            providers = [p for p in preferred if p in avail] or None
        self._np = np
        self.hist_frames = max(2, int(hist_frames))
        self.model_path = model_path
        self._sess = ort.InferenceSession(model_path, providers=providers)
        self._in_name = self._sess.get_inputs()[0].name
        self._out_name = self._sess.get_outputs()[0].name

    def generate_branches(self, history, count, style, horizon_s, fps, floor_y):
        if not history:
            return None
        np = self._np
        seq = list(history[-self.hist_frames:])
        while len(seq) < self.hist_frames:
            seq.insert(0, seq[0])
        arr = np.zeros((1, self.hist_frames, 17, 3), dtype=np.float32)
        for ti, (_t, jmap) in enumerate(seq):
            for jid in range(17):
                if jid in jmap:
                    arr[0, ti, jid, :] = jmap[jid][0]
        pred = self._sess.run([self._out_name], {self._in_name: arr})[0]
        branches = []
        n_out = min(count, int(pred.shape[0]))
        n_frames = int(pred.shape[1])
        dt = 1.0 / float(fps)
        for bi in range(n_out):
            frames = []
            for fi in range(n_frames):
                jdict = {}
                for jid in range(17):
                    x, y, z = (float(pred[bi, fi, jid, 0]),
                               max(float(floor_y), float(pred[bi, fi, jid, 1])),
                               float(pred[bi, fi, jid, 2]))
                    jdict[str(jid)] = [round(x, 4), round(y, 4), round(z, 4), 0.9]
                r0 = _root_position({int(k): ((v[0], v[1], v[2]), v[3])
                                     for k, v in jdict.items()})
                frames.append({
                    "t": round(fi * dt, 4),
                    "root": [round(r0[0], 4), round(r0[1], 4), round(r0[2], 4)],
                    "yaw": 0.0,
                    "joints": jdict,
                })
            branches.append({
                "id": "branch-%d" % (bi + 1),
                "style": style,
                "fps": int(fps),
                "horizon_s": round(float(horizon_s), 3),
                "origin": frames[0]["root"] if frames else [0.0, 0.94, 0.0],
                "velocity": [0.0, 0.0, 0.0],
                "heading": 0.0,
                "frames": frames,
            })
        return branches


class MotionBranchEngine:
    """Rolling fused-skeleton recorder + C1-continuous counterfactual generator."""

    def __init__(self, max_history=120, fps=30, floor_y=0.0, backend=None):
        self.max_history = max(8, int(max_history))
        self.fps = max(10, min(60, int(fps)))
        self.floor_y = float(floor_y)
        self.backend = backend
        self._lock = threading.Lock()
        self._history = collections.deque(maxlen=self.max_history)
        self._active_branches = []
        self._branch_seq = 0

    def push_skeleton(self, joints, timestamp_s=None):
        """Record one fused world-frame skeleton sample (`SkeletonFuser` or JSON
        format) into the rolling buffer."""
        norm = _normalize_joints(joints)
        if not norm:
            return
        t = float(time.time() if timestamp_s is None else timestamp_s)
        with self._lock:
            if self._history and t <= self._history[-1][0]:
                t = self._history[-1][0] + 1e-4
            self._history.append((t, norm))

    def clear_branches(self):
        with self._lock:
            self._active_branches = []

    def clear_history(self):
        with self._lock:
            self._history.clear()
            self._active_branches = []

    @property
    def active_branches(self):
        with self._lock:
            return list(self._active_branches)

    def _estimate_state(self, hist):
        """Return `(p0_map, v0_map, conf_map, root0, v_root0, heading, floor_y)`
        from the rolling skeleton history."""
        if not hist:
            p0 = dict(_DEFAULT_POSE)
            v0 = {j: (0.0, 0.0, 0.0) for j in p0}
            conf = {j: 0.95 for j in p0}
            root0 = _root_position({j: (p, 0.95) for j, p in p0.items()})
            return p0, v0, conf, root0, (0.0, 0.0, 0.0), 0.0, self.floor_y

        t_now, latest = hist[-1]
        p0 = {j: p for j, (p, _c) in latest.items()}
        conf = {j: c for j, (_p, c) in latest.items()}

        # Pick a reference sample 0.06..0.35 s ago for clean velocity estimate.
        ref = None
        for t_prev, j_prev in reversed(hist[:-1]):
            dt = t_now - t_prev
            if dt >= 0.05:
                ref = (t_prev, j_prev)
                if dt >= 0.12:
                    break
        if ref is None and len(hist) >= 2:
            ref = hist[-2]

        v0 = {}
        max_spd = 3.0
        for j, p in p0.items():
            if ref is not None and j in ref[1]:
                dt = max(1e-3, t_now - ref[0])
                pp = ref[1][j][0]
                vx = (p[0] - pp[0]) / dt
                vy = (p[1] - pp[1]) / dt
                vz = (p[2] - pp[2]) / dt
                spd = math.sqrt(vx * vx + vy * vy + vz * vz)
                if spd > max_spd:
                    s = max_spd / spd
                    vx, vy, vz = vx * s, vy * s, vz * s
                v0[j] = (vx, vy, vz)
            else:
                v0[j] = (0.0, 0.0, 0.0)

        root0 = _root_position(latest)
        if 11 in v0 and 12 in v0:
            v_root0 = (
                0.5 * (v0[11][0] + v0[12][0]),
                0.5 * (v0[11][1] + v0[12][1]),
                0.5 * (v0[11][2] + v0[12][2]),
            )
        else:
            n = float(max(1, len(v0)))
            v_root0 = (
                sum(v[0] for v in v0.values()) / n,
                sum(v[1] for v in v0.values()) / n,
                sum(v[2] for v in v0.values()) / n,
            )

        heading = _infer_heading(latest, v_root0[0], v_root0[2])
        min_y = min(p[1] for p in p0.values())
        # Respect floor_y while never forcing a t=0 discontinuity if live feet
        # sit slightly below nominal floor_y.
        eff_floor = min(self.floor_y, min_y)
        return p0, v0, conf, root0, v_root0, heading, eff_floor

    def _resolve_styles(self, count, style):
        st = str(style or "diverge").strip().lower()
        if st == "diverge":
            palette = ["diverge_left", "diverge_right", "pause_look_back"]
            return [palette[i % len(palette)] for i in range(count)]
        if st not in VALID_STYLES:
            st = "diverge_left"
        if count == 1:
            return [st]
        if st == "diverge_left":
            alt = ["diverge_left", "diverge_right", "pause_look_back"]
            return [alt[i % len(alt)] for i in range(count)]
        return [st for _ in range(count)]

    def _rollout_procedural(self, branch_id, style, horizon_s, fps, state):
        p0, v0, conf, root0, v_root0, heading, floor_y = state
        n_frames = max(2, int(round(horizon_s * fps)) + 1)
        dt = 1.0 / float(fps)
        tau = min(0.8, max(0.25, 0.30 * horizon_s))
        tau_damp = 0.28

        vx0, vy0, vz0 = v_root0
        base_speed = max(0.75, math.hypot(vx0, vz0))
        rel0 = {j: (p[0] - root0[0], p[1] - root0[1], p[2] - root0[2])
                for j, p in p0.items()}
        v_rel0 = {j: (v0[j][0] - vx0, v0[j][1] - vy0, v0[j][2] - vz0)
                  for j in p0}

        # Style kinematics parameters
        if style == "diverge_left":
            turn_rad = math.radians(38.0)
            target_speed = base_speed
        elif style == "diverge_right":
            turn_rad = -math.radians(38.0)
            target_speed = base_speed
        elif style == "pause_look_back":
            turn_rad = math.radians(135.0)
            target_speed = 0.0
        elif style == "step_reach":
            turn_rad = math.radians(10.0)
            target_speed = 0.35
        else:  # walk_past
            turn_rad = math.radians(8.0)
            target_speed = max(0.95, base_speed)

        # Integrate root position R(t) using trapezoidal integration of v(t)
        # where v(0) = v_root0 and dv/dt(0) = 0 -> EXACT C1 continuity at t=0!
        rx, ry, rz = root0
        prev_vx, prev_vy, prev_vz = vx0, vy0, vz0
        dist_traveled = 0.0
        frames = []

        for k in range(n_frames):
            t = k * dt
            u = min(1.0, t / tau)
            w = _smoothstep(u)  # w(0) = 0, w'(0) = 0

            # Instantaneous target root velocity
            cur_yaw = turn_rad * w
            cur_heading = heading + cur_yaw
            if style == "pause_look_back":
                # Smoothly slow to 0 by t ~ 1.0s, hold, then gently step back
                if t > 2.2:
                    back_w = _smoothstep((t - 2.2) / 0.8)
                    spd = 0.45 * back_w
                else:
                    spd = 0.0
                tvx = math.sin(cur_heading) * spd
                tvz = math.cos(cur_heading) * spd
            elif style == "step_reach":
                step_env = max(0.0, 1.0 - _smoothstep(max(0.0, t - 1.2) / 0.6))
                spd = target_speed * step_env
                tvx = math.sin(cur_heading) * spd
                tvz = math.cos(cur_heading) * spd
            else:
                tvx = math.sin(cur_heading) * target_speed
                tvz = math.cos(cur_heading) * target_speed

            vx = (1.0 - w) * vx0 + w * tvx
            vy = (1.0 - w) * vy0
            vz = (1.0 - w) * vz0 + w * tvz

            if k > 0:
                # Exact C1-preserving step: at k=1, w(dt) = O(dt^2), so
                # (R(dt) - R(0))/dt = v_root0 + O(dt^2)!
                dx = 0.5 * (prev_vx + vx) * dt
                dy = 0.5 * (prev_vy + vy) * dt
                dz = 0.5 * (prev_vz + vz) * dt
                rx += dx
                ry += dy
                rz += dz
                dist_traveled += math.hypot(dx, dz)
                prev_vx, prev_vy, prev_vz = vx, vy, vz

            # Damped inertia integral: f(0)=0, f'(0)=1
            inertia_t = tau_damp * (1.0 - math.exp(-t / tau_damp))
            # Stride phase driven by walked distance (~0.65 m per half-stride)
            gait_phase = dist_traveled * (math.pi / 0.65)
            gait_amp = min(1.0, math.hypot(vx, vz) / 0.75) * w
            bob_y = 0.022 * abs(math.sin(gait_phase)) * gait_amp
            reach_w = _smoothstep(max(0.0, t - 0.3) / 1.0) if style == "step_reach" else 0.0

            # Compute world joint coordinates before floor clamp
            raw_pts = {}
            for j, r0 in rel0.items():
                vr = v_rel0[j]
                lx = r0[0] + vr[0] * inertia_t
                ly = r0[1] + vr[1] * inertia_t + bob_y
                lz = r0[2] + vr[2] * inertia_t

                # Procedural limb swing (zero value and derivative at t=0 via w)
                swing = math.sin(gait_phase) * gait_amp
                lift_l = max(0.0, math.sin(gait_phase)) * gait_amp
                lift_r = max(0.0, -math.sin(gait_phase)) * gait_amp
                if j == 13:    # left knee
                    lz += 0.14 * swing
                    ly += 0.04 * lift_l
                elif j == 15:  # left ankle
                    lz += 0.24 * swing
                    ly += 0.08 * lift_l
                elif j == 14:  # right knee
                    lz -= 0.14 * swing
                    ly += 0.04 * lift_r
                elif j == 16:  # right ankle
                    lz -= 0.24 * swing
                    ly += 0.08 * lift_r
                elif j == 7:   # left elbow (opposite leg)
                    lz -= 0.10 * swing
                elif j == 9:   # left wrist
                    lz -= 0.18 * swing
                elif j == 8:   # right elbow
                    lz += 0.10 * swing + 0.14 * reach_w
                    ly += 0.12 * reach_w
                elif j == 10:  # right wrist
                    lz += 0.18 * swing + 0.34 * reach_w
                    ly += 0.28 * reach_w
                elif j in HEAD_JOINTS and style == "pause_look_back":
                    # Extra head glance over shoulder
                    hx, hy, hz = _rot_y((lx, ly, lz), 0.35 * w)
                    lx, ly, lz = hx, hy, hz

                wx, wy, wz = _rot_y((lx, ly, lz), cur_yaw)
                raw_pts[j] = (rx + wx, ry + wy, rz + wz)

            # Floor grounding: keep feet and all joints >= floor_y for k > 0
            # (never alters k == 0 so exact C0/C1 continuity holds).
            if k > 0 and raw_pts:
                min_y = min(pt[1] for pt in raw_pts.values())
                if min_y < floor_y:
                    lift = floor_y - min_y
                    raw_pts = {j: (pt[0], pt[1] + lift, pt[2])
                               for j, pt in raw_pts.items()}
                    ry_out = ry + lift
                else:
                    ry_out = ry
            else:
                ry_out = ry

            j_out = {
                str(j): [round(pt[0], 4), round(pt[1], 4), round(pt[2], 4),
                         round(conf.get(j, 0.9), 2)]
                for j, pt in raw_pts.items()
            }
            frames.append({
                "t": round(t, 4),
                "root": [round(rx, 4), round(ry_out, 4), round(rz, 4)],
                "yaw": round(cur_yaw, 4),
                "joints": j_out,
            })

        return {
            "id": branch_id,
            "style": style,
            "fps": int(fps),
            "horizon_s": round(float(horizon_s), 3),
            "origin": [round(root0[0], 4), round(root0[1], 4), round(root0[2], 4)],
            "velocity": [round(vx0, 4), round(vy0, 4), round(vz0, 4)],
            "heading": round(heading, 4),
            "frames": frames,
        }

    def spawn_branch(self, count=2, style="diverge", horizon_s=4.0):
        """Generate `count` (1..3) counterfactual 3D skeleton trajectories
        branching seamlessly from the latest fused skeleton pose & velocity."""
        n = max(1, min(3, int(count)))
        h_s = max(0.5, min(12.0, float(horizon_s)))
        with self._lock:
            hist = list(self._history)

        branches = None
        if self.backend is not None:
            branches = self.backend.generate_branches(
                hist, n, style, h_s, self.fps, self.floor_y)

        if not branches:
            state = self._estimate_state(hist)
            styles = self._resolve_styles(n, style)
            branches = []
            with self._lock:
                seq_start = self._branch_seq
                self._branch_seq += n
            for i, st in enumerate(styles):
                bid = "branch-%d" % (seq_start + i + 1)
                branches.append(self._rollout_procedural(
                    bid, st, h_s, self.fps, state))

        with self._lock:
            self._active_branches = list(branches)

        return {
            "type": "motion_branch",
            "action": "spawn",
            "t0": round(time.time(), 4),
            "horizon_s": round(h_s, 3),
            "fps": int(self.fps),
            "branches": branches,
        }
