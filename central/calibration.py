"""
Rig extrinsic calibration from a tracked marker ball (the "wand" pass).

Why this method: the rig's sensors stand on a circle looking INWARD at the
subject, so any two cameras see mostly *different sides* of everything — ICP
has almost no shared surface to lock onto (and needs an initial guess anyway),
and a flat checkerboard/ArUco board can't face more than ~two cameras at once.
A small SPHERE has neither problem: it looks identical from every direction,
and although each camera only sees its facing cap, the fitted *center* is the
same physical 3D point for all of them. Waving the ball through the capture
volume for ~30 s therefore gives every camera a long, shared trajectory of
common 3D points — dense 3D↔3D correspondences — from which each camera's
rigid transform into a reference camera's frame is a closed-form solve
(Kabsch/Umeyama), no initial guess needed.

Pipeline (script wiring lives in scripts/calibrate_rig.py; this module is the
pure math, NumPy-only, unit-tested headlessly in tests/test_calibration.py):
  1. per sensor, per frame: foreground points of the ball -> fit_sphere()
     (known radius; the visible cap's centroid alone is biased toward each
     camera by ~r/2, which would poison the solve with a per-camera offset)
  2. pair each sensor's (time, center) track against the reference sensor's
     by nearest timestamp (pair_tracks) — hardware sync cables make this
     exact; without them a slowly-moved ball keeps pairing error small
  3. solve_rigid() per sensor -> R, t mapping that sensor's points into the
     reference frame; report RMS residual as the accuracy figure.

The transforms are applied at the RELAY (one canonical world frame on the
wire, per the north star), composed after unprojection; the viewer stays
source-agnostic and can place each sensor's gizmo from the same transforms.
"""

import json
import threading
from collections import deque

import numpy as np


def fit_sphere(points, radius, iters=10):
    """Center of a sphere of KNOWN radius fitted to surface points (N,3).

    Gauss-Newton on residuals (|p - c| - r), initialised at the centroid pushed
    half a radius away from the origin (the camera): a camera only sees the
    facing cap, whose centroid sits ~r/2 in front of the true center, so this
    start point is already close and GN converges in a few iterations.
    Returns (center (3,), rms) or (None, None) if degenerate (< 4 points).
    """
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if p.shape[0] < 4:
        return None, None
    c = p.mean(axis=0)
    n = np.linalg.norm(c)
    if n > 1e-9:
        c = c * (1.0 + 0.5 * radius / n)     # push away from the camera
    for _ in range(iters):
        d = p - c                             # (N,3)
        dist = np.linalg.norm(d, axis=1)
        dist = np.maximum(dist, 1e-12)
        res = dist - radius                   # (N,)
        J = -d / dist[:, None]                # d res / d c
        g = J.T.dot(res)
        H = J.T.dot(J)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        c = c - step
        if np.linalg.norm(step) < 1e-7:
            break
    dist = np.linalg.norm(p - c, axis=1)
    rms = float(np.sqrt(np.mean((dist - radius) ** 2)))
    return c, rms


def segment_ball(points, radius, min_points=40, max_points=8000,
                 max_fit_rms=0.012, max_extent_factor=2.6,
                 min_extent_factor=0.5, min_aspect=0.5, max_input=8000):
    """Find the marker ball as the best spherical CLUSTER in a foreground cloud.

    The old approach fit a sphere to the whole per-sensor cloud, so it only
    worked when the ball was the *only* foreground — but during a wand pass the
    operator's body and arm are in frame too (a body is tens of thousands of
    points), which the point-count gate then rejected outright. That made
    detection near-impossible on an inward-facing rig, where you cannot keep
    your body out of every camera while putting the ball in the centre.

    Instead we voxel-cluster the cloud (one cell per radius) and fit_sphere only
    the compact, ball-sized clusters, returning the one whose fit best matches
    the known radius. Held out on a thin stick the ball forms its own spatial
    cluster (a thin dowel rarely fills a whole voxel densely enough to bridge it
    to the hand); the body is a separate, far larger cluster that fails the
    count/extent gates, and a cluster that merges ball+arm fails the extent/rms
    gates. **Capturing a background plate first** (the fine procedure requires
    it) removes the room/floor entirely, so the only clusters to score are the
    operator and the ball — cheaper and far more reliable.

    Returns (center (3,), rms, n_inliers) or (None, None, 0).
    """
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if p.shape[0] < min_points:
        return None, None, 0
    # PERFORMANCE: the voxel np.unique(axis=0) + connected-components below is
    # SUPERLINEAR in point count (measured: 26 ms @ 21k pts, 135 ms @ 100k,
    # 318 ms @ 200k). Running that per-sensor per-frame on the relay's single
    # reader thread is what made fine align crawl on a close-range full-body
    # foreground. The ball is located from its spatial CLUSTER, not from point
    # DENSITY, so a coarse subsample finds it identically (validated: sub-mm
    # centre error at an 8k cap on a 200k cloud) at a fixed ~12 ms cost. Stride-
    # subsample (deterministic, no RNG) to bound the work; a sparser stick also
    # separates the ball from the hand more cleanly, not less.
    if p.shape[0] > max_input:
        step = int(np.ceil(p.shape[0] / float(max_input)))
        p = p[::step]
    cell = float(radius) if radius > 1e-6 else 0.05
    vox = np.floor(p / cell).astype(np.int64)
    uniq, inv = np.unique(vox, axis=0, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    m = uniq.shape[0]
    # Connected components over the occupied cells (26-neighbourhood, union-find).
    cell_index = {(int(c[0]), int(c[1]), int(c[2])): i
                  for i, c in enumerate(uniq)}
    parent = list(range(m))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for c, i in cell_index.items():
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    j = cell_index.get((c[0] + dx, c[1] + dy, c[2] + dz))
                    if j is not None and j > i:
                        ra, rb = find(i), find(j)
                        if ra != rb:
                            parent[ra] = rb
    cell_root = np.array([find(i) for i in range(m)], dtype=np.int64)
    pt_root = cell_root[inv]

    best = None                                   # (center, rms, n)
    for r in np.unique(pt_root):
        idx = np.nonzero(pt_root == r)[0]
        n = idx.shape[0]
        if n < min_points or n > max_points:
            continue
        cluster = p[idx]
        extent = float(np.max(cluster.max(axis=0) - cluster.min(axis=0)))
        # A ball cap spans ~2r at most and isn't a tiny nub; reject merged
        # blobs (too big) and specks (too small).
        if extent > max_extent_factor * radius or \
                extent < min_extent_factor * radius:
            continue
        # SPHERICITY gate — this is what stops the lock jumping onto legs/arms.
        # A ball cap is roughly isotropic in its tangent plane (its two largest
        # PCA eigenvalues are comparable); an elongated body part (leg, arm,
        # torso strip) has one dominant axis, so sqrt(lambda2/lambda1) is small.
        d = cluster - cluster.mean(axis=0)
        ev = np.linalg.eigvalsh(d.T.dot(d) / cluster.shape[0])   # ascending
        l1 = float(max(ev[2], 0.0))
        l2 = float(max(ev[1], 0.0))
        if l1 > 1e-12 and np.sqrt(l2 / l1) < min_aspect:
            continue
        c, rms = fit_sphere(cluster, radius)
        if c is None or rms > max_fit_rms:
            continue
        if best is None or rms < best[1]:
            best = (c, rms, n)
    if best is None:
        return None, None, 0
    return best


def solve_rigid(A, B):
    """Rigid transform (R, t) minimising |R·A + t - B|^2 (Kabsch/Umeyama).

    A, B: (N,3) corresponding points (N >= 3, not collinear). Returns
    (R (3,3), t (3,), rms). R is a proper rotation (det +1).
    """
    A = np.asarray(A, dtype=np.float64).reshape(-1, 3)
    B = np.asarray(B, dtype=np.float64).reshape(-1, 3)
    ca = A.mean(axis=0)
    cb = B.mean(axis=0)
    H = (A - ca).T.dot(B - cb)
    U, _, Vt = np.linalg.svd(H)
    S = np.eye(3)
    if np.linalg.det(Vt.T.dot(U.T)) < 0:      # reflection guard
        S[2, 2] = -1.0
    R = Vt.T.dot(S).dot(U.T)
    t = cb - R.dot(ca)
    res = (A.dot(R.T) + t) - B
    rms = float(np.sqrt(np.mean(np.sum(res ** 2, axis=1))))
    return R, t, rms


def solve_rigid_ransac(A, B, threshold=0.03, iters=300, min_inliers=12,
                       seed=0):
    """Outlier-robust rigid solve (RANSAC around solve_rigid).

    The wand pass WILL feed a few bad correspondences — a frame where one
    camera locked the real ball while another briefly locked a leg/arm — and a
    plain least-squares Kabsch is wrecked by even a handful of them (this is why
    a fine pass could land on wildly wrong poses). RANSAC samples minimal
    3-point rigid fits, scores each by how many pairs register within
    `threshold` (metres), keeps the largest consensus set and refits on it.

    A, B: (N,3) corresponding points. Returns (R, t, rms, inlier_idx) or None
    if no consensus of at least min_inliers is found.
    """
    A = np.asarray(A, dtype=np.float64).reshape(-1, 3)
    B = np.asarray(B, dtype=np.float64).reshape(-1, 3)
    n = A.shape[0]
    if n < 3:
        return None
    if n <= max(4, min_inliers // 2):             # too few to bother — plain fit
        R, t, rms = solve_rigid(A, B)
        return R, t, rms, np.arange(n)
    rng = np.random.RandomState(seed)
    best = None                                    # (inlier_idx,)
    for _ in range(iters):
        idx = rng.choice(n, 3, replace=False)
        try:
            R, t, _ = solve_rigid(A[idx], B[idx])
        except np.linalg.LinAlgError:
            continue
        res = np.linalg.norm(A.dot(R.T) + t - B, axis=1)
        inl = np.nonzero(res < threshold)[0]
        if best is None or inl.shape[0] > best.shape[0]:
            best = inl
    if best is None or best.shape[0] < min_inliers:
        return None
    R, t, rms = solve_rigid(A[best], B[best])
    # One refit-and-reselect pass tightens the consensus set.
    res = np.linalg.norm(A.dot(R.T) + t - B, axis=1)
    inl = np.nonzero(res < threshold)[0]
    if inl.shape[0] >= 3:
        R, t, rms = solve_rigid(A[inl], B[inl])
        best = inl
    return R, t, rms, best


def pair_tracks(track_a, track_b, max_dt=0.02):
    """Pair two (time, point) tracks by nearest timestamp.

    track_*: sequences of (t_seconds, center (3,)). Returns (A, B) arrays of
    matched points (one match per track_a sample at most, within max_dt).
    Hardware-synced sensors pair exactly; free-running ones rely on a slowly
    moved ball (at 0.5 m/s, 16 ms of skew = 8 mm — folded into the residual).
    """
    if not track_a or not track_b:
        return np.zeros((0, 3)), np.zeros((0, 3))
    tb = np.array([s[0] for s in track_b])
    order = np.argsort(tb)
    tb = tb[order]
    pb = np.array([track_b[i][1] for i in order])
    A, B = [], []
    for ta, pa in track_a:
        i = int(np.searchsorted(tb, ta))
        best, bdt = None, max_dt
        for j in (i - 1, i):
            if 0 <= j < len(tb):
                dt = abs(tb[j] - ta)
                if dt <= bdt:
                    best, bdt = j, dt
        if best is not None:
            A.append(pa)
            B.append(pb[best])
    return np.asarray(A, dtype=np.float64), np.asarray(B, dtype=np.float64)


def solve_rig(tracks, ref=None, max_dt=0.02, min_pairs=30, gravities=None,
              ransac_threshold=0.03):
    """Solve every sensor's rigid transform into a reference sensor's frame.

    tracks: {sensor_id: [(t_seconds, center (3,)), ...]} — the wand pass.
    ref: reference sensor id (default: lowest id present).
    gravities: optional {sensor_id: view-frame gravity (down)}. When given, the
        whole solution is post-rotated by the REFERENCE sensor's leveling so the
        fine world comes out gravity-aligned (floor ~flat), matching the rough
        tier's frame — so a fine calib refines the rough one instead of snapping
        to a differently-oriented frame. Detect Floor then perfects the level.
    Returns {sensor_id: {"R": (3,3), "t": (3,), "rms": float, "pairs": int}},
    with the reference mapping to identity (or its leveling). Correspondences are
    solved OUTLIER-ROBUSTLY (solve_rigid_ransac): a few ball/leg mis-locks can't
    corrupt the rigid fit.

    Registration is GRAPH-BASED, not direct-to-reference: it builds a pairwise
    transform for EVERY co-visible sensor pair and chains them from the reference
    along a max-support spanning tree. This is what makes a 3+-camera RING work —
    a ball spot is usually seen by only 2 of N cameras, so a camera that rarely
    shares the ball with the reference DIRECTLY still registers by chaining
    through a neighbour it does share it with (s1 -> s2 -> ref). With a star
    topology (every camera co-visible with the ref) it reduces to the old
    direct solve. Sensors with no sufficiently-supported path to the reference
    are omitted.
    """
    if not tracks:
        return {}
    if ref is None:
        ref = min(tracks)
    sensors = [s for s in tracks if len(tracks[s]) > 0]
    # Pairwise relative transforms (robust). edges[(i, j)] maps sensor i's points
    # INTO sensor j's frame: X_j = R·X_i + t. Compute once per unordered pair and
    # store both directions (the inverse is exact).
    edges = {}
    for a in range(len(sensors)):
        for b in range(a + 1, len(sensors)):
            i, j = sensors[a], sensors[b]
            A, B = pair_tracks(tracks[i], tracks[j], max_dt=max_dt)
            if A.shape[0] < min_pairs:
                continue
            sol = solve_rigid_ransac(A, B, threshold=ransac_threshold,
                                     min_inliers=max(4, min_pairs // 2))
            if sol is None:                        # no clean consensus for i<->j
                continue
            R, t, rms, inliers = sol               # maps i -> j
            npairs = int(inliers.shape[0])
            edges[(i, j)] = (R, t, rms, npairs)
            edges[(j, i)] = (R.T, -R.T.dot(t), rms, npairs)   # j -> i (inverse)
    # Max-support spanning tree from the reference (greedy Prim's, always taking
    # the edge with the MOST inlier pairs so error accumulates least along a
    # chain). M[s] = (R, t) maps sensor s's points into the reference frame.
    out = {ref: {"R": np.eye(3), "t": np.zeros(3), "rms": 0.0,
                 "pairs": len(tracks[ref])}}
    M = {ref: (np.eye(3), np.zeros(3))}
    while True:
        best = None            # (npairs, u, R_u_ref, t_u_ref, rms) for unvisited u
        for (u, v), (R_uv, t_uv, rms, npairs) in edges.items():
            if v in M and u not in M:              # edge from unvisited u -> visited v
                Rv, tv = M[v]                      # v -> ref
                Ru = Rv.dot(R_uv)                  # u -> ref = (v->ref) ∘ (u->v)
                tu = Rv.dot(t_uv) + tv
                if best is None or npairs > best[0]:
                    best = (npairs, u, Ru, tu, rms)
        if best is None:
            break
        npairs, u, Ru, tu, rms = best
        M[u] = (Ru, tu)
        out[u] = {"R": Ru, "t": tu, "rms": rms, "pairs": npairs}
    if gravities is not None:
        L = level_rotation(gravities.get(ref, (0.0, -1.0, 0.0)))
        for s in out.values():
            s["R"] = L.dot(np.asarray(s["R"], dtype=np.float64))
            s["t"] = L.dot(np.asarray(s["t"], dtype=np.float64))
    return out


# --------------------------------------------------------------------------
# Frame-level collection (shared by scripts/calibrate_rig.py and the relay's
# viewer-driven calibration sessions). Frames come in as the raw per-sensor
# point clouds the relay unprojects (view frame, BEFORE any rig transform);
# the trackers gate out implausible frames and accumulate (time, point) tracks
# in the shape solve_rig()/solve_rough() consume.
# --------------------------------------------------------------------------

class BallTracker:
    """Accumulates per-sensor (time, ball-center) tracks for the Tier-2 wand
    pass. Each frame is gated before fitting:

      - point count must be plausible for the ball alone (a person in frame is
        tens of thousands of points; the ball's visible cap is tens..thousands
        depending on distance) — reject 'count';
      - the sphere fit must converge with a small residual (ToF noise is a few
        mm; a body part masquerading as foreground fits terribly) — reject 'fit'.

    Gates are deliberately loose defaults, tunable from the CLI/command.
    """

    def __init__(self, radius, min_points=40, max_points=8000,
                 max_fit_rms=0.012, min_aspect=0.5):
        self.radius = float(radius)
        self.min_points = int(min_points)
        self.max_points = int(max_points)
        self.max_fit_rms = float(max_fit_rms)
        self.min_aspect = float(min_aspect)
        self.tracks = {}            # sensor_id -> [(t_seconds, center (3,))]
        self.rejected = {}          # sensor_id -> {"count": n, "fit": n}
        self.last = {}              # sensor_id -> (center (3,), rms, n) latest ok

    def _reject(self, sensor_id, reason):
        r = self.rejected.setdefault(sensor_id, {"count": 0, "fit": 0})
        r[reason] += 1
        return reason

    def add(self, sensor_id, t_seconds, points):
        """Consider one frame. Returns 'ok', 'count' or 'fit'.

        The ball is SEGMENTED out of the (background-subtracted) foreground as
        the best spherical cluster, so the operator's body being in frame no
        longer kills the frame — see segment_ball()."""
        p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if p.shape[0] < self.min_points:
            return self._reject(sensor_id, "count")
        c, rms, n = segment_ball(p, self.radius, min_points=self.min_points,
                                 max_points=self.max_points,
                                 max_fit_rms=self.max_fit_rms,
                                 min_aspect=self.min_aspect)
        if c is None:
            return self._reject(sensor_id, "fit")
        self.tracks.setdefault(sensor_id, []).append((float(t_seconds), c))
        self.last[sensor_id] = (c, rms, n)
        return "ok"

    def counts(self):
        return {sid: len(track) for sid, track in self.tracks.items()}


class StationaryBallSampler:
    """Stop-and-go wand sampling for UNSYNCED / slow rigs.

    Continuous waving pairs each camera's ball centre by nearest timestamp, but
    with no hardware frame-sync (and a slow node) the cameras grab the ball at
    different instants — while it MOVES — so the paired 3D points are the ball at
    different physical positions (error = speed x time-skew, tens of mm on a
    Nano). Holding the ball STILL removes that error entirely: a stationary ball
    is in the same place no matter when each camera sampled it.

    So this watches each camera's detection settle: a camera is "still" only when
    its detection SPEED across the rolling `still_window` is under
    `max_still_speed` (measured by averaging the window's two halves, so ToF
    jitter is suppressed) and it has observed for at least `min_still_time`. A
    velocity gate (not a fixed displacement) means a slow transition between
    spots is rejected regardless of how full the window is. When a quorum of
    cameras is simultaneously still AND
    the ball has moved to a NEW spot since the last capture (>= `move_dist`), it
    commits ONE averaged sample per still camera under a shared capture id. Those
    ids act as exact correspondence keys (solve_rig pairs by them, no max_dt
    guesswork), and the per-window averaging also beats down ToF noise. The
    operator's loop is: move the orb, hold ~1 s, it captures, move again.

    LATE JOIN (the 3+-camera ring fix): the capture commits the instant the
    QUORUM (`min_still_sensors`, default 2) settles — but on an inward ring the
    cameras see the ball at different distances/noise levels and settle at
    different times, so the slowest camera was systematically excluded from
    every capture (it can only pair through captures it shares, so its solve
    edges starved at ~1/3 the capture rate and the graph never reached it).
    Now, while the ball is still HELD at the captured spot, any camera that
    settles within `late_join_window` seconds of the commit appends its own
    window-averaged sample under the SAME capture id — correct because a
    stationary ball is at one physical spot no matter when each camera sampled
    it (the whole premise of stop-and-go). The operator's cue: keep holding
    until every camera's marker confirms it joined (see capture_members()).
    """

    # A camera is "still" when its detection's SPEED across the window is under
    # max_still_speed (m/s) — a velocity gate, so it rejects a slow transition
    # between spots regardless of how full the window is, unlike a fixed
    # displacement threshold. still_radius is a secondary jitter cap.
    def __init__(self, radius, still_window=0.8, min_still_time=0.5,
                 max_still_speed=0.015, still_radius=0.010, move_dist=0.08,
                 min_still_sensors=2, min_samples=3, min_points=40,
                 max_points=8000, max_fit_rms=0.012, min_aspect=0.5,
                 late_join_window=2.5):
        self.radius = float(radius)
        self.still_window = float(still_window)
        self.min_still_time = float(min_still_time)
        self.max_still_speed = float(max_still_speed)
        self.still_radius = float(still_radius)
        self.move_dist = float(move_dist)
        self.min_still_sensors = int(min_still_sensors)
        self.late_join_window = float(late_join_window)
        self.min_samples = int(min_samples)
        self.min_points = int(min_points)
        self.max_points = int(max_points)
        self.max_fit_rms = float(max_fit_rms)
        self.min_aspect = float(min_aspect)
        self._lock = threading.Lock()
        self.tracks = {}            # sid -> [(capture_id, center)]
        self.buffers = {}           # sid -> deque[(t, center)]
        self.still = {}             # sid -> bool (latest)
        self.last = {}              # sid -> (center, rms, n) latest detection
        self.captured_centers = {}  # sid -> center at the last committed capture
        self.captures = 0
        self.state = "armed"        # "armed" (ready) | "captured" (await move)
        self._capture_time = None   # t_seconds of the last commit (late join)
        self.rejected = {}

    def _reject(self, sid, reason):
        r = self.rejected.setdefault(sid, {"count": 0, "fit": 0})
        r[reason] += 1
        return reason

    def add(self, sensor_id, t_seconds, points):
        p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if p.shape[0] < self.min_points:
            with self._lock:
                self.still[sensor_id] = False
            return self._reject(sensor_id, "count")
        c, rms, n = segment_ball(p, self.radius, min_points=self.min_points,
                                 max_points=self.max_points,
                                 max_fit_rms=self.max_fit_rms,
                                 min_aspect=self.min_aspect)
        if c is None:
            with self._lock:
                self.still[sensor_id] = False
            return self._reject(sensor_id, "fit")
        with self._lock:
            self.last[sensor_id] = (c, rms, n)
            buf = self.buffers.setdefault(sensor_id, deque())
            buf.append((float(t_seconds), c))
            while buf and t_seconds - buf[0][0] > self.still_window:
                buf.popleft()
            self.still[sensor_id] = self._is_still(buf)
            self._try_capture(float(t_seconds))
            return "ok"

    def _is_still(self, buf):
        if len(buf) < self.min_samples:
            return False
        if buf[-1][0] - buf[0][0] < self.min_still_time:
            return False
        pts = np.array([c for _, c in buf])
        ts = np.array([t for t, _ in buf])
        # SPEED gate: compare the mean position (and mean time) of the first half
        # of the window to the second half, and divide displacement by the time
        # baseline → a velocity. Averaging each half suppresses per-frame ToF
        # jitter, so this measures systematic MOTION; dividing by the ACTUAL
        # baseline makes it duration-independent, so a slow transition between
        # spots is rejected even on a short/partial window (a fixed-displacement
        # threshold let it through as the window filled — the "it grabbed while I
        # was still moving" bug).
        half = max(1, len(pts) // 2)
        drift = float(np.linalg.norm(
            pts[:half].mean(axis=0) - pts[half:].mean(axis=0)))
        dt = float(ts[half:].mean() - ts[:half].mean())
        if dt <= 1e-6 or drift / dt > self.max_still_speed:
            return False
        # Secondary jitter cap so a single glitchy frame can't pass as still.
        spread = float(np.linalg.norm(pts - pts.mean(axis=0), axis=1).max())
        return spread < self.still_radius

    def _window_center(self, sid):
        buf = self.buffers.get(sid)
        if not buf:
            return None
        return np.array([c for _, c in buf]).mean(axis=0)

    def _try_capture(self, t_seconds):
        """Global state machine (called under the lock). One capture per hold:
        commit when a quorum is still, let slower cameras LATE-JOIN the same
        capture while the ball is still held there, then wait for the ball to
        move away before arming the next one."""
        still_sensors = [s for s, v in self.still.items() if v]
        if self.state == "armed":
            if len(still_sensors) >= self.min_still_sensors:
                cid = float(self.captures + 1)
                self.captured_centers = {}
                for s in still_sensors:
                    ctr = self._window_center(s)
                    if ctr is None:
                        continue
                    self.tracks.setdefault(s, []).append((cid, ctr))
                    self.captured_centers[s] = ctr
                self.captures += 1
                self.state = "captured"
                self._capture_time = t_seconds
            return
        # captured: (1) LATE JOIN — a camera that settles shortly after the
        # commit appends its sample under the SAME capture id (the ball hasn't
        # moved: a captured sensor spotting >= move_dist motion re-arms below,
        # which ends the join window). Gate on a FRESH buffer so a camera whose
        # frames stopped (occlusion sets still=False, but a dead node freezes
        # its last flag) can't join with a stale window.
        if (self._capture_time is not None and
                t_seconds - self._capture_time <= self.late_join_window):
            cid = float(self.captures)
            for s in still_sensors:
                if s in self.captured_centers:
                    continue
                buf = self.buffers.get(s)
                if not buf or t_seconds - buf[-1][0] > self.still_window:
                    continue
                ctr = self._window_center(s)
                if ctr is None:
                    continue
                self.tracks.setdefault(s, []).append((cid, ctr))
                self.captured_centers[s] = ctr
        # (2) re-arm once the ball moved away from the captured spot.
        for s, cap in self.captured_centers.items():
            cur = self.last.get(s)
            if cur is not None and \
                    np.linalg.norm(cur[0] - cap) >= self.move_dist:
                self.state = "armed"
                self.captured_centers = {}
                break

    def counts(self):
        with self._lock:
            return {sid: len(t) for sid, t in self.tracks.items()}

    def capture_members(self):
        """Sensors whose sample is committed into the CURRENT capture (empty
        once the ball moves away and the sampler re-arms). Drives the viewer's
        per-camera 'your sample is in' confirmation — the operator holds the
        spot until every camera that can see the ball appears here."""
        with self._lock:
            if self.state != "captured":
                return set()
            return set(self.captured_centers)


class CentroidTracker:
    """Accumulates per-sensor (time, foreground-centroid) tracks for the Tier-1
    rough pass. The landmark is the operator's body (after background
    subtraction), so the only gate is 'enough points to be a person'."""

    def __init__(self, min_points=300):
        self.min_points = int(min_points)
        self.tracks = {}            # sensor_id -> [(t_seconds, centroid (3,))]

    def add(self, sensor_id, t_seconds, points):
        p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if p.shape[0] < self.min_points:
            return "count"
        self.tracks.setdefault(sensor_id, []).append(
            (float(t_seconds), p.mean(axis=0)))
        return "ok"

    def counts(self):
        return {sid: len(track) for sid, track in self.tracks.items()}


# --------------------------------------------------------------------------
# Tier-1 rough solve: per-camera IMU roll/pitch (leveling) + body-centroid
# track match for yaw/XY (+ relative height). See docs/rig_calibration.md.
# --------------------------------------------------------------------------

def level_rotation(gravity_view):
    """Rotation taking a measured view-frame gravity (down) unit vector onto
    world down (0,-1,0) — the roll/pitch part of a sensor's pose, straight from
    its IMU. Returns identity for a degenerate input."""
    g = np.asarray(gravity_view, dtype=np.float64).reshape(3)
    n = np.linalg.norm(g)
    if n < 1e-9:
        return np.eye(3)
    g = g / n
    d = np.array([0.0, -1.0, 0.0])
    v = np.cross(g, d)
    c = float(g.dot(d))
    if c < -1.0 + 1e-9:                  # g points straight UP: 180° roll about Z
        return np.diag([-1.0, -1.0, 1.0])
    vx = np.array([[0.0, -v[2], v[1]],
                   [v[2], 0.0, -v[0]],
                   [-v[1], v[0], 0.0]])
    return np.eye(3) + vx + vx.dot(vx) * (1.0 / (1.0 + c))


def solve_yaw_translation(A, B):
    """Best yaw (rotation about +Y) + translation mapping A onto B (N,3 each,
    already leveled). Restricting the rotation to yaw is what makes centroid
    tracks usable: the centroid is biased toward each camera by roughly half
    the body depth, and a full 3D Kabsch would convert that bias into a bogus
    tilt — leveling comes from the IMU instead, which measures it directly.
    Returns (R (3,3), t (3,), rms)."""
    A = np.asarray(A, dtype=np.float64).reshape(-1, 3)
    B = np.asarray(B, dtype=np.float64).reshape(-1, 3)
    ca = A.mean(axis=0)
    cb = B.mean(axis=0)
    a = A - ca
    b = B - cb
    # R_y(phi): x' = c·x + s·z ; z' = -s·x + c·z. Maximise sum(b · R a).
    C = float(np.sum(a[:, 0] * b[:, 0] + a[:, 2] * b[:, 2]))
    S = float(np.sum(a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2]))
    phi = np.arctan2(S, C)
    c, s = np.cos(phi), np.sin(phi)
    R = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    t = cb - R.dot(ca)
    res = A.dot(R.T) + t - B
    rms = float(np.sqrt(np.mean(np.sum(res ** 2, axis=1))))
    return R, t, rms


def solve_rough(tracks, gravities, ref=None, max_dt=0.05, min_pairs=15):
    """Tier-1 rough rig solve (zero props, ~5-10 cm expected).

    tracks: {sensor_id: [(t_seconds, centroid (3,)), ...]} — the operator's
        foreground-centroid track per sensor (walk a small "L").
    gravities: {sensor_id: (gx,gy,gz)} — view-frame gravity per sensor (IMU).

    Per sensor: level by its own gravity (roll/pitch), then solve yaw + XYZ
    translation against the reference sensor's leveled track. The world frame
    is the REFERENCE sensor's LEVELED frame, so the floor comes out flat by
    construction (the reference maps by its own leveling, not identity).
    Returns the same shape as solve_rig(); sensors with too few matched pairs
    are omitted.
    """
    if not tracks:
        return {}
    if ref is None:
        ref = min(tracks)
    levels = {sid: level_rotation(gravities.get(sid, (0.0, -1.0, 0.0)))
              for sid in tracks}
    leveled = {sid: [(t, levels[sid].dot(c)) for t, c in track]
               for sid, track in tracks.items()}
    out = {ref: {"R": levels[ref], "t": np.zeros(3), "rms": 0.0,
                 "pairs": len(tracks[ref])}}
    for sid, track in leveled.items():
        if sid == ref:
            continue
        A, B = pair_tracks(track, leveled[ref], max_dt=max_dt)
        if A.shape[0] < min_pairs:
            continue
        R_yaw, t, rms = solve_yaw_translation(A, B)
        out[sid] = {"R": R_yaw.dot(levels[sid]), "t": t, "rms": rms,
                    "pairs": int(A.shape[0])}
    return out


# --------------------------------------------------------------------------
# Skeleton-based alignment ("skeleton" tier, docs/skeleton_pose.md). A pose
# model on each node turns the operator into ~17 named 3D landmarks per frame
# — unlike the body CENTROID (biased toward each camera by half the body
# depth), a named joint is semantically the SAME physical point from every
# viewpoint, so joints give dense true 3D<->3D correspondences and support a
# full 3D Kabsch solve (no yaw-only restriction, no IMU dependency).
# Expected accuracy ~2-5 cm (2D keypoint jitter + surface-vs-joint-center
# depth), i.e. a better ROUGH tier; the wand pass remains the ~mm answer.
# --------------------------------------------------------------------------

class JointTracker:
    """Accumulates per-sensor, PER-JOINT (time, 3D point) tracks from pose
    keypoints already unprojected into each sensor's view frame."""

    def __init__(self, min_conf=0.35):
        self.min_conf = float(min_conf)
        self.tracks = {}      # sensor_id -> {joint_id: [(t, p (3,))]}

    def add(self, sensor_id, t_seconds, joints):
        """joints: iterable of (joint_id, p (3,), conf). Low-confidence or
        depth-less (all-zero) joints are skipped. Returns kept count."""
        per = self.tracks.setdefault(sensor_id, {})
        kept = 0
        for jid, p, conf in joints:
            if conf < self.min_conf:
                continue
            p = np.asarray(p, dtype=np.float64).reshape(3)
            if not np.any(p):
                continue
            per.setdefault(int(jid), []).append((float(t_seconds), p))
            kept += 1
        return kept

    def counts(self):
        """Total joint samples per sensor (for progress display)."""
        return {sid: sum(len(tr) for tr in per.values())
                for sid, per in self.tracks.items()}


def solve_skeleton(tracks, ref=None, max_dt=0.05, min_pairs=60,
                   gravities=None):
    """Solve every sensor's rigid transform into the reference sensor's frame
    from matched per-joint tracks.

    tracks: {sensor_id: {joint_id: [(t, p), ...]}} (JointTracker.tracks).
    gravities: optional {sensor_id: view-frame gravity (down)}. When given, the
        whole solution is post-rotated by the REFERENCE sensor's leveling so a
        tilted or vertically mounted reference camera produces an upright world
        frame (matching solve_rig and solve_rough).
    Correspondences are paired per joint by nearest timestamp, then stacked
    across all joints into one closed-form solve_rigid per sensor. Returns the
    solve_rig()-shaped dict; sensors with < min_pairs total matched joint
    samples are omitted.
    """
    if not tracks:
        return {}
    if ref is None:
        ref = min(tracks)
    ref_joints = tracks[ref]
    out = {ref: {"R": np.eye(3), "t": np.zeros(3), "rms": 0.0,
                 "pairs": sum(len(tr) for tr in ref_joints.values())}}
    for sid, per in tracks.items():
        if sid == ref:
            continue
        A_all, B_all = [], []
        for jid, track in per.items():
            ref_track = ref_joints.get(jid)
            if not ref_track:
                continue
            A, B = pair_tracks(track, ref_track, max_dt=max_dt)
            if A.shape[0]:
                A_all.append(A)
                B_all.append(B)
        if not A_all:
            continue
        A = np.vstack(A_all)
        B = np.vstack(B_all)
        if A.shape[0] < min_pairs:
            continue
        R, t, rms = solve_rigid(A, B)
        out[sid] = {"R": R, "t": t, "rms": rms, "pairs": int(A.shape[0])}
    if gravities is not None:
        L = level_rotation(gravities.get(ref, (0.0, -1.0, 0.0)))
        for s in out.values():
            s["R"] = L.dot(np.asarray(s["R"], dtype=np.float64))
            s["t"] = L.dot(np.asarray(s["t"], dtype=np.float64))
    return out


# --------------------------------------------------------------------------
# Per-sensor floor leveling ("floor" tier). One rigid transform can only
# flatten ONE plane — with several uncalibrated (or IMU-rough-aligned)
# cameras, each cloud carries its own floor tilt, so making every cloud sit
# flush on the world floor requires a per-sensor correction folded into the
# rig calibration. Each sensor's floor plane is fitted in its own cloud and a
# correction (rotate its floor normal onto +Y about the floor centroid, then
# shift to one common height) is composed onto that sensor's existing rig
# transform (identity if uncalibrated). This levels roll/pitch/height per
# camera; yaw/XY still come from the rough/fine solves.
# NOTE: on a FINE (wand) calibrated rig the floors are already coplanar to
# ~mm — re-leveling per sensor there can only degrade the mm registration, so
# it's meant for uncalibrated/rough rigs (the viewer gates accordingly).
# --------------------------------------------------------------------------

class FloorSampler:
    """Accumulates a bounded per-sensor sample of RAW view-frame points for
    the floor fit (per-frame subsample, hard cap per sensor)."""

    def __init__(self, per_frame=4000, cap=80000):
        self.per_frame = int(per_frame)
        self.cap = int(cap)
        self.samples = {}           # sensor_id -> [np (n,3), ...]
        self._totals = {}

    def add(self, sensor_id, t_seconds, points):
        p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if p.shape[0] == 0:
            return "count"
        if self._totals.get(sensor_id, 0) >= self.cap:
            return "full"
        if p.shape[0] > self.per_frame:
            idx = np.linspace(0, p.shape[0] - 1, self.per_frame).astype(int)
            p = p[idx]
        self.samples.setdefault(sensor_id, []).append(p)
        self._totals[sensor_id] = self._totals.get(sensor_id, 0) + p.shape[0]
        return "ok"

    def counts(self):
        return dict(self._totals)

    def stacked(self):
        return {sid: np.vstack(chunks) for sid, chunks in self.samples.items()}


def _fit_plane_ols(pts):
    """Orthogonal least-squares plane (unit normal, centroid) or (None, None)
    if fewer than 3 points or degenerate/collinear."""
    if pts.shape[0] < 3:
        return None, None
    c = pts.mean(axis=0)
    d = pts - c
    evals, V = np.linalg.eigh(d.T.dot(d))
    if not (evals[1] > 1e-10 and np.isfinite(evals[2])):
        return None, None
    n = V[:, 0]
    nn = np.linalg.norm(n)
    if nn < 1e-12:
        return None, None
    return n / nn, c


def _lowest_supported_height(proj):
    """Histogram `proj` (128 bins) to find the lowest elevation with real
    point support, ignoring isolated stray outliers below the floor while still
    catching tilted floors spread across adjacent thin bins."""
    h_min = float(proj.min())
    h_max = float(proj.max())
    if h_max <= h_min + 1e-3:
        return h_min
    nb = 128
    bin_h = (h_max - h_min) / nb
    hist, _ = np.histogram(proj, bins=nb, range=(h_min, h_max))
    min_support = max(10.0, proj.shape[0] * 0.01)
    win_bins = max(1, min(8, int(round(0.06 / bin_h))))
    win_sum = 0
    for b in range(nb):
        win_sum += int(hist[b])
        if b >= win_bins:
            win_sum -= int(hist[b - win_bins])
        if hist[b] >= min_support:
            return h_min + (b + 0.5) * bin_h
        if win_sum >= min_support:
            start = max(0, b - win_bins + 1)
            while start < b and hist[start] == 0:
                start += 1
            return h_min + (start + 0.5) * bin_h
    return h_min


def fit_floor(points, up_hint, band=0.35, refine_tol=0.025, min_inliers=300,
              max_tilt_deg=40.0, min_inlier_frac=0.2, iters=250,
              max_ransac_points=6000, seed=0):
    """Fit the floor plane in a cloud via lower-bounded height gating, RANSAC,
    and orthogonal least-squares refinement (matching the viewer's
    floor_detector.js). Returns (normal (3,), centroid (3,), rms, inliers) with
    the normal oriented along `up_hint`, or (None, None, None, 0) if no
    credible floor plane lies within `max_tilt_deg` of `up_hint`."""
    W = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if W.shape[0] == 0:
        return None, None, None, 0
    finite = np.all(np.isfinite(W), axis=1)
    if not np.all(finite):
        W = W[finite]
    if W.shape[0] < min_inliers:
        return None, None, None, 0

    u = np.asarray(up_hint, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(u)):
        u = np.array([0.0, 1.0, 0.0])
    n_u = np.linalg.norm(u)
    u = np.array([0.0, 1.0, 0.0]) if n_u < 1e-9 else u / n_u
    min_dot = float(np.cos(np.radians(max_tilt_deg)))

    proj = W.dot(u)
    lvl = _lowest_supported_height(proj)
    gate = (proj >= lvl - refine_tol * 3.0) & (proj <= lvl + band)
    G = W[gate]
    if G.shape[0] < min(min_inliers, 50):
        return None, None, None, 0

    if max_ransac_points > 0 and G.shape[0] > max_ransac_points:
        idx = np.linspace(0, G.shape[0] - 1, max_ransac_points).astype(np.int64)
        Rpts = G[idx]
    else:
        Rpts = G

    rn = Rpts.shape[0]
    rng = np.random.RandomState(seed)
    best_n = None
    best_d = 0.0
    best_cnt = 0
    for _ in range(int(iters)):
        tri = rng.choice(rn, 3, replace=False)
        a, b, c_pt = Rpts[tri[0]], Rpts[tri[1]], Rpts[tri[2]]
        n = np.cross(b - a, c_pt - a)
        ln = float(np.linalg.norm(n))
        if ln < 1e-6:
            continue
        n = n / ln
        du = float(n.dot(u))
        if du < 0.0:
            n = -n
            du = -du
        if du < min_dot:
            continue
        d = -float(n.dot(a))
        cnt = int(np.count_nonzero(np.abs(Rpts.dot(n) + d) < refine_tol))
        if cnt > best_cnt:
            best_cnt = cnt
            best_n = n
            best_d = d

    if best_n is None:
        return None, None, None, 0

    g_mask = np.abs(G.dot(best_n) + best_d) < refine_tol
    if int(np.count_nonzero(g_mask)) < max(3, G.shape[0] * min_inlier_frac):
        return None, None, None, 0

    n, c = _fit_plane_ols(G[g_mask])
    if n is None:
        return None, None, None, 0
    if n.dot(u) < 0.0:
        n = -n
    if float(n.dot(u)) < min_dot:
        return None, None, None, 0

    # Refine across all valid points so a tilted floor rising above `band`
    # contributes its full baseline.
    for _ in range(2):
        w_mask = np.abs((W - c).dot(n)) < refine_tol
        P = W[w_mask]
        n2, c2 = _fit_plane_ols(P)
        if n2 is None:
            break
        if n2.dot(u) < 0.0:
            n2 = -n2
        if float(n2.dot(u)) < min_dot:
            break
        n, c = n2, c2

    P = W[np.abs((W - c).dot(n)) < refine_tol]
    if P.shape[0] < min_inliers:
        return None, None, None, 0
    g_inl = int(np.count_nonzero(np.abs((G - c).dot(n)) < refine_tol))
    if g_inl < max(3, G.shape[0] * min_inlier_frac):
        return None, None, None, 0
    rms = float(np.sqrt(np.mean(((P - c).dot(n)) ** 2)))
    return n, c, rms, int(P.shape[0])


def fit_floor_at_seed(points, seed_point, camera_origin=(0.0, 0.0, 0.0),
                      up_hint=None, radii=(0.45, 0.85), refine_tol=0.025,
                      seed_tol=0.05, min_local_inliers=25, min_inliers=80,
                      min_local_frac=0.2, iters=250, seed=0):
    """Fit the dominant plane passing near a user-picked 3D `seed_point` (no
    IMU tilt rejection). Searches a local sphere around the seed, refines over
    all coplanar points in `points` while keeping the seed on the plane, and
    orients the normal toward `camera_origin` (the camera sits above the floor).
    Returns (normal (3,), centroid (3,), rms, inliers) or (None, None, None, 0).
    """
    W = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    s = np.asarray(seed_point, dtype=np.float64).reshape(3)
    if W.shape[0] == 0 or not np.all(np.isfinite(s)):
        return None, None, None, 0
    finite = np.all(np.isfinite(W), axis=1)
    if not np.all(finite):
        W = W[finite]
    if W.shape[0] < min_inliers:
        return None, None, None, 0

    d2 = np.sum((W - s) ** 2, axis=1)
    rng = np.random.RandomState(seed)
    best_n = None
    best_c = None
    for rad in radii:
        L = W[d2 <= float(rad) ** 2]
        if L.shape[0] < min_local_inliers:
            continue
        if L.shape[0] > 4000:
            idx = np.linspace(0, L.shape[0] - 1, 4000).astype(np.int64)
            Rpts = L[idx]
        else:
            Rpts = L
        rn = Rpts.shape[0]
        bn = None
        bd = 0.0
        bcnt = 0
        for _ in range(int(iters)):
            tri = rng.choice(rn, 3, replace=False)
            a, b, c_pt = Rpts[tri[0]], Rpts[tri[1]], Rpts[tri[2]]
            n = np.cross(b - a, c_pt - a)
            ln = float(np.linalg.norm(n))
            if ln < 1e-6:
                continue
            n = n / ln
            d = -float(n.dot(a))
            if abs(float(n.dot(s)) + d) > seed_tol:
                continue
            cnt = int(np.count_nonzero(np.abs(Rpts.dot(n) + d) < refine_tol))
            if cnt > bcnt:
                bcnt = cnt
                bn = n
                bd = d
        if bn is None:
            continue
        l_mask = np.abs(L.dot(bn) + bd) < refine_tol
        l_cnt = int(np.count_nonzero(l_mask))
        if l_cnt < max(min_local_inliers, L.shape[0] * min_local_frac):
            continue
        n1, c1 = _fit_plane_ols(L[l_mask])
        if n1 is None or abs(float((s - c1).dot(n1))) > seed_tol * 1.5:
            continue
        best_n, best_c = n1, c1
        break

    if best_n is None:
        return None, None, None, 0

    n, c = best_n, best_c
    for _ in range(2):
        P = W[np.abs((W - c).dot(n)) < refine_tol]
        n2, c2 = _fit_plane_ols(P)
        if n2 is None:
            break
        if abs(float((s - c2).dot(n2))) > seed_tol * 1.5:
            break
        n, c = n2, c2

    P = W[np.abs((W - c).dot(n)) < refine_tol]
    if P.shape[0] < min_inliers:
        return None, None, None, 0

    # Orient normal toward the camera (always on the upper side of the floor).
    oriented = False
    if camera_origin is not None:
        cam = np.asarray(camera_origin, dtype=np.float64).reshape(3)
        if np.all(np.isfinite(cam)):
            dc = float((cam - c).dot(n))
            if abs(dc) > 1e-3:
                if dc < 0.0:
                    n = -n
                oriented = True
    if not oriented and up_hint is not None:
        u = np.asarray(up_hint, dtype=np.float64).reshape(3)
        if np.all(np.isfinite(u)) and float(n.dot(u)) < 0.0:
            n = -n

    rms = float(np.sqrt(np.mean(((P - c).dot(n)) ** 2)))
    return n, c, rms, int(P.shape[0])


def solve_floor_level(samples, up_hints, rig=None, ref=None, seeds=None,
                      initial_rotations=None, target_y=None):
    """Per-sensor floor leveling composed onto an existing rig solution.

    samples:  {sensor_id: (N,3) RAW view-frame points} (floor in view!).
    up_hints: {sensor_id: up unit vector in each sensor's starting frame (R0)}
              (e.g. -R0·gravity_i; missing -> (0,1,0)).
    rig:      existing {sensor_id: {"R","t",...}} or None (uncalibrated).
    seeds:    optional {sensor_id: (x,y,z)} user-picked floor points in RAW
              view frame. When provided, only seeded sensors are fitted (via
              fit_floor_at_seed, without IMU tilt gating); others stay as-is.
    initial_rotations: optional {sensor_id: 0|90|180|270} CW roll applied as
              R0 for sensors NOT yet in `rig`, so a vertical camera unrolls
              about its own optical axis before the small pitch/roll correction.
    target_y: optional common world floor height (e.g. 0.0). When None, keeps
              the reference sensor's fitted floor centroid Y.

    Returns the merged solution dict; "rms" is the plane-fit rms and "pairs"
    the inlier count for floor-levelled sensors.
    """
    from node import camera_modes
    rig = rig or {}
    init_rots = initial_rotations or {}
    fits = {}
    for sid, pts in samples.items():
        if seeds is not None and sid not in seeds:
            continue
        prev = rig.get(sid)
        if prev is not None:
            R0 = np.asarray(prev["R"], dtype=np.float64)
            t0 = np.asarray(prev["t"], dtype=np.float64)
        else:
            rot = init_rots.get(sid, 0)
            R0 = np.asarray(camera_modes.roll_matrix_view(rot),
                            dtype=np.float64)
            t0 = np.zeros(3)
        W = np.asarray(pts, dtype=np.float64).dot(R0.T) + t0
        hint = up_hints.get(sid, (0.0, 1.0, 0.0))
        if seeds is not None:
            seed_raw = np.asarray(seeds[sid], dtype=np.float64).reshape(3)
            seed_w = R0.dot(seed_raw) + t0
            n, c, rms, inliers = fit_floor_at_seed(
                W, seed_w, camera_origin=t0, up_hint=hint)
        else:
            n, c, rms, inliers = fit_floor(W, hint)
        if n is None:
            continue
        fits[sid] = (R0, t0, n, c, rms, inliers)
    if not fits:
        return {}
    if ref is None or ref not in fits:
        ref = min(fits)
    h = float(target_y) if target_y is not None else float(fits[ref][3][1])
    up = np.array([0.0, 1.0, 0.0])
    out = dict(rig)                          # unsolved sensors keep old entries
    for sid, (R0, t0, n, c, rms, inliers) in fits.items():
        # Correction about the floor centroid: x' = Rc·(x - c) + c + dy.
        v = np.cross(n, up)
        cos = float(n.dot(up))
        if cos < -1.0 + 1e-9:
            Rc = np.diag([-1.0, -1.0, 1.0])
        else:
            vx = np.array([[0.0, -v[2], v[1]],
                           [v[2], 0.0, -v[0]],
                           [-v[1], v[0], 0.0]])
            Rc = np.eye(3) + vx + vx.dot(vx) * (1.0 / (1.0 + cos))
        dy = np.array([0.0, h - c[1], 0.0])
        out[sid] = {"R": Rc.dot(R0),
                    "t": Rc.dot(t0 - c) + c + dy,
                    "rms": rms, "pairs": inliers}
    return out


# --------------------------------------------------------------------------
# rig_calib.json I/O — the file the calibration writes and the relay applies.
# Per sensor: R (3x3, row-major nested lists), t (metres), rms, pairs; plus
# tier ("fine" | "rough"), reference sensor id and the ball radius used.
# --------------------------------------------------------------------------

def rig_to_dict(solution, tier, ref, ball_radius=None):
    sensors = {}
    for sid, s in solution.items():
        sensors[str(int(sid))] = {
            "R": np.asarray(s["R"], dtype=float).reshape(3, 3).tolist(),
            "t": np.asarray(s["t"], dtype=float).reshape(3).tolist(),
            "rms": float(s["rms"]),
            "pairs": int(s["pairs"]),
        }
    out = {"version": 1, "tier": tier, "ref": int(ref), "sensors": sensors}
    if ball_radius is not None:
        out["ball_radius"] = float(ball_radius)
    return out


def save_rig_calib(path, solution, tier, ref, ball_radius=None):
    with open(path, "w") as f:
        json.dump(rig_to_dict(solution, tier, ref, ball_radius), f, indent=2)
        f.write("\n")


def load_rig_calib(path):
    """Load rig_calib.json -> ({sensor_id: (R (3,3) f32, t (3,) f32)}, meta).
    meta echoes tier/ref/ball_radius plus per-sensor rms/pairs for display."""
    with open(path) as f:
        data = json.load(f)
    transforms = {}
    meta = {"tier": data.get("tier"), "ref": data.get("ref"),
            "ball_radius": data.get("ball_radius"), "sensors": {}}
    for sid_str, s in data.get("sensors", {}).items():
        sid = int(sid_str)
        R = np.asarray(s["R"], dtype=np.float32).reshape(3, 3)
        t = np.asarray(s["t"], dtype=np.float32).reshape(3)
        transforms[sid] = (R, t)
        meta["sensors"][sid] = {"rms": float(s.get("rms", 0.0)),
                                "pairs": int(s.get("pairs", 0))}
    return transforms, meta
