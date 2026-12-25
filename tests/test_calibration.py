"""Headless tests for central/calibration.py (the wand-calibration math).

Synthetic ground truth throughout: random rigid transforms per sensor, a smooth
random ball trajectory, camera-facing sphere caps with depth-like noise. The
solver must recover each transform to millimetres/fractions of a degree.
Run: python3 -m tests.test_calibration
"""

import numpy as np

from central.calibration import (fit_sphere, pair_tracks, solve_rigid,
                                 solve_rig, segment_ball,
                                 StationaryBallSampler)

RNG = np.random.RandomState(7)
BALL_R = 0.05  # 10 cm ball


def random_rotation():
    q = RNG.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def sphere_cap(center, radius, view_origin, n=400, noise=0.002):
    """Points on the sphere cap FACING view_origin, +/- depth-ish noise."""
    to_cam = view_origin - center
    to_cam = to_cam / np.linalg.norm(to_cam)
    pts = []
    while len(pts) < n:
        v = RNG.normal(size=3)
        v /= np.linalg.norm(v)
        if v.dot(to_cam) > 0.15:              # visible hemisphere-ish
            pts.append(center + v * radius)
    pts = np.array(pts)
    return pts + RNG.normal(scale=noise, size=pts.shape)


def trajectory(n=120):
    """A smooth wandering path through a ~1.5 m capture volume."""
    t = np.linspace(0, 6 * np.pi, n)
    return np.stack([
        0.6 * np.sin(t * 0.7) + 0.1 * np.sin(t * 2.3),
        0.4 * np.sin(t * 1.1) + 1.0,
        0.6 * np.cos(t * 0.9) + 0.1 * np.cos(t * 3.1),
    ], axis=1)


def test_fit_sphere():
    center = np.array([0.2, -0.1, 1.8])
    pts = sphere_cap(center, BALL_R, view_origin=np.zeros(3))
    c, rms = fit_sphere(pts, BALL_R)
    err = np.linalg.norm(c - center)
    assert err < 0.004, "sphere center off by %.4f m" % err
    assert rms < 0.01
    # Degenerate input is refused, not crashed on.
    c2, _ = fit_sphere(pts[:3], BALL_R)
    assert c2 is None
    # Centroid alone would be biased toward the camera by ~r/2 — confirm the
    # fit beats it decisively (this is WHY we fit instead of averaging).
    centroid_err = np.linalg.norm(pts.mean(axis=0) - center)
    assert centroid_err > 3 * err
    print("fit_sphere: OK (err %.1f mm, centroid bias %.1f mm)"
          % (err * 1000, centroid_err * 1000))


def test_segment_ball():
    # The realistic wand-pass frame: the operator's BODY plus the ball, both in
    # the (background-subtracted) foreground. The old whole-cloud fit died on
    # this — the body's point count blew the gate. segment_ball must pull the
    # ball cluster out and ignore the body.
    center = np.array([0.35, 1.1, 1.9])
    ball = sphere_cap(center, BALL_R, view_origin=np.zeros(3), n=500)
    # A big blobby "body": a tall box of points well away from the ball so the
    # thin-stick gap is represented (no bridging points between them).
    body = np.column_stack([
        RNG.uniform(-0.25, 0.25, 9000),
        RNG.uniform(0.0, 1.7, 9000),
        RNG.uniform(2.3, 2.6, 9000),
    ])
    cloud = np.vstack([ball, body])
    RNG.shuffle(cloud)
    c, rms, n = segment_ball(cloud, BALL_R)
    assert c is not None, "ball not found in a body+ball foreground"
    err = np.linalg.norm(c - center)
    assert err < 0.006, "segmented ball center off by %.4f m" % err
    assert n >= 200 and n <= 900, "picked the wrong cluster (%d pts)" % n
    # A cloud that is ONLY the body has no ball -> honest miss, not a false lock.
    assert segment_ball(body, BALL_R)[0] is None
    # An elongated, ball-SIZED leg/arm fragment (a short cylinder shell) must be
    # rejected by the sphericity gate — this is the "lock jumps onto my leg" bug.
    axis = np.linspace(-0.18, 0.18, 600)              # ~36 cm long
    ang = RNG.uniform(0, 2 * np.pi, 600)
    leg = np.column_stack([
        BALL_R * np.cos(ang) + 0.9,
        axis + 1.0,                                    # long axis = vertical
        BALL_R * np.sin(ang) + 2.0,
    ]) + RNG.normal(scale=0.002, size=(600, 3))
    assert segment_ball(leg, BALL_R)[0] is None, "elongated leg passed as a ball"
    print("segment_ball: OK (err %.1f mm, %d ball pts of %d; leg rejected)"
          % (err * 1000, n, cloud.shape[0]))


def test_solve_rigid():
    R_true = random_rotation()
    t_true = np.array([0.4, -0.2, 2.5])
    A = RNG.uniform(-1, 1, size=(200, 3))
    B = A.dot(R_true.T) + t_true + RNG.normal(scale=0.001, size=(200, 3))
    R, t, rms = solve_rigid(A, B)
    assert np.linalg.norm(R - R_true) < 1e-2
    assert np.linalg.norm(t - t_true) < 2e-3
    assert rms < 3e-3
    print("solve_rigid: OK (rms %.1f mm)" % (rms * 1000))


def test_pair_tracks():
    pts = trajectory(50)
    ta = [(i / 30.0, pts[i]) for i in range(50)]
    tb = [(i / 30.0 + 0.004, pts[i] + 0.001) for i in range(0, 50, 2)]
    A, B = pair_tracks(ta, tb, max_dt=0.02)
    assert A.shape[0] >= 24                     # every other sample matched
    A2, B2 = pair_tracks(ta, [(9.0, np.zeros(3))], max_dt=0.02)
    assert A2.shape[0] == 0                     # nothing within max_dt
    print("pair_tracks: OK (%d pairs)" % A.shape[0])


def test_solve_rig_end_to_end():
    """Full synthetic wand pass: 3 sensors on a circle looking inward."""
    world_path = trajectory(150)                # ball centers, world frame
    times = np.arange(150) / 30.0
    # Sensor poses: on a 2.2 m circle, looking roughly at the centre.
    sensor_T = {}                               # world -> sensor_i
    for sid, ang in ((0, 0.0), (1, 2.1), (2, 4.2)):
        R = random_rotation()
        t = np.array([2.2 * np.cos(ang), RNG.uniform(-0.2, 0.2),
                      2.2 * np.sin(ang)])
        sensor_T[sid] = (R, t)

    tracks = {}
    for sid, (R, t) in sensor_T.items():
        cam_origin_world = -R.T.dot(t)          # camera position in world
        track = []
        for k in range(150):
            if sid == 2 and k % 3 == 0:
                continue                        # sensor 2 drops frames
            center_w = world_path[k]
            center_s = R.dot(center_w) + t      # ball center in sensor frame
            cap_w = sphere_cap(center_w, BALL_R,
                               view_origin=cam_origin_world, n=150)
            cap_s = cap_w.dot(R.T) + t
            c, _ = fit_sphere(cap_s, BALL_R)
            jitter = 0.001 * (sid + 1)          # per-sensor clock skew
            track.append((times[k] + jitter, c))
            del center_s
        tracks[sid] = track

    rig = solve_rig(tracks, ref=0)
    assert set(rig) == {0, 1, 2}
    for sid in (1, 2):
        R_est, t_est = rig[sid]["R"], rig[sid]["t"]
        # Ground truth sensor_i -> sensor_0: x0 = R01·xi + t01 with
        # R01 = R0·Ri^T, t01 = t0 - R01·ti.
        R0, t0 = sensor_T[0]
        Ri, ti = sensor_T[sid]
        R_true = R0.dot(Ri.T)
        t_true = t0 - R_true.dot(ti)
        rot_err = np.degrees(np.arccos(
            np.clip((np.trace(R_est.T.dot(R_true)) - 1) / 2, -1, 1)))
        t_err = np.linalg.norm(t_est - t_true)
        assert rot_err < 0.5, "sensor %d rotation off %.2f deg" % (sid, rot_err)
        assert t_err < 0.01, "sensor %d translation off %.1f mm" % (sid, t_err * 1000)
        print("solve_rig sensor %d: OK (rot %.3f deg, t %.1f mm, rms %.1f mm, "
              "%d pairs)" % (sid, rot_err, t_err * 1000,
                             rig[sid]["rms"] * 1000, rig[sid]["pairs"]))


def test_solve_rig_robust_to_outliers():
    """A fine pass WILL mis-lock occasionally (a leg instead of the ball). The
    plain Kabsch is wrecked by a handful of such pairs; the RANSAC solve must
    shrug them off and still recover the pose to millimetres."""
    world_path = trajectory(150)
    times = np.arange(150) / 30.0
    R_true = random_rotation()
    t_true = np.array([1.4, -0.1, 0.7])
    ref_track, bad_track = [], []
    for k in range(150):
        c_ref = world_path[k]
        c_bad = R_true.dot(c_ref) + t_true
        # 20% of sensor-1 frames are outliers: the lock was on a leg ~0.4-0.9 m
        # away from the true ball centre.
        if k % 5 == 0:
            c_bad = c_bad + RNG.uniform(-1, 1, 3) * 0.6
        ref_track.append((times[k], c_ref + RNG.normal(scale=0.001, size=3)))
        bad_track.append((times[k], c_bad + RNG.normal(scale=0.001, size=3)))
    rig = solve_rig({0: ref_track, 1: bad_track}, ref=0)
    assert 1 in rig, "robust solve dropped the sensor entirely"
    R_est, t_est = rig[1]["R"], rig[1]["t"]
    # solve_rig maps sensor1 -> ref(0). bad = R_true·ref + t_true, so the
    # sensor1->ref map is the INVERSE: (R_true^T, -R_true^T·t_true).
    R_map = R_true.T
    t_map = -R_true.T.dot(t_true)
    rot_err = np.degrees(np.arccos(
        np.clip((np.trace(R_est.T.dot(R_map)) - 1) / 2, -1, 1)))
    t_err = np.linalg.norm(t_est - t_map)
    assert rot_err < 0.6, "outliers corrupted rotation (%.2f deg)" % rot_err
    assert t_err < 0.012, "outliers corrupted translation (%.1f mm)" % (t_err * 1000)
    print("solve_rig robustness: OK (rot %.3f deg, t %.1f mm, %d/%d inliers)"
          % (rot_err, t_err * 1000, rig[1]["pairs"], len(bad_track)))


def test_stationary_sampler():
    """Stop-and-go sampling: hold the ball at several spots (still), moving
    between them. The sampler must commit ONE clean averaged sample per hold per
    camera, and solve_rig on those must recover the pose — even though the two
    cameras are sampled at DIFFERENT instants (the unsynced-rig case)."""
    R1 = random_rotation()
    t1 = np.array([1.2, -0.1, 0.5])
    poses = {0: (np.eye(3), np.zeros(3)), 1: (R1, t1)}
    holds = [np.array(h) for h in [
        (-0.4, 0.9, 0.1), (0.3, 1.1, -0.2), (0.0, 0.7, 0.3),
        (-0.2, 1.3, -0.1), (0.4, 0.8, 0.2), (-0.3, 1.0, -0.3)]]
    # Defaults: whole 0.8 s window must be still (< 8 mm) — so a slow transition
    # is NOT mistaken for a hold. Hold longer than the window below.
    s = StationaryBallSampler(BALL_R, move_dist=0.06, min_samples=3)

    def feed(center_w, t, jitter):
        for sid, (R, tt) in poses.items():
            cam = -R.T.dot(tt)
            cap = sphere_cap(center_w, BALL_R, view_origin=cam, n=200)
            cap = cap.dot(R.T) + tt + RNG.normal(scale=jitter, size=cap.shape)
            # unsynced: the two cameras are fed at slightly different times
            s.add(sid, t + 0.007 * sid, cap)

    t = 0.0
    for hi, h in enumerate(holds):
        for _ in range(32):                     # hold ~1.06 s (> still_window)
            feed(h, t, 0.0008)
            t += 0.033
        if hi + 1 < len(holds):                 # move to the next spot
            for f in range(6):
                feed(h + (holds[hi + 1] - h) * (f + 1) / 6.0, t, 0.001)
                t += 0.033

    assert s.captures >= 5, "only %d holds captured" % s.captures

    # A SLOW continuous drift (a deliberate transition between spots, ~2 cm/s)
    # must NOT be mistaken for a hold — the whole-window stillness test rejects
    # it. This is the "it grabbed while I was still moving" fix.
    s2 = StationaryBallSampler(BALL_R, move_dist=0.06, min_samples=3)
    t2 = 0.0
    for k in range(120):                        # ~4 s of continuous slow motion
        feed_center = np.array([-0.4 + 0.02 * t2, 1.0, 0.0])  # 2 cm/s
        for sid, (R, tt) in poses.items():
            cam = -R.T.dot(tt)
            cap = sphere_cap(feed_center, BALL_R, view_origin=cam, n=200)
            cap = cap.dot(R.T) + tt + RNG.normal(scale=0.0008, size=cap.shape)
            s2.add(sid, t2 + 0.007 * sid, cap)
        t2 += 0.033
    assert s2.captures == 0, "slow drift wrongly captured %d times" % s2.captures
    rig = solve_rig(s.tracks, ref=0, min_pairs=4)
    assert 1 in rig, "stationary solve dropped the sensor"
    R_map, t_map = R1.T, -R1.T.dot(t1)          # sensor1 -> ref is the inverse
    R_est, t_est = rig[1]["R"], rig[1]["t"]
    rot_err = np.degrees(np.arccos(
        np.clip((np.trace(R_est.T.dot(R_map)) - 1) / 2, -1, 1)))
    t_err = np.linalg.norm(t_est - t_map)
    assert rot_err < 1.0, "stationary rotation off %.2f deg" % rot_err
    assert t_err < 0.02, "stationary translation off %.1f mm" % (t_err * 1000)
    print("StationaryBallSampler: OK (%d holds, rot %.3f deg, t %.1f mm)"
          % (s.captures, rot_err, t_err * 1000))


def _ring_poses(n=3, radius=1.8, height=1.0):
    """n cameras on a circle, 360/n deg apart, looking inward: (R, t) with
    p_sensor = R·p_world + t (the convention the other tests use)."""
    poses = {}
    for i in range(n):
        th = 2 * np.pi * i / n
        c, s = np.cos(th), np.sin(th)
        R = np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])  # yaw
        cam_w = np.array([radius * np.sin(th), height, radius * np.cos(th)])
        poses[i] = (R, -R.dot(cam_w))
    return poses


def _run_ring_pass(late_join_window):
    """Feed a 3-camera 120-deg ring where sensor 2 settles LATE at every hold
    (the real-rig failure: per-camera distance/noise spreads settle times, so
    the quorum-2 commit fired before the slowest camera joined). Returns the
    sampler after 6 holds."""
    poses = _ring_poses()
    holds = [np.array(h) for h in [
        (-0.4, 0.9, 0.1), (0.3, 1.1, -0.2), (0.0, 0.7, 0.3),
        (-0.2, 1.3, -0.1), (0.4, 0.8, 0.2), (-0.3, 1.0, -0.3)]]
    s = StationaryBallSampler(BALL_R, move_dist=0.06, min_samples=3,
                              late_join_window=late_join_window)

    def feed(center_w, t, sensors):
        for sid in sensors:
            R, tt = poses[sid]
            cam = -R.T.dot(tt)
            cap = sphere_cap(center_w, BALL_R, view_origin=cam, n=200)
            cap = cap.dot(R.T) + tt + RNG.normal(scale=0.0008, size=cap.shape)
            s.add(sid, t + 0.007 * sid, cap)

    t = 0.0
    for hi, h in enumerate(holds):
        for f in range(60):                     # hold ~2 s
            # Sensor 2 "locks on" 0.5 s into the hold — its detections during
            # the approach lag behind (slower/noisier camera), so it settles
            # well after the quorum has already committed the capture.
            feed(h, t, sensors=(0, 1) if f < 15 else (0, 1, 2))
            t += 0.033
        if hi + 1 < len(holds):                 # move to the next spot
            for f in range(6):
                feed(h + (holds[hi + 1] - h) * (f + 1) / 6.0, t, (0, 1, 2))
                t += 0.033
    return s


def test_stationary_late_join():
    """A camera that settles AFTER the quorum commit must still land in the
    same capture (late join) — without it, a 3-camera inward ring starves the
    slow camera's solve edges and the fine pass can never register it (the
    'all three markers were green but s1/s2 kept at prior align' failure)."""
    # Old behaviour (no late join): sensor 2 misses every capture.
    s_old = _run_ring_pass(late_join_window=0.0)
    assert s_old.captures >= 5, "only %d holds captured" % s_old.captures
    n2_old = len(s_old.tracks.get(2, []))
    assert n2_old == 0, (
        "expected the late-settling camera to be starved without late join, "
        "got %d captures" % n2_old)

    # With late join: sensor 2 joins EVERY capture under the same ids.
    s = _run_ring_pass(late_join_window=2.5)
    assert s.captures >= 5, "only %d holds captured" % s.captures
    n2 = len(s.tracks.get(2, []))
    assert n2 == s.captures, (
        "late join incomplete: sensor 2 in %d/%d captures" % (n2, s.captures))
    ids0 = [cid for cid, _ in s.tracks[0]]
    ids2 = [cid for cid, _ in s.tracks[2]]
    assert set(ids2) <= set(ids0) and len(set(ids2)) == n2, \
        "late joins must reuse the committed capture ids"

    # The relay's stationary defaults (min_pairs=6) must now solve the ring.
    poses = _ring_poses()
    rig = solve_rig(s.tracks, ref=0, min_pairs=min(6, s.captures))
    for sid in (1, 2):
        assert sid in rig, "ring solve dropped sensor %d" % sid
        R_i, t_i = poses[sid]
        R0, t0 = poses[0]
        R_map = R0.dot(R_i.T)                   # sensor i -> sensor 0
        t_map = t0 - R_map.dot(t_i)
        rot_err = np.degrees(np.arccos(np.clip(
            (np.trace(rig[sid]["R"].T.dot(R_map)) - 1) / 2, -1, 1)))
        t_err = np.linalg.norm(rig[sid]["t"] - t_map)
        assert rot_err < 1.0, "s%d rotation off %.2f deg" % (sid, rot_err)
        assert t_err < 0.02, "s%d translation off %.1f mm" % (sid, t_err * 1e3)
    members = s.capture_members()
    assert members == {0, 1, 2} or s.state == "armed", \
        "capture_members should report every joined sensor while held"
    print("stationary late join: OK (%d holds, s2 %d->%d captures)"
          % (s.captures, n2_old, n2))


def test_segment_ball_on_stick_and_heavy_clutter():
    """Regression: a 10 cm radius ball mounted on a stick (or held near a body /
    160k noisy foreground) previously merged into the stick connected component
    or starved under stride subsampling, causing one camera to lose lock."""
    r10 = 0.10
    center = np.array([0.0, 1.1, -1.6])
    ball = sphere_cap(center, r10, view_origin=np.zeros(3), n=550, noise=0.003)
    # 2.5 cm diameter stick attached directly to the bottom of the ball
    sy = np.linspace(center[1] - r10, center[1] - r10 - 0.45, 180)
    sa = RNG.uniform(0, 2 * np.pi, 180)
    stick = np.column_stack([
        center[0] + 0.0125 * np.cos(sa),
        sy,
        center[2] + 0.0125 * np.sin(sa),
    ]) + RNG.normal(scale=0.003, size=(180, 3))
    body = np.column_stack([
        RNG.uniform(-0.35, 0.35, 20000),
        RNG.uniform(0.0, 1.70, 20000),
        RNG.uniform(-2.25, -1.95, 20000),
    ])
    wall = np.column_stack([
        RNG.uniform(-1.4, 1.4, 120000),
        RNG.uniform(0.0, 2.0, 120000),
        np.full(120000, -2.5) + RNG.normal(scale=0.004, size=120000),
    ])

    for label, pts in (
        ("stick", np.vstack([ball, stick])),
        ("stick+body", np.vstack([ball, stick, body])),
        ("stick+120k_wall", np.vstack([ball, stick, wall])),
    ):
        c, rms, n = segment_ball(pts, r10)
        assert c is not None, "missed ball in %s" % label
        err = float(np.linalg.norm(c - center))
        assert err < 0.008, "%s center off by %.1f mm" % (label, err * 1000)
        assert n >= 200, "%s starved to %d pts" % (label, n)

    # Hint fast-track must converge to the same sub-mm center
    c_hint, _, _ = segment_ball(np.vstack([ball, stick, body]), r10,
                                hint=center + np.array([0.015, -0.01, 0.01]))
    assert c_hint is not None and np.linalg.norm(c_hint - center) < 0.006

    # 10 cm radius vertical leg cylinder (tilted view) must still be rejected
    ly = np.linspace(-0.22, 0.22, 800)
    la = RNG.uniform(-1.2, 1.2, 800)
    leg10 = np.column_stack([
        0.10 * np.sin(la) + 0.3,
        ly + 0.6,
        0.10 * np.cos(la) - 1.8,
    ]) + RNG.normal(scale=0.003, size=(800, 3))
    assert segment_ball(leg10, r10)[0] is None, "10 cm cylinder false-locked"
    assert segment_ball(wall, r10)[0] is None, "noisy flat wall false-locked"
    print("segment_ball stick + 120k clutter + cylinder guard: OK")


def test_stationary_single_spike_resilience():
    """A single noisy ToF frame (13 mm jitter) in a held window must not block
    the 3rd camera from settling and joining the capture."""
    poses = _ring_poses()
    s = StationaryBallSampler(BALL_R, move_dist=0.06, min_samples=3)
    spot = np.array([0.1, 1.0, 0.0])
    t = 0.0
    for f in range(36):
        for sid, (R, tt) in poses.items():
            cam = -R.T.dot(tt)
            # Inject 1 single 13 mm spike on sensor 2 mid-hold
            c_use = spot + (np.array([0.013, 0.0, 0.0])
                            if (sid == 2 and f == 16) else np.zeros(3))
            cap = sphere_cap(c_use, BALL_R, view_origin=cam, n=180)
            cap = cap.dot(R.T) + tt + RNG.normal(scale=0.0008, size=cap.shape)
            s.add(sid, t + 0.005 * sid, cap)
        t += 0.033
    assert s.captures == 1, "expected 1 capture, got %d" % s.captures
    assert s.capture_members() == {0, 1, 2}, (
        "sensor 2 blocked by single ToF spike: members=%s" % s.capture_members())
    print("stationary single-spike resilience: OK (all 3 joined)")


def test_solve_rig_locked_anchors():
    """Locking K0+K1 keeps their exact (R, t) bit-for-bit identical while
    pooling K0+K2 and K1+K2 observations to align K2 into the locked world."""
    from central import calib_session
    # True world->cam poses: cam_pt = R_w2c @ world_pt + t_w2c
    # So cam->world (stored in rig) is R = R_w2c.T, t = -R_w2c.T @ t_w2c
    poses_w2c = _ring_poses()
    true_c2w = {}
    for sid, (Rw, tw) in poses_w2c.items():
        Rc = Rw.T
        tc = -Rc.dot(tw) + np.array([0.42, 0.15, -0.31])  # non-centered world!
        true_c2w[sid] = (Rc, tc)

    def world_to_cam(sid, pw):
        Rc, tc = true_c2w[sid]
        return Rc.T.dot(pw - tc)

    # 4 spots seen ONLY by K0+K2, 4 spots seen ONLY by K1+K2 (never all 3, and
    # < min_pairs=6 with either single camera alone -> proves world pooling!)
    spots_02 = [
        np.array([0.0, 0.6, 0.2]), np.array([0.3, 1.4, -0.3]),
        np.array([-0.4, 1.1, 0.4]), np.array([0.2, 0.8, -0.5]),
    ]
    spots_12 = [
        np.array([0.8, 0.7, 0.3]), np.array([0.6, 1.5, -0.2]),
        np.array([1.0, 1.2, 0.1]), np.array([0.5, 0.9, 0.6]),
    ]
    tracks = {0: [], 1: [], 2: []}
    cid = 1.0
    for pw in spots_02:
        tracks[0].append((cid, world_to_cam(0, pw) + RNG.normal(scale=0.0005, size=3)))
        tracks[2].append((cid, world_to_cam(2, pw) + RNG.normal(scale=0.0005, size=3)))
        cid += 1.0
    for pw in spots_12:
        tracks[1].append((cid, world_to_cam(1, pw) + RNG.normal(scale=0.0005, size=3)))
        tracks[2].append((cid, world_to_cam(2, pw) + RNG.normal(scale=0.0005, size=3)))
        cid += 1.0

    locked_rig = {0: true_c2w[0], 1: true_c2w[1]}
    locked_meta = {0: {"rms": 0.0, "pairs": 14}, 1: {"rms": 0.0021, "pairs": 12}}
    sol = solve_rig(tracks, min_pairs=6, locked_rig=locked_rig, locked_meta=locked_meta)
    assert set(sol) == {0, 1, 2}, "expected all 3 solved, got %s" % sorted(sol)
    for sid in (0, 1):
        assert np.array_equal(sol[sid]["R"], true_c2w[sid][0]), "locked K%d R moved!" % sid
        assert np.array_equal(sol[sid]["t"], true_c2w[sid][1]), "locked K%d t moved!" % sid
    assert sol[1]["rms"] == 0.0021 and sol[1]["pairs"] == 12
    assert sol[2]["pairs"] == 8, "expected 8 pooled pairs, got %d" % sol[2]["pairs"]
    assert sol[2]["rms"] < 0.003, "K2 rms too high: %.4f" % sol[2]["rms"]
    assert np.allclose(sol[2]["R"], true_c2w[2][0], atol=1e-2)
    assert np.allclose(sol[2]["t"], true_c2w[2][1], atol=1e-2)

    # Also verify _solve_session skips center_rig_xz when locked anchors are set!
    class _StubTracker:
        def __init__(self, tr):
            self.tracks = tr
    sess = {
        "tier": "fine", "tracker": _StubTracker(tracks), "min_pairs": 6,
        "mode": "stationary", "locked_sensors": [0, 1],
    }
    rig_meta = {"ref": 0, "tier": "fine", "sensors": locked_meta}
    tier, rig, kept, unsolved, reason = calib_session._solve_session(
        sess, {}, locked_rig, rig_meta)
    assert reason is None and tier == "fine" and unsolved == []
    assert np.array_equal(rig[0]["t"], true_c2w[0][1]), "_solve_session shifted locked K0!"
    assert np.array_equal(rig[1]["t"], true_c2w[1][1]), "_solve_session shifted locked K1!"

    # When K2 has no tracks, _solve_session must fail with a clear reason (not fake success)
    sess_empty = {
        "tier": "fine", "tracker": _StubTracker({0: tracks[0], 1: tracks[1]}),
        "min_pairs": 6, "mode": "stationary", "locked_sensors": [0, 1],
    }
    _, rig_bad, _, _, reason_bad = calib_session._solve_session(
        sess_empty, {}, locked_rig, rig_meta)
    assert not rig_bad and reason_bad and "locked" in reason_bad.lower()
    print("solve_rig locked anchors + session guard: OK (K2 rms %.2f mm over 8 pooled pairs)"
          % (sol[2]["rms"] * 1000))


def test_stationary_locked_gating():
    """With K0+K1 locked, StationaryBallSampler must NOT commit a capture when
    only K0+K1 see the ball, and MUST commit once K2 + a locked camera settle."""
    poses = _ring_poses()
    s = StationaryBallSampler(BALL_R, move_dist=0.06, min_samples=3,
                              locked_sensors=[0, 1])
    spot1 = np.array([0.1, 1.0, 0.0])
    t = 0.0
    # Hold still with ONLY locked K0 and K1 -> must NOT commit
    for _ in range(28):
        for sid in (0, 1):
            R, tt = poses[sid]
            cam = -R.T.dot(tt)
            cap = sphere_cap(spot1, BALL_R, view_origin=cam, n=180)
            cap = cap.dot(R.T) + tt + RNG.normal(scale=0.0006, size=cap.shape)
            s.add(sid, t + 0.004 * sid, cap)
        t += 0.033
    assert s.captures == 0, "wasted capture on locked-only K0+K1!"

    # Now unlocked K2 joins at the same spot -> must commit capture #1!
    for _ in range(24):
        for sid in (1, 2):
            R, tt = poses[sid]
            cam = -R.T.dot(tt)
            cap = sphere_cap(spot1, BALL_R, view_origin=cam, n=180)
            cap = cap.dot(R.T) + tt + RNG.normal(scale=0.0006, size=cap.shape)
            s.add(sid, t + 0.004 * sid, cap)
        t += 0.033
    assert s.captures == 1, "expected 1 capture once K2 joined, got %d" % s.captures
    assert 2 in s.capture_members() and 1 in s.capture_members()
    print("stationary locked gating: OK (skipped locked-only, captured K1+K2)")


def test_stationary_rejects_stale_lagged_camera():
    """A lagged camera still holding Spot #1's stale buffer must NEVER be paired
    with Spot #2 when the other cameras move and settle at Spot #2."""
    poses = _ring_poses()
    s = StationaryBallSampler(BALL_R, move_dist=0.06, min_samples=3,
                              settle_grace=0.0)
    spot1 = np.array([-0.2, 1.0, 0.1])
    spot2 = np.array([0.3, 1.1, -0.2])

    def feed(center_w, t_s, sids):
        for sid in sids:
            R, tt = poses[sid]
            cam = -R.T.dot(tt)
            cap = sphere_cap(center_w, BALL_R, view_origin=cam, n=180)
            cap = cap.dot(R.T) + tt + RNG.normal(scale=0.0005, size=cap.shape)
            s.add(sid, t_s + 0.003 * sid, cap)

    t = 0.0
    for _ in range(26):
        feed(spot1, t, (0, 1, 2))
        t += 0.033
    assert s.captures == 1 and s.capture_members() == {0, 1, 2}

    # Move K0 & K1 to spot2, while K2 stays stalled/lagged on spot1 (or silent)
    for _ in range(4):
        feed(spot2, t, (0, 1))
        t += 0.033
    assert s.state == "armed", "should have re-armed once K0/K1 moved"
    # Even if K2 sends one stale frame from spot1 while K0+K1 settle at spot2,
    # K2 must NOT be committed into capture #2!
    for f in range(26):
        feed(spot2, t, (0, 1))
        if f < 4:
            feed(spot1, t, (2,))
        t += 0.033
    assert s.captures == 2, "expected capture #2 for K0+K1, got %d" % s.captures
    assert 2 not in s.capture_members(), (
        "lagged K2 at spot1 was wrongly committed to spot2: %s" % s.capture_members())
    assert len(s.tracks[2]) == 1, "K2 track corrupted with stale spot1"

    # Once K2 genuinely arrives at spot2 and settles, it cleanly joins capture #2
    for _ in range(26):
        feed(spot2, t, (0, 1, 2))
        t += 0.033
    assert len(s.tracks[2]) == 2
    assert np.linalg.norm(s.tracks[2][1][1] - s.tracks[2][0][1]) > 0.35
    print("stationary stale/lagged camera rejection: OK")


def test_stationary_rejects_mismatched_camera():
    """Both calibration-free rigid distance (capture >= 3) and prior-rig
    agreement (capture #1) must reject a camera mis-locked onto the wrong spot."""
    poses = _ring_poses()

    def feed_custom(sampler, per_sid_world, t_s):
        for sid, pw in per_sid_world.items():
            R, tt = poses[sid]
            cam = -R.T.dot(tt)
            cap = sphere_cap(pw, BALL_R, view_origin=cam, n=180)
            cap = cap.dot(R.T) + tt + RNG.normal(scale=0.0005, size=cap.shape)
            sampler.add(sid, t_s + 0.003 * sid, cap)

    # Part A: Zero prior rig -> capture 1 & 2 clean, capture 3 has K2 mis-locked 25 cm off
    s = StationaryBallSampler(BALL_R, move_dist=0.06, min_samples=3,
                              settle_grace=0.0)
    spots = [np.array([-0.3, 0.9, 0.2]),
             np.array([0.3, 1.2, -0.2]),
             np.array([0.0, 0.7, -0.1])]
    t = 0.0
    for idx, sp in enumerate(spots):
        for _ in range(26):
            if idx == 2:
                # K2 mis-locks 25 cm away from the real ball!
                feed_custom(s, {0: sp, 1: sp, 2: sp + np.array([0.25, 0.10, 0.0])}, t)
            else:
                feed_custom(s, {0: sp, 1: sp, 2: sp}, t)
            t += 0.033
        if idx < 2:
            for step in range(4):
                nxt = sp + (spots[idx + 1] - sp) * (step + 1) / 4.0
                feed_custom(s, {0: nxt, 1: nxt, 2: nxt}, t)
                t += 0.033
    assert s.captures == 3, "expected 3 captures, got %d" % s.captures
    assert len(s.tracks[0]) == 3 and len(s.tracks[1]) == 3
    assert len(s.tracks[2]) == 2, (
        "mismatched K2 should have been rejected on capture #3 (got %d)" % len(s.tracks[2]))
    assert s.mismatch.get(2) is True, "expected mismatch flag set on K2"

    # Part B: Prior rig catches K2 mis-lock immediately on Capture #1!
    prior_c2w = {sid: (R.T, -R.T.dot(tt)) for sid, (R, tt) in poses.items()}
    s2 = StationaryBallSampler(BALL_R, move_dist=0.06, min_samples=3,
                               prior_rig=prior_c2w, prior_tol=0.16,
                               settle_grace=0.0)
    t = 0.0
    sp0 = np.array([0.1, 1.0, 0.0])
    for _ in range(26):
        feed_custom(s2, {0: sp0, 1: sp0, 2: sp0 + np.array([0.30, 0.0, 0.0])}, t)
        t += 0.033
    assert s2.captures == 1 and s2.capture_members() == {0, 1}
    assert len(s2.tracks.get(2, [])) == 0 and s2.mismatch.get(2) is True
    print("stationary mismatched camera rejection (rigid-dist + prior-rig): OK")


def test_stationary_waits_for_settling_third_camera():
    """When 2 cameras settle while a 3rd camera already sees the ball and is
    still settling, settle_grace holds off briefly so all 3 commit together."""
    poses = _ring_poses()
    s = StationaryBallSampler(BALL_R, move_dist=0.06, min_samples=3,
                              late_join_window=6.0, settle_grace=0.55)
    sp = np.array([0.0, 1.0, 0.0])
    t = 0.0
    for f in range(36):
        sids = (0, 1) if f < 8 else (0, 1, 2)
        for sid in sids:
            R, tt = poses[sid]
            cam = -R.T.dot(tt)
            cap = sphere_cap(sp, BALL_R, view_origin=cam, n=180)
            cap = cap.dot(R.T) + tt + RNG.normal(scale=0.0005, size=cap.shape)
            s.add(sid, t + 0.003 * sid, cap)
        if f == 18:
            # At f=18 (0.59s), K0 & K1 are still, K2 has seen ball for 0.33s
            # (actively settling) -> must STILL be waiting, not committed early!
            assert s.captures == 0, "committed early before settling K2 finished"
        t += 0.033
    assert s.captures == 1 and s.capture_members() == {0, 1, 2}
    print("stationary wait-for-settling grace: OK (all 3 committed together)")


if __name__ == "__main__":
    test_fit_sphere()
    test_segment_ball()
    test_segment_ball_on_stick_and_heavy_clutter()
    test_solve_rigid()
    test_pair_tracks()
    test_solve_rig_end_to_end()
    test_solve_rig_robust_to_outliers()
    test_stationary_sampler()
    test_stationary_late_join()
    test_stationary_single_spike_resilience()
    test_solve_rig_locked_anchors()
    test_stationary_locked_gating()
    test_stationary_rejects_stale_lagged_camera()
    test_stationary_rejects_mismatched_camera()
    test_stationary_waits_for_settling_third_camera()
    print("\nALL CALIBRATION TESTS PASSED")
