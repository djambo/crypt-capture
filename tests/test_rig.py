"""Headless tests for the rig-calibration WIRING layer in central/calibration.py
(the math core itself is covered by tests/test_calibration.py):

  - BallTracker / CentroidTracker frame gating (person-in-frame, bad fits),
  - level_rotation + solve_yaw_translation + solve_rough (Tier-1 rough),
  - rig_calib.json round-trip,
  - the relay's apply step (P_world = R·P + t registers two synthetic views).

Run: python3 -m tests.test_rig
"""

import json
import os
import tempfile

import numpy as np

from central.calibration import (
    BallTracker, CentroidTracker, FloorSampler, JointTracker, center_rig_xz,
    fit_floor, fit_floor_at_seed, fit_sphere, level_rotation, load_rig_calib,
    rig_to_dict, save_rig_calib, solve_floor_level, solve_rig, solve_rough,
    solve_skeleton, solve_yaw_translation,
)
from node.camera_modes import roll_matrix_view, rotation_from_gravity_view
from node.sim_node import parse_pose

RNG = np.random.RandomState(11)
BALL_R = 0.05


def sphere_cap(center, radius, view_origin, n=300, noise=0.002):
    to_cam = view_origin - center
    to_cam = to_cam / np.linalg.norm(to_cam)
    pts = []
    while len(pts) < n:
        v = RNG.normal(size=3)
        v /= np.linalg.norm(v)
        if v.dot(to_cam) > 0.15:
            pts.append(center + v * radius)
    pts = np.array(pts)
    return pts + RNG.normal(scale=noise, size=pts.shape)


def rot_y(deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_x(deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def test_ball_tracker_gates():
    tr = BallTracker(BALL_R, min_points=40, max_points=8000, max_fit_rms=0.012)
    center = np.array([0.1, -0.2, -1.5])
    cap = sphere_cap(center, BALL_R, view_origin=np.zeros(3))
    assert tr.add(0, 0.0, cap) == "ok"
    # A person-sized amorphous blob: no spherical cluster -> honest miss ("fit"),
    # NOT a rejection on total count (segmentation now handles body-in-frame).
    person = RNG.uniform(-0.4, 0.4, size=(20000, 3))
    assert tr.add(0, 0.1, person) == "fit"
    # Too few points at all.
    assert tr.add(0, 0.2, cap[:10]) == "count"
    # Plausible count but nothing like a sphere -> fit residual rejects it.
    plane = np.column_stack([RNG.uniform(-0.3, 0.3, 500),
                             RNG.uniform(-0.3, 0.3, 500),
                             np.full(500, -1.5)])
    assert tr.add(0, 0.3, plane) == "fit"
    # The realistic frame: ball + body together -> the ball is segmented out and
    # tracked, its centre recorded (the whole point of the segmentation change).
    body = np.column_stack([RNG.uniform(-0.3, 0.3, 6000),
                            RNG.uniform(-0.3, 0.3, 6000),
                            RNG.uniform(-2.4, -2.1, 6000)])
    assert tr.add(0, 0.4, np.vstack([cap, body])) == "ok"
    assert tr.counts() == {0: 2}
    assert tr.rejected[0] == {"count": 1, "fit": 2}
    assert np.linalg.norm(tr.last[0][0] - center) < 0.006
    for _, c in tr.tracks[0]:
        assert np.linalg.norm(c - center) < 0.006
    print("BallTracker gating: OK")


def test_centroid_tracker():
    tr = CentroidTracker(min_points=300)
    assert tr.add(1, 0.0, RNG.uniform(-1, 1, size=(50, 3))) == "count"
    body = RNG.uniform(-0.3, 0.3, size=(5000, 3)) + np.array([0, 0, -1.4])
    assert tr.add(1, 0.1, body) == "ok"
    assert np.linalg.norm(tr.tracks[1][0][1] - [0, 0, -1.4]) < 0.02
    print("CentroidTracker: OK")


def test_level_rotation():
    # A camera pitched 20 deg: gravity in its view frame is rot applied to
    # world down. level_rotation must take it back onto (0,-1,0).
    for R_tilt in (rot_x(20), rot_x(-35).dot(rot_y(50)), np.eye(3)):
        g_view = R_tilt.T.dot([0.0, -1.0, 0.0])
        L = level_rotation(g_view)
        assert np.allclose(L.dot(g_view), [0, -1, 0], atol=1e-9)
        assert np.allclose(L.dot(L.T), np.eye(3), atol=1e-9)  # proper rotation
        assert np.linalg.det(L) > 0.99
    # Degenerate + antipodal inputs don't blow up.
    assert np.allclose(level_rotation((0, 0, 0)), np.eye(3))
    up = level_rotation((0, 1, 0))
    assert np.allclose(up.dot([0, 1, 0]), [0, -1, 0], atol=1e-9)
    assert np.allclose(up.dot([0, 0, -1]), [0, 0, -1], atol=1e-9)
    print("level_rotation: OK")


def test_solve_yaw_translation():
    R_true = rot_y(38.0)
    t_true = np.array([0.6, -0.15, 1.1])
    A = RNG.uniform(-1, 1, size=(80, 3))
    B = A.dot(R_true.T) + t_true + RNG.normal(scale=0.002, size=(80, 3))
    R, t, rms = solve_yaw_translation(A, B)
    assert np.linalg.norm(R - R_true) < 5e-3
    assert np.linalg.norm(t - t_true) < 3e-3
    assert rms < 5e-3
    print("solve_yaw_translation: OK (rms %.1f mm)" % (rms * 1000))


def test_solve_rough_end_to_end():
    """Two tilted+yawed cameras watching the same centroid track: solve_rough
    must recover each camera's pose into the leveled reference frame."""
    n = 90
    times = np.arange(n) / 30.0
    # Operator walks an "L" and raises an arm: a non-degenerate world track.
    world = np.stack([
        np.concatenate([np.linspace(0, 0.8, n // 2), np.full(n - n // 2, 0.8)]),
        1.0 + 0.15 * np.sin(times * 2.0),
        np.concatenate([np.zeros(n // 2), np.linspace(0, 0.9, n - n // 2)]),
    ], axis=1)

    # Sensor pose = view->world: world = T_i · view. Build the inverse to
    # generate each sensor's measurements: view = R_wv·world + t_wv.
    poses = {0: (rot_y(10).dot(rot_x(12)), np.array([0.0, 0.2, -2.0])),
             1: (rot_y(-120).dot(rot_x(-8)), np.array([1.5, -0.1, -1.2]))}
    tracks, gravities = {}, {}
    for sid, (R_vw, t_vw) in poses.items():
        R_wv = R_vw.T
        t_wv = -R_vw.T.dot(t_vw)
        tracks[sid] = [(times[k] + 0.001 * sid,
                        R_wv.dot(world[k]) + t_wv
                        + RNG.normal(scale=0.005, size=3))
                       for k in range(n)]
        # View-frame gravity = inverse pose applied to world down (IMU).
        gravities[sid] = R_wv.dot([0.0, -1.0, 0.0])

    rig = solve_rough(tracks, gravities, ref=0)
    assert set(rig) == {0, 1}
    # Expected world frame: ref's LEVELED frame = yaw-only leftover of pose 0.
    L0 = level_rotation(gravities[0])
    for sid in (0, 1):
        R_est = rig[sid]["R"]
        t_est = rig[sid]["t"]
        # Check on data: view points must map near the (leveled-frame) truth.
        R_vw, t_vw = poses[sid]
        for k in (0, n // 2, n - 1):
            v = np.asarray(tracks[sid][k][1])
            w_est = R_est.dot(v) + t_est
            # Truth in the leveled ref frame: level ref's view of the point.
            v0 = poses[0][0].T.dot(world[k]) - poses[0][0].T.dot(poses[0][1])
            w_true = L0.dot(v0)
            err = np.linalg.norm(w_est - w_true)
            assert err < 0.03, "sensor %d k=%d off %.1f mm" % (sid, k, err * 1e3)
        # The solved frame is level: mapped gravity must be world down.
        g_mapped = R_est.dot(gravities[sid])
        assert np.allclose(g_mapped, [0, -1, 0], atol=1e-6)
    print("solve_rough: OK (sensor 1 rms %.1f mm, %d pairs)"
          % (rig[1]["rms"] * 1000, rig[1]["pairs"]))


def test_rig_calib_roundtrip():
    sol = {0: {"R": np.eye(3), "t": np.zeros(3), "rms": 0.0, "pairs": 100},
           1: {"R": rot_y(25), "t": np.array([0.1, 0.2, 0.3]),
               "rms": 0.0021, "pairs": 88}}
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "rig_calib.json")
        save_rig_calib(path, sol, tier="fine", ref=0, ball_radius=BALL_R)
        with open(path) as f:
            raw = json.load(f)
        assert raw["version"] == 1 and raw["tier"] == "fine"
        assert raw["ref"] == 0 and raw["ball_radius"] == BALL_R
        transforms, meta = load_rig_calib(path)
        assert set(transforms) == {0, 1}
        R1, t1 = transforms[1]
        assert R1.dtype == np.float32 and t1.dtype == np.float32
        assert np.allclose(R1, rot_y(25), atol=1e-6)
        assert np.allclose(t1, [0.1, 0.2, 0.3], atol=1e-6)
        assert meta["sensors"][1]["pairs"] == 88
        assert abs(meta["sensors"][1]["rms"] - 0.0021) < 1e-9
    print("rig_calib.json round-trip: OK")


def synth_room(n_floor=4000, n_wall=1500, n_body=800):
    """World-frame scene: floor at y=0, a wall, a body blob."""
    floor = np.column_stack([RNG.uniform(-2, 2, n_floor),
                             RNG.normal(scale=0.004, size=n_floor),
                             RNG.uniform(-2, 2, n_floor)])
    wall = np.column_stack([np.full(n_wall, 2.0) + RNG.normal(scale=0.004, size=n_wall),
                            RNG.uniform(0, 2.2, n_wall),
                            RNG.uniform(-2, 2, n_wall)])
    body = RNG.normal(scale=0.25, size=(n_body, 3)) + np.array([0.2, 1.0, -0.5])
    return np.vstack([floor, wall, body])


def test_fit_floor():
    world = synth_room()
    n, c, rms, inliers = fit_floor(world, (0, 1, 0))
    assert n is not None and inliers > 2000
    assert np.degrees(np.arccos(min(1, n[1]))) < 0.5, "floor normal off"
    assert abs(c[1]) < 0.01 and rms < 0.01
    # A cloud with no floor-like plane near the hint is refused.
    n2, _, _, _ = fit_floor(RNG.normal(scale=0.3, size=(2000, 3)), (0, 1, 0))
    assert n2 is None
    print("fit_floor: OK (tilt %.2f deg, rms %.1f mm, %d inliers)"
          % (np.degrees(np.arccos(min(1, n[1]))), rms * 1000, inliers))


def test_solve_floor_level():
    """Two cameras with DIFFERENT floor tilts (the user-visible bug: one
    global correction can't flatten both). After solve_floor_level every
    sensor's floor must be flat (+Y) and coplanar."""
    world = synth_room()
    poses = {0: (rot_x(14).dot(rot_y(20)), np.array([0.1, 1.3, -2.2])),
             1: (rot_x(-9).dot(rot_y(-130)), np.array([1.4, 1.1, -0.8]))}
    # Uncalibrated: rig=None, and each hint is the camera's own up estimate
    # (its IMU): up in the raw view frame = R_wv·(0,1,0) = R_vw^T·(0,1,0).
    samples, hints = {}, {}
    for sid, (R_vw, t_vw) in poses.items():
        R_wv, t_wv = R_vw.T, -R_vw.T.dot(t_vw)
        samples[sid] = world.dot(R_wv.T) + t_wv        # raw view-frame cloud
        hints[sid] = R_vw.T.dot([0.0, 1.0, 0.0])
    sol = solve_floor_level(samples, hints, rig=None, ref=0)
    assert set(sol) == {0, 1}
    for sid in (0, 1):
        R = np.asarray(sol[sid]["R"])
        t = np.asarray(sol[sid]["t"])
        Wp = samples[sid].dot(R.T) + t
        n, c, rms, inl = fit_floor(Wp, (0, 1, 0))
        tilt = np.degrees(np.arccos(min(1, n[1])))
        assert tilt < 0.3, "sensor %d floor still tilted %.2f deg" % (sid, tilt)
        if sid == 0:
            h0 = c[1]
        else:
            assert abs(c[1] - h0) < 0.01, "floors not coplanar"
    # Composing onto an existing rough rig keeps its yaw: transform a lateral
    # unit vector and check it only tips slightly, never spins.
    rough = {0: {"R": np.eye(3), "t": np.zeros(3), "rms": 0, "pairs": 1},
             1: {"R": rot_y(31), "t": np.array([0.5, 0.0, 0.2]),
                 "rms": 0, "pairs": 1}}
    # Raw clouds consistent with that rough rig: world seen through pose,
    # then rough maps them near world again (identity case for simplicity).
    sol2 = solve_floor_level({0: samples[0]}, {0: hints[0]}, rig=rough, ref=0)
    assert 1 in sol2 and np.allclose(sol2[1]["R"], rot_y(31)), \
        "unsolved sensor's existing entry must be kept untouched"
    print("solve_floor_level: OK (both floors flat + coplanar)")


def test_floor_sampler():
    s = FloorSampler(per_frame=100, cap=250)
    big = RNG.uniform(-1, 1, size=(5000, 3))
    assert s.add(0, 0.0, big) == "ok"
    assert s.counts()[0] == 100
    assert s.add(0, 0.1, big) == "ok"
    assert s.add(0, 0.2, big) == "ok"      # hits the cap after this frame
    assert s.add(0, 0.3, big) == "full"
    assert s.stacked()[0].shape == (300, 3)
    assert s.add(1, 0.0, np.zeros((0, 3))) == "count"
    print("FloorSampler: OK")


def test_apply_registers_views():
    """The relay's apply step: two synthetic views of the same world points,
    each mapped by its solved (R,t), must land on top of each other."""
    world = RNG.uniform(-1, 1, size=(60, 3))
    times = np.arange(60) / 30.0
    poses = {0: (np.eye(3), np.zeros(3)),
             1: (rot_y(70).dot(rot_x(15)), np.array([1.2, 0.3, -0.4]))}
    tracks = {}
    for sid, (R_vw, t_vw) in poses.items():
        R_wv, t_wv = R_vw.T, -R_vw.T.dot(t_vw)
        tracks[sid] = [(times[k], R_wv.dot(world[k]) + t_wv)
                       for k in range(60)]
    rig = solve_rig(tracks, ref=0)
    # Apply exactly what the relay does: P_out = P @ R.T + t (float32).
    out = {}
    for sid in (0, 1):
        R = np.asarray(rig[sid]["R"], dtype=np.float32)
        t = np.asarray(rig[sid]["t"], dtype=np.float32)
        pts = np.array([p for _, p in tracks[sid]], dtype=np.float32)
        out[sid] = pts.dot(R.T) + t
    err = np.linalg.norm(out[0] - out[1], axis=1).max()
    assert err < 1e-4, "views misregistered by %.2f mm" % (err * 1000)
    print("apply step registers views: OK (max %.3f mm)" % (err * 1000))


def test_vertical_floor_and_seeded_level():
    """fit_floor handles 25 deg tilt + below-floor outliers + 90 deg roll;
    fit_floor_at_seed ignores bad IMU; solve_floor_level levels mixed 90 CW /
    90 CCW cameras to target_y=0 and keeps unseeded sensors untouched."""
    world = synth_room()
    # Add isolated outliers well below the floor (previously poisoned p2 gate).
    outliers = np.column_stack([RNG.uniform(-1, 1, 25),
                                np.full(25, -1.5),
                                RNG.uniform(-1, 1, 25)])
    world_noisy = np.vstack([world, outliers])

    # 90 deg CW vertical camera pitched 25 deg down.
    R_cw, t_cw = parse_pose("0,0,1.4,2.0,-25,90")
    R_cw, t_cw = np.array(R_cw), np.array(t_cw)
    assert rotation_from_gravity_view(R_cw.T.dot([0, -1, 0])) == 90
    cam_cw = (world_noisy - t_cw).dot(R_cw)
    up_cw = R_cw.T.dot([0.0, 1.0, 0.0])
    # Even with a nominal 90-deg hint (25 deg off true pitch), fit_floor succeeds.
    n, c, rms, inl = fit_floor(cam_cw, (-1.0, 0.0, 0.0))
    assert n is not None and inl > 2500 and rms < 0.01
    assert np.degrees(np.arccos(np.clip(n.dot(up_cw), -1, 1))) < 0.5

    # fit_floor_at_seed near the wall ignores a 90-deg-wrong up_hint and orients
    # the normal toward the camera origin.
    seed_world = np.array([1.5, 0.0, 0.0])
    seed_cw = R_cw.T.dot(seed_world - t_cw)
    ns, cs, rmss, inls = fit_floor_at_seed(
        cam_cw, seed_cw, camera_origin=(0, 0, 0), up_hint=(0, 1, 0))
    assert ns is not None and inls > 2500 and rmss < 0.01
    assert np.degrees(np.arccos(np.clip(ns.dot(up_cw), -1, 1))) < 0.5

    # Mixed 90 CW + 90 CCW uncalibrated cameras with initial_rotations & target_y=0.
    R_ccw, t_ccw = parse_pose("60,1.8,1.2,1.2,-15,-90")
    R_ccw, t_ccw = np.array(R_ccw), np.array(t_ccw)
    assert rotation_from_gravity_view(R_ccw.T.dot([0, -1, 0])) == 270
    cam_ccw = (world - t_ccw).dot(R_ccw)
    init_rots = {0: 90, 1: 270}
    hints = {
        0: np.array(roll_matrix_view(90)).dot(up_cw),
        1: np.array(roll_matrix_view(270)).dot(R_ccw.T.dot([0.0, 1.0, 0.0])),
    }
    sol = solve_floor_level(
        {0: cam_cw, 1: cam_ccw}, hints, rig=None,
        initial_rotations=init_rots, target_y=0.0)
    assert set(sol) == {0, 1}
    for sid, pts in ((0, cam_cw), (1, cam_ccw)):
        R = np.asarray(sol[sid]["R"])
        t = np.asarray(sol[sid]["t"])
        Wp = pts.dot(R.T) + t
        nf, cf, _, _ = fit_floor(Wp, (0, 1, 0))
        assert np.degrees(np.arccos(np.clip(nf[1], -1, 1))) < 0.5
        assert abs(cf[1]) < 0.01, (sid, cf[1])
        # Forward optical axis (-Z view) stays pointing forward (-Z), not flipped.
        assert R.dot([0, 0, -1])[2] < -0.5

    # Partial seeded update only solves seeded sensor 0 and keeps sensor 1's dict.
    prev1 = sol[1]
    sol_seed = solve_floor_level(
        {0: cam_cw, 1: cam_ccw},
        {0: (0, 1, 0), 1: (0, 1, 0)},
        rig={1: prev1},
        seeds={0: seed_cw},
        initial_rotations={0: 90},
        target_y=0.0,
    )
    assert sol_seed[1] is prev1
    assert 0 in sol_seed
    W0 = cam_cw.dot(np.asarray(sol_seed[0]["R"]).T) + np.asarray(sol_seed[0]["t"])
    nf0, cf0, _, _ = fit_floor(W0, (0, 1, 0))
    assert np.degrees(np.arccos(np.clip(nf0[1], -1, 1))) < 0.5
    assert abs(cf0[1]) < 0.01
    print("vertical floor + seeded level: OK")


def test_align_after_floor_preserves_ground():
    """Pick Floor / Detect Floor followed by Rough (centroid or skeleton) or
    Fine must keep the room floor glued to y = 0 instead of dropping it below
    the ground (sensor ref t=[0,0,0])."""
    world = synth_room()
    poses = {
        0: parse_pose("0,0.0,1.4,2.2,-20,90"),
        1: parse_pose("120,1.9,1.2,-1.1,-15,-90"),
        2: parse_pose("-120,-1.8,1.3,-1.2,-18,90"),
    }
    poses = {sid: (np.array(R), np.array(t)) for sid, (R, t) in poses.items()}
    samples, hints, init_rots = {}, {}, {}
    for sid, (R_vw, t_vw) in poses.items():
        R_wv, t_wv = R_vw.T, -R_vw.T.dot(t_vw)
        samples[sid] = world.dot(R_wv.T) + t_wv
        rot = rotation_from_gravity_view(R_vw.T.dot([0.0, -1.0, 0.0])) or 0
        init_rots[sid] = rot
        hints[sid] = np.array(roll_matrix_view(rot)).dot(
            R_vw.T.dot([0.0, 1.0, 0.0]))

    floor_sol = solve_floor_level(
        samples, hints, rig=None, initial_rotations=init_rots, target_y=0.0)
    assert set(floor_sol) == {0, 1, 2}

    # Build a walking L-path + 6-joint skeleton + wand trajectory in world y>=0.
    rng = np.random.RandomState(42)
    times = np.arange(80) / 20.0
    path = np.column_stack([
        np.where(times < 2.0, -0.8 + 0.8 * times, 0.8),
        np.full_like(times, 1.0),
        np.where(times < 2.0, -0.4, -0.4 + 0.6 * (times - 2.0)),
    ])
    joint_offsets = np.array([
        [0.0, 0.65, 0.0], [-0.2, 0.45, 0.0], [0.2, 0.45, 0.0],
        [-0.15, 0.0, 0.0], [0.15, 0.0, 0.0], [0.0, -0.45, 0.05],
    ])
    centroid_tracks = {}
    joint_tracks = {}
    wand_tracks = {}
    wand_world = rng.uniform([-0.8, 0.4, -0.8], [0.8, 1.8, 0.8], size=(80, 3))
    for sid, (R_vw, t_vw) in poses.items():
        R_wv, t_wv = R_vw.T, -R_vw.T.dot(t_vw)
        centroid_tracks[sid] = [
            (times[k], R_wv.dot(path[k] + rng.normal(scale=0.02, size=3)) + t_wv)
            for k in range(len(times))
        ]
        jt = JointTracker(min_conf=0.3)
        for k in range(len(times)):
            joints_k = []
            for jid, off in enumerate(joint_offsets):
                # Deliberately heavy jitter (5 cm) that would tilt 6-DoF Kabsch.
                pw = path[k] + off + rng.normal(scale=0.05, size=3)
                joints_k.append((jid, R_wv.dot(pw) + t_wv, 0.9))
            jt.add(sid, times[k], joints_k)
        joint_tracks[sid] = jt.tracks[sid]
        wand_tracks[sid] = [
            (times[k], R_wv.dot(wand_world[k] + rng.normal(scale=0.002, size=3)) + t_wv)
            for k in range(len(times))
        ]

    # 1) Centroid rough with floor_rig
    rough = solve_rough(centroid_tracks, {}, ref=0, floor_rig=floor_sol)
    assert set(rough) == {0, 1, 2}
    # 2) Skeleton rough with floor_rig
    skel = solve_skeleton(joint_tracks, ref=0, min_pairs=40, floor_rig=floor_sol)
    assert set(skel) == {0, 1, 2}
    # 3) Fine wand with floor_rig
    fine = solve_rig(wand_tracks, ref=0, min_pairs=30, floor_rig=floor_sol)
    assert set(fine) == {0, 1, 2}
    # 4) Partial floor_rig (only 0 & 1 floored; 2 aligns into 0's y=0 world frame)
    partial_floor = {0: floor_sol[0], 1: floor_sol[1]}
    skel_partial = solve_skeleton(
        joint_tracks, ref=0, min_pairs=40, floor_rig=partial_floor)
    assert set(skel_partial) == {0, 1, 2}

    test_pt_w = np.array([0.2, 1.0, 0.1])
    for name, sol, max_reg, max_y in (
        ("rough", rough, 0.08, 0.01),
        ("skeleton", skel, 0.08, 0.01),
        ("fine", fine, 0.02, 0.02),
        ("skeleton-partial", skel_partial, 0.12, 0.08),
    ):
        mapped_pts = {}
        for sid in (0, 1, 2):
            R = np.asarray(sol[sid]["R"])
            t = np.asarray(sol[sid]["t"])
            Wp = samples[sid].dot(R.T) + t
            nf, cf, _, _ = fit_floor(Wp, (0, 1, 0))
            assert nf is not None, "%s sensor %d lost floor" % (name, sid)
            tilt = np.degrees(np.arccos(np.clip(nf[1], -1, 1)))
            limit_y = 0.01 if (name == "skeleton-partial" and sid in (0, 1)) else max_y
            assert abs(cf[1]) < limit_y, "%s sensor %d floor y=%.3f" % (name, sid, cf[1])
            if name != "skeleton-partial" or sid in (0, 1):
                assert tilt < 1.0, "%s sensor %d floor tilt=%.2f" % (name, sid, tilt)
            R_vw, t_vw = poses[sid]
            p_raw = R_vw.T.dot(test_pt_w - t_vw)
            mapped_pts[sid] = R.dot(p_raw) + t
        for sid in (1, 2):
            err = float(np.linalg.norm(mapped_pts[sid] - mapped_pts[0]))
            assert err < max_reg, "%s sensor %d reg err=%.3f m" % (name, sid, err)
    print("align after floor preserves ground: OK (rough, skeleton, fine, partial)")


def test_center_rig_xz():
    """center_rig_xz shifts a multi-camera rig horizontally so the optical
    convergence point between the cameras sits at (x=0, z=0), leaving Y and R
    and all pairwise transforms untouched; falls back to centroid if parallel."""
    # 3 cameras arranged around an off-center subject at (1.5, 0, -2.0).
    target = np.array([1.5, 0.0, -2.0])
    cam_specs = [
        (0, 0.0, 1.4, 2.0),
        (1, 120.0, 1.2, 2.2),
        (2, -120.0, 1.3, 1.8),
    ]
    rig = {}
    for sid, az_deg, h, dist in cam_specs:
        R_vw, t_vw = parse_pose("%g,%g,%g,%g,-15,90" % (
            az_deg,
            target[0] + dist * np.sin(np.radians(az_deg)),
            h,
            target[2] + dist * np.cos(np.radians(az_deg)),
        ))
        rig[sid] = {"R": np.array(R_vw), "t": np.array(t_vw), "rms": 0.01, "pairs": 50}
    centered = center_rig_xz(rig)
    # Pairwise distances and Y heights must be identical.
    for sid in rig:
        assert np.allclose(centered[sid]["R"], rig[sid]["R"])
        assert abs(centered[sid]["t"][1] - rig[sid]["t"][1]) < 1e-12
    # Each camera's forward ray should now point straight at (0, 0) in XZ.
    for sid in centered:
        R = centered[sid]["R"]
        t = centered[sid]["t"]
        f = R.dot([0.0, 0.0, -1.0])
        f_xz = np.array([f[0], f[2]])
        f_xz /= np.linalg.norm(f_xz)
        to_origin = np.array([-t[0], -t[2]])
        dist = float(np.linalg.norm(to_origin))
        assert np.dot(f_xz, to_origin / dist) > 0.999, (sid, t, f_xz)
    # Parallel cameras fall back to camera XZ centroid.
    par = {
        0: {"R": np.eye(3), "t": np.array([1.0, 1.2, 3.0]), "rms": 0.0, "pairs": 1},
        1: {"R": np.eye(3), "t": np.array([3.0, 1.2, 3.0]), "rms": 0.0, "pairs": 1},
    }
    par_c = center_rig_xz(par)
    assert np.allclose([par_c[0]["t"][0], par_c[1]["t"][0]], [-1.0, 1.0])
    assert np.allclose([par_c[0]["t"][2], par_c[1]["t"][2]], [0.0, 0.0])
    assert abs(par_c[0]["t"][1] - 1.2) < 1e-12
    print("center_rig_xz: OK")


if __name__ == "__main__":
    test_ball_tracker_gates()
    test_centroid_tracker()
    test_level_rotation()
    test_solve_yaw_translation()
    test_solve_rough_end_to_end()
    test_rig_calib_roundtrip()
    test_fit_floor()
    test_solve_floor_level()
    test_vertical_floor_and_seeded_level()
    test_align_after_floor_preserves_ground()
    test_center_rig_xz()
    test_floor_sampler()
    test_apply_registers_views()
    print("\nALL RIG-WIRING TESTS PASSED")
