"""
Viewer-driven rig calibration sessions (fine wand, rough/skeleton, floor level)
for PreviewServer.

Session state lives directly on `server._calib_session` (guarded by
`server._calib_lock`) so callers and tests inspecting or assigning
`server._calib_session` continue to work without indirection.
"""

import math
import threading
import time

import numpy as np

from central import calibration
from node import camera_modes

CALIB_STATUS_EVERY_S = 1.0    # progress broadcast cadence during collection

_CMD_TO_TIER = {
    "calibrate_fine": "fine",
    "calibrate_rough": "rough",
    "calibrate_floor": "floor",
}


def _parse_floor_seeds(raw):
    """Parse optional `{sensor_id: [x, y, z]}` raw view-frame floor seeds."""
    if not isinstance(raw, dict):
        return None
    out = {}
    for k, v in raw.items():
        try:
            sid = int(k)
        except (TypeError, ValueError):
            continue
        if not isinstance(v, (list, tuple)) or len(v) != 3:
            continue
        try:
            pt = (float(v[0]), float(v[1]), float(v[2]))
        except (TypeError, ValueError):
            continue
        if all(math.isfinite(c) for c in pt):
            out[sid] = pt
    return out or None


def _parse_locked_sensors(raw):
    """Parse optional list of sensor IDs to keep fixed as world-frame anchors."""
    if not isinstance(raw, (list, tuple, set)):
        return []
    out = set()
    for v in raw:
        try:
            sid = int(v)
        except (TypeError, ValueError):
            continue
        if sid >= 0:
            out.add(sid)
    return sorted(out)


def build_session(cmd, current_rig=None, rig_meta=None):
    """Construct a calibration session dict and its tracker from a browser cmd."""
    tier = _CMD_TO_TIER[cmd.get("cmd")]
    # Fine defaults to stationary (stop-and-go) mode for unsynced/slow rigs;
    # "continuous" stays available for hardware-synced rigs.
    mode = cmd.get("mode", "stationary")
    seeds = _parse_floor_seeds(cmd.get("seeds")) if tier == "floor" else None
    locked_req = (_parse_locked_sensors(cmd.get("locked_sensors"))
                  if tier in ("fine", "rough") else [])
    if current_rig is not None:
        locked_sensors = [s for s in locked_req if s in current_rig]
    else:
        locked_sensors = locked_req
    default_seconds = {"fine": 60.0 if mode == "stationary" else 30.0,
                       "rough": 10.0,
                       "floor": 1.5 if seeds else 3.0}[tier]
    seconds = float(cmd.get("seconds", default_seconds))
    radius = None
    min_pairs = 0
    status_every = CALIB_STATUS_EVERY_S
    if tier == "fine":
        radius = float(cmd.get("ball_radius", 0.05))
        common = dict(
            min_points=int(cmd.get("min_points", 40)),
            max_points=int(cmd.get("max_points", 8000)),
            max_fit_rms=float(cmd.get("max_fit_rms", 0.012)),
            min_aspect=float(cmd.get("min_aspect", 0.5)))
        if mode == "continuous":
            tracker = calibration.BallTracker(radius, **common)
            min_pairs = int(cmd.get("min_pairs", 30))
        else:
            prior_tier = (rig_meta or {}).get("tier") if current_rig else None
            if prior_tier == "fine":
                prior_tol = float(cmd.get("prior_tol", 0.16))
            elif prior_tier in ("rough", "skeleton"):
                prior_tol = float(cmd.get("prior_tol", 0.35))
            else:
                prior_tol = None
            tracker = calibration.StationaryBallSampler(
                radius,
                still_window=float(cmd.get("still_window", 0.75)),
                min_still_time=float(cmd.get("min_still_time", 0.50)),
                max_still_speed=float(cmd.get("max_still_speed", 0.012)),
                still_radius=float(cmd.get("still_radius", 0.012)),
                move_dist=float(cmd.get("move_dist", 0.08)),
                min_still_sensors=int(cmd.get("min_still_sensors", 2)),
                min_samples=int(cmd.get("min_samples", 5)),
                late_join_window=float(cmd.get("late_join_window", 6.0)),
                locked_sensors=locked_sensors or None,
                max_fresh_age=float(cmd.get("max_fresh_age", 0.22)),
                max_window_rms=float(cmd.get("max_window_rms", 0.0085)),
                prior_rig=current_rig or None,
                prior_tol=prior_tol,
                dist_tol=float(cmd.get("dist_tol", 0.032)),
                **common)
            min_pairs = int(cmd.get("min_pairs", 6))
        status_every = float(cmd.get("status_every", 0.20))
    elif tier == "rough":
        tracker = calibration.CentroidTracker(
            min_points=int(cmd.get("min_points", 300)))
        min_pairs = int(cmd.get("min_pairs", 15))
    else:
        tracker = calibration.FloorSampler()
    session = {
        "tier": tier, "tracker": tracker, "seconds": seconds,
        "deadline": time.time() + seconds,
        "ball_radius": radius, "min_pairs": min_pairs,
        "mode": mode, "status_every": status_every,
        "target_captures": int(cmd.get("target_captures", 14)),
        "seeds": seeds,
        "locked_sensors": locked_sensors,
    }
    if tier == "rough":
        # Rough auto-upgrades to the skeleton solve when nodes stream pose
        # keypoints; collect both and prefer named joints.
        session["joints"] = calibration.JointTracker(
            min_conf=float(cmd.get("min_conf", 0.35)))
        session["min_joint_pairs"] = int(cmd.get("min_joint_pairs", 60))
    return session


def start_calibration(server, cmd):
    """Start a calibration collection session on `server` (or broadcast busy)."""
    with server._calib_lock:
        if server._calib_session is not None:
            server._broadcast_text({
                "type": "calib_status", "state": "busy",
                "tier": server._calib_session["tier"]})
            return
        session = build_session(cmd, current_rig=server._rig,
                                rig_meta=server._rig_meta)
        server._calib_session = session
    # Refresh IMU gravity on every node so cameras turned since connect are
    # leveled with their current orientation.
    send_fn = getattr(server, "send_to_nodes", None)
    if callable(send_fn):
        try:
            send_fn({"cmd": "set_imu", "once": True})
        except Exception:
            pass
    radius = session["ball_radius"]
    locked = session.get("locked_sensors") or []
    lock_note = (" (locked: %s)" % ",".join("K%d" % s for s in locked)
                 if locked else "")
    print("[preview] %s calibration: collecting for %.0f s%s%s" % (
        session["tier"], session["seconds"],
        " (ball r=%.3f m)" % radius if radius else "",
        lock_note))
    threading.Thread(target=server._calibration_loop, args=(session,),
                     daemon=True).start()


def cancel_calibration(server):
    """Cancel any active calibration session on `server` and return it."""
    with server._calib_lock:
        session = server._calib_session
        if session is not None:
            session["cancelled"] = True
            server._calib_session = None
        return session


def calibration_loop(server, session):
    """Broadcast collection progress, then solve when time is up (or once a
    stationary fine pass reaches its target capture count)."""
    tracker = session["tracker"]
    every = session.get("status_every", CALIB_STATUS_EVERY_S)
    while True:
        if session.get("cancelled"):
            return
        left = session["deadline"] - time.time()
        captures = getattr(tracker, "captures", None)
        if left <= 0 or (captures is not None and
                         captures >= session.get("target_captures", 14)):
            break
        msg = {
            "type": "calib_status", "state": "collecting",
            "tier": session["tier"], "seconds_left": round(left, 1),
            "centers": {str(s): n for s, n in tracker.counts().items()},
        }
        if session.get("mode"):
            msg["mode"] = session["mode"]
        if session.get("locked_sensors"):
            msg["locked"] = [str(s) for s in session["locked_sensors"]]
        if captures is not None:
            msg["captures"] = captures
            msg["target_captures"] = session.get("target_captures", 14)
            msg["capturing"] = getattr(tracker, "state", None) == "captured"
        if session.get("joints") is not None:
            msg["joints"] = {str(s): n for s, n
                             in session["joints"].counts().items()}
        balls = session.get("balls")
        if balls:
            members = set()
            get_members = getattr(tracker, "capture_members", None)
            if get_members is not None:
                members = get_members()
            now = time.time()
            mismatch_map = getattr(tracker, "mismatch", None) or {}
            still_map = getattr(tracker, "still", None) or {}
            fresh = {str(s): {"c": v["c"], "rms": v["rms"], "n": v["n"],
                              "still": bool(still_map.get(s, v.get("still", False))),
                              "mismatch": bool(mismatch_map.get(s, False)),
                              "cap": s in members}
                     for s, v in list(balls.items()) if now - v["t"] < 0.75}
            if fresh:
                msg["balls"] = fresh
        server._broadcast_text(msg)
        time.sleep(min(every, max(left, 0.02)))
    server._finish_calibration(session)


def feed_calibration(server, sensor_id, xyz):
    """Feed a RAW (pre-rig-transform) view-frame cloud into the active session.
    For fine passes, also stash the latest detected ball centre in the current
    wire (post-rig) frame for the viewer's LOCK marker."""
    session = server._calib_session
    if session is None or time.time() > session["deadline"]:
        return
    status = session["tracker"].add(sensor_id, time.time(), xyz)
    if session["tier"] == "fine":
        if status == "ok":
            c, rms, n = session["tracker"].last[sensor_id]
            disp_fn = getattr(server, "_display_rig", None)
            rig = disp_fn(sensor_id) if callable(disp_fn) else server._rig.get(sensor_id)
            if rig is not None:
                R, t = rig
                c = (np.asarray(c, dtype=np.float64).dot(
                    np.asarray(R, dtype=np.float64).T)
                    + np.asarray(t, dtype=np.float64))
            still = bool(getattr(session["tracker"], "still", {}).get(
                sensor_id, False))
            session.setdefault("balls", {})[sensor_id] = {
                "c": [float(c[0]), float(c[1]), float(c[2])],
                "rms": float(rms), "n": int(n), "still": still,
                "t": time.time(),
            }
        else:
            balls = session.get("balls")
            if balls and sensor_id in balls:
                balls[sensor_id]["still"] = False


def feed_joints(server, sensor_id, now, joints):
    """Feed RAW (pre-rig) view-frame 3D joints into an active rough session."""
    session = server._calib_session
    if (session is not None and session.get("joints") is not None
            and now <= session["deadline"]):
        session["joints"].add(sensor_id, now, joints)


def _extract_floor_rig(current_rig, rig_meta):
    """Return `({sid: (R, t)}, floor_y)` for sensors in `current_rig` whose
    floor plane has already been leveled onto `y = floor_y`."""
    if not current_rig or not rig_meta:
        return {}, None
    floor_y = rig_meta.get("floor_y")
    floor_sids = rig_meta.get("floor_sensors")
    if floor_sids is None:
        if rig_meta.get("tier") == "floor":
            floor_sids = list(current_rig)
            if floor_y is None:
                floor_y = 0.0
        else:
            return {}, None
    floor_rig = {int(s): current_rig[int(s)]
                 for s in floor_sids if int(s) in current_rig}
    if not floor_rig:
        return {}, None
    return floor_rig, (0.0 if floor_y is None else float(floor_y))


def _solve_session(session, sensor_gravity, current_rig, rig_meta,
                   sensor_rotations=None):
    """Solve a completed session. Returns (tier, rig, kept, unsolved, reason)."""
    tracker = session["tracker"]
    tier = session["tier"]
    tracked_sensors = None
    samples = None
    prev = None
    seeds = session.get("seeds") if tier == "floor" else None
    rots = sensor_rotations or {}
    floor_rig, _ = _extract_floor_rig(current_rig, rig_meta)
    old_ref = (rig_meta or {}).get("ref")
    meta_sensors = (rig_meta or {}).get("sensors", {})
    locked_req = session.get("locked_sensors") or []
    locked_rig = ({int(s): current_rig[int(s)]
                   for s in locked_req if int(s) in current_rig}
                  if tier in ("fine", "rough") and current_rig else {})

    def _preferred_ref(track_keys):
        if old_ref is not None and old_ref in floor_rig and old_ref in track_keys:
            return old_ref
        return None

    gravities = {}
    for sid in set(sensor_gravity) | set(rots):
        eg = camera_modes.effective_gravity_view(
            sensor_gravity.get(sid), rots.get(sid))
        if eg is not None:
            gravities[sid] = eg
    if tier == "fine":
        ransac_thr = 0.020 if session.get("mode") == "stationary" else 0.030
        rig = calibration.solve_rig(tracker.tracks,
                                    ref=_preferred_ref(tracker.tracks),
                                    min_pairs=session["min_pairs"],
                                    gravities=gravities or None,
                                    ransac_threshold=ransac_thr,
                                    floor_rig=floor_rig or None,
                                    locked_rig=locked_rig or None,
                                    locked_meta=meta_sensors)
    elif tier == "rough":
        rig = {}
        joint_tracker = session.get("joints")
        if joint_tracker is not None and joint_tracker.tracks:
            rig_sk = calibration.solve_skeleton(
                joint_tracker.tracks,
                ref=_preferred_ref(joint_tracker.tracks),
                min_pairs=session["min_joint_pairs"],
                gravities=gravities or None,
                floor_rig=floor_rig or None,
                locked_rig=locked_rig or None,
                locked_meta=meta_sensors)
            # Upgrade only if the joint solve covered every unlocked sensor seen
            # so a mixed rig (one node without pose) falls back to centroid solve.
            seen = set(tracker.tracks) | set(joint_tracker.tracks)
            if rig_sk and set(rig_sk) >= seen and (
                    not locked_rig or bool(set(rig_sk) - set(locked_rig))):
                rig = rig_sk
                tier = "skeleton"
                tracked_sensors = set(joint_tracker.tracks)
        if not rig:
            rig = calibration.solve_rough(tracker.tracks, gravities,
                                          ref=_preferred_ref(tracker.tracks),
                                          min_pairs=session["min_pairs"],
                                          floor_rig=floor_rig or None,
                                          locked_rig=locked_rig or None,
                                          locked_meta=meta_sensors)
    else:
        samples = tracker.stacked()
        hints = {}
        init_rots = {}
        for sid in samples:
            g = gravities.get(sid) or (0.0, -1.0, 0.0)
            rig_i = current_rig.get(sid)
            up = -np.asarray(g, dtype=np.float64)
            if rig_i is not None:
                up = np.asarray(rig_i[0], dtype=np.float64).dot(up)
            else:
                rot = rots.get(sid)
                if rot is None:
                    rot = camera_modes.rotation_from_gravity_view(
                        sensor_gravity.get(sid)) or 0
                if rot:
                    init_rots[sid] = rot
                    R0 = np.asarray(camera_modes.roll_matrix_view(rot),
                                    dtype=np.float64)
                    up = R0.dot(up)
            hints[sid] = up
        meta_sensors = (rig_meta or {}).get("sensors", {})
        prev = {sid: {"R": R, "t": t,
                      "rms": meta_sensors.get(sid, {}).get("rms", 0.0),
                      "pairs": meta_sensors.get(sid, {}).get("pairs", 0)}
                for sid, (R, t) in list(current_rig.items())}
        rig = calibration.solve_floor_level(
            samples, hints, rig=prev, ref=(rig_meta or {}).get("ref"),
            seeds=seeds, initial_rotations=init_rots, target_y=0.0)

    if not rig or (locked_rig and not (set(rig) - set(locked_rig))):
        if locked_rig:
            lock_names = ", ".join("K%d" % s for s in sorted(locked_rig))
            fine_reason = (
                "could not align unlocked camera(s) to locked %s: hold the ball "
                "STILL where an unlocked camera AND at least one locked camera "
                "both see it" % lock_names
                if session.get("mode") == "stationary" else
                "too few ball correspondences between unlocked camera(s) and "
                "locked %s" % lock_names)
            rough_reason = (
                "could not align unlocked camera(s) to locked %s: ensure the "
                "subject is visible to both an unlocked camera and a locked camera"
                % lock_names)
        else:
            fine_reason = (
                "too few held positions: hold the ball STILL at several spots "
                "(each seen by >=2 cameras) so captures accumulate"
                if session.get("mode") == "stationary" else
                "no ball detections passed the gates: background captured on "
                "every sensor, ball (only) in frame?")
            rough_reason = "no usable centroid tracks: is a subject in frame?"
        floor_reason = (
            "no flat floor plane found at the picked spot(s): click a clear "
            "patch of floor with background cleared"
            if seeds else
            "no credible floor plane on any sensor: is the "
            "floor in view (clear the background subtraction)?")
        reason = {
            "fine": fine_reason,
            "rough": rough_reason,
            "skeleton": rough_reason,
            "floor": floor_reason,
        }[tier]
        return tier, {}, [], [], reason

    # Keep a prior transform for any sensor this pass could not register when
    # the reference sensor matches (or when locked anchors fix the world frame),
    # so a partial pass never drops an unseen camera back to raw.
    kept = []
    if tier in ("fine", "rough", "skeleton") and current_rig:
        same_frame = bool(locked_rig) or (
            old_ref is not None and (old_ref == min(rig)
                                     or (old_ref in floor_rig and old_ref in rig)))
        if same_frame:
            for sid, (R, t) in list(current_rig.items()):
                if sid not in rig:
                    m = meta_sensors.get(sid) or meta_sensors.get(str(sid)) or {}
                    rig[sid] = {"R": R, "t": t,
                                "rms": float(m.get("rms", 0.0)),
                                "pairs": int(m.get("pairs", 0))}
                    kept.append(sid)

    # Never shift XZ when locked cameras anchor the world frame (their R, t must
    # stay bit-for-bit identical!).
    if tier in ("fine", "rough", "skeleton") and len(rig) >= 2 and not locked_rig:
        rig = calibration.center_rig_xz(rig)

    if tier == "floor":
        targets = seeds if seeds is not None else samples
        unsolved = sorted(sid for sid in targets
                          if rig.get(sid) is prev.get(sid))
    else:
        unsolved = sorted((tracked_sensors or set(tracker.tracks)) - set(rig))
    return tier, rig, kept, unsolved, None


def finish_calibration(server, session):
    """Finalize and persist a completed calibration session, then announce."""
    with server._calib_lock:
        if server._calib_session is not session:
            return
        server._calib_session = None
    tracker = session["tracker"]
    sensor_rots = dict(getattr(server, "_sensor_rotation", None) or {})
    prev_floor_rig, prev_floor_y = _extract_floor_rig(
        server._rig, server._rig_meta)
    tier, rig, kept, unsolved, reason = _solve_session(
        session, server._sensor_gravity, server._rig, server._rig_meta,
        sensor_rotations=sensor_rots)
    if not rig:
        print("[preview] %s calibration failed: %s" % (tier, reason))
        server._broadcast_text({
            "type": "calib_status", "state": "failed", "tier": tier,
            "reason": reason,
            "centers": {str(s): n for s, n in tracker.counts().items()}})
        return

    path = server.rig_calib_path or "rig_calib.json"
    ref = (server._rig_meta or {}).get("ref")
    if (ref is None or ref not in rig or
            (prev_floor_rig and ref not in prev_floor_rig
             and (set(rig) & set(prev_floor_rig)))):
        floored_solved = [s for s in rig if s in prev_floor_rig]
        ref = min(floored_solved) if floored_solved else min(rig)
    out_floor_y = None
    out_floor_sensors = None
    if tier == "floor":
        out_floor_y = 0.0
        targets = set(session["seeds"]) if session.get("seeds") else set(rig)
        newly_floored = (targets & set(rig)) - set(unsolved)
        out_floor_sensors = sorted(
            (set(prev_floor_rig) & set(rig)) | newly_floored)
    elif tier in ("rough", "skeleton"):
        if prev_floor_rig and (set(rig) & set(prev_floor_rig)):
            out_floor_y = prev_floor_y
            out_floor_sensors = sorted(s for s in rig if s in prev_floor_rig)
    elif tier == "fine":
        if prev_floor_rig and (set(rig) & set(prev_floor_rig)):
            out_floor_y = prev_floor_y
            out_floor_sensors = sorted(rig)
    calibration.save_rig_calib(path, rig, tier=tier, ref=ref,
                               ball_radius=session["ball_radius"],
                               floor_y=out_floor_y,
                               floor_sensors=out_floor_sensors)
    for sid in sorted(rig):
        print("[preview] %s calibration sensor %d: rms %.1f mm over %d pairs"
              % (tier, sid, rig[sid]["rms"] * 1000, rig[sid]["pairs"]))
    if server.rig_calib_path:
        server._load_rig_calib(announce=True, force=True)
    else:
        server._rig, server._rig_meta = calibration.load_rig_calib(path)
        server._announce_rig_change()
    locked_ids = [s for s in (session.get("locked_sensors") or []) if s in rig]
    done_msg = {
        "type": "calib_status", "state": "done", "tier": tier,
        "sensors": {str(sid): {"rms": s["rms"], "pairs": s["pairs"]}
                    for sid, s in rig.items()},
        "kept": [str(s) for s in kept],
        "locked": [str(s) for s in locked_ids],
        "unsolved": [str(s) for s in unsolved],
    }
    if out_floor_y is not None:
        done_msg["floor_y"] = out_floor_y
    if tier == "floor":
        done_msg["seeded"] = bool(session.get("seeds"))
    server._broadcast_text(done_msg)
