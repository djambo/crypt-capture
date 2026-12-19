"""
Unit tests for PC-side real-data depth enhancement (central/depth_enhance.py),
counterfactual 3D skeleton motion branching (central/motion_branch.py), and
PreviewServer WS flows (set_enhance, spawn_branch, clear_branches) while
preserving zero-copy CPV4 pass-through when enhancement is OFF.

Run: python3 tests/test_ai_and_branching.py
"""

import io
import math
import os
import socket
import struct
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image

from central import depth_enhance, geometry, motion_branch, preview_server as ps
from protocol import rvl
from protocol.frame import Frame, encode_calib


def test_depth_enhancer_hole_fill_and_discontinuity_preservation():
    """Fills 1x1 and 2x2 interior ToF dropout holes cleanly without bridging a
    > 60 mm depth discontinuity and without dilating outer silhouettes."""
    h, w = 64, 64
    depth = np.zeros((h, w), dtype=np.uint16)
    # Foreground plane at 1500 mm (rows 12..44, cols 10..28)
    depth[12:44, 10:28] = 1500
    # Background plane at 2100 mm separated by a 1-px gap at col 28 (600 mm jump!)
    depth[12:44, 29:50] = 2100

    # Punch a 1x1 interior hole and a 2x2 interior hole in foreground
    depth[20, 18] = 0
    depth[28:30, 16:18] = 0
    # Add an isolated flying pixel out in empty space (should be rejected)
    depth[5, 5] = 1800

    enh = depth_enhance.DepthEnhancer(
        enabled=True, hole_fill_px=2, smooth_sigma=25.0, discontinuity_mm=60.0)
    out = enh.enhance(0, depth, now=0.0)

    # Interior holes filled near 1500 mm
    assert abs(int(out[20, 18]) - 1500) <= 5, out[20, 18]
    assert np.all(np.abs(out[28:30, 16:18].astype(np.int32) - 1500) <= 5), \
        out[28:30, 16:18]

    # 1-px discontinuity gap between 1500 mm and 2100 mm MUST remain 0 (unbridged)
    assert np.all(out[12:44, 28] == 0), "bridged 600 mm depth discontinuity!"

    # Outer straight silhouette boundary must NOT dilate outward
    assert np.all(out[11, 10:28] == 0), "outer top silhouette dilated"
    assert np.all(out[12:44, 9] == 0), "outer left silhouette dilated"

    # Isolated flying pixel rejected
    assert out[5, 5] == 0, "flying pixel not rejected"
    print("depth enhancer hole fill + discontinuity + outlier rejection: OK")


def test_depth_enhancer_temporal_spike_and_pluggable_backends():
    """Temporal spike rejection suppresses a single-frame multipath glitch;
    pluggable NeuralDepthBackend and NullAvatar3DGSBackend work cleanly."""
    h, w = 32, 32
    base = np.zeros((h, w), dtype=np.uint16)
    base[8:24, 8:24] = 1600
    enh = depth_enhance.DepthEnhancer(
        enabled=True, hole_fill_px=1, smooth_sigma=0.0,
        discontinuity_mm=60.0, temporal_jump_mm=120.0)

    enh.enhance(0, base, now=0.0)
    enh.enhance(0, base, now=0.033)
    # Single-frame multipath spike on 2 adjacent pixels (+500 mm)
    glitched = base.copy()
    glitched[15, 15] = 2100
    glitched[15, 16] = 2100
    out = enh.enhance(0, glitched, now=0.066)
    assert abs(int(out[15, 15]) - 1600) <= 5, out[15, 15]
    assert abs(int(out[15, 16]) - 1600) <= 5, out[15, 16]

    # Custom NeuralDepthBackend hook
    calls = []

    class _MockNeural(depth_enhance.NeuralDepthBackend):
        name = "mock-neural"
        replaces_heuristic = True

        def enhance_depth(self, sensor_id, depth_u16, rgb_grid=None,
                          timestamp_s=None):
            calls.append(sensor_id)
            return np.where(depth_u16 > 0, depth_u16 + 10, 0).astype(np.uint16)

    enh_nn = depth_enhance.DepthEnhancer(enabled=True, neural_backend=_MockNeural())
    out_nn = enh_nn.enhance(3, base, now=1.0)
    assert calls == [3]
    assert int(out_nn[15, 15]) == 1610

    # NullAvatar3DGSBackend interface contract
    avatar = depth_enhance.NullAvatar3DGSBackend()
    res = avatar.fit_avatar([], {})
    assert res["ok"] is False and res["backend"] == "none"
    print("depth enhancer temporal spike + pluggable backends: OK")


def _walking_skeleton(t, vx=0.2, vz=0.8):
    """Synthetic walking fused skeleton moving at constant (vx, 0, vz)."""
    out = {}
    for j, (x, y, z) in motion_branch._DEFAULT_POSE.items():
        out[j] = ((x + vx * t, y, z + vz * t), 0.95)
    return out


def test_motion_branch_c1_continuity_and_floor_grounding():
    """Generated counterfactual branches match live pose AND velocity at t=0
    (exact C1 continuity), diverge smoothly over horizon, and stay floor-grounded."""
    eng = motion_branch.MotionBranchEngine(fps=30, floor_y=0.0)
    vx_true, vz_true = 0.25, 0.85
    for i in range(12):
        t = 100.0 + i / 30.0
        eng.push_skeleton(_walking_skeleton(i / 30.0, vx=vx_true, vz=vz_true),
                          timestamp_s=t)

    live_pose = _walking_skeleton(11 / 30.0, vx=vx_true, vz=vz_true)
    res = eng.spawn_branch(count=3, style="diverge", horizon_s=4.0)
    assert res["type"] == "motion_branch" and res["action"] == "spawn"
    assert len(res["branches"]) == 3
    styles = [b["style"] for b in res["branches"]]
    assert styles == ["diverge_left", "diverge_right", "pause_look_back"], styles

    dt = 1.0 / 30.0
    for b in res["branches"]:
        frames = b["frames"]
        assert len(frames) == 121  # 4.0s * 30fps + 1
        assert frames[0]["t"] == 0.0
        # C0 continuity at t=0: every joint matches live pose within rounding (1e-3 m)
        for j, (lp, _c) in live_pose.items():
            jp0 = frames[0]["joints"][str(j)]
            err0 = math.sqrt((jp0[0] - lp[0]) ** 2 + (jp0[1] - lp[1]) ** 2
                             + (jp0[2] - lp[2]) ** 2)
            assert err0 < 1e-3, (b["style"], j, err0)

        # C1 continuity at t=0: initial finite-difference velocity matches live velocity
        r0 = frames[0]["root"]
        r1 = frames[1]["root"]
        vx_init = (r1[0] - r0[0]) / dt
        vy_init = (r1[1] - r0[1]) / dt
        vz_init = (r1[2] - r0[2]) / dt
        assert abs(vx_init - vx_true) < 0.05, (b["style"], vx_init, vx_true)
        assert abs(vy_init) < 0.05, (b["style"], vy_init)
        assert abs(vz_init - vz_true) < 0.05, (b["style"], vz_init, vz_true)

        # Floor grounding: no joint dips below floor_y (0.0) across full horizon
        for fr in frames:
            for jid, jv in fr["joints"].items():
                assert jv[1] >= -1e-3, (b["style"], fr["t"], jid, jv[1])

    # Diverge left vs diverge right must separate laterally by t=4s
    end_l = res["branches"][0]["frames"][-1]["root"]
    end_r = res["branches"][1]["frames"][-1]["root"]
    sep = math.hypot(end_l[0] - end_r[0], end_l[2] - end_r[2])
    assert sep > 1.0, "diverge_left and diverge_right did not separate: %.2f m" % sep

    # Custom MotionDiffusionBackend hook overrides procedural generator
    class _MockMDM(motion_branch.MotionDiffusionBackend):
        name = "mock-mdm"

        def generate_branches(self, history, count, style, horizon_s, fps, floor_y):
            return [{
                "id": "mdm-1", "style": style, "fps": fps,
                "horizon_s": horizon_s, "origin": [0, 1, 0],
                "velocity": [0, 0, 0], "heading": 0.0,
                "frames": [{"t": 0.0, "root": [0, 1, 0], "yaw": 0.0, "joints": {}}],
            }]

    eng_mdm = motion_branch.MotionBranchEngine(backend=_MockMDM())
    res_mdm = eng_mdm.spawn_branch(count=1, style="step_reach", horizon_s=2.0)
    assert res_mdm["branches"][0]["id"] == "mdm-1"
    print("motion branch C1 continuity + floor grounding + MDM hook: OK (sep=%.2f m)" % sep)


def test_preview_server_ws_enhance_branch_and_cpv4_zerocopy():
    """Verify set_enhance latching, spawn_branch/clear_branches WS flow,
    CPV4 zero-copy untouched when enhance is OFF, and active hole-fill when ON."""
    srv = ps.PreviewServer(rig_calib="", wire="cpv4", stride=1, max_points=0,
                           temporal_denoise=None, spatial_denoise=None,
                           scene_sync=False)
    texts = []
    srv._broadcast_text = texts.append

    # Fresh server has no latched enhance key (matches existing relay_state tests)
    assert "enhance" not in srv._relay_state_message()["settings"]
    assert not srv._enhance_active()

    # Feed a fused skeleton into _motion_branch and spawn + clear via WS cmds
    srv._motion_branch.push_skeleton(_walking_skeleton(0.0), timestamp_s=10.0)
    srv._motion_branch.push_skeleton(_walking_skeleton(0.1), timestamp_s=10.1)
    srv._on_browser_command({
        "cmd": "spawn_branch", "count": 2, "style": "diverge", "horizon_s": 3.0,
    })
    assert texts and texts[-1]["type"] == "motion_branch"
    assert texts[-1]["action"] == "spawn" and len(texts[-1]["branches"]) == 2
    srv._on_browser_command({"cmd": "clear_branches"})
    assert texts[-1] == {"type": "motion_branch", "action": "clear", "branches": []}

    # Build a CVF1 RVL + cropped JPEG frame with an interior 1x1 hole
    w, h = 64, 48
    depth = np.zeros((h, w), dtype=np.uint16)
    depth[10:36, 12:44] = 1750
    depth[20, 24] = 0  # interior ToF hole
    d_rvl = rvl.compress(depth)
    buf = io.BytesIO()
    Image.fromarray(np.full((26, 32, 3), 120, dtype=np.uint8)).save(
        buf, format="JPEG", quality=80)
    c_payload = struct.pack("<HHHH", 12, 10, 32, 26) + buf.getvalue()

    def _run_one_frame():
        got = []
        srv._broadcast = lambda sid, payload: got.append(bytes(payload))
        s_srv, s_cli = socket.socketpair()
        s_cli.sendall(encode_calib(0, w, h, 50.0, 50.0, w / 2.0, h / 2.0))
        s_cli.sendall(Frame(0, 1, 1_700_000_000_000_000_000, w, h,
                            d_rvl, c_payload, True, True, 1, True).encode())
        s_cli.shutdown(socket.SHUT_WR)
        srv._serve_node(s_srv, ("test", 0))
        s_cli.close()
        return got[0]

    # 1. With enhance OFF (default): monkeypatch rvl.decompress to fail -> proves
    #    CPV4 zero-copy pass-through is 100% untouched!
    orig_dec = rvl.decompress
    orig_dec_into = getattr(rvl, "decompress_into", None)

    def _boom(*_a, **_kw):
        raise AssertionError("RVL decode called while enhance is OFF!")

    rvl.decompress = _boom
    if orig_dec_into is not None:
        rvl.decompress_into = _boom
    try:
        out_off = _run_one_frame()
        assert out_off[:4] == b"CPV4"
    finally:
        rvl.decompress = orig_dec
        if orig_dec_into is not None:
            rvl.decompress_into = orig_dec_into

    # 2. Enable enhance via WS `set_enhance` -> latches & broadcasts relay_state
    texts.clear()
    srv._on_browser_command({
        "cmd": "set_enhance", "enabled": True,
        "hole_fill_px": 2, "smooth_sigma": 20.0,
    })
    assert texts and texts[-1]["type"] == "relay_state"
    assert texts[-1]["settings"]["enhance"] == {
        "enabled": True, "hole_fill_px": 2, "smooth_sigma": 20.0,
    }

    # Run frame with enhance ON: interior hole at (20, 24) is filled!
    out_on = _run_one_frame()
    assert out_on[:4] == b"CPV4"
    dlen, clen, cx0, cy0, cbw, cbh = struct.unpack_from("<IIHHHH", out_on, 28)
    dec_d = np.frombuffer(
        rvl.decompress(out_on[44:44 + dlen], w * h), dtype=np.uint16
    ).reshape(h, w)
    assert abs(int(dec_d[20, 24]) - 1750) <= 5, dec_d[20, 24]
    # Cropped JPEG color stayed pass-through verbatim!
    dpad = (4 - (dlen & 3)) & 3
    assert out_on[44 + dlen + dpad:44 + dlen + dpad + clen] == c_payload[8:]

    # 3. Disable enhance via WS `set_enhance` -> returns to zero-copy pass-through!
    srv._on_browser_command({"cmd": "set_enhance", "enabled": False})
    assert not srv._enhance_active()
    assert srv._relay_state_message()["settings"]["enhance"]["enabled"] is False
    print("preview_server set_enhance + spawn_branch + CPV4 zero-copy: OK")


def test_depth_enhancer_c_parity_curvature_and_speed():
    """Confirm C fast-path (`depth_enhance_u16`) matches NumPy semantics
    (exact mask, <= 1 mm diff), preserves curved limb geometry without inward
    shell shrinkage, and runs < 3 ms/frame on a 640x576 human subject so 3
    sensors easily hold 30 fps."""
    h, w = 576, 640
    rng = np.random.RandomState(123)
    yy, xx = np.mgrid[0:h, 0:w]

    # Realistic human-sized curved torso + limb (~26k valid px, bbox ~160x400)
    dx_t = (xx - 320.0) / 56.0
    in_torso = (yy >= 88) & (yy <= 488) & (np.abs(dx_t) <= 0.96)
    z_clean = np.zeros((h, w), dtype=np.float32)
    z_clean[in_torso] = 1850.0 + 130.0 * (
        1.0 - np.sqrt(np.clip(1.0 - dx_t[in_torso] ** 2, 0.0, 1.0))
    )
    dx_a = (xx - 285.0) / 22.0
    in_arm = (yy >= 170) & (yy <= 330) & (np.abs(dx_a) <= 0.94)
    z_clean[in_arm] = 1580.0 + 45.0 * (
        1.0 - np.sqrt(np.clip(1.0 - dx_a[in_arm] ** 2, 0.0, 1.0))
    )
    clean_u16 = np.rint(z_clean).astype(np.uint16)

    enh_c = depth_enhance.DepthEnhancer(
        enabled=True, hole_fill_px=2, smooth_sigma=25.0,
        discontinuity_mm=60.0, use_c=True)
    enh_np = depth_enhance.DepthEnhancer(
        enabled=True, hole_fill_px=2, smooth_sigma=25.0,
        discontinuity_mm=60.0, use_c=False)
    assert enh_c.backend == "c", "expected C fast-path backend, got %s" % enh_c.backend

    # 1. Curvature-safe bilateral check on noiseless curved limb + torso
    out_clean_c = enh_c.enhance(0, clean_u16, now=0.0)
    out_clean_np = enh_np.enhance(0, clean_u16, now=0.0)
    assert np.array_equal(out_clean_c != 0, out_clean_np != 0)
    assert int(np.abs(out_clean_c.astype(np.int32)
                      - out_clean_np.astype(np.int32)).max()) <= 1
    both = (clean_u16 > 0) & (out_clean_c > 0)
    shift = np.abs(out_clean_c[both].astype(np.int32)
                   - clean_u16[both].astype(np.int32))
    assert float(shift.mean()) <= 1.0, "curved limb shifted: mean=%.2f mm" % shift.mean()
    assert int(shift.max()) <= 4, "curved limb max shift=%d mm" % int(shift.max())

    # 2. High-range uint16 (> 32767 mm) parity check for SSE2 pack path
    hi = np.zeros((32, 32), dtype=np.uint16)
    hi[8:24, 8:24] = 50000
    hi[12, 12] = 0
    hi[16:18, 16:18] = 65535
    oc_hi = enh_c.enhance(9, hi, now=0.0)
    on_hi = enh_np.enhance(9, hi, now=0.0)
    assert np.array_equal(oc_hi, on_hi)
    assert int(oc_hi[12, 12]) == 50000 and int(oc_hi[16, 16]) == 65535

    # 3. Multi-frame noisy + hole + flying-pixel + temporal spike parity
    enh_c.reset()
    enh_np.reset()
    seq = []
    valid_m = clean_u16 > 0
    for i in range(6):
        fr = clean_u16.copy()
        noise = rng.normal(0.0, 4.5, fr.shape)
        fr[valid_m] = np.clip(
            np.rint(fr[valid_m].astype(np.float32) + noise[valid_m]),
            500.0, 60000.0).astype(np.uint16)
        fr[valid_m & (rng.rand(h, w) < 0.015)] = 0
        # Add isolated flying pixels near subject bbox
        fr[95, 250] = 2400
        fr[470, 390] = 1100
        if i == 3:
            # Single-frame multipath spike on 2 adjacent interior pixels
            fr[250, 320] = 2450
            fr[250, 321] = 2450
        seq.append(fr)

    out_buf = np.empty((h, w), dtype=np.uint16)
    for i, fr in enumerate(seq):
        oc = enh_c.enhance(0, fr, now=i / 30.0, out=out_buf)
        assert oc is out_buf
        on = enh_np.enhance(0, fr, now=i / 30.0)
        assert np.array_equal(oc != 0, on != 0), "mask mismatch on frame %d" % i
        md = int(np.abs(oc.astype(np.int32) - on.astype(np.int32)).max())
        assert md <= 1, "C vs NumPy diff %d mm on frame %d" % (md, i)

    # 4. Speed benchmark on 640x576 human subject (< 3 ms/frame single-thread,
    #    and 3 concurrent sensor threads well under 30 fps 33 ms budget)
    n_bench = 40
    t0 = time.perf_counter()
    for i in range(n_bench):
        enh_c.enhance(0, seq[i % len(seq)], now=10.0 + i / 30.0)
    ms_per_frame = (time.perf_counter() - t0) * 1000.0 / n_bench
    assert ms_per_frame < 3.0, (
        "C depth_enhance_u16 too slow: %.2f ms/frame (budget < 3.0 ms)" % ms_per_frame
    )

    enh_par = depth_enhance.DepthEnhancer(
        enabled=True, hole_fill_px=2, smooth_sigma=25.0, use_c=True)
    for sid in (0, 1, 2):
        enh_par.enhance(sid, seq[0], now=0.0)
        enh_par.enhance(sid, seq[1], now=0.033)

    def _run_sensor(sid):
        for i in range(30):
            enh_par.enhance(sid, seq[i % len(seq)], now=1.0 + i / 30.0)

    t0 = time.perf_counter()
    threads = [threading.Thread(target=_run_sensor, args=(sid,)) for sid in (0, 1, 2)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    ms_per_3cam_bundle = (time.perf_counter() - t0) * 1000.0 / 30.0
    assert ms_per_3cam_bundle < 10.0, (
        "3-sensor parallel depth enhance too slow: %.2f ms/bundle" % ms_per_3cam_bundle
    )
    print("depth enhancer C parity + curvature + speed: OK "
          "(%.2f ms/frame, %.2f ms per 3-cam bundle, mean curved shift %.3f mm)" % (
              ms_per_frame, ms_per_3cam_bundle, float(shift.mean())))


if __name__ == "__main__":
    test_depth_enhancer_hole_fill_and_discontinuity_preservation()
    test_depth_enhancer_temporal_spike_and_pluggable_backends()
    test_depth_enhancer_c_parity_curvature_and_speed()
    test_motion_branch_c1_continuity_and_floor_grounding()
    test_preview_server_ws_enhance_branch_and_cpv4_zerocopy()
    print("all AI enhancement & motion branching tests passed")
