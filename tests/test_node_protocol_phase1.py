"""
Phase 1 node & protocol unit tests:
  - Bit-exact C vs NumPy RVL parity & decompress_into (including fallback)
  - Bit-exact C vs NumPy fused mask (uint16 plate_threshold_u16, denoise, erode)
  - 2px edge-bleed + mean foreground RGB fill (C vs NumPy parity, smaller JPEG
    and higher silhouette-edge PSNR than black-fill)
  - protocol/frame.py message_buffered() Linux FIONREAD zero-copy check + mock
    socket fallback
  - CaptureClock hardware-synced timestamp_ns & deterministic cross-node frame_id
  - _SendQueue priority control drain + Condition wakeup (no 4 ms sleep poll)
  - Pose pre-letterbox (letterbox_to_rgb + infer_preletterboxed rescale)
  - Python 3.6 AST compatibility across ALL node/*.py and protocol/*.py files

Run: python3 -m tests.test_node_protocol_phase1
"""

import ast
import glob
import io
import os
import socket
import struct
import sys
import threading
import time
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

if "pyk4a" not in sys.modules:
    stub = types.ModuleType("pyk4a")
    stub.PyK4A = type("PyK4A", (), {})
    stub.Config = type("Config", (), {})
    stub.DepthMode = types.SimpleNamespace(
        NFOV_UNBINNED=1, NFOV_2X2BINNED=2, WFOV_2X2BINNED=3, WFOV_UNBINNED=4)
    stub.ColorResolution = types.SimpleNamespace(
        RES_720P=1, RES_1080P=2, RES_1440P=3, RES_1536P=4, RES_2160P=5,
        RES_3072P=6)
    stub.FPS = types.SimpleNamespace(FPS_5=1, FPS_15=2, FPS_30=3)
    stub.ImageFormat = types.SimpleNamespace(COLOR_BGRA32=1)
    stub.WiredSyncMode = types.SimpleNamespace(
        STANDALONE=1, MASTER=2, SUBORDINATE=3)
    stub.CalibrationType = types.SimpleNamespace(ACCEL=1, DEPTH=2, COLOR=3)
    sys.modules["pyk4a"] = stub

from node.background import (BackgroundSubtractor, denoise_mask, erode_mask,
                             foreground_mask, fused_mask_depth,
                             plate_threshold_u16)
from node.kinect_node import (CaptureClock, _SendQueue, _configure_tcp_socket,
                              _encode_jpeg, bleed_mean_fill)
from node.pose import COCO_JOINTS, decode_movenet, letterbox, letterbox_to_rgb
from protocol import frame as F
from protocol import rvl


def test_c_rvl_and_decompress_into():
    assert rvl.has_c_fastpath(), "expected gcc C fast-path to build on this host"
    assert rvl.encoder_name() == "c"
    assert rvl.decoder_name() == "c"

    rng = np.random.RandomState(7)
    d = np.zeros((120, 160), dtype=np.uint16)
    d[20:100, 40:120] = (1400 + rng.randint(-15, 16, (80, 80))).astype(np.uint16)
    d[50:60, 70:80] = 0

    c_bytes = rvl._compress_c(d)
    np_bytes = rvl._compress_np(d)
    assert c_bytes == np_bytes, "C RVL must be bit-identical to NumPy RVL"

    out2d = np.full_like(d, 9999)
    ret = rvl.decompress_into(c_bytes, out2d)
    assert ret is out2d
    assert np.array_equal(out2d, d)

    # Non-contiguous or wrong dtype must raise ValueError.
    bad = np.empty((120, 160), dtype=np.int32)
    try:
        rvl.decompress_into(c_bytes, bad)
        raise AssertionError("expected ValueError for int32 buffer")
    except ValueError:
        pass

    # Verify truncated buffer fails safely without crashing.
    out_trunc = np.full(d.size, 77, dtype=np.uint16)
    assert rvl._decompress_c_into(c_bytes[:4], out_trunc) is False
    print("C RVL + decompress_into: OK")


def test_fused_mask_bit_exact_parity():
    rng = np.random.RandomState(42)
    h, w = 96, 128
    # Fractional float32 plate + edge cases: 0 (unknown), < margin, exact int,
    # and > 65535.
    plate = rng.uniform(0.0, 4000.0, size=(h, w)).astype(np.float32)
    plate[0:10, 0:20] = 0.0
    plate[10:20, 0:20] = 25.5
    plate[20:30, 0:20] = 2000.0
    plate[30:40, 0:20] = 2000.4

    depth = rng.randint(0, 4000, size=(h, w)).astype(np.uint16)
    depth[40:80, 40:90] = rng.randint(1000, 1500, size=(40, 50)).astype(np.uint16)
    plate[40:80, 40:90] = 2500.3
    depth[55:60, 60:65] = 0

    for margin in (0, 50, 100):
        pt = plate_threshold_u16(plate, margin)
        # Check exact integer threshold equivalence to float32 formula.
        fg_ref = foreground_mask(plate, depth, margin)
        fg_u16 = (pt == 0) | (depth < pt)
        valid = depth > 0
        assert np.array_equal(valid & fg_ref, valid & fg_u16), (
            "uint16 threshold mismatch at margin=%d" % margin)

        for dn in (0, 2, 4):
            for er in (0, 1, 2):
                # Reference NumPy pipeline
                keep = (depth > 0) & foreground_mask(plate, depth, margin)
                keep = denoise_mask(keep, dn)
                if er > 0:
                    keep = erode_mask(keep, er)
                ref = np.where(keep, depth, 0).astype(np.uint16)
                ref_pts = int(keep.sum())

                # Fused C pipeline
                got, pts, bbox = fused_mask_depth(
                    depth, pt, min_neighbors=dn, erode_px=er)
                assert pts == ref_pts, (margin, dn, er, pts, ref_pts)
                assert np.array_equal(got, ref), (margin, dn, er)
                if pts == 0:
                    assert bbox == (0, 0, 0, 0)
                else:
                    rows = np.flatnonzero(keep.any(axis=1))
                    cols = np.flatnonzero(keep.any(axis=0))
                    exp_bb = (int(cols[0]), int(rows[0]),
                              int(cols[-1] - cols[0] + 1),
                              int(rows[-1] - rows[0] + 1))
                    assert bbox == exp_bb, (bbox, exp_bb)

    # Check BackgroundSubtractor cached threshold invalidation.
    bg = BackgroundSubtractor(margin_mm=50)
    bg.plate = plate
    t1 = bg.threshold_u16()
    t2 = bg.threshold_u16()
    assert t1 is t2, "threshold_u16 should be cached"
    bg.margin = 100
    t3 = bg.threshold_u16()
    assert t3 is not t1, "margin change must invalidate threshold cache"
    print("fused_mask_depth C vs NumPy bit-exact parity: OK")


def test_bleed_mean_fill_and_jpeg_win():
    from PIL import Image

    h, w = 120, 100
    yy, xx = np.mgrid[0:h, 0:w]
    mask = ((xx - 50) ** 2 / 32.0 ** 2 + (yy - 60) ** 2 / 46.0 ** 2) < 1.0
    bgra = np.zeros((h, w, 4), dtype=np.uint8)
    bgra[..., 0] = np.clip(90 + xx, 0, 255)      # B
    bgra[..., 1] = np.clip(110 + yy // 2, 0, 255)  # G
    bgra[..., 2] = np.clip(160 + xx // 3, 0, 255)  # R
    bgra[..., 3] = 255

    # C bleed+mean fill vs pure-NumPy fallback parity.
    c_out = bleed_mean_fill(bgra, mask, iters=2, src_is_bgr=True, out_is_bgr=False)
    orig_get = rvl.get_fast_lib
    rvl.get_fast_lib = lambda: None
    try:
        np_out = bleed_mean_fill(
            bgra, mask, iters=2, src_is_bgr=True, out_is_bgr=False)
    finally:
        rvl.get_fast_lib = orig_get
    # Foreground pixels must be bit-identical to original RGB.
    orig_rgb = bgra[..., 2::-1]
    assert np.array_equal(c_out[mask], orig_rgb[mask])
    assert np.array_equal(np_out[mask], orig_rgb[mask])
    # Background mean/bleed matches within +/-1 rounding difference.
    assert int(np.abs(c_out.astype(np.int16) - np_out.astype(np.int16)).max()) <= 1

    # Compare JPEG size & silhouette-edge PSNR against black-fill.
    blk = orig_rgb.copy()
    blk[~mask] = 0
    b_blk = _encode_jpeg(blk, quality=80, is_rgb=True)
    b_bld = _encode_jpeg(c_out, quality=80, is_rgb=True)
    assert b_blk is not None and b_bld is not None
    assert len(b_bld) < len(b_blk), (
        "bleed+mean JPEG (%d B) should be smaller than black-fill (%d B)"
        % (len(b_bld), len(b_blk)))

    dec_blk = np.asarray(Image.open(io.BytesIO(b_blk)), dtype=np.float64)
    dec_bld = np.asarray(Image.open(io.BytesIO(b_bld)), dtype=np.float64)
    edge = mask & (~erode_mask(mask, 1))
    mse_blk = np.mean((orig_rgb[edge].astype(np.float64) - dec_blk[edge]) ** 2)
    mse_bld = np.mean((orig_rgb[edge].astype(np.float64) - dec_bld[edge]) ** 2)
    assert mse_bld < mse_blk, (
        "bleed+mean edge MSE (%.2f) should beat black-fill (%.2f)"
        % (mse_bld, mse_blk))
    print("bleed_mean_fill: OK (JPEG %d -> %d B, edge MSE %.1f -> %.1f)"
          % (len(b_blk), len(b_bld), mse_blk, mse_bld))


def test_message_buffered_fionread_and_fallback():
    # Real TCP socket: verify FIONREAD reports exact queued bytes without
    # full-payload MSG_PEEK.
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    cli = socket.create_connection(srv.getsockname())
    _configure_tcp_socket(cli)
    conn, _ = srv.accept()
    try:
        msg = F.Frame(0, 1, 999, 16, 16, b"D" * 4000, b"C" * 3000).encode()
        cli.sendall(msg[:2000])
        time.sleep(0.03)
        avail = F._sock_readable_bytes(conn)
        if sys.platform.startswith("linux"):
            assert avail == 2000, "expected FIONREAD=2000, got %r" % (avail,)
        assert F.message_buffered(conn) is False

        # Spy wrapper: verifies message_buffered never requests a full-payload
        # MSG_PEEK (max recv size <= HEADER_SIZE) on Linux.
        peek_sizes = []

        class _SpySock(object):
            def __init__(self, s):
                self._s = s

            def fileno(self):
                return self._s.fileno()

            def recv(self, n, flags=0):
                peek_sizes.append(n)
                return self._s.recv(n, flags)

        cli.sendall(msg[2000:])
        time.sleep(0.03)
        assert F.message_buffered(_SpySock(conn)) is True
        if sys.platform.startswith("linux"):
            assert max(peek_sizes) <= F.HEADER_SIZE, (
                "unexpected large MSG_PEEK on Linux: %r" % (peek_sizes,))
        kind, got = F.read_message(conn)
        assert kind == "frame" and got.frame_id == 1
    finally:
        cli.close()
        conn.close()
        srv.close()

    # Mock socket without fileno(): must fall back cleanly to MSG_PEEK.
    class _MockSock(object):
        def __init__(self, buf):
            self._buf = buf

        def recv(self, n, flags=0):
            return self._buf[:n]

    full_msg = F.Frame(0, 2, 1000, 4, 4, b"A" * 80, b"B" * 40).encode()
    assert F.message_buffered(_MockSock(full_msg[:60])) is False
    assert F.message_buffered(_MockSock(full_msg)) is True
    print("message_buffered FIONREAD + mock fallback: OK")


def test_capture_clock_hw_fid_determinism():
    # Two hardware-synced cameras (master delay=0, sub delay=160 us) with
    # chrony-level wall clock offset (0.4 ms) and OS scheduling stalls.
    c0 = CaptureClock()
    c1 = CaptureClock()
    base_wall = 1750000000.000
    period_us = 1000000.0 / 30.0

    fids0, fids1 = [], []
    ts0, ts1 = [], []
    for k in range(40):
        dev0 = int(round(500000 + k * period_us))
        dev1 = dev0 + 160                              # 160 us sub delay
        # Inject a 65 ms OS scheduling stall on cam1 at k=15.
        stall1 = 0.065 if k == 15 else 0.0
        w0 = base_wall + (k * period_us) / 1e6 + 0.008
        w1 = base_wall + (k * period_us) / 1e6 + 0.0084 + stall1
        fid0, t0 = c0.stamp(w0, dev_ts_usec=dev0, sub_delay_us=0, fps=30)
        fid1, t1 = c1.stamp(w1, dev_ts_usec=dev1, sub_delay_us=160, fps=30)
        fids0.append(fid0)
        fids1.append(fid1)
        ts0.append(t0)
        ts1.append(t1)

    assert fids0 == fids1, "synced cameras drifted in frame_id"
    # Even on the 65 ms stall frame (k=15), rolling median keeps timestamp_ns
    # locked within <2 ms of master.
    skew_ms = [abs(a - b) / 1e6 for a, b in zip(ts0, ts1)]
    assert max(skew_ms) < 2.0, "max skew %.2f ms >= 2.0 ms" % max(skew_ms)

    # Simulate cam1 dropping/parking 3 frames (k=40,41,42) then resuming at 43:
    # frame_id must jump by 3 and re-lock identically with cam0.
    for k in range(40, 44):
        dev0 = int(round(500000 + k * period_us))
        w0 = base_wall + (k * period_us) / 1e6 + 0.008
        fid0, _ = c0.stamp(w0, dev_ts_usec=dev0, sub_delay_us=0, fps=30)
    dev1_43 = int(round(500000 + 43 * period_us)) + 160
    w1_43 = base_wall + (43 * period_us) / 1e6 + 0.0084
    fid1_43, _ = c1.stamp(w1_43, dev_ts_usec=dev1_43, sub_delay_us=160, fps=30)
    assert fid1_43 == fid0, "dropped frames broke frame_id lock: %d vs %d" % (
        fid1_43, fid0)

    # Simulate camera restart (dev_ts_usec resets near 0): reset() preserves
    # monotonicity and stays synced with wall clock.
    c1.reset()
    w1_44 = base_wall + (44 * period_us) / 1e6 + 0.0084
    fid1_44, _ = c1.stamp(w1_44, dev_ts_usec=33333, sub_delay_us=160, fps=30)
    assert fid1_44 == fid1_43 + 1, (fid1_43, fid1_44)

    # Fallback with no hardware timestamp (dev_ts_usec=None) stays monotonic.
    c_nohw = CaptureClock()
    a, _ = c_nohw.stamp(base_wall, dev_ts_usec=None, fps=30)
    b, _ = c_nohw.stamp(base_wall + 0.001, dev_ts_usec=None, fps=30)
    assert b > a
    print("CaptureClock hw_fid determinism + stall immunity: OK (max skew %.2f ms)"
          % max(skew_ms))


def test_send_queue_priority_and_wakeup():
    q = _SendQueue(max_frames=2)
    q.put_frame("f1")
    q.put_frame("f2")
    assert q.frames_full() is True

    # Priority control blob must drain BEFORE queued frames even when full.
    q.put_ctrl(b"CTRL1")
    assert q.get() == ("raw", b"CTRL1")
    assert q.frames_full() is True

    # drop_limit drops excess non-critical blobs cleanly.
    assert q.put_ctrl(b"A", drop_limit=1) is True
    assert q.put_ctrl(b"B", drop_limit=1) is False
    assert q.get() == ("raw", b"A")

    # wait_frame_slot wakes immediately when sender pops a frame (no 4 ms poll).
    woke = []

    def waiter():
        t0 = time.perf_counter()
        ok = q.wait_frame_slot(timeout=1.0)
        woke.append((ok, (time.perf_counter() - t0) * 1000.0))

    th = threading.Thread(target=waiter, daemon=True)
    th.start()
    time.sleep(0.01)
    assert q.get() == ("frame", "f1")
    th.join(timeout=1.0)
    assert woke and woke[0][0] is True and woke[0][1] < 200.0, woke
    q.close()
    assert q.get() == ("frame", "f2")
    assert q.get() is None
    print("_SendQueue priority & Condition wakeup: OK")


def test_pose_preletterbox_equivalence():
    rng = np.random.RandomState(11)
    bgra = rng.randint(0, 255, size=(576, 640, 4), dtype=np.uint8)
    rgb = np.ascontiguousarray(bgra[..., 2::-1])

    sq_ref, s_ref, px_ref, py_ref = letterbox(rgb, 192)
    sq_fast, s_fast, px_fast, py_fast = letterbox_to_rgb(bgra, 192)
    assert sq_fast.shape == (192, 192, 3) and sq_fast.dtype == np.uint8
    assert np.array_equal(sq_fast, sq_ref)
    assert (s_fast, px_fast, py_fast) == (s_ref, px_ref, py_ref)

    # Check composed coord transform when child size differs (192 -> 256).
    sq2, s2, px2, py2 = letterbox(sq_fast, 256)
    comp_scale = s_fast * s2
    comp_px = px_fast * s2 + px2
    comp_py = py_fast * s2 + py2
    u_orig, v_orig = 410.0, 290.0
    x_norm = (u_orig * comp_scale + comp_px) / 256.0
    y_norm = (v_orig * comp_scale + comp_py) / 256.0
    raw = np.zeros((1, 1, COCO_JOINTS, 3), dtype=np.float32)
    raw[0, 0, 9] = (y_norm, x_norm, 0.9)
    kps = decode_movenet(raw, comp_scale, comp_px, comp_py, 256)
    assert abs(kps[9][1] - u_orig) < 1e-3 and abs(kps[9][2] - v_orig) < 1e-3
    print("Pose pre-letterbox equivalence: OK")


def test_start_camera_wired_sync_start_fallback():
    """When no 3.5 mm sync cable is plugged in, libk4a fails immediately inside
    k4a.start() for master/sub modes. _start_camera must catch it, still call
    k4a.close() even if k4a.stop() raises, latch STANDALONE, and start cleanly."""
    from node import kinect_node as kn
    events = []

    class FakeK4A(object):
        def __init__(self, cfg):
            self.cfg = cfg

        def start(self):
            events.append(("start", self.cfg.kw["wired_sync_mode"]))
            if self.cfg.kw["wired_sync_mode"] != kn.WiredSyncMode.STANDALONE:
                raise RuntimeError("Cannot start cameras (sync jack unplugged)")

        def get_capture(self, timeout=0):
            events.append(("get_capture", timeout))
            return None

        def stop(self):
            events.append(("stop", self.cfg.kw["wired_sync_mode"]))
            raise RuntimeError("not started")

        def close(self):
            events.append(("close", self.cfg.kw["wired_sync_mode"]))

    orig_pyk4a = kn.PyK4A
    orig_cfg = kn.Config

    class FakeConfig(object):
        def __init__(self, **kw):
            self.kw = kw

    kn.PyK4A = FakeK4A
    kn.Config = FakeConfig
    try:
        cfg = {
            "depth_mode": "NFOV_UNBINNED",
            "color_resolution": "1536P",
            "fps": 30,
            "align": "color_to_depth",
        }
        for init_mode in ("sub", "master"):
            events.clear()
            sync_state = {"mode": init_mode, "delay": 160}
            cam = kn._start_camera(cfg, sync_state, sensor_id=1, sync_timeout=1.0)
            assert isinstance(cam, FakeK4A)
            assert sync_state["mode"] == "standalone"
            assert sync_state["delay"] == 0
            assert ("close", getattr(kn.WiredSyncMode,
                                     "SUBORDINATE" if init_mode == "sub"
                                     else "MASTER")) in events
            assert ("start", kn.WiredSyncMode.STANDALONE) in events
    finally:
        kn.PyK4A = orig_pyk4a
        kn.Config = orig_cfg
    print("_start_camera wired-sync k4a.start() fallback: OK")


def test_apply_color_controls_and_relay_latch():
    """Verify _apply_color_controls ordering (powerline -> exposure -> gain ->
    brightness -> backlight) and PreviewServer latching of set_color_controls."""
    from node import kinect_node as kn
    from central.preview_server import PreviewServer

    calls = []

    class FakeK4ACtrl(object):
        def __setattr__(self, name, val):
            calls.append((name, val))
            object.__setattr__(self, name, val)

    # Manual exposure + gain + brightness + backlight + powerline
    cam = FakeK4ACtrl()
    kn._apply_color_controls(
        cam, exposure=30000, powerline=50, sensor_id=0,
        gain=220, brightness=150, backlight_compensation=True,
        auto_exposure=False)
    names = [k for k, _ in calls]
    assert names.index("powerline_frequency") < names.index("exposure"), calls
    assert names.index("exposure") < names.index("gain"), calls
    assert cam.powerline_frequency == 1
    assert cam.exposure == 30000
    assert cam.gain == 220
    assert cam.brightness == 150
    assert cam.backlight_compensation == 1

    # Auto exposure skips manual gain so firmware auto-gain stays active.
    calls.clear()
    cam2 = FakeK4ACtrl()
    kn._apply_color_controls(
        cam2, exposure=30000, powerline=None, sensor_id=1,
        gain=220, brightness=140, backlight_compensation=False,
        auto_exposure=True)
    assert ("exposure_mode_auto", True) in calls
    assert all(k != "gain" for k, _ in calls), calls
    assert ("brightness", 140) in calls
    assert ("backlight_compensation", 0) in calls

    # PreviewServer latches & clamps set_color_controls.
    srv = PreviewServer(rig_calib=None, scene_sync=False)
    changed, clear_bg = srv._latch_command({
        "cmd": "set_color_controls",
        "auto_exposure": False,
        "exposure_us": 50000,
        "gain": 300,
        "brightness": -5,
        "backlight_compensation": True,
    })
    assert changed is True and clear_bg is False
    cc = srv._latched_settings["color_controls"]
    assert cc["auto_exposure"] is False
    assert cc["exposure_us"] == 50000
    assert cc["gain"] == 255
    assert cc["brightness"] == 0
    assert cc["backlight_compensation"] is True
    print("_apply_color_controls & relay latch: OK")


def test_resolve_auto_sync_and_start_camera_auto():
    """Verify --sync auto jack-sense mapping (3-camera daisy chain + standalone
    + delay override) and chunked subordinate wait before master boots."""
    from node import kinect_node as kn

    assert kn.resolve_auto_sync(False, False) == ("standalone", 0)
    assert kn.resolve_auto_sync(False, True) == ("master", 0)
    assert kn.resolve_auto_sync(True, True) == ("sub", 160)
    assert kn.resolve_auto_sync(True, False) == ("sub", 320)
    assert kn.resolve_auto_sync(True, True, sub_delay_us=480) == ("sub", 480)
    assert kn.resolve_auto_sync(True, False, sub_delay_us=640) == ("sub", 640)
    assert kn.resolve_auto_sync(False, True, sub_delay_us=160) == ("master", 0)

    orig_pyk4a = kn.PyK4A
    orig_cfg = kn.Config
    orig_probe = kn._probe_sync_jack

    class FakeConfig(object):
        def __init__(self, **kw):
            self.kw = kw

    try:
        kn.Config = FakeConfig
        cfg = {
            "depth_mode": "NFOV_UNBINNED",
            "color_resolution": "1536P",
            "fps": 30,
            "align": "color_to_depth",
        }

        # 1) All 4 jack states + unavailable probe resolve properly.
        cases = [
            ((False, True), "master", 0, kn.WiredSyncMode.MASTER),
            ((True, True), "sub", 160, kn.WiredSyncMode.SUBORDINATE),
            ((True, False), "sub", 320, kn.WiredSyncMode.SUBORDINATE),
            ((False, False), "standalone", 0, kn.WiredSyncMode.STANDALONE),
            (None, "standalone", 0, kn.WiredSyncMode.STANDALONE),
        ]
        for jack_ret, exp_mode, exp_delay, exp_enum in cases:
            started = []

            class FakeK4AOk(object):
                def __init__(self, c):
                    self.c = c

                def start(self):
                    started.append(self.c.kw)

                def get_capture(self, timeout=0):
                    return object()

                def stop(self):
                    pass

                def close(self):
                    pass

            kn.PyK4A = FakeK4AOk
            kn._probe_sync_jack = lambda device_id=0, r=jack_ret: r
            st = {"mode": "auto", "delay": 0}
            cam = kn._start_camera(cfg, st, sensor_id=0, sync_timeout=2.0)
            assert isinstance(cam, FakeK4AOk)
            assert st == {"mode": exp_mode, "delay": exp_delay}, (jack_ret, st)
            assert started[-1]["wired_sync_mode"] == exp_enum
            assert started[-1]["subordinate_delay_off_master_usec"] == exp_delay

        # 2) Subordinate booting before master: retries TimeoutError chunks and
        #    locks onto wired sync as soon as master pulse arrives!
        attempts = [0]

        class FakeK4ADelayedMaster(object):
            def __init__(self, c):
                self.c = c

            def start(self):
                pass

            def get_capture(self, timeout=0):
                attempts[0] += 1
                if attempts[0] < 3:
                    raise TimeoutError("waiting for master pulse")
                return object()

            def stop(self):
                pass

            def close(self):
                pass

        kn.PyK4A = FakeK4ADelayedMaster
        kn._probe_sync_jack = lambda device_id=0: (True, True)
        st = {"mode": "auto", "delay": 0}
        cam = kn._start_camera(cfg, st, sensor_id=1, sync_timeout=2.0)
        assert isinstance(cam, FakeK4ADelayedMaster)
        assert attempts[0] == 3, attempts
        assert st == {"mode": "sub", "delay": 160}, st

        # 3) Subordinate with NO master ever arriving times out and falls back.
        closed = []

        class FakeK4ANoMaster(object):
            def __init__(self, c):
                self.c = c

            def start(self):
                pass

            def get_capture(self, timeout=0):
                time.sleep(0.06)
                raise TimeoutError("master offline")

            def stop(self):
                pass

            def close(self):
                closed.append(self.c.kw["wired_sync_mode"])

        kn.PyK4A = FakeK4ANoMaster
        kn._probe_sync_jack = lambda device_id=0: (True, False)
        st = {"mode": "auto", "delay": 0}
        cam = kn._start_camera(cfg, st, sensor_id=2, sync_timeout=0.18)
        assert isinstance(cam, FakeK4ANoMaster)
        assert st == {"mode": "standalone", "delay": 0}, st
        assert kn.WiredSyncMode.SUBORDINATE in closed
    finally:
        kn.PyK4A = orig_pyk4a
        kn.Config = orig_cfg
        kn._probe_sync_jack = orig_probe
    print("resolve_auto_sync & chunked _start_camera: OK")


def test_color_controls_auto_wakeup_node_and_server():
    """Verify automatic Manual (30 ms, gain 128) -> Auto ISP wake-up on both
    kinect_node startup and PreviewServer node connect."""
    from node import kinect_node as kn
    from central.preview_server import PreviewServer
    from protocol import control

    calls = []

    class FakeK4AWake(object):
        def __setattr__(self, name, val):
            calls.append((name, val))
            object.__setattr__(self, name, val)

    # Default auto boot: wakeup_auto=True must nudge manual -> auto.
    cam = FakeK4AWake()
    kn._apply_color_controls(
        cam, exposure=None, powerline=50, sensor_id=0,
        wakeup_auto=True, wakeup_delay_s=0.0)
    names = [k for k, _ in calls]
    assert names == [
        "powerline_frequency", "exposure", "gain", "brightness",
        "exposure_mode_auto",
    ], calls
    assert calls[1] == ("exposure", 30000)
    assert calls[2] == ("gain", 128)
    assert calls[3] == ("brightness", 128)
    assert calls[4] == ("exposure_mode_auto", True)

    # Explicit manual exposure: wakeup_auto=True must NOT override back to auto!
    calls.clear()
    cam_m = FakeK4AWake()
    kn._apply_color_controls(
        cam_m, exposure=20000, powerline=None, sensor_id=0,
        gain=180, auto_exposure=False, wakeup_auto=True, wakeup_delay_s=0.0)
    assert ("exposure", 20000) in calls
    assert ("gain", 180) in calls
    assert ("exposure_mode_auto", True) not in calls

    # PreviewServer._wakeup_node_exposure sends Manual -> Auto when unset,
    # and skips when auto_exposure=False is latched.
    srv = PreviewServer(rig_calib=None, scene_sync=False)
    srv._auto_exposure_wakeup_delay = 0.01

    class FakeConn(object):
        def __init__(self):
            self.sent = []

        def sendall(self, data):
            self.sent.append(data)

    conn = FakeConn()
    with srv._lock:
        srv._nodes.append(conn)
    srv._wakeup_node_exposure(conn, ("127.0.0.1", 12345))
    import json
    assert len(conn.sent) == 2, conn.sent
    assert conn.sent[0][:4] == control.MAGIC
    assert conn.sent[1][:4] == control.MAGIC
    cmd1 = json.loads(conn.sent[0][control.HEADER_SIZE:].decode("utf-8"))
    cmd2 = json.loads(conn.sent[1][control.HEADER_SIZE:].decode("utf-8"))
    assert cmd1["cmd"] == "set_color_controls"
    assert cmd1["auto_exposure"] is False and cmd1["exposure_us"] == 30000
    assert cmd2["cmd"] == "set_color_controls" and cmd2["auto_exposure"] is True

    # Latched manual mode suppresses automatic wake-up.
    srv._latch_command({"cmd": "set_color_controls", "auto_exposure": False,
                        "exposure_us": 25000})
    conn2 = FakeConn()
    with srv._lock:
        srv._nodes.append(conn2)
    srv._wakeup_node_exposure(conn2, ("127.0.0.1", 12346))
    assert conn2.sent == [], conn2.sent
    print("Manual->Auto exposure wake-up (node + server): OK")


def test_sync_restart_rig_ordering_and_role_reporting():
    """Verify PreviewServer smart sync_restart_rig always restarts Subordinates
    first, waits for disconnect + arming, and restarts Master last, and tracks
    STATUS_SYNC_* role reports cleanly."""
    from central.preview_server import PreviewServer
    from protocol import frame as PF

    srv = PreviewServer(rig_calib=None, scene_sync=False)
    srv._sync_restart_disconnect_timeout = 0.05
    srv._sync_restart_arm_delay = 0.05
    srv._sync_restart_reconnect_timeout = 0.15

    # Register 3 fake node connections with sensor 2 reported as master!
    conns = {0: object(), 1: object(), 2: object()}
    with srv._lock:
        for sid, c in conns.items():
            srv._nodes.append(c)
            srv._node_sensors[c] = {sid}
    srv._handle_node_control("status", {"sensor_id": 0, "event": PF.STATUS_SYNC_SUB})
    srv._handle_node_control("status", {"sensor_id": 1, "event": PF.STATUS_SYNC_SUB})
    srv._handle_node_control("status", {"sensor_id": 2, "event": PF.STATUS_SYNC_MASTER})

    rs = srv._relay_state_message()
    assert rs["sync_roles"] == {"0": "sub", "1": "sub", "2": "master"}, rs

    sent_cmds = []
    broadcasts = []

    def fake_send_to_nodes(cmd):
        sent_cmds.append(dict(cmd))
        # Simulate targeted node disconnecting on restart.
        sid = cmd.get("sensor")
        if sid in conns:
            with srv._lock:
                srv._node_sensors[conns[sid]] = set()
        return 1

    srv.send_to_nodes = fake_send_to_nodes
    srv._broadcast_text = lambda obj: broadcasts.append(dict(obj))

    subs, master = srv._pick_sync_restart_plan([0, 1, 2])
    assert master == 2 and subs == [0, 1], (subs, master)

    # Run synchronously via worker to assert deterministic ordering:
    # Master stops first (entering its 8 s boot delay), then Subordinates
    # restart immediately so they arm during Master's silence and Master is
    # never killed out from under already-locked Subordinates!
    srv._sync_restart_active = True
    srv._sync_restart_worker("restart", subs, master)
    order = [c["sensor"] for c in sent_cmds if c.get("cmd") == "node_admin"]
    assert order == [2, 0, 1], "master must stop before subs arm: %r" % (order,)
    states = [m.get("state") for m in broadcasts if m.get("type") == "sync_restart_status"]
    assert states == ["restarting_master", "restarting_subs", "arming_subs", "done"], states
    assert srv._sync_restart_active is False
    print("Smart sync_restart_rig ordering & sync role reporting: OK")


def test_python36_ast_safety():
    """Every file in node/*.py and protocol/*.py must parse cleanly as
    Python 3.6 AST (1st-gen Jetson Nano JetPack 4 compatibility)."""
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    files = sorted(glob.glob(os.path.join(repo, "node", "*.py"))
                   + glob.glob(os.path.join(repo, "protocol", "*.py")))
    assert files, "no node/protocol python files found"
    for path in files:
        with open(path, "r", encoding="utf-8") as f:
            src = f.read()
        tree = ast.parse(src, filename=path, feature_version=(3, 6))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "__future__":
                names = [a.name for a in node.names]
                assert "annotations" not in names, (
                    "%s uses PEP 563 future annotations (not Py3.6)" % path)
            if isinstance(node, ast.FunctionDef):
                posonly = getattr(node.args, "posonlyargs", [])
                assert not posonly, "%s uses positional-only args" % path
    print("Python 3.6 AST check: OK (%d files)" % len(files))


if __name__ == "__main__":
    test_c_rvl_and_decompress_into()
    test_fused_mask_bit_exact_parity()
    test_bleed_mean_fill_and_jpeg_win()
    test_message_buffered_fionread_and_fallback()
    test_capture_clock_hw_fid_determinism()
    test_send_queue_priority_and_wakeup()
    test_pose_preletterbox_equivalence()
    test_start_camera_wired_sync_start_fallback()
    test_apply_color_controls_and_relay_latch()
    test_resolve_auto_sync_and_start_camera_auto()
    test_color_controls_auto_wakeup_node_and_server()
    test_sync_restart_rig_ordering_and_role_reporting()
    test_python36_ast_safety()
    print("\nALL PHASE 1 NODE & PROTOCOL TESTS PASSED")
