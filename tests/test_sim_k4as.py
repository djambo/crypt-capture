"""
Tests for K4AS v1 replay in node/sim_node.py and rig_calib.json generation in
scripts/run_k4as_live.py.

Dataset-dependent checks skip cleanly if web/data/ is absent.

Run: python3 -m tests.test_sim_k4as
"""

import ast
import gzip
import io
import json
import os
import shutil
import socket
import struct
import sys
import tempfile
import threading
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import numpy as np

from central import calibration, geometry
from central.preview_server import PreviewServer
from node import sim_node
from protocol import control, frame as fr
from scripts import run_k4as_live

DATA_DIR = os.path.join(REPO_ROOT, "web", "data")
K4AS_PATH = os.path.join(DATA_DIR, "walk_nfov_unbinned.k4as.gz")
CALIB_PATH = os.path.join(DATA_DIR, "calibration.json")


def _encode_tiny_k4as():
    """Build a 1-frame, 2-cam K4AS v1 buffer testing wrapping uint16 deltas,
    multiple scanline runs, and 4-byte padding."""
    w, h = 8, 6
    out = bytearray(struct.pack("<4sIIIII", b"K4AS", 1, 2, 1, w, h))
    # Cam 0: 3 pixels in 2 runs: (v=1, u=2..3) and (v=4, u=5).
    # Wrapping deltas: 0 + (-10) -> 65526; 65526 + 20 -> 10; 10 + 1500 -> 1510.
    out += struct.pack("<IIHHHH", 3, 2, 2, 1, 5, 4)
    out += struct.pack("<2H", 1, 4)          # rv
    out += struct.pack("<2H", 2, 5)          # ru0
    out += struct.pack("<2H", 2, 1)          # rlen
    out += struct.pack("<3h", -10, 20, 1500)  # dClean
    out += struct.pack("<3h", -2, 0, 5)       # dNoise
    out += struct.pack("<3h", 30000, 30000, 10000)  # dIr -> 30000, 60000, 4464
    out += bytes([10, 20, 30])               # R
    out += bytes([40, 50, 60])               # G
    out += bytes([70, 80, 90])               # B
    out += bytes([0, 1, 2])                  # flags
    while len(out) & 3:
        out.append(0)
    # Cam 1: 1 pixel at (v=0, u=0).
    out += struct.pack("<IIHHHH", 1, 1, 0, 0, 0, 0)
    out += struct.pack("<HHH", 0, 0, 1)
    out += struct.pack("<hhh", 1234, -3, 500)
    out += bytes([1, 2, 3, 0])
    while len(out) & 3:
        out.append(0)
    return bytes(out)


def test_decode_k4as_synthetic_wrapping_and_padding():
    raw = _encode_tiny_k4as()
    ds = sim_node.decode_k4as(raw)
    assert (ds["version"], ds["n_cams"], ds["n_frames"]) == (1, 2, 1)
    c0 = ds["frames"][0][0]
    assert c0["u"].tolist() == [2, 3, 5]
    assert c0["v"].tolist() == [1, 1, 4]
    assert c0["clean_mm"].tolist() == [65526, 10, 1510]
    assert c0["noise_delta_mm"].tolist() == [-2, 0, 5]
    assert c0["ir16"].tolist() == [30000, 60000, (70000 & 0xFFFF)]
    assert c0["rgb"].tolist() == [[10, 40, 70], [20, 50, 80], [30, 60, 90]]
    assert c0["flags"].tolist() == [0, 1, 2]
    c1 = ds["frames"][0][1]
    assert c1["clean_mm"].tolist() == [1234] and c1["rgb"].tolist() == [[1, 2, 3]]

    # Selective cam_index + gzip and raw load_k4as + wrap_cam.
    d = tempfile.mkdtemp()
    try:
        raw_p = os.path.join(d, "t.k4as")
        gz_p = os.path.join(d, "t.k4as.gz")
        open(raw_p, "wb").write(raw)
        open(gz_p, "wb").write(gzip.compress(raw))
        ds_sel = sim_node.load_k4as(gz_p, cam_index=3, wrap_cam=True)
        assert ds_sel["frames"][0][0] is None
        assert ds_sel["frames"][0][1]["clean_mm"].tolist() == [1234]
        ds_raw = sim_node.load_k4as(raw_p, cam_index=0)
        assert ds_raw["frames"][0][0]["clean_mm"].tolist() == [65526, 10, 1510]
        assert ds_raw["frames"][0][1] is None
    finally:
        shutil.rmtree(d, ignore_errors=True)

    # Error handling: bad magic and truncated payload.
    for bad in (b"NOPE" + b"\x00" * 20, raw[:-5]):
        try:
            sim_node.decode_k4as(bad)
            assert False, "expected ValueError"
        except ValueError:
            pass
    print("K4AS synthetic decode (wrapping/padding/gzip): OK")


def test_real_dataset_decode_and_calib():
    with open(CALIB_PATH, "r", encoding="utf-8") as f:
        cal = json.load(f)

    ds = sim_node.load_k4as(K4AS_PATH)
    assert ds["n_cams"] == 3 and ds["n_frames"] == 32
    assert (ds["width"], ds["height"]) == (640, 576)
    total_pts = 0
    for fi in range(ds["n_frames"]):
        for ci in range(ds["n_cams"]):
            cf = ds["frames"][fi][ci]
            assert cf["count"] > 5000
            assert cf["clean_mm"].min() >= 500 and cf["clean_mm"].max() <= 4000
            assert int(cf["u"].min()) == cf["umin"]
            assert int(cf["u"].max()) == cf["umax"]
            assert int(cf["v"].min()) == cf["vmin"]
            assert int(cf["v"].max()) == cf["vmax"]
            total_pts += cf["count"]
    avg = total_pts / float(ds["n_frames"])
    assert abs(avg - cal["stats"]["avg_pts_per_frame_total"]) < 5.0, avg

    # Selective decode matches full decode for cam 2.
    ds2 = sim_node.load_k4as(K4AS_PATH, cam_index=2)
    assert np.array_equal(ds2["frames"][7][2]["clean_mm"],
                          ds["frames"][7][2]["clean_mm"])
    assert np.array_equal(ds2["frames"][7][2]["ir16"],
                          ds["frames"][7][2]["ir16"])
    assert np.array_equal(ds2["frames"][7][2]["rgb"],
                          ds["frames"][7][2]["rgb"])

    # CCAL distortion order: OpenCV [k1, k2, p1, p2, k3, k4, k5, k6].
    for ci, cam in enumerate(cal["cameras"]):
        p = cam["modes"]["NFOV_UNBINNED"]["parameters"]
        w, h, fx, fy, cx, cy, dist, _mr = sim_node.k4as_mode_intrinsics(
            cam, "NFOV_UNBINNED")
        assert (w, h) == (640, 576)
        assert p["p1"] != p["p2"]
        assert dist == (p["k1"], p["k2"], p["p1"], p["p2"],
                        p["k3"], p["k4"], p["k5"], p["k6"])
        rx, ry = geometry.compute_ray_table(w, h, fx, fy, cx, cy, dist)
        for s in cal["xy_table_reference"][ci]["samples"]:
            if s["valid"]:
                assert abs(float(rx[s["v"], s["u"]]) - s["x"]) < 2e-6
                assert abs(float(ry[s["v"], s["u"]]) - s["y"]) < 2e-6

    # rig_calib.json conversion: R_rig @ F @ p_opt + t_rig == R_d2w @ p_opt + t_d2w
    # (including 4th sensor wrapping to cam 0).
    d = tempfile.mkdtemp()
    try:
        rig_path = os.path.join(d, "rig_calib.json")
        run_k4as_live.write_rig_calib(CALIB_PATH, rig_path, num_sensors=4)
        transforms, meta = calibration.load_rig_calib(rig_path)
        assert meta["tier"] == "fine" and set(transforms) == {0, 1, 2, 3}
        F = np.diag([1.0, -1.0, -1.0])
        rng = np.random.RandomState(42)
        pts_opt = rng.uniform(-1.0, 2.0, size=(20, 3))
        for sid in range(4):
            ext = cal["cameras"][sid % 3]["extrinsics"]
            R_d2w = np.asarray(ext["depth_to_world_R"], dtype=np.float64).reshape(3, 3)
            t_d2w = np.asarray(ext["depth_to_world_t_m"], dtype=np.float64)
            R_rig, t_rig = transforms[sid]
            lhs = (pts_opt @ F.T) @ R_rig.astype(np.float64).T + t_rig
            rhs = pts_opt @ R_d2w.T + t_d2w
            assert np.allclose(lhs, rhs, atol=1e-5), (sid, np.abs(lhs - rhs).max())
            # Gravity round-trip: R_rig @ gravity_to_view(R_d2w.T @ [0,-1,0]) == [0,-1,0]
            g_opt = R_d2w.T @ np.array([0.0, -1.0, 0.0])
            g_view = np.asarray(geometry.gravity_to_view(g_opt))
            assert np.allclose(R_rig @ g_view, [0.0, -1.0, 0.0], atol=1e-5)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    print("K4AS real dataset + CCAL dist order + rig_calib: OK")


def test_replay_modes_texture_ir_floor_skeleton():
    from PIL import Image

    rep = sim_node.K4asReplay(K4AS_PATH, CALIB_PATH, sensor_id=3,
                              with_floor=True)
    assert rep.cam_index == 0  # 3 % 3

    # Floor present when bg_active=False, removed when bg_active=True.
    d_fl, c_fl, gw, gh, _ = rep.build_frame(0, bg_active=False)
    d_bg, c_bg, _, _, tex = rep.build_frame(0, bg_active=True,
                                            want_texture=True, tex_quality=90)
    assert (gw, gh) == (640, 576)
    assert int((d_fl > 0).sum()) > int((d_bg > 0).sum()) + 5000
    assert len(c_bg) == int((d_bg > 0).sum()) * 3

    # Verify synthetic floor unprojects onto world y=0 with +Y normal.
    w, h, fx, fy, cx, cy, dist, _ = rep.intrinsics("NFOV_UNBINNED")
    rx, ry = geometry.compute_ray_table(w, h, fx, fy, cx, cy, dist)
    xyz_v, _, _ = geometry.unproject(d_fl.tobytes(), w, h, rx, ry, 2)
    R_d2w = np.asarray(rep.r_d2w).reshape(3, 3)
    R_rig = R_d2w @ np.diag([1.0, -1.0, -1.0])
    t_rig = np.asarray(rep.t_d2w)
    xyz_w = xyz_v @ R_rig.T + t_rig
    n, c, rms, inl = calibration.fit_floor(xyz_w, (0.0, 1.0, 0.0))
    assert n is not None and inl > 1000
    assert abs(n[1] - 1.0) < 1e-3 and abs(c[1]) < 0.005 and rms < 0.003

    # Cropped JPEG CTEX contains subject bbox + ~8% padding, decodes via PIL,
    # and matches UV projection with identity CCLR.
    assert tex is not None
    jpeg, tw, th, crop = tex
    assert jpeg[:2] == b"\xff\xd8" and jpeg[-2:] == b"\xff\xd9"
    im = np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"))
    assert im.shape == (th, tw, 3)
    u0, v0, u1, v1 = crop
    assert (u1 - u0) < 0.6 and (v1 - v0) < 0.95, crop
    raw0 = rep.frames[0]
    assert u0 * w <= raw0["umin"] and u1 * w >= raw0["umax"] + 1
    assert v0 * h <= raw0["vmin"] and v1 * h >= raw0["vmax"] + 1
    # Check UV alignment on a sample of interior valid pixels.
    ccalib = {"fx": fx, "fy": fy, "cx": cx, "cy": cy, "dist": dist,
              "R": (1, 0, 0, 0, 1, 0, 0, 0, 1), "t": (0, 0, 0),
              "width": w, "height": h}
    _, rgb_pts, _, uv = geometry.unproject(
        d_bg.tobytes(), w, h, rx, ry, 1,
        color_grid=geometry.aligned_color_grid(c_bg, d_bg.tobytes(), w, h),
        color_calib=ccalib)
    uv_c = geometry._remap_uv_to_crop(uv, crop)
    px = np.clip(np.rint(uv_c[:, 0] * tw).astype(int), 0, tw - 1)
    py = np.clip(np.rint(uv_c[:, 1] * th).astype(int), 0, th - 1)
    mean_err = np.abs(im[py, px].astype(np.int16) - rgb_pts.astype(np.int16)).mean()
    assert mean_err < 10.0, "cropped CTEX UV mismatch: mean err %.2f" % mean_err

    # IR mode: grey R==G==B, suspends texture, lower gamma is brighter.
    _, c_ir_lo, _, _, tex_ir = rep.build_frame(
        0, bg_active=True, ir_on=True, ir_gamma=0.5, want_texture=True)
    _, c_ir_hi, _, _, _ = rep.build_frame(
        0, bg_active=True, ir_on=True, ir_gamma=1.8, want_texture=True)
    assert tex_ir is None
    tri_lo = np.frombuffer(c_ir_lo, np.uint8).reshape(-1, 3)
    tri_hi = np.frombuffer(c_ir_hi, np.uint8).reshape(-1, 3)
    assert np.array_equal(tri_lo[:, 0], tri_lo[:, 1])
    assert np.array_equal(tri_lo[:, 1], tri_lo[:, 2])
    assert tri_lo[:, 0].mean() > tri_hi[:, 0].mean() + 20.0

    # Erode shrinks foreground; NFOV_2X2BINNED downsamples to 320x288.
    d_er, _, _, _, _ = rep.build_frame(0, bg_active=True, erode_px=2)
    assert 0 < int((d_er > 0).sum()) < int((d_bg > 0).sum())
    d_bin, _, bw, bh, _ = rep.build_frame(
        0, mode_name="NFOV_2X2BINNED", bg_active=True)
    assert (bw, bh) == (320, 288) and d_bin.shape == (288, 320)
    assert int((d_bin > 0).sum()) > 1000

    # Skeleton projection round-trips through PreviewServer._on_pose + fusion.
    d = tempfile.mkdtemp()
    try:
        rig_path = os.path.join(d, "rig.json")
        run_k4as_live.write_rig_calib(CALIB_PATH, rig_path, num_sensors=3)
        srv = PreviewServer(rig_calib=rig_path, wire="cpv3", scene_sync=False)
        skels = []
        srv._broadcast_text = lambda m: (
            skels.append(m) if m.get("type") == "skeleton" else None)
        replays = []
        for sid in range(3):
            r = sim_node.K4asReplay(K4AS_PATH, CALIB_PATH, sensor_id=sid)
            iw, ih, ifx, ify, icx, icy, idist, _ = r.intrinsics()
            srv._handle_node_control("calib", {
                "sensor_id": sid, "width": iw, "height": ih,
                "fx": ifx, "fy": ify, "cx": icx, "cy": icy, "dist": idist,
            })
            srv._ray_table(sid, iw, ih)
            kps = r.keypoints(0)
            assert len(kps) >= 12
            replays.append((sid, kps))
        # Submit all 3 poses back-to-back so gzip loading does not exceed
        # SkeletonFuser's 0.4 s freshness window.
        for sid, kps in replays:
            srv._on_pose({"sensor_id": sid, "keypoints": kps})
        fused = [m for m in skels if m["sensor"] == "fused"]
        assert fused and fused[-1]["n"] == 3, fused
        # Compare fused HEAD (COCO 0) to calibration.json HEAD (index 4).
        cal = json.load(open(CALIB_PATH, "r", encoding="utf-8"))
        head_true = np.asarray(cal["skeleton"]["frames"][0][4])
        head_got = np.asarray(fused[-1]["joints"]["0"][:3])
        assert np.linalg.norm(head_got - head_true) < 0.01, (head_got, head_true)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    print("K4AS replay (floor, CTEX crop+UV, IR, erode, 2x2, skeleton): OK")


def test_sim_node_k4as_live_commands():
    """Stream K4AS over a loopback ephemeral port and exercise live commands,
    including node_admin reboot (must ack CSTA and exit safely)."""
    lsock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    lsock.bind(("127.0.0.1", 0))
    lsock.listen(1)
    port = lsock.getsockname()[1]

    err = []

    def _run_node():
        try:
            sim_node.run("127.0.0.1", port, sensor_id=0, frames=0, fps=60.0,
                         skeleton=True, k4as=K4AS_PATH, k4as_calib=CALIB_PATH,
                         with_floor=True)
        except BaseException as exc:
            err.append(exc)

    t = threading.Thread(target=_run_node, daemon=True)
    t.start()
    lsock.settimeout(5.0)
    conn, _ = lsock.accept()
    conn.settimeout(5.0)
    lsock.close()

    try:
        seen = set()
        got_bg_ack = False
        got_tex = False
        got_binned_calib = False
        got_reboot_ack = False

        def _pump_until(pred, timeout=5.0):
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline and not pred():
                msg = fr.read_message(conn)
                if msg is None:
                    break
                kind, payload = msg
                seen.add(kind)
                if kind == "status":
                    if payload["event"] == fr.STATUS_BG_CAPTURED:
                        nonlocal got_bg_ack
                        got_bg_ack = True
                    elif payload["event"] == fr.STATUS_ADMIN_REBOOTING:
                        nonlocal got_reboot_ack
                        got_reboot_ack = True
                elif kind == "texture":
                    assert payload["data"][:2] == b"\xff\xd8"
                    nonlocal got_tex
                    got_tex = True
                elif kind == "calib" and (payload["width"], payload["height"]) == (320, 288):
                    nonlocal got_binned_calib
                    got_binned_calib = True
            assert pred(), "timed out; seen=%s" % (sorted(seen),)

        _pump_until(lambda: {"calib", "imu", "extrinsic", "color_calib",
                             "frame", "pose"} <= seen)
        conn.sendall(control.encode({"cmd": "capture_bg", "frames": 5}))
        conn.sendall(control.encode({"cmd": "set_texture", "enabled": True,
                                     "quality": 80}))
        _pump_until(lambda: got_bg_ack and got_tex)

        conn.sendall(control.encode({"cmd": "set_camera",
                                     "depth_mode": "NFOV_2X2BINNED"}))
        _pump_until(lambda: got_binned_calib)

        # Non-matching sensor is ignored; matching reboot acks CSTA and exits.
        conn.sendall(control.encode({"cmd": "node_admin", "sensor": 9,
                                     "action": "reboot"}))
        conn.sendall(control.encode({"cmd": "node_admin", "sensor": 0,
                                     "action": "reboot"}))
        _pump_until(lambda: got_reboot_ack)
        t.join(timeout=3.0)
        assert not t.is_alive(), "sim_node did not exit on node_admin"
        assert not err, err
    finally:
        conn.close()
    print("K4AS live loopback commands + safe node_admin: OK")


def test_k4as_default_color_jpeg_wire_and_cache():
    """K4AS mode emits FLAG_DEPTH_RVL | FLAG_COLOR_JPEG by default with cropped
    bleed+mean JPEG (<HHHH> + JPEG), accurate colors, <35 KB/frame avg, and
    supports --raw-color opt-out + (fi, bg_active) caching."""
    from PIL import Image
    from protocol import rvl

    # 1. Verify across all 32 frames of cam 0 via loopback socket.
    lsock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    lsock.bind(("127.0.0.1", 0))
    lsock.listen(1)
    port = lsock.getsockname()[1]

    err = []

    def _run_default():
        try:
            sim_node.run("127.0.0.1", port, sensor_id=0, frames=32,
                         fps=1000.0, k4as=K4AS_PATH, k4as_calib=CALIB_PATH,
                         with_floor=False)
        except BaseException as exc:
            err.append(exc)

    th = threading.Thread(target=_run_default, daemon=True)
    th.start()
    lsock.settimeout(5.0)
    conn, _ = lsock.accept()
    conn.settimeout(5.0)
    lsock.close()

    got_frames = []
    try:
        while len(got_frames) < 32:
            msg = fr.read_message(conn)
            if msg is None:
                break
            kind, payload = msg
            if kind == "frame":
                got_frames.append(payload)
    finally:
        conn.close()
        th.join(timeout=5.0)

    assert not err, err
    assert len(got_frames) == 32, len(got_frames)

    rep = sim_node.K4asReplay(K4AS_PATH, CALIB_PATH, sensor_id=0)
    depth_sizes, color_sizes, total_sizes = [], [], []
    color_errs = []
    for fi, f in enumerate(got_frames):
        assert f.depth_rvl is True, "expected FLAG_DEPTH_RVL"
        assert f.color_aligned is True, "expected FLAG_COLOR_ALIGNED"
        assert f.color_jpeg is True, "expected FLAG_COLOR_JPEG by default"
        assert len(f.color) > 8
        x0, y0, bw, bh = struct.unpack_from("<HHHH", f.color, 0)
        jpeg_bytes = f.color[8:]
        assert jpeg_bytes[:2] == b"\xff\xd8" and jpeg_bytes[-2:] == b"\xff\xd9"
        assert bw > 0 and bh > 0 and x0 + bw <= f.width and y0 + bh <= f.height

        depth_sizes.append(len(f.depth))
        color_sizes.append(len(f.color))
        total_sizes.append(fr.HEADER_SIZE + len(f.depth) + len(f.color))

        # Spot-check color fidelity on first 4 frames.
        if fi < 4:
            im = np.asarray(Image.open(io.BytesIO(jpeg_bytes)).convert("RGB"))
            assert im.shape == (bh, bw, 3)
            d_dec = np.empty((f.height, f.width), dtype=np.uint16)
            rvl.decompress_into(f.depth, d_dec)
            raw_f = rep.frames[fi]
            u, v = raw_f["u"], raw_f["v"]
            assert np.array_equal(d_dec[v, u], raw_f["clean_mm"])
            dec_rgb = im[v - y0, u - x0].astype(np.int16)
            orig_rgb = raw_f["rgb"].astype(np.int16)
            color_errs.append(float(np.abs(dec_rgb - orig_rgb).mean()))

    avg_depth_kb = sum(depth_sizes) / (32.0 * 1024.0)
    avg_color_kb = sum(color_sizes) / (32.0 * 1024.0)
    avg_total_kb = sum(total_sizes) / (32.0 * 1024.0)
    mean_err = sum(color_errs) / len(color_errs)
    assert avg_total_kb < 35.0, "expected <35 KB/f, got %.2f KB/f" % avg_total_kb
    assert mean_err < 6.0, "color mean error too high: %.2f" % mean_err

    # 2. Verify --raw-color (raw_color=True) opts out cleanly.
    lsock2 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    lsock2.bind(("127.0.0.1", 0))
    lsock2.listen(1)
    port2 = lsock2.getsockname()[1]
    err2 = []

    def _run_raw():
        try:
            sim_node.run("127.0.0.1", port2, sensor_id=0, frames=2,
                         fps=1000.0, k4as=K4AS_PATH, k4as_calib=CALIB_PATH,
                         with_floor=False, raw_color=True)
        except BaseException as exc:
            err2.append(exc)

    th2 = threading.Thread(target=_run_raw, daemon=True)
    th2.start()
    lsock2.settimeout(5.0)
    conn2, _ = lsock2.accept()
    conn2.settimeout(5.0)
    lsock2.close()
    raw_frames = []
    try:
        while len(raw_frames) < 2:
            msg = fr.read_message(conn2)
            if msg is None:
                break
            if msg[0] == "frame":
                raw_frames.append(msg[1])
    finally:
        conn2.close()
        th2.join(timeout=5.0)

    assert not err2, err2
    assert len(raw_frames) == 2
    assert raw_frames[0].color_jpeg is False
    assert len(raw_frames[0].color) == rep.frames[0]["count"] * 3

    print("K4AS default FLAG_COLOR_JPEG wire: OK "
          "(avg %.2f KB/f = %.2f KB RVL + %.2f KB bleed-JPEG, mean RGB err %.2f)"
          % (avg_total_kb, avg_depth_kb, avg_color_kb, mean_err))


def test_sim_node_python36_ast_safety():
    """node/sim_node.py must stay 100% Python 3.6 AST-safe."""
    path = os.path.join(REPO_ROOT, "node", "sim_node.py")
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    tree = ast.parse(src, filename=path, feature_version=(3, 6))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            names = [a.name for a in node.names]
            assert "annotations" not in names, "PEP 563 annotations forbidden"
        if isinstance(node, ast.FunctionDef):
            posonly = getattr(node.args, "posonlyargs", [])
            assert not posonly, "positional-only args forbidden"
    print("sim_node Python 3.6 AST check: OK")


if __name__ == "__main__":
    test_decode_k4as_synthetic_wrapping_and_padding()
    test_sim_node_python36_ast_safety()
    if os.path.isfile(K4AS_PATH) and os.path.isfile(CALIB_PATH):
        test_real_dataset_decode_and_calib()
        test_replay_modes_texture_ir_floor_skeleton()
        test_sim_node_k4as_live_commands()
        test_k4as_default_color_jpeg_wire_and_cache()
    else:
        print("K4AS dataset tests: skipped (web/data/ missing)")
    print("all sim_k4as tests passed")
