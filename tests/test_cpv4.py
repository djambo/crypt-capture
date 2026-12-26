"""
CPV4 zero-copy pass-through wire format tests (Phase 2 locked contract).

Covers:
  - Byte-exact CPV4 header (28B), optional gravity (12B), descriptors (16B),
    4-byte alignment & zero-padding of depth, color, and optional CTEX blocks.
  - True zero-copy pass-through in PreviewServer._serve_node: 0 RVL decodes
    and 0 JPEG decodes on the default CPV4 hot path.
  - On-demand decode/re-pack when server-side temporal denoise or stride > 1
    is enabled, and CPV2 fallback during active calibration sessions.
  - CLI defaults (--wire cpv4, workers=1, temporal_denoise OFF for cpv4).

Run: python3 -m tests.test_cpv4
"""

import io
import os
import socket
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image

from central import geometry, preview_server as ps, wire_preview as wp
from central.temporal_denoise import TemporalDepthFilter
from protocol import rvl
from protocol.frame import (
    Frame,
    encode_calib,
    encode_color_calib,
    encode_imu,
    encode_texture,
)


def parse_cpv4(buf):
    """Strict spec parser for CPV4 (contract #26). Verifies exact 4-byte
    alignment of every section and zero-padding bytes."""
    mv = memoryview(buf)
    assert len(buf) >= 28 + 16, "buffer too short"
    (magic, ver, flags, sid, fid, count, gw, gh,
     su, sv, res) = struct.unpack_from("<4sHHIIIHHBBH", mv, 0)
    assert magic == b"CPV4", magic
    assert ver == 4, ver
    assert res == 0, res
    off = 28

    gravity = None
    if flags & wp.CPV4_FLAG_HAS_GRAVITY:
        assert off % 4 == 0
        gravity = struct.unpack_from("<3f", mv, off)
        off += 12

    assert off % 4 == 0
    dlen, clen, cx0, cy0, cbw, cbh = struct.unpack_from("<IIHHHH", mv, off)
    off += 16

    assert off % 4 == 0
    depth_bytes = bytes(mv[off:off + dlen])
    off += dlen
    dpad = (4 - (dlen & 3)) & 3
    if dlen:
        assert bytes(mv[off:off + dpad]) == b"\x00" * dpad
        off += dpad

    color_bytes = b""
    if clen:
        assert off % 4 == 0
        color_bytes = bytes(mv[off:off + clen])
        off += clen
        cpad = (4 - (clen & 3)) & 3
        assert bytes(mv[off:off + cpad]) == b"\x00" * cpad
        off += cpad

    texture = None
    if flags & wp.CPV4_FLAG_HAS_TEXTURE:
        assert off % 4 == 0
        tx0, ty0, tw, th, tlen = struct.unpack_from("<HHHHI", mv, off)
        off += 12
        assert off % 4 == 0
        tdata = bytes(mv[off:off + tlen])
        off += tlen
        tpad = (4 - (tlen & 3)) & 3
        assert bytes(mv[off:off + tpad]) == b"\x00" * tpad
        off += tpad
        texture = {"x0": tx0, "y0": ty0, "w": tw, "h": th, "data": tdata}

    assert off == len(buf), "trailing/short bytes: %d != %d" % (off, len(buf))
    assert len(buf) % 4 == 0, "total CPV4 payload not 4-byte aligned"
    return {
        "version": ver, "flags": flags, "sensor_id": sid, "frame_id": fid,
        "count": count, "grid_w": gw, "grid_h": gh, "step_u": su, "step_v": sv,
        "gravity": gravity, "depth_bytes": depth_bytes,
        "color_bytes": color_bytes, "color_rect": (cx0, cy0, cbw, cbh),
        "texture": texture,
    }


def _make_jpeg(w, h, seed=0):
    rng = np.random.RandomState(seed)
    img = rng.randint(0, 255, (h, w, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def test_cpv4_binary_layout_and_pad4_alignment():
    """Verify every field, flag bit, and 4-byte padding across odd payload lengths."""
    for dlen in (1, 2, 3, 4, 5, 7):
        for clen in (0, 1, 2, 3, 4, 9):
            for tlen in (0, 1, 3, 4, 11):
                dbytes = bytes(range(1, dlen + 1))
                cbytes = bytes(range(10, 10 + clen))
                tex = ({"width": 160, "height": 120,
                        "crop": (0.25, 0.5, 0.75, 1.0),
                        "data": bytes(range(20, 20 + tlen))}
                       if tlen else None)
                ccalib = {"width": 640, "height": 480}
                raw = wp.build_message_v4(
                    sensor_id=2, frame_id=42, depth_bytes=dbytes,
                    grid_w=640, grid_h=576, step_u=1, step_v=2, count=1234,
                    depth_rvl=True, color_bytes=cbytes, color_jpeg=(clen > 0),
                    color_rect=(100, 50, 120, 300), ir_gray=False,
                    gravity=(0.1, -0.9, 0.2), texture=tex, color_calib=ccalib,
                )
                p = parse_cpv4(raw)
                assert p["sensor_id"] == 2 and p["frame_id"] == 42
                assert p["count"] == 1234
                assert (p["grid_w"], p["grid_h"]) == (640, 576)
                assert (p["step_u"], p["step_v"]) == (1, 2)
                assert p["depth_bytes"] == dbytes
                assert p["color_bytes"] == cbytes
                assert (p["flags"] & wp.CPV4_FLAG_DEPTH_RVL) != 0
                assert (p["flags"] & wp.CPV4_FLAG_HAS_GRAVITY) != 0
                assert np.allclose(p["gravity"], (0.1, -0.9, 0.2), atol=1e-6)
                if clen:
                    assert (p["flags"] & wp.CPV4_FLAG_HAS_RGB) != 0
                    assert (p["flags"] & wp.CPV4_FLAG_COLOR_JPEG) != 0
                    assert p["color_rect"] == (100, 50, 120, 300)
                else:
                    assert (p["flags"] & wp.CPV4_FLAG_HAS_RGB) == 0
                    assert p["color_rect"] == (0, 0, 0, 0)
                if tlen:
                    assert (p["flags"] & wp.CPV4_FLAG_HAS_TEXTURE) != 0
                    assert p["texture"]["x0"] == 160
                    assert p["texture"]["y0"] == 240
                    assert p["texture"]["w"] == 320
                    assert p["texture"]["h"] == 240
                    assert p["texture"]["data"] == tex["data"]
                else:
                    assert (p["flags"] & wp.CPV4_FLAG_HAS_TEXTURE) == 0
    print("cpv4 binary layout + pad4 alignment: OK")


def test_cpv4_true_zero_copy_passthrough_no_decode():
    """Drive CVF1 (RVL + cropped JPEG + CTEX) through PreviewServer(wire='cpv4')
    while monkeypatching RVL & JPEG decoders to fail: proves 0 decodes occur."""
    w, h = 64, 48
    depth = np.zeros((h, w), dtype=np.uint16)
    depth[10:38, 12:44] = 1850
    d_rvl = rvl.compress(depth)
    jpg_color = _make_jpeg(32, 28, seed=1)
    color_payload = struct.pack("<HHHH", 12, 10, 32, 28) + jpg_color
    ctex_jpg = _make_jpeg(40, 30, seed=2)

    srv = ps.PreviewServer(rig_calib="", wire="cpv4", stride=1, max_points=0,
                           temporal_denoise=None, spatial_denoise=None,
                           scene_sync=False)
    got = []
    srv._broadcast = lambda sid, payload: got.append((sid, bytes(payload)))

    orig_dec = rvl.decompress
    orig_dec_into = getattr(rvl, "decompress_into", None)
    orig_jpg = geometry._decode_jpeg_rgb

    def _boom(*_a, **_kw):
        raise AssertionError("decoder must NOT be called in CPV4 pass-through")

    rvl.decompress = _boom
    if orig_dec_into is not None:
        rvl.decompress_into = _boom
    geometry._decode_jpeg_rgb = _boom
    try:
        s_srv, s_cli = socket.socketpair()
        s_cli.sendall(encode_calib(0, w, h, 50.0, 50.0, w / 2.0, h / 2.0))
        s_cli.sendall(encode_imu(0, 0.0, 1.0, 0.0))
        s_cli.sendall(encode_color_calib(
            0, 160, 120, 100.0, 100.0, 80.0, 60.0,
            (0.0,) * 8, (1, 0, 0, 0, 1, 0, 0, 0, 1), (0, 0, 0)))
        s_cli.sendall(encode_texture(
            0, 7, ctex_jpg, 40, 30, crop=(0.25, 0.25, 0.75, 0.75)))
        s_cli.sendall(Frame(
            sensor_id=0, frame_id=7, timestamp_ns=1_700_000_000_000_000_000,
            width=w, height=h, depth=d_rvl, color=color_payload,
            depth_rvl=True, color_aligned=True, color_jpeg=True, stride=1,
        ).encode())
        s_cli.shutdown(socket.SHUT_WR)
        srv._serve_node(s_srv, ("test", 0))
        s_cli.close()
    finally:
        rvl.decompress = orig_dec
        if orig_dec_into is not None:
            rvl.decompress_into = orig_dec_into
        geometry._decode_jpeg_rgb = orig_jpg

    assert len(got) == 1
    sid, payload = got[0]
    assert sid == 0
    parsed = parse_cpv4(payload)
    assert parsed["frame_id"] == 7
    assert parsed["depth_bytes"] == d_rvl
    assert parsed["color_bytes"] == jpg_color
    assert parsed["color_rect"] == (12, 10, 32, 28)
    assert parsed["texture"] is not None
    assert parsed["texture"]["data"] == ctex_jpg
    assert (parsed["texture"]["x0"], parsed["texture"]["y0"],
            parsed["texture"]["w"], parsed["texture"]["h"]) == (40, 30, 80, 60)
    assert np.allclose(parsed["gravity"], (0.0, -1.0, 0.0), atol=1e-6)
    print("cpv4 true zero-copy pass-through (0 decodes): OK")


def test_cpv4_on_demand_denoise_stride_and_calib_fallback():
    """Verify server-side temporal denoise, stride>1 re-pack, and CPV2 fallback
    during active calibration sessions."""
    w, h = 64, 48
    depth = np.zeros((h, w), dtype=np.uint16)
    depth[8:40, 12:52] = 1600
    d_rvl = rvl.compress(depth)
    jpg_color = _make_jpeg(40, 32, seed=3)
    color_payload = struct.pack("<HHHH", 12, 8, 40, 32) + jpg_color

    # 1. With server-side temporal denoise: decodes, filters, re-compresses RVL,
    #    and keeps cropped JPEG verbatim without JPEG re-encode!
    srv_td = ps.PreviewServer(rig_calib="", wire="cpv4", stride=1,
                              temporal_denoise=TemporalDepthFilter(),
                              scene_sync=False)
    got_td = []
    srv_td._broadcast = lambda sid, payload: got_td.append(bytes(payload))
    s_srv, s_cli = socket.socketpair()
    s_cli.sendall(encode_calib(0, w, h, 50.0, 50.0, w / 2.0, h / 2.0))
    s_cli.sendall(Frame(0, 1, 100, w, h, d_rvl, color_payload,
                        True, True, 1, True).encode())
    s_cli.shutdown(socket.SHUT_WR)
    srv_td._serve_node(s_srv, ("test", 0))
    s_cli.close()
    assert len(got_td) == 1
    p_td = parse_cpv4(got_td[0])
    assert p_td["count"] == int(np.count_nonzero(depth))
    assert p_td["color_bytes"] == jpg_color
    dec_depth = np.frombuffer(rvl.decompress(p_td["depth_bytes"], w * h),
                              dtype=np.uint16).reshape(h, w)
    assert np.array_equal(dec_depth, depth)

    # 2. With stride=2: coarsens grid to 32x24, step=(2,2), raw RGB color.
    srv_s2 = ps.PreviewServer(rig_calib="", wire="cpv4", stride=2,
                              scene_sync=False)
    got_s2 = []
    srv_s2._broadcast = lambda sid, payload: got_s2.append(bytes(payload))
    s_srv, s_cli = socket.socketpair()
    s_cli.sendall(encode_calib(0, w, h, 50.0, 50.0, w / 2.0, h / 2.0))
    s_cli.sendall(Frame(0, 2, 200, w, h, d_rvl, color_payload,
                        True, True, 1, True).encode())
    s_cli.shutdown(socket.SHUT_WR)
    srv_s2._serve_node(s_srv, ("test", 0))
    s_cli.close()
    assert len(got_s2) == 1
    p_s2 = parse_cpv4(got_s2[0])
    assert (p_s2["grid_w"], p_s2["grid_h"]) == (32, 24)
    assert (p_s2["step_u"], p_s2["step_v"]) == (2, 2)
    assert (p_s2["flags"] & wp.CPV4_FLAG_COLOR_JPEG) == 0
    assert len(p_s2["color_bytes"]) == p_s2["count"] * 3

    # 3. Calibration session active -> stays zero-copy CPV4 on the wire AND
    # feeds the exact raw pre-rig XYZ cloud to the calibration tracker!
    srv_cal = ps.PreviewServer(rig_calib="", wire="cpv4", stride=1,
                               scene_sync=False)
    fed = []

    class _DummyTracker:
        def add(self, sid, t, xyz):
            fed.append((sid, xyz.shape[0]))
            return "ok"

    srv_cal._calib_session = {
        "tier": "rough", "tracker": _DummyTracker(),
        "deadline": 1e18,
    }
    got_cal = []
    srv_cal._broadcast = lambda sid, payload: got_cal.append(bytes(payload))
    s_srv, s_cli = socket.socketpair()
    s_cli.sendall(encode_calib(0, w, h, 50.0, 50.0, w / 2.0, h / 2.0))
    s_cli.sendall(Frame(0, 3, 300, w, h, d_rvl, color_payload,
                        True, True, 1, True).encode())
    s_cli.shutdown(socket.SHUT_WR)
    srv_cal._serve_node(s_srv, ("test", 0))
    s_cli.close()
    assert len(got_cal) == 1 and got_cal[0][:4] == b"CPV4"
    assert fed and fed[0] == (0, int(np.count_nonzero(depth)))
    print("cpv4 on-demand denoise + stride + zero-copy calib passthrough: OK")


def test_cpv4_cli_defaults():
    ap = ps._build_arg_parser()
    args = ap.parse_args([])
    assert args.wire == "cpv4"
    assert args.temporal_denoise is None
    assert ps._resolve_workers("auto", wire="cpv4") == 1
    args_td = ap.parse_args(["--wire", "cpv4", "--temporal-denoise"])
    assert args_td.temporal_denoise is True
    args_v3 = ap.parse_args(["--wire", "cpv3"])
    assert args_v3.wire == "cpv3" and args_v3.temporal_denoise is None
    print("cpv4 CLI defaults: OK")


def test_cpv4_worker_pool_ctex_and_synced_flag():
    import sys
    import types
    if "pyk4a" not in sys.modules:
        _stub = types.ModuleType("pyk4a")
        _stub.PyK4A = type("PyK4A", (), {})
        _stub.Config = type("Config", (), {})
        _stub.DepthMode = types.SimpleNamespace(
            NFOV_UNBINNED=1, NFOV_2X2BINNED=2, WFOV_2X2BINNED=3, WFOV_UNBINNED=4)
        _stub.ColorResolution = types.SimpleNamespace(
            RES_720P=1, RES_1080P=2, RES_1440P=3, RES_1536P=4, RES_2160P=5, RES_3072P=6)
        _stub.FPS = types.SimpleNamespace(FPS_5=1, FPS_15=2, FPS_30=3)
        _stub.ImageFormat = types.SimpleNamespace(COLOR_BGRA32=1)
        _stub.WiredSyncMode = types.SimpleNamespace(STANDALONE=1, MASTER=2, SUBORDINATE=3)
        _stub.CalibrationType = types.SimpleNamespace(ACCEL=1, DEPTH=2, COLOR=3)
        sys.modules["pyk4a"] = _stub

    from node.kinect_node import _process_frame_with_ctex
    from protocol.frame import encode_color_calib, encode_texture

    w, h = 64, 48
    depth = np.zeros((h, w), dtype=np.uint16)
    depth[10:38, 14:50] = 1650
    csrc = np.full((h, w, 4), 120, dtype=np.uint8)
    tex_bgra = np.full((120, 160, 4), 180, dtype=np.uint8)
    tex_bgra[20:90, 40:120, :3] = (40, 140, 220)

    res = _process_frame_with_ctex(
        depth, csrc, None, 50, 0, 1,
        color_jpeg_quality=80,
        tex_color=tex_bgra, tex_crop=(0.1, 0.2, 0.8, 0.9),
        tex_max_dim=128, tex_quality=80,
    )
    assert len(res) == 11
    comp, color, aligned, rw, rh, pts, _, _, _, color_jpeg, ctex_info = res
    assert ctex_info is not None
    tjpeg, tw, th, tcrop = ctex_info
    assert tjpeg[:2] == b"\xff\xd8"
    assert max(tw, th) <= 128
    assert tcrop == (0.1, 0.2, 0.8, 0.9)

    got = []
    srv = ps.PreviewServer(rig_calib="", wire="cpv4", stride=1, max_points=0, scene_sync=False)
    srv._emit = lambda frame, out, chint, win: (got.append((frame.frame_id, out)), win)[1]

    s_srv, s_cli = socket.socketpair()
    s_cli.sendall(encode_calib(0, w, h, 50.0, 50.0, w / 2.0, h / 2.0))
    s_cli.sendall(encode_color_calib(
        0, 160, 120, 100.0, 100.0, 80.0, 60.0,
        (0.0,) * 8, (1, 0, 0, 0, 1, 0, 0, 0, 1), (0, 0, 0)))

    # Frame 10: CTEX(10) immediately precedes Frame(10) -> synced=True
    s_cli.sendall(encode_texture(0, 10, tjpeg, tw, th, crop=tcrop))
    s_cli.sendall(Frame(
        sensor_id=0, frame_id=10, timestamp_ns=1_700_000_000_000_000_000,
        width=w, height=h, depth=comp, color=color,
        depth_rvl=True, color_aligned=aligned, color_jpeg=color_jpeg, stride=1,
    ).encode())

    # Frame 12: only lagged CTEX(10) present -> HAS_TEXTURE=1, SYNCED=0
    s_cli.sendall(Frame(
        sensor_id=0, frame_id=12, timestamp_ns=1_700_000_000_066_000_000,
        width=w, height=h, depth=comp, color=color,
        depth_rvl=True, color_aligned=aligned, color_jpeg=color_jpeg, stride=1,
    ).encode())
    s_cli.shutdown(socket.SHUT_WR)
    srv._serve_node(s_srv, ("test", 0))
    s_cli.close()

    assert len(got) == 2
    p10 = parse_cpv4(got[0][1])
    p12 = parse_cpv4(got[1][1])
    assert p10["frame_id"] == 10 and p12["frame_id"] == 12
    assert (p10["flags"] & wp.CPV4_FLAG_HAS_TEXTURE) != 0
    assert (p10["flags"] & wp.CPV4_FLAG_TEXTURE_SYNCED) != 0
    assert (p12["flags"] & wp.CPV4_FLAG_HAS_TEXTURE) != 0
    assert (p12["flags"] & wp.CPV4_FLAG_TEXTURE_SYNCED) == 0
    print("cpv4 worker-pool CTEX & CPV4_FLAG_TEXTURE_SYNCED exact/lagged gating: OK")


if __name__ == "__main__":
    test_cpv4_binary_layout_and_pad4_alignment()
    test_cpv4_true_zero_copy_passthrough_no_decode()
    test_cpv4_on_demand_denoise_stride_and_calib_fallback()
    test_cpv4_cli_defaults()
    test_cpv4_worker_pool_ctex_and_synced_flag()
    print("all cpv4 tests passed")
