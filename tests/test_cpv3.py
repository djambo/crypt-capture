"""
CPV3 (browser-GPU-unproject wire, approach A / docs/gpu_unproject.md) tests.

The relay ships DEPTH + a valid-mask bitmap + per-sensor calibration instead of
XYZ; the browser unprojects on the GPU. These tests prove the representation is
LOSSLESS: reconstructing XYZ from the CPV3 frame (depth + bitmap + step) through
the same ray table + rig gives the EXACT points CPV1 emits — so no geometry is
lost by moving unprojection to the client.

Run: python3 -m tests.test_cpv3
"""

import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import central.preview_server as ps


def _rays(w, h, fx, fy, cx, cy):
    return ps.compute_ray_table(w, h, fx, fy, cx, cy, (0.0,) * 8)


def _blob_depth(w, h):
    yy, xx = np.mgrid[0:h, 0:w]
    r2 = ((xx - w * 0.5) / (w * 0.25)) ** 2 + ((yy - h * 0.55) / (h * 0.3)) ** 2
    d = np.where(r2 < 1.0, 1200 + 800 * np.sqrt(np.clip(r2, 0, 1)), 0)
    return d.astype(np.uint16)


def _parse_cpv3(buf):
    magic, flags, sensor, frame, count = struct.unpack_from("<4sIIII", buf, 0)
    assert magic == b"CPV3"
    o = 20
    step_u, step_v = struct.unpack_from("<HH", buf, o); o += 4
    depth = np.frombuffer(buf, dtype="<u2", count=count, offset=o).copy(); o += count * 2
    rgb = None
    if flags & ps.FLAG_RGB:
        rgb = np.frombuffer(buf, dtype=np.uint8, count=count * 3, offset=o).reshape(-1, 3).copy()
        o += count * 3
    gravity = None
    if flags & ps.FLAG_GRAVITY:
        gravity = struct.unpack_from("<3f", buf, o); o += 12
    grid_w, grid_h = struct.unpack_from("<HH", buf, o); o += 4
    nbytes = (grid_w * grid_h + 7) // 8
    bits = np.frombuffer(buf, dtype=np.uint8, count=nbytes, offset=o); o += nbytes
    indices = np.flatnonzero(np.unpackbits(bits, bitorder="little")[:grid_w * grid_h])
    texture = None
    if flags & ps.FLAG_TEXTURE:
        fmt, tw, th, tlen, u0, v0, u1, v1 = struct.unpack_from(
            "<BHHI4f", buf, o)
        o += 25
        texture = {"format": fmt, "width": tw, "height": th,
                   "crop": (u0, v0, u1, v1),
                   "data": buf[o:o + tlen]}
        o += tlen
    assert o == len(buf), "trailing/short CPV3 bytes: %d != %d" % (o, len(buf))
    return {"count": count, "step_u": step_u, "step_v": step_v, "depth": depth,
            "grid_w": grid_w, "grid_h": grid_h, "indices": indices,
            "rgb": rgb, "gravity": gravity, "texture": texture}


def _reconstruct(f, ray_x, ray_y, rig=None):
    """Mirror the browser's GPU unprojection from a parsed CPV3 frame."""
    u = f["indices"] % f["grid_w"]
    v = f["indices"] // f["grid_w"]
    fu = v * f["step_v"]                     # full-res row
    fc = u * f["step_u"]                     # full-res col
    rx = ray_x[fu, fc]
    ry = ray_y[fu, fc]
    z = f["depth"].astype(np.float32) / 1000.0
    xyz = np.column_stack((rx * z, -ry * z, -z)).astype(np.float32)
    if rig is not None:
        R, t = rig
        xyz = xyz.dot(np.asarray(R).T) + np.asarray(t)
    return xyz


def test_extract_matches_unproject():
    w, h = 64, 48
    rx, ry = _rays(w, h, 40.0, 40.0, w / 2.0, h / 2.0)
    depth = _blob_depth(w, h)
    xyz_ref, _, (gw, gh, idx_ref) = ps.unproject(depth.tobytes(), w, h, rx, ry, 1)
    dvals, gw2, gh2, idx, su, sv, _rgb = ps.extract_depth_grid(depth.tobytes(), w, h, 1)
    assert (gw2, gh2) == (gw, gh) and su == 1 and sv == 1
    assert np.array_equal(idx, idx_ref)
    assert dvals.size == xyz_ref.shape[0]


def test_cpv3_reconstructs_cpv1_points():
    w, h = 128, 96
    rx, ry = _rays(w, h, 90.0, 90.0, w / 2.0, h / 2.0)
    depth = _blob_depth(w, h)
    xyz_ref, _, _ = ps.unproject(depth.tobytes(), w, h, rx, ry, 1)

    dvals, gw, gh, idx, su, sv, _rgb = ps.extract_depth_grid(depth.tobytes(), w, h, 1)
    buf = ps.build_message_v3(2, 9, dvals, gw, gh, idx, su, sv,
                              gravity=(0.0, -1.0, 0.0))
    f = _parse_cpv3(buf)
    assert f["count"] == xyz_ref.shape[0] and f["gravity"][1] == -1.0
    xyz_v3 = _reconstruct(f, rx, ry)
    assert np.allclose(xyz_v3, xyz_ref, atol=1e-4), \
        np.abs(xyz_v3 - xyz_ref).max()


def test_cpv3_reconstructs_with_stride_and_rig():
    # A relay stride > 1 (the browser must map grid cell -> full-res pixel via
    # step) plus a rig transform (applied in _reconstruct, i.e. on the GPU).
    w, h = 200, 150
    rx, ry = _rays(w, h, 120.0, 120.0, w / 2.0, h / 2.0)
    depth = _blob_depth(w, h)
    R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    t = np.array([0.3, -0.1, 1.2])
    xyz_ref, _, _ = ps.unproject(depth.tobytes(), w, h, rx, ry, 2)
    xyz_ref = xyz_ref.dot(R.T) + t

    dvals, gw, gh, idx, su, sv, _rgb = ps.extract_depth_grid(depth.tobytes(), w, h, 2)
    assert su == 2 and sv == 2
    f = _parse_cpv3(ps.build_message_v3(0, 0, dvals, gw, gh, idx, su, sv))
    xyz_v3 = _reconstruct(f, rx, ry, rig=(R, t))
    assert np.allclose(xyz_v3, xyz_ref, atol=1e-4), \
        np.abs(xyz_v3 - xyz_ref).max()


def test_cpv3_carries_rgb():
    # Per-point rgb rides the CPV3 wire in the SAME order as depth, so the
    # browser colours the point render frame-locked (no texture). It must match
    # the rgb unproject() emits from the same aligned colour grid.
    w, h = 64, 48
    rx, ry = _rays(w, h, 40.0, 40.0, w / 2.0, h / 2.0)
    depth = _blob_depth(w, h)
    # A deterministic colour grid, only meaningful where depth is valid.
    yy, xx = np.mgrid[0:h, 0:w]
    cgrid = np.stack([(xx * 3) & 0xFF, (yy * 5) & 0xFF, (xx + yy) & 0xFF],
                     axis=-1).astype(np.uint8)
    _, rgb_ref, _ = ps.unproject(depth.tobytes(), w, h, rx, ry, 1, color_grid=cgrid)
    dvals, gw, gh, idx, su, sv, rgb = ps.extract_depth_grid(
        depth.tobytes(), w, h, 1, color_grid=cgrid)
    assert np.array_equal(rgb, rgb_ref)          # same order/values as unproject
    f = _parse_cpv3(ps.build_message_v3(1, 3, dvals, gw, gh, idx, su, sv, rgb=rgb))
    assert f["rgb"] is not None and f["rgb"].shape[0] == f["count"]
    assert np.array_equal(f["rgb"], rgb_ref)     # survives the wire, in order
    # And the geometry still reconstructs with the rgb block present.
    xyz_ref, _, _ = ps.unproject(depth.tobytes(), w, h, rx, ry, 1)
    assert np.allclose(_reconstruct(f, rx, ry), xyz_ref, atol=1e-4)


def test_cpv3_size_vs_cpv1():
    w, h = 640, 576
    rx, ry = _rays(w, h, 500.0, 500.0, w / 2.0, h / 2.0)
    depth = _blob_depth(w, h)
    xyz, rgb, grid = ps.unproject(depth.tobytes(), w, h, rx, ry, 1)
    cpv1 = ps.build_message(0, 0, xyz, np.zeros((xyz.shape[0], 3), np.uint8), None, grid)
    dvals, gw, gh, idx, su, sv, _rgb = ps.extract_depth_grid(depth.tobytes(), w, h, 1)
    cpv3 = ps.build_message_v3(0, 0, dvals, gw, gh, idx, su, sv)
    ratio = len(cpv3) / len(cpv1)
    assert ratio < 0.25, ratio            # depth+bitmap ≪ xyz+rgb+u32 grid
    print("  size: cpv1 %d B -> cpv3 %d B (%.0f%% of cpv1, %d pts)"
          % (len(cpv1), len(cpv3), ratio * 100, xyz.shape[0]))


def test_cpv3_texture_and_crop():
    w, h = 64, 48
    depth = _blob_depth(w, h)
    dvals, gw, gh, idx, su, sv, _rgb = ps.extract_depth_grid(
        depth.tobytes(), w, h, 1)
    jpeg = b"\xff\xd8\xff\xe0" + bytes(range(120)) + b"\xff\xd9"
    crop = (0.125, 0.25, 0.75, 0.875)
    tex = {"format": 0, "width": 40, "height": 30, "crop": crop, "data": jpeg}
    buf = ps.build_message_v3(0, 5, dvals, gw, gh, idx, su, sv,
                              gravity=(0.0, -0.8, -0.6), texture=tex)
    f = _parse_cpv3(buf)
    assert f["texture"] is not None
    assert f["texture"]["format"] == 0
    assert (f["texture"]["width"], f["texture"]["height"]) == (40, 30)
    assert np.allclose(f["texture"]["crop"], crop, atol=1e-6)
    assert f["texture"]["data"] == jpeg
    # Default crop when omitted or None is the full frame (0, 0, 1, 1).
    for omit in ({"format": 0, "width": 8, "height": 8, "data": jpeg},
                 {"format": 0, "width": 8, "height": 8, "crop": None, "data": jpeg}):
        f2 = _parse_cpv3(ps.build_message_v3(
            0, 6, dvals, gw, gh, idx, su, sv, texture=omit))
        assert f2["texture"]["crop"] == (0.0, 0.0, 1.0, 1.0)
        assert f2["texture"]["data"] == jpeg


def test_cpv3_gravity_is_pre_rig():
    from protocol.frame import Frame
    w, h = 16, 16
    rx, ry = _rays(w, h, 12.0, 12.0, 8.0, 8.0)
    depth = np.full((h, w), 1500, dtype=np.uint16).tobytes()
    srv = ps.PreviewServer(rig_calib="", wire="cpv3", scene_sync=False)
    # 90 deg rotation about Z: would rotate (0, -1, 0) -> (1, 0, 0) if applied.
    R = np.array([[0.0, -1.0, 0.0],
                  [1.0, 0.0, 0.0],
                  [0.0, 0.0, 1.0]], dtype=np.float32)
    t = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    fr = Frame(0, 1, 0, w, h, b"", b"")
    out, _n, xyz_raw = srv._finish_frame(
        fr, depth, 1, rx, ry, None, None, (R, t), (0.0, -1.0, 0.0))
    assert xyz_raw is None
    parsed = _parse_cpv3(out)
    assert np.allclose(parsed["gravity"], (0.0, -1.0, 0.0), atol=1e-6)


def test_sensor_calib_extrinsic_and_rebroadcast():
    srv = ps.PreviewServer(rig_calib="", wire="cpv3", scene_sync=False)
    msgs = []
    srv._broadcast_text = msgs.append
    srv._handle_node_control("calib", {
        "sensor_id": 1, "width": 640, "height": 576,
        "fx": 500.0, "fy": 501.0, "cx": 320.0, "cy": 288.0,
        "dist": (0.1, -0.2, 0.001, -0.002, 0.03, 0.0, 0.0, 0.0),
    })
    assert len(msgs) == 1 and msgs[0]["type"] == "sensor_calib"
    assert msgs[0]["extrinsic"] is None

    # Non-identity CEXT triggers a sensor_calib rebroadcast with row-major R, t.
    R = (1.0, 0.0, 0.0, 0.0, 0.99, -0.14, 0.0, 0.14, 0.99)
    t = (0.032, 0.002, -0.004)
    srv._handle_node_control("extrinsic", {"sensor_id": 1, "R": R, "t": t})
    assert len(msgs) == 2 and msgs[1]["type"] == "sensor_calib"
    ext = msgs[1]["extrinsic"]
    assert ext is not None
    assert np.allclose(ext["R"], R, atol=1e-6)
    assert np.allclose(ext["t"], t, atol=1e-6)

    # Identity CEXT resets extrinsic back to None and rebroadcasts.
    srv._handle_node_control("extrinsic", {
        "sensor_id": 1, "R": (1, 0, 0, 0, 1, 0, 0, 0, 1), "t": (0, 0, 0),
    })
    assert len(msgs) == 3 and msgs[2]["extrinsic"] is None


def test_cpv3_fast_path_parity_and_workers_default():
    """CPV3 fast-path (direct boolean mask packbits, raw_rgb zero-scatter, and
    jpeg_color_bbox direct crop-indexing) must be byte-for-byte identical to
    the legacy scatter-gather path."""
    import io
    from PIL import Image
    from central.geometry import (
        aligned_color_grid,
        extract_depth_grid_mask,
        jpeg_color_bbox,
        jpeg_color_grid,
    )

    w, h = 64, 48
    depth = _blob_depth(w, h)
    valid = depth != 0
    yy, xx = np.mgrid[0:h, 0:w]
    cgrid = np.stack([(xx * 3) & 0xFF, (yy * 5) & 0xFF, (xx + yy) & 0xFF],
                     axis=-1).astype(np.uint8)
    raw_rgb = cgrid[valid].tobytes()

    # 1. Raw RGB fast-path vs legacy aligned_color_grid + extract_depth_grid
    cgrid_ref = aligned_color_grid(raw_rgb, depth.tobytes(), w, h)
    d1, gw1, gh1, idx1, su1, sv1, rgb1 = ps.extract_depth_grid(
        depth.tobytes(), w, h, 1, color_grid=cgrid_ref)
    ref_raw = ps.build_message_v3(0, 7, d1, gw1, gh1, idx1, su1, sv1,
                                  gravity=(0.0, -1.0, 0.0), rgb=rgb1)

    d2, gw2, gh2, mask2, su2, sv2, rgb2 = extract_depth_grid_mask(
        depth.tobytes(), w, h, 1, raw_rgb=raw_rgb)
    fast_raw = ps.build_message_v3(0, 7, d2, gw2, gh2, None, su2, sv2,
                                   gravity=(0.0, -1.0, 0.0), rgb=rgb2,
                                   mask=mask2)
    assert fast_raw == ref_raw, "CPV3 raw_rgb fast-path diverged from legacy"

    # 2. JPEG bbox fast-path vs legacy jpeg_color_grid + extract_depth_grid
    ys, xs = np.where(valid)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    buf = io.BytesIO()
    Image.fromarray(cgrid[y0:y1, x0:x1]).save(buf, format="JPEG", quality=85)
    jpg_payload = struct.pack("<HHHH", x0, y0, x1 - x0, y1 - y0) + buf.getvalue()

    cgrid_jpg_ref = jpeg_color_grid(jpg_payload, w, h)
    dj1, gwj1, ghj1, idxj1, suj1, svj1, rgbj1 = ps.extract_depth_grid(
        depth.tobytes(), w, h, 1, color_grid=cgrid_jpg_ref)
    ref_jpg = ps.build_message_v3(1, 8, dj1, gwj1, ghj1, idxj1, suj1, svj1,
                                  rgb=rgbj1)

    bbox = jpeg_color_bbox(jpg_payload, w, h)
    assert bbox is not None
    dj2, gwj2, ghj2, maskj2, suj2, svj2, rgbj2 = extract_depth_grid_mask(
        depth.tobytes(), w, h, 1, color_bbox=bbox)
    fast_jpg = ps.build_message_v3(1, 8, dj2, gwj2, ghj2, None, suj2, svj2,
                                   rgb=rgbj2, mask=maskj2)
    assert fast_jpg == ref_jpg, "CPV3 jpeg_color_bbox fast-path diverged"

    # 3. _resolve_workers defaults to 1 for CPV3 auto.
    assert ps._resolve_workers("auto", wire="cpv3") == 1
    assert ps._resolve_workers("4", wire="cpv3") == 4


def run():
    test_extract_matches_unproject()
    test_cpv3_reconstructs_cpv1_points()
    test_cpv3_reconstructs_with_stride_and_rig()
    test_cpv3_carries_rgb()
    test_cpv3_size_vs_cpv1()
    test_cpv3_texture_and_crop()
    test_cpv3_gravity_is_pre_rig()
    test_sensor_calib_extrinsic_and_rebroadcast()
    test_cpv3_fast_path_parity_and_workers_default()
    print("cpv3 tests: OK")


if __name__ == "__main__":
    run()
