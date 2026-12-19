"""
IMU / orientation path tests (headless; numpy required for the relay parts).

Covers the CIMU node->central message round-trip, the optical->view gravity
transform, and the CPV1 gravity block + flag in build_message.

Run: python3 -m tests.test_imu
"""

import importlib
import math
import os
import struct
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from node import camera_modes
from protocol import frame


class _FakeSock(object):
    """Minimal recv()-only socket over a fixed byte buffer (for read_message)."""

    def __init__(self, data):
        self.data = data
        self.i = 0

    def recv(self, n):
        chunk = self.data[self.i:self.i + n]
        self.i += len(chunk)
        return chunk


def test_imu_roundtrip():
    raw = frame.encode_imu(2, 0.1, 0.2, 0.3)
    assert raw[:4] == frame.IMU_MAGIC
    kind, payload = frame.read_message(_FakeSock(raw))
    assert kind == "imu", kind
    assert payload["sensor_id"] == 2
    gx, gy, gz = payload["gravity"]
    assert abs(gx - 0.1) < 1e-6 and abs(gy - 0.2) < 1e-6 and abs(gz - 0.3) < 1e-6
    print("imu roundtrip: OK")


def test_dispatch_still_reads_calib():
    # The new IMU branch must not break the existing calib dispatch.
    raw = frame.encode_calib(1, 640, 576, 500.0, 500.0, 320.0, 288.0)
    kind, payload = frame.read_message(_FakeSock(raw))
    assert kind == "calib" and payload["sensor_id"] == 1
    print("calib dispatch intact: OK")


def test_gravity_to_view():
    try:
        from central import preview_server as ps
    except ImportError as exc:
        print("gravity_to_view: skipped (%s)" % exc)
        return

    # A level, upright camera: gravity points straight down in the optical frame
    # (+Y down) -> straight down in the view frame (-Y, since view Y is up).
    v = ps.gravity_to_view((0.0, 1.0, 0.0))
    assert abs(v[0]) < 1e-6 and abs(v[1] + 1.0) < 1e-6 and abs(v[2]) < 1e-6, v

    # Output is always normalized.
    v = ps.gravity_to_view((0.0, 3.0, 4.0))
    n = (v[0] ** 2 + v[1] ** 2 + v[2] ** 2) ** 0.5
    assert abs(n - 1.0) < 1e-6, n
    assert ps.gravity_to_view((0.0, 0.0, 0.0)) is None
    print("gravity_to_view: OK")


def test_build_message_gravity_block():
    try:
        import numpy as np
        from central import preview_server as ps
    except ImportError as exc:
        print("build_message gravity: skipped (%s)" % exc)
        return

    xyz = np.zeros((4, 3), dtype="<f4")
    # No gravity -> no flag, no trailing block.
    plain = ps.build_message(0, 0, xyz)
    flags = struct.unpack_from("<I", plain, 4)[0]
    assert not (flags & ps.FLAG_GRAVITY)
    assert len(plain) == 20 + 4 * 12

    # With gravity -> flag set + a trailing 3×float32 block after the positions.
    g = (0.0, -1.0, 0.0)
    msg = ps.build_message(0, 0, xyz, None, g)
    flags = struct.unpack_from("<I", msg, 4)[0]
    assert flags & ps.FLAG_GRAVITY
    tail = struct.unpack_from("<3f", msg, 20 + 4 * 12)
    assert tuple(round(c, 5) for c in tail) == g, tail
    print("build_message gravity block: OK")


def test_default_accel_and_rotation_helpers():
    # Static accel reports +1g UP; negating default_accel_to_depth gives gravity (down).
    def grav(ax, ay, az):
        dx, dy, dz = camera_modes.default_accel_to_depth(ax, ay, az)
        m = math.sqrt(dx * dx + dy * dy + dz * dz)
        return (-dx / m, -dy / m, -dz / m)

    assert grav(0.0, 0.0, -9.81) == (0.0, 1.0, 0.0)   # level -> +Y down
    assert grav(9.81, 0.0, 0.0) == (0.0, 0.0, 1.0)    # face-down -> +Z down
    assert grav(0.0, 9.81, 0.0) == (1.0, 0.0, 0.0)    # 90 CW -> +X down
    assert grav(0.0, -9.81, 0.0) == (-1.0, 0.0, 0.0)  # 90 CCW -> -X down

    # Proper rotation (det = +1).
    c0 = camera_modes.default_accel_to_depth(1, 0, 0)
    c1 = camera_modes.default_accel_to_depth(0, 1, 0)
    c2 = camera_modes.default_accel_to_depth(0, 0, 1)
    det = (c0[0] * (c1[1] * c2[2] - c1[2] * c2[1])
           - c0[1] * (c1[0] * c2[2] - c1[2] * c2[0])
           + c0[2] * (c1[0] * c2[1] - c1[1] * c2[0]))
    assert det == 1, det

    # parse_rotation_mode
    assert camera_modes.parse_rotation_mode("auto") == "auto"
    assert camera_modes.parse_rotation_mode(" AUTO ") == "auto"
    assert camera_modes.parse_rotation_mode(0) == 0
    assert camera_modes.parse_rotation_mode(90) == 90
    assert camera_modes.parse_rotation_mode(-90) == 270
    assert camera_modes.parse_rotation_mode("270") == 270
    for bad in (None, True, False, 45, 90.5, "45", "nan", float("inf")):
        assert camera_modes.parse_rotation_mode(bad) is None, bad

    # rotation_from_gravity_optical / view + deadzone
    assert camera_modes.rotation_from_gravity_optical((0, 1, 0)) == 0
    assert camera_modes.rotation_from_gravity_optical((1, 0, 0)) == 90
    assert camera_modes.rotation_from_gravity_optical((0, -1, 0)) == 180
    assert camera_modes.rotation_from_gravity_optical((-1, 0, 0)) == 270
    assert camera_modes.rotation_from_gravity_optical((0.1, 0.1, 0.99)) is None
    assert camera_modes.rotation_from_gravity_view((0, -1, 0)) == 0
    assert camera_modes.rotation_from_gravity_view((1, 0, 0)) == 90
    assert camera_modes.rotation_from_gravity_view((0, 1, 0)) == 180
    assert camera_modes.rotation_from_gravity_view((-1, 0, 0)) == 270
    assert camera_modes.rotation_from_gravity_view((0.05, -0.05, -0.99)) is None

    # roll_matrix_view maps nominal gravity to (0, -1, 0) and preserves -Z.
    for rot in camera_modes.ROTATIONS:
        R = camera_modes.roll_matrix_view(rot)
        g = camera_modes.gravity_view_for_rotation(rot)
        rg = tuple(sum(R[i][j] * g[j] for j in range(3)) for i in range(3))
        assert rg == (0.0, -1.0, 0.0), (rot, rg)
        rf = tuple(R[i][2] * -1.0 for i in range(3))
        assert rf == (0.0, 0.0, -1.0), (rot, rf)

    # effective_gravity_view preserves agreeing tilted IMU, overrides wrong/missing.
    assert camera_modes.effective_gravity_view((0.0, -1.0, 0.0), None) == (0.0, -1.0, 0.0)
    tilted = (0.92, 0.05, -0.38)
    eg = camera_modes.effective_gravity_view(tilted, 90)
    assert eg[2] < -0.3 and eg[0] > 0.85, eg
    assert camera_modes.effective_gravity_view((0.0, -1.0, 0.0), 90) == (1.0, 0.0, 0.0)
    assert camera_modes.effective_gravity_view(None, 270) == (-1.0, 0.0, 0.0)
    print("default_accel + rotation helpers: OK")


def test_kinect_node_read_gravity_info():
    try:
        import numpy as np
    except ImportError as exc:
        print("kinect_node gravity info: skipped (%s)" % exc)
        return

    class _AnyEnum(object):
        def __getattr__(self, name):
            return name

    had_pyk4a = "pyk4a" in sys.modules
    old_pyk4a = sys.modules.get("pyk4a")
    had_kn = "node.kinect_node" in sys.modules
    old_kn = sys.modules.get("node.kinect_node")
    stub = types.ModuleType("pyk4a")
    for attr in ("PyK4A", "Config", "DepthMode", "ColorResolution", "FPS",
                 "ImageFormat", "WiredSyncMode", "CalibrationType"):
        setattr(stub, attr, _AnyEnum())
    sys.modules["pyk4a"] = stub
    try:
        kn = importlib.import_module("node.kinect_node") if not had_kn else importlib.reload(old_kn)
        orig_drain = kn._drain_accel
        orig_warned = kn._IMU_EXTRINSIC_WARNED[0]
        try:
            # Valid factory ACCEL->DEPTH rotation (exact (-y, z, -x)).
            R_valid = np.array([[0.0, -1.0, 0.0],
                                [0.0, 0.0, 1.0],
                                [-1.0, 0.0, 0.0]])

            class _Cal(object):
                def __init__(self, R):
                    self.R = R

                def get_extrinsic_parameters(self, src, dst):
                    return self.R, np.zeros(3)

            class _K4A(object):
                def __init__(self, R):
                    self.calibration = _Cal(R)

            kn._drain_accel = lambda _k: (0.0, 9.81, 0.0)  # 90 CW
            g, raw, src = kn._read_gravity_optical_info(_K4A(R_valid))
            assert src == "sdk-extrinsic" and raw == (0.0, 9.81, 0.0)
            assert np.allclose(g, (1.0, 0.0, 0.0), atol=1e-6), g

            # Zero / reflection matrix falls back to default (-y, z, -x).
            for R_bad in (np.zeros((3, 3)), np.diag([1.0, 1.0, -1.0])):
                g, _, src = kn._read_gravity_optical_info(_K4A(R_bad))
                assert src == "default(-y,z,-x)", src
                assert np.allclose(g, (1.0, 0.0, 0.0), atol=1e-6), g

            # Explicit --imu-axes overrides SDK extrinsic.
            g, _, src = kn._read_gravity_optical_info(
                _K4A(R_valid), axes=lambda x, y, z: (x, -y, z))
            assert src == "imu-axes"
            assert np.allclose(g, (0.0, 1.0, 0.0), atol=1e-6), g

            # Missing sample -> ("none").
            kn._drain_accel = lambda _k: None
            assert kn._read_gravity_optical_info(_K4A(R_valid)) == (None, None, "none")
        finally:
            kn._drain_accel = orig_drain
            kn._IMU_EXTRINSIC_WARNED[0] = orig_warned
    finally:
        if had_pyk4a:
            sys.modules["pyk4a"] = old_pyk4a
        else:
            sys.modules.pop("pyk4a", None)
        if not had_kn:
            sys.modules.pop("node.kinect_node", None)
    print("kinect_node _read_gravity_optical_info: OK")


if __name__ == "__main__":
    test_imu_roundtrip()
    test_dispatch_still_reads_calib()
    test_gravity_to_view()
    test_build_message_gravity_block()
    test_default_accel_and_rotation_helpers()
    test_kinect_node_read_gravity_info()
    print("\nALL IMU TESTS PASSED")
