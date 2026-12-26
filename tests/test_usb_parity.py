"""Tests for local USB Azure Kinect parity with Ethernet Jetson nodes."""

import ctypes
import json
import os
import socket
import tempfile
import threading
import time
import unittest
from unittest import mock

from central import local_usb, preview_server
from node import k4a_ctypes, kinect_node
from protocol import frame as frame_proto


class TestK4aCtypes(unittest.TestCase):
    def test_enums_and_config_struct(self):
        cfg = k4a_ctypes.Config(
            color_resolution=k4a_ctypes.ColorResolution.RES_1536P,
            depth_mode=k4a_ctypes.DepthMode.NFOV_UNBINNED,
            camera_fps=k4a_ctypes.FPS.FPS_30,
            wired_sync_mode=k4a_ctypes.WiredSyncMode.SUBORDINATE,
            subordinate_delay_off_master_usec=480,
            synchronized_images_only=True,
        )
        c = cfg.to_struct()
        self.assertEqual(c.color_format, int(k4a_ctypes.ImageFormat.COLOR_BGRA32))
        self.assertEqual(c.color_resolution, int(k4a_ctypes.ColorResolution.RES_1536P))
        self.assertEqual(c.depth_mode, int(k4a_ctypes.DepthMode.NFOV_UNBINNED))
        self.assertEqual(c.camera_fps, int(k4a_ctypes.FPS.FPS_30))
        self.assertEqual(c.synchronized_images_only, True)
        self.assertEqual(c.wired_sync_mode, int(k4a_ctypes.WiredSyncMode.SUBORDINATE))
        self.assertEqual(c.subordinate_delay_off_master_usec, 480)

    def test_struct_field_alignment(self):
        # k4a_calibration_t has 2 camera calibs, 4x4 extrinsics matrix, 2 ints
        calib = k4a_ctypes._CalibrationStruct()
        self.assertEqual(len(calib.extrinsics), 4)
        self.assertEqual(len(calib.extrinsics[0]), 4)
        self.assertEqual(len(calib.extrinsics[0][0].rotation), 9)
        self.assertEqual(len(calib.extrinsics[0][0].translation), 3)
        imu = k4a_ctypes._ImuSampleStruct()
        self.assertEqual(ctypes.sizeof(imu.acc_sample), 12)
        self.assertEqual(ctypes.sizeof(imu.gyro_sample), 12)

    def test_find_k4a_dll_dir_from_env(self):
        with tempfile.TemporaryDirectory() as td:
            open(os.path.join(td, "k4a.dll"), "wb").close()
            open(os.path.join(td, "depthengine_2_0.dll"), "wb").close()
            with mock.patch.dict(os.environ, {"K4A_DLL_DIR": td}):
                found = k4a_ctypes.find_k4a_dll_dir()
                self.assertEqual(os.path.abspath(found), os.path.abspath(td))


class TestKinectNodeUsbParity(unittest.TestCase):
    def test_resolve_auto_sync_4_cameras(self):
        # Backward compatible defaults
        self.assertEqual(
            kinect_node.resolve_auto_sync(False, False), ("standalone", 0))
        self.assertEqual(
            kinect_node.resolve_auto_sync(False, True), ("master", 0))
        self.assertEqual(
            kinect_node.resolve_auto_sync(True, True), ("sub", 160))
        self.assertEqual(
            kinect_node.resolve_auto_sync(True, False), ("sub", 320))
        # Explicit sensor_id stagger for 3- and 4-camera daisy chains
        self.assertEqual(
            kinect_node.resolve_auto_sync(True, True, sensor_id=1), ("sub", 160))
        self.assertEqual(
            kinect_node.resolve_auto_sync(True, True, sensor_id=2), ("sub", 320))
        self.assertEqual(
            kinect_node.resolve_auto_sync(True, False, sensor_id=2), ("sub", 320))
        self.assertEqual(
            kinect_node.resolve_auto_sync(True, False, sensor_id=3), ("sub", 480))
        self.assertEqual(
            kinect_node.resolve_auto_sync(True, False, sensor_id=4), ("sub", 640))
        # Explicit sub_delay_us always wins
        self.assertEqual(
            kinect_node.resolve_auto_sync(True, False, sub_delay_us=500, sensor_id=3),
            ("sub", 500))


class _FakeProc(object):
    def __init__(self, rc=None):
        self._rc = rc
        self.terminated = False
        self.killed = False
        self.stdout = mock.Mock()
        self.stdout.readline.return_value = ""

    def poll(self):
        return self._rc

    def terminate(self):
        self.terminated = True
        if self._rc is None:
            self._rc = 0

    def wait(self, timeout=None):
        return self._rc

    def kill(self):
        self.killed = True
        self._rc = -9


class TestLocalUsbSupervisor(unittest.TestCase):
    def test_pick_stable_sensor_id_persists_and_avoids_rig_calib(self):
        smap = {}
        # K0, K1, K2 already calibrated in rig_calib.json -> USB Kinect gets K3
        sid = local_usb.pick_stable_sensor_id("000358592312", smap, {0, 1, 2})
        self.assertEqual(sid, 3)
        self.assertEqual(smap["000358592312"], 3)

        # Even if rig_calib is cleared, same serial remembers K3
        sid2 = local_usb.pick_stable_sensor_id("000358592312", smap, set())
        self.assertEqual(sid2, 3)

        # Second USB camera gets lowest remaining free ID (0 if 0..2 not reserved, else 4)
        sid3 = local_usb.pick_stable_sensor_id("000999999999", smap, {0, 1, 2})
        self.assertEqual(sid3, 4)

        # Explicit sensor ID overrides and persists
        sid4 = local_usb.pick_stable_sensor_id("000777777777", smap, {0, 1, 2}, explicit_id=7)
        self.assertEqual(sid4, 7)
        self.assertEqual(smap["000777777777"], 7)

    def test_supervisor_launch_no_chatter_and_relaunch(self):
        with tempfile.TemporaryDirectory() as td:
            rig_path = os.path.join(td, "rig_calib.json")
            with open(rig_path, "w", encoding="utf-8") as f:
                json.dump({"sensors": {"0": {}, "1": {}, "2": {}}}, f)
            usb_map_path = os.path.join(td, "usb_sensors.json")

            spawned = []

            def _fake_popen(cmd, **kwargs):
                p = _FakeProc(rc=None)
                spawned.append((cmd, p))
                return p

            sup = local_usb.LocalUsbSupervisor(
                node_port=9123,
                rig_calib_path=rig_path,
                usb_map_path=usb_map_path,
                poll_interval=0.5,
                restart_delay=0.05,
                pose_model=os.path.join(td, "missing.onnx"),
            )

            with mock.patch.object(local_usb.k4a_ctypes, "installed_count", return_value=1), \
                 mock.patch.object(local_usb.k4a_ctypes, "list_devices",
                                   return_value=[{"device_id": 0, "serial": "000358592312", "busy": False}]) as m_list, \
                 mock.patch.object(local_usb.k4a_ctypes, "find_k4a_dll_dir", return_value=None), \
                 mock.patch.object(local_usb.subprocess, "Popen", side_effect=_fake_popen):
                # First scan discovers device, assigns K3, persists usb_sensors.json, spawns child
                sup._scan_and_supervise_once()
                self.assertEqual(len(spawned), 1)
                cmd0, proc0 = spawned[0]
                self.assertIn("--sensor", cmd0)
                self.assertEqual(cmd0[cmd0.index("--sensor") + 1], "3")
                self.assertIn("--local-usb", cmd0)
                self.assertIn("--device-serial", cmd0)
                self.assertEqual(cmd0[cmd0.index("--device-serial") + 1], "000358592312")
                self.assertEqual(cmd0[cmd0.index("--port") + 1], "9123")
                self.assertEqual(m_list.call_count, 1)

                with open(usb_map_path, "r", encoding="utf-8") as f:
                    saved = json.load(f)
                self.assertEqual(saved, {"000358592312": 3})

                # Second scan while child is running MUST NOT call list_devices() (zero USB chatter)
                sup._next_usb_scan = 0.0
                sup._scan_and_supervise_once()
                self.assertEqual(m_list.call_count, 1)
                self.assertEqual(len(spawned), 1)

                # Simulate clean admin restart (rc=0) -> supervisor relaunches K3
                proc0._rc = 0
                sup._scan_and_supervise_once()
                time.sleep(0.25)
                sup._scan_and_supervise_once()
                self.assertEqual(len(spawned), 2)
                self.assertEqual(spawned[1][0][spawned[1][0].index("--sensor") + 1], "3")

                # Stop terminates active child
                sup.stop()
                self.assertTrue(spawned[1][1].terminated)


class TestPreviewServerUsbTransport(unittest.TestCase):
    def test_preview_server_defaults_local_usb_off_and_cli_auto(self):
        srv = preview_server.PreviewServer(rig_calib=None)
        self.assertFalse(srv._local_usb)

        ap = preview_server._build_arg_parser()
        args = ap.parse_args([])
        self.assertEqual(args.local_usb, "auto")
        self.assertFalse(args.no_local_usb)
        self.assertIsNone(args.usb_sensor_id)
        self.assertEqual(args.usb_sync, "auto")
        self.assertEqual(args.usb_sub_delay_us, 0)

        args_off = ap.parse_args(["--no-local-usb", "--usb-sensor-id", "4", "--usb-sync", "sub", "--usb-sub-delay-us", "480"])
        self.assertTrue(args_off.no_local_usb)
        self.assertEqual(args_off.usb_sensor_id, 4)
        self.assertEqual(args_off.usb_sync, "sub")
        self.assertEqual(args_off.usb_sub_delay_us, 480)

    def test_node_transports_tagged_in_relay_state_and_health(self):
        srv = preview_server.PreviewServer(rig_calib=None, wire="cpv4", scene_sync=False)
        c_usb = mock.Mock()
        c_lan = mock.Mock()
        with srv._lock:
            srv._nodes.extend([c_usb, c_lan])
            srv._node_sensors[c_usb] = set()
            srv._node_sensors[c_lan] = set()
            srv._conn_transport[c_usb] = "usb"
            srv._conn_transport[c_lan] = "lan"

        srv._register_node_sensor(c_lan, 0)
        srv._register_node_sensor(c_usb, 3)

        st = srv._relay_state_message()
        self.assertEqual(st["sensors"], [0, 3])
        self.assertEqual(st["node_transports"], {"0": "lan", "3": "usb"})

        hp = srv._health_payload()
        self.assertEqual(hp["node_transports"], {"0": "lan", "3": "usb"})

        # Disconnect USB sensor -> transport entry cleaned up
        srv._unregister_node(c_usb)
        st2 = srv._relay_state_message()
        self.assertEqual(st2["sensors"], [0])
        self.assertEqual(st2["node_transports"], {"0": "lan"})

    def test_loopback_socket_auto_classified_as_usb(self):
        srv = preview_server.PreviewServer(rig_calib=None, wire="cpv4", scene_sync=False)
        s_a, s_b = socket.socketpair()
        try:
            t = threading.Thread(
                target=srv._serve_node, args=(s_a, ("127.0.0.1", 55555)), daemon=True)
            t.start()
            s_b.sendall(frame_proto.encode_status(3, frame_proto.STATUS_SYNC_STANDALONE))
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                st = srv._relay_state_message()
                if 3 in st["sensors"] and st["sync_roles"].get("3") == "standalone":
                    break
                time.sleep(0.02)
            st = srv._relay_state_message()
            self.assertEqual(st["sensors"], [3])
            self.assertEqual(st["node_transports"], {"3": "usb"})
            self.assertEqual(st["sync_roles"], {"3": "standalone"})
        finally:
            s_b.close()
            t.join(timeout=2.0)
        self.assertEqual(srv._relay_state_message()["node_transports"], {})


class TestCrossHostClockAlignment(unittest.TestCase):
    def test_sensor_clock_aligner_cancels_windows_vs_jetson_offset(self):
        aligner = preview_server.SensorClockAligner()
        base_true_ns = 1_798_310_949_000_000_000  # real Unix ns
        # Jetson K0 clock is +260 ms ahead of Windows relay clock;
        # Windows local USB K3 clock equals Windows relay clock (0 ms offset).
        jetson_bias_ns = +260_000_000
        usb_bias_ns = 0
        period_ns = 33_333_333

        aligned_diffs_ms = []
        for i in range(40):
            true_cap = base_true_ns + i * period_ns
            # Add realistic one-sided positive encode/network jitter (0..18 ms)
            j0 = (18 if i in (0, 12, 27) else (i % 4)) * 1_000_000
            j3 = (15 if i in (0, 19) else ((i + 1) % 3)) * 1_000_000
            arr0 = true_cap + 25_000_000 + j0
            arr3 = true_cap + 27_000_000 + j3
            ts0 = true_cap + jetson_bias_ns
            ts3 = true_cap + usb_bias_ns

            a0, spread0 = aligner.align(0, ts0, arrival_ns=arr0)
            a3, spread3 = aligner.align(3, ts3, arrival_ns=arr3)
            if i >= 15:
                aligned_diffs_ms.append(abs(a0 - a3) / 1e6)
                self.assertGreater(spread3, 200_000_000)

        # Despite 260 ms host clock skew + arrival spikes, aligned timestamps
        # agree within < 6 ms (just the 2 ms pipeline latency delta).
        self.assertLess(max(aligned_diffs_ms), 6.0, aligned_diffs_ms)

        # Synthetic non-epoch timestamps pass through untouched
        syn_t, syn_s = aligner.align(0, 10_000_000_000, arrival_ns=base_true_ns)
        self.assertEqual(syn_t, 10_000_000_000)
        self.assertEqual(syn_s, 0)

        # Disconnect drops state cleanly
        aligner.drop_sensor(3)
        self.assertNotIn(3, aligner.offsets_ms())

    def test_capture_clock_no_fid_ratchet_after_multi_frame_gpu_stall(self):
        c0 = kinect_node.CaptureClock()
        c3 = kinect_node.CaptureClock()
        base_wall = 1798310949.0
        period_us = 1e6 / 30.0
        for k in range(50):
            dev = int(round(500_000 + k * period_us))
            w0 = base_wall + (k * period_us) / 1e6 + 0.008
            # Simulate a 10-frame GPU contention burst (+150 ms) on K3
            stall = 0.150 if 15 <= k < 25 else 0.0
            w3 = base_wall + (k * period_us) / 1e6 + 0.008 + stall
            f0, t0 = c0.stamp(w0, dev_ts_usec=dev, sub_delay_us=0, fps=30)
            f3, t3 = c3.stamp(w3, dev_ts_usec=dev, sub_delay_us=0, fps=30)
            if k >= 26:
                self.assertEqual(f3, f0, "fid ratcheted after stall at k=%d" % k)
                self.assertLess(abs(t3 - t0) / 1e6, 2.0)


if __name__ == "__main__":
    unittest.main()
