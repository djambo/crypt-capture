"""
Central live-preview relay server.

Bridges the capture nodes to browser viewers on two TCP ports:

    node(s) --TCP Frame stream--> preview_server --WebSocket CPV1/2/3--> browser
                                                 --HTTP /recordings, /data, /

For each incoming frame it RVL-decodes depth, optionally runs temporal/spatial
denoising, and either ships depth + bitmap + RGB for browser GPU unprojection
(CPV3, CLI default) or unprojects on the relay (CPV1/CPV2). See
docs/preview_protocol.md.

Heavy helpers live in sibling modules and are re-exported here for backwards
compatibility with existing callers and tests:
  - central.geometry: intrinsics, ray tables, unprojection, color-grid helpers
  - central.wire_preview: CPV1/CPV2/CPV3 binary encoders and constants
  - central.transport: ClientSender, SceneBundler, HTTP serving
  - central.calib_session: viewer-driven rough/skeleton/fine/floor sessions

Run:
    python3 -m central.preview_server
    python3 -m central.preview_server --wire cpv1 --stride 2
"""

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import copy
import gc
import json
import math
import os
import select
import socket
import ssl
import struct
import threading
import time

import numpy as np

from central import (
    avatar_3dgs,
    calib_session,
    calibration,
    depth_enhance,
    local_usb as local_usb_mod,
    motion_branch,
    recording,
    skeleton_fusion,
)
from central.calib_session import CALIB_STATUS_EVERY_S
from central.geometry import (
    _JPEG_DEC,
    _coarsen_depth_grid,
    _decode_jpeg_rgb,
    _project_color_uv,
    _remap_uv_to_crop,
    aligned_color_grid,
    compute_ray_table,
    default_intrinsics,
    extract_depth_grid,
    extract_depth_grid_mask,
    gravity_to_view,
    jpeg_color_bbox,
    jpeg_color_grid,
    load_intrinsics,
    unproject,
)
from central.transport import (
    ClientSender,
    HTTP_CORS,
    HTTP_KEEPALIVE_TIMEOUT,
    SceneBundler,
    has_demo_data,
    serve_http_request,
    should_keep_alive,
)
from central.wire_preview import (
    CPV2_QUANT_LEVELS,
    FLAG_GRAVITY,
    FLAG_GRID,
    FLAG_POSITIONS,
    FLAG_RGB,
    FLAG_TEXTURE,
    FLAG_UV,
    PREVIEW_MAGIC,
    PREVIEW_MAGIC_V2,
    PREVIEW_MAGIC_V3,
    PREVIEW_MAGIC_V4,
    _CPV2_QUANT,
    _PREVIEW_HEADER,
    _build_message_v2,
    _quantize_positions,
    _texture_block,
    _uv_block,
    build_message,
    build_message_v3,
    build_message_v4,
)
from node import camera_modes
from protocol import control, discovery, rvl, websocket
from protocol.frame import message_buffered, read_message

# Browser -> node commands the relay forwards to every connected node.
# node_admin carries a `sensor` field and non-matching nodes ignore it.
_FORWARDED_COMMANDS = (
    "capture_bg", "clear_bg", "set_bg_margin",
    "set_denoise", "set_erode", "set_camera", "set_color_controls",
    "set_imu", "set_rotation", "set_texture", "set_ir", "node_admin",
)
# Browser -> relay commands handled here (never forwarded to nodes).
_RELAY_COMMANDS = (
    "calibrate_fine", "calibrate_rough", "calibrate_floor",
    "reload_rig_calib", "clear_rig_calib",
    "record_start", "record_stop", "list_recordings",
    "delete_recording",
    "set_enhance", "spawn_branch", "clear_branches",
    "list_avatars", "fit_avatar", "select_avatar", "delete_avatar",
    "set_client_tier", "sync_restart_rig",
)

RIG_CALIB_POLL_S = 1.0        # how often rig_calib.json mtime is checked
RECORD_STATUS_EVERY_S = 1.0   # live REC stats broadcast cadence

# Recent JPEG textures kept per sensor for frame_id pairing with geometry.
TEXTURE_BUFFER = 16
# Max capture frame_id skew allowed when pairing async CTEX JPEG onto a live
# depth frame (2 frames ~= 66 ms at 30 fps; larger skew causes color trailing
# outside moving 3D geometry so the browser should use frame-locked colorBitmap).
MAX_TEXTURE_SKEW = 2

# How long after a node's own CPOS message the relay keeps its central pose
# fallback suppressed for that sensor (docs/skeleton_pose.md).
NODE_POSE_QUIET_S = 2.0

# Per-sensor throughput window (reset every 30 emitted frames).
_WIN_ZERO = {
    "t": 0.0, "n": 0, "pts": 0, "bytes": 0, "drop": 0,
    "dec": 0.0, "den": 0.0, "col": 0.0, "fin": 0.0,
    "wait": 0.0, "oth": 0.0, "othmax": 0.0,
}

_STATUS_EVENT_NAMES = {
    1: "bg_captured",
    2: "restarting",
    3: "rebooting",
    4: "sync_standalone",
    5: "sync_master",
    6: "sync_sub",
}


def _extract_passthrough_color(frame):
    """Extract `(color_bytes, color_is_jpeg, color_rect, count_hint)` from an
    incoming node CVF1 Frame without decoding JPEG or allocating grids."""
    if not (frame.color_aligned and frame.color):
        return b"", False, (0, 0, 0, 0), 0
    if frame.color_jpeg:
        if len(frame.color) <= 8:
            return b"", False, (0, 0, 0, 0), 0
        x0, y0, bw, bh = struct.unpack_from("<HHHH", frame.color)
        if bw == 0 or bh == 0 or x0 + bw > frame.width or y0 + bh > frame.height:
            return b"", False, (0, 0, 0, 0), 0
        return memoryview(frame.color)[8:], True, (x0, y0, bw, bh), 0
    return frame.color, False, (0, 0, 0, 0), len(frame.color) // 3


class SensorClockAligner(object):
    """Per-sensor wall-clock offset estimator for cross-host capture sync.

    Each node maps its crystal-locked Kinect hardware timestamp onto its own
    OS wall clock (`frame.timestamp_ns`). Across heterogeneous hosts (e.g.
    Linux Jetsons on NTP vs a Windows PC whose OS clock drifted 200-500 ms),
    trusting raw `timestamp_ns` across hosts shifts one camera's frames by
    hundreds of milliseconds in both live `SceneBundler` and saved `CPR2`
    takes.

    Because `arrival_ns - timestamp_ns = encode_and_net_latency - host_clock_bias`
    and transport/CPU queuing jitter is strictly one-sided (>= 0), tracking the
    low-percentile of `arrival_ns - timestamp_ns` per sensor cancels each
    host's OS clock bias completely while preserving the sensor's crystal-locked
    inter-frame cadence (~33.33 ms, zero network jitter).
    """

    MIN_REAL_NS = 1_000_000_000_000_000_000  # ~2001-09-09; ignore synthetic ts
    WINDOW = 60
    WARMUP_FRAMES = 20
    STEP_SNAP_NS = 250_000_000               # 250 ms sustained step -> snap
    STEP_CONFIRM = 5
    SLEW_MAX_NS = 500_000                    # <= 0.5 ms/frame steady-state slew
    MIN_REALTIME_DT_NS = 5_000_000           # freeze offset in fast unit-test loops

    def __init__(self):
        self._lock = threading.Lock()
        self._sensors = {}  # sid -> state dict

    def align(self, sensor_id, timestamp_ns, arrival_ns=None):
        """Return `(aligned_ts_ns, cross_host_skew_ns)` where `aligned_ts_ns`
        is mapped onto the relay's unified wall clock and `cross_host_skew_ns`
        is the current max spread between active sensors' host clock offsets."""
        if timestamp_ns is None:
            return timestamp_ns, 0
        ts = int(timestamp_ns)
        if ts < self.MIN_REAL_NS:
            return ts, 0
        now_ns = time.time_ns() if arrival_ns is None else int(arrival_ns)
        obs_ns = now_ns - ts
        sid = int(sensor_id)
        log_msg = None
        with self._lock:
            st = self._sensors.get(sid)
            if st is None:
                st = {
                    "samples": collections.deque([obs_ns], maxlen=self.WINDOW),
                    "offset_ns": float(obs_ns),
                    "last_arr_ns": now_ns,
                    "n": 1,
                    "step_run": 0,
                    "logged": False,
                }
                self._sensors[sid] = st
            else:
                dt_arr = now_ns - st["last_arr_ns"]
                st["last_arr_ns"] = now_ns
                if dt_arr >= self.MIN_REALTIME_DT_NS:
                    st["n"] += 1
                    if abs(obs_ns - st["offset_ns"]) > self.STEP_SNAP_NS:
                        st["step_run"] += 1
                        if st["step_run"] >= self.STEP_CONFIRM:
                            st["offset_ns"] = float(obs_ns)
                            st["samples"].clear()
                            st["samples"].append(obs_ns)
                            st["step_run"] = 0
                    else:
                        st["step_run"] = 0
                        st["samples"].append(obs_ns)
                        s_sorted = sorted(st["samples"])
                        if st["n"] < self.WARMUP_FRAMES:
                            target = float(s_sorted[0])
                        else:
                            target = float(s_sorted[min(2, len(s_sorted) - 1)])
                        err = target - st["offset_ns"]
                        if st["n"] < self.WARMUP_FRAMES:
                            if err < 0.0:
                                st["offset_ns"] = target
                            else:
                                st["offset_ns"] += min(err, 1_000_000.0)
                        else:
                            if err > self.SLEW_MAX_NS:
                                err = float(self.SLEW_MAX_NS)
                            elif err < -self.SLEW_MAX_NS:
                                err = float(-self.SLEW_MAX_NS)
                            st["offset_ns"] += err
                    if (not st["logged"]) and st["n"] == self.WARMUP_FRAMES:
                        st["logged"] = True
                        if abs(st["offset_ns"]) >= 25_000_000.0:
                            log_msg = (
                                "[preview] sensor %d host clock offset calibrated: "
                                "%+.1f ms vs relay"
                                % (sid, -st["offset_ns"] / 1e6)
                            )
            aligned = int(round(ts + st["offset_ns"]))
            offs = [s["offset_ns"] for s in self._sensors.values()]
            spread = int(round(max(offs) - min(offs))) if len(offs) >= 2 else 0
        if log_msg is not None:
            print(log_msg)
        return aligned, spread

    def drop_sensor(self, sensor_id):
        with self._lock:
            self._sensors.pop(int(sensor_id), None)

    def offsets_ms(self):
        with self._lock:
            return {
                sid: round(-st["offset_ns"] / 1e6, 1)
                for sid, st in sorted(self._sensors.items())
            }


class PreviewServer:
    _HTTP_CORS = HTTP_CORS

    def __init__(self, calib=None, stride=2, max_points=0,
                 rig_calib="rig_calib.json", pose_model=None, pose_trt=False,
                 send_grid=True, recordings_dir="recordings",
                 temporal_denoise=None, spatial_denoise=None, workers=1,
                 wire="cpv1", tls_cert=None, tls_key=None,
                 scene_sync=True, scene_sync_timeout=0.036,
                 web_dir=None, demo_dir=None,
                 enhance=False, enhance_hole_fill_px=2,
                 enhance_smooth_sigma=25.0, depth_enhancer=None,
                 motion_branch_engine=None, avatars_dir="avatars",
                 avatar_fitter=None,
                 local_usb=False, usb_sensor_id=None, usb_sync="auto",
                 usb_sub_delay_us=0, usb_pose_model="models/movenet.onnx"):
        self.calib = calib
        self.stride = stride
        self.max_points = max_points
        self.send_grid = send_grid
        self.web_dir = web_dir or None
        self.demo_dir = demo_dir or None
        self.http_keepalive_timeout = HTTP_KEEPALIVE_TIMEOUT

        # Optional TLS for the browser port (wss:// + https://).
        self._ssl_ctx = None
        if tls_cert and tls_key:
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(certfile=tls_cert, keyfile=tls_key)
            self._ssl_ctx = ctx

        # One shared worker pool for the stateless heavy stage (unproject +
        # build_message) so N sensors do not oversubscribe to N*workers threads.
        self.workers = max(1, int(workers))
        self._pool = (ThreadPoolExecutor(max_workers=self.workers)
                      if self.workers > 1 else None)

        self._temporal_denoise = temporal_denoise
        self._spatial_denoise = spatial_denoise

        # Python API keeps default wire="cpv1" for existing callers/tests;
        # CLI main() defaults --wire to "cpv4".
        wl = str(wire).lower()
        self.wire_format = (wl if wl in ("cpv1", "cpv2", "cpv3", "cpv4")
                            else "cpv1")

        # Central-side pose fallback for sensors that do not emit CPOS.
        self.pose_model = pose_model
        self.pose_trt = pose_trt
        self._central_pose = {}             # sensor_id -> PoseWorker | None
        self._central_stride = {}           # sensor_id -> node stride
        self._node_pose_seen = {}           # sensor_id -> last CPOS wall time

        self._lock = threading.Lock()
        self._clients = []                  # browser WebSocket sockets
        self._client_senders = {}           # conn -> ClientSender
        self._client_tiers = {}             # conn -> "high" | "standalone"
        self._xr_sids = {}                  # conn -> small int id
        self._xr_sid_next = 0
        self._nodes = []                    # connected node TCP sockets
        self._node_sensors = {}             # conn -> set[sensor_id]
        self._conn_transport = {}           # conn -> "usb" | "lan"
        self._node_transport = {}           # sensor_id -> "usb" | "lan"
        self._local_usb = bool(local_usb)
        self._usb_sensor_id = usb_sensor_id
        self._usb_sync = usb_sync or "auto"
        self._usb_sub_delay_us = int(usb_sub_delay_us or 0)
        self._usb_pose_model = usb_pose_model
        self._usb_supervisor = None
        self._latched_settings = {}         # observed forwarded settings only
        self._sender_dropped_seen = 0

        self._intr = {}                     # (w, h) -> fallback intrinsics+dist
        self._sensor_intr = {}              # sensor_id -> (fx, fy, cx, cy, dist)
        self._sensor_dims = {}              # sensor_id -> (w, h) full-res grid
        self._ray = {}                      # sensor_id -> (w, h, ray_x, ray_y)
        self._sensor_gravity = {}           # sensor_id -> (gx, gy, gz) view-frame
        self._sensor_rotation = {}          # sensor_id -> manual CW deg (0/90/180/270)
        self._sensor_extrinsic = {}         # sensor_id -> (R 3x3, t 3) or None
        self._sensor_color_calib = {}       # sensor_id -> CCLR dict
        self._pending_texture = {}          # sensor_id -> deque[(fid, tex)]
        # Durable per-sensor node status (only bg_captured); transient events
        # (connected/disconnected/restarting/rebooting) are never stored here.
        self._node_status = {}
        # Active per-sensor wired-sync role reported by nodes ("master", "sub",
        # "standalone"); cleared on disconnect.
        self._node_sync_role = {}
        self._sync_restart_active = False
        self.frames_relayed = 0

        # Rig extrinsics (docs/rig_calibration.md).
        self.rig_calib_path = rig_calib or None
        self._rotations_path = (
            os.path.join(os.path.dirname(self.rig_calib_path),
                         "sensor_rotations.json")
            if self.rig_calib_path else None)
        self._rig = {}                      # sensor_id -> (R f32 3x3, t f32 3)
        self._rig_meta = None
        self._rig_mtime = None
        self._calib_lock = threading.Lock()
        self._calib_session = None

        # Scene recording (CPR1 + sidecar JSON).
        self.recordings_dir = recordings_dir
        self._recorder = recording.TakeRecorder(recordings_dir)

        # Canonical rigged 3DGS avatar store + background fitter state.
        self.avatars_dir = avatars_dir
        self._avatar_store = avatar_3dgs.AvatarStore(avatars_dir)
        self._avatar_fitter = avatar_fitter
        self._avatar_fit_lock = threading.Lock()
        self._avatar_fit_status = None

        # Cross-sensor skeleton fusion (central/skeleton_fusion.py).
        self._skeleton_fuser = skeleton_fusion.SkeletonFuser()

        # Optional PC-side real-data depth enhancement (OFF by default so CPV4
        # zero-copy pass-through stays untouched unless enabled).
        if depth_enhancer is not None:
            self._depth_enhancer = depth_enhancer
        elif enhance:
            self._depth_enhancer = depth_enhance.DepthEnhancer(
                enabled=True,
                hole_fill_px=enhance_hole_fill_px,
                smooth_sigma=enhance_smooth_sigma,
            )
        else:
            self._depth_enhancer = None
        if self._depth_enhancer is not None and self._depth_enhancer.enabled:
            self._latched_settings["enhance"] = self._depth_enhancer.config_dict()

        # Counterfactual 3D motion branching engine (central/motion_branch.py).
        self._motion_branch = (
            motion_branch_engine if motion_branch_engine is not None
            else motion_branch.MotionBranchEngine()
        )

        # Scene-coherent broadcast (SceneBundler) + cross-host clock alignment.
        self._clock_aligner = SensorClockAligner()
        self._bundler = (SceneBundler(self._flush_bundle,
                                      timeout=scene_sync_timeout)
                         if scene_sync else None)
        if self.rig_calib_path:
            self._load_sensor_rotations()
            self._load_rig_calib(announce=False)

    # --- browser (WebSocket + HTTP) side ---------------------------------

    def _ws_accept_loop(self, host, port):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((host, port))
        srv.listen(128)
        scheme = "wss" if self._ssl_ctx is not None else "ws"
        http_scheme = "https" if self._ssl_ctx is not None else "http"
        extra = " + static %s" % self.web_dir if self.web_dir else ""
        print("[preview] browser WebSocket on %s://%s:%d/ (%s /recordings%s)"
              % (scheme, host, port, http_scheme.upper(), extra))
        while True:
            conn, addr = srv.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            threading.Thread(target=self._serve_client, args=(conn, addr),
                             daemon=True).start()

    def _serve_client(self, conn, addr):
        """One browser connection: a WebSocket upgrade becomes a viewer; a
        plain HTTP request is routed to serve_http_request."""
        if self._ssl_ctx is not None:
            try:
                conn = self._ssl_ctx.wrap_socket(conn, server_side=True)
            except (OSError, ssl.SSLError):
                conn.close()
                return
        try:
            parsed = websocket.read_http_request(conn)
        except OSError:
            parsed = None
        if not parsed:
            conn.close()
            return
        request_line, headers = parsed
        if "websocket" not in headers.get("upgrade", "").lower():
            try:
                while True:
                    keep_alive = should_keep_alive(request_line, headers)
                    ok = self._serve_http(conn, request_line, headers,
                                          keep_alive=keep_alive)
                    if not (ok and keep_alive):
                        break
                    try:
                        conn.settimeout(self.http_keepalive_timeout)
                        parsed = websocket.read_http_request(conn)
                    except OSError:
                        parsed = None
                    if not parsed:
                        break
                    request_line, headers = parsed
                    if "websocket" in headers.get("upgrade", "").lower():
                        break
            finally:
                conn.close()
            return
        if not websocket.server_handshake(conn, parsed):
            conn.close()
            return
        with self._lock:
            self._clients.append(conn)
            self._client_senders[conn] = ClientSender(conn, self._drop)
            nclients = len(self._clients)
        print("[preview] viewer connected %s (%d total)" % (addr[0], nclients))

        if self._rig:
            self._send_text(conn, self._rig_poses_message())
        for sid in sorted(self._sensor_intr):
            msg = self._sensor_calib_message(sid)
            if msg is not None:
                self._send_text(conn, msg)
        for sid, event in sorted(self._node_status.items()):
            self._send_text(conn, {"type": "node_status", "sensor": sid,
                                   "event": event})
        self._send_text(conn, self._relay_state_message())
        self._send_text(conn, self._recordings_message())
        self._send_text(conn, self._avatars_message())
        with self._avatar_fit_lock:
            av_status = (dict(self._avatar_fit_status)
                         if self._avatar_fit_status is not None else None)
        if av_status is not None:
            self._send_text(conn, av_status)
        status = self._recorder.status()
        if status is not None:
            self._send_text(conn, dict(status, type="record_status",
                                       state="recording"))
        self._ws_reader(conn)

    def _health_payload(self):
        with self._lock:
            transports = {str(k): v for k, v in sorted(self._node_transport.items())}
        return {
            "ok": True,
            "wire": self.wire_format,
            "sensors": self._connected_sensors(),
            "node_transports": transports,
            "has_demo": has_demo_data(self.demo_dir),
        }

    def _serve_http(self, conn, request_line, headers=None, keep_alive=False):
        """Serve plain HTTP requests on the WebSocket port."""
        return serve_http_request(
            conn, request_line, headers=headers,
            recordings_dir=self.recordings_dir,
            web_dir=self.web_dir,
            demo_dir=self.demo_dir,
            health_fn=self._health_payload,
            keep_alive=keep_alive,
            avatars_dir=self.avatars_dir,
        )

    def _ws_reader(self, conn):
        """Read browser JSON commands and detect disconnects promptly."""
        try:
            while True:
                msg = websocket.read_frame(conn)
                if msg is None or msg[0] == websocket.OP_CLOSE:
                    break
                opcode, payload = msg
                if opcode == websocket.OP_TEXT and payload:
                    try:
                        cmd = json.loads(payload.decode("utf-8"))
                    except ValueError:
                        continue
                    self._on_browser_command(cmd, conn)
        except OSError:
            pass
        finally:
            self._drop(conn)

    def _connected_sensors(self):
        with self._lock:
            sids = set()
            for conn_sids in self._node_sensors.values():
                sids.update(conn_sids)
            return sorted(sids)

    def _relay_state_message(self):
        with self._lock:
            sids = set()
            for conn_sids in self._node_sensors.values():
                sids.update(conn_sids)
            settings = copy.deepcopy(self._latched_settings)
            sync_roles = {str(k): v for k, v in sorted(self._node_sync_role.items())}
            node_transports = {
                str(k): v for k, v in sorted(self._node_transport.items())
            }
            sync_restart_active = bool(self._sync_restart_active)
        return {
            "type": "relay_state",
            "wire": self.wire_format,
            "sensors": sorted(sids),
            "settings": settings,
            "sync_roles": sync_roles,
            "node_transports": node_transports,
            "sync_restart_active": sync_restart_active,
        }

    def _latch_command(self, cmd):
        """Record observed forwarded settings in self._latched_settings without
        inventing node defaults. Returns (settings_changed, clear_bg_cache)."""
        name = cmd.get("cmd")
        changed = False
        clear_bg = False
        with self._lock:
            s = self._latched_settings
            if name == "set_ir":
                prev = s.get("ir")
                cur = dict(prev) if isinstance(prev, dict) else {}
                cur["enabled"] = bool(cmd.get("enabled", False))
                if "gamma" in cmd and cmd["gamma"] is not None:
                    try:
                        g = float(cmd["gamma"])
                    except (TypeError, ValueError):
                        g = None
                    if g is not None and math.isfinite(g):
                        cur["gamma"] = max(0.1, min(4.0, g))
                if cur != prev:
                    s["ir"] = cur
                    changed = True
            elif name == "set_camera":
                prev = s.get("camera")
                cur = dict(prev) if isinstance(prev, dict) else {}
                dm = cmd.get("depth_mode")
                if dm in camera_modes.DEPTH_MODES:
                    if cur.get("depth_mode") != dm:
                        clear_bg = True
                    cur["depth_mode"] = dm
                cr = cmd.get("color_resolution")
                if cr in camera_modes.COLOR_RESOLUTIONS:
                    if cur.get("color_resolution") != cr:
                        clear_bg = True
                    cur["color_resolution"] = cr
                al = cmd.get("align")
                if al in camera_modes.ALIGN_MODES:
                    if cur.get("align") != al:
                        clear_bg = True
                    cur["align"] = al
                if "fps" in cmd and cmd["fps"] is not None:
                    try:
                        fps = int(cmd["fps"])
                    except (TypeError, ValueError):
                        fps = None
                    if fps in camera_modes.FPS_CHOICES:
                        cur["fps"] = fps
                if cur and cur != prev:
                    s["camera"] = cur
                    changed = True
            elif name == "set_bg_margin":
                if "mm" in cmd and cmd["mm"] is not None:
                    try:
                        mm = int(cmd["mm"])
                    except (TypeError, ValueError):
                        mm = None
                    if mm is not None and s.get("bg_margin_mm") != mm:
                        s["bg_margin_mm"] = mm
                        changed = True
            elif name == "set_denoise":
                if "min_neighbors" in cmd and cmd["min_neighbors"] is not None:
                    try:
                        val = int(cmd["min_neighbors"])
                    except (TypeError, ValueError):
                        val = None
                    if val is not None and s.get("denoise") != val:
                        s["denoise"] = val
                        changed = True
            elif name == "set_erode":
                if "px" in cmd and cmd["px"] is not None:
                    try:
                        px = max(0, int(cmd["px"]))
                    except (TypeError, ValueError):
                        px = None
                    if px is not None and s.get("erode_px") != px:
                        s["erode_px"] = px
                        changed = True
            elif name == "set_color_controls":
                if cmd.get("sensor") is None:
                    prev = s.get("color_controls")
                    cur = dict(prev) if isinstance(prev, dict) else {}
                    if "powerline" in cmd and cmd["powerline"] is not None:
                        try:
                            pl = int(cmd["powerline"])
                            if pl in (50, 60):
                                cur["powerline"] = pl
                        except (TypeError, ValueError):
                            pass
                    if "auto_exposure" in cmd and cmd["auto_exposure"] is not None:
                        cur["auto_exposure"] = bool(cmd["auto_exposure"])
                    if "exposure_us" in cmd and cmd["exposure_us"] is not None:
                        try:
                            cur["exposure_us"] = max(
                                500, min(200000, int(cmd["exposure_us"])))
                            if "auto_exposure" not in cmd:
                                cur["auto_exposure"] = False
                        except (TypeError, ValueError):
                            pass
                    if "gain" in cmd and cmd["gain"] is not None:
                        try:
                            cur["gain"] = max(0, min(255, int(cmd["gain"])))
                        except (TypeError, ValueError):
                            pass
                    if "brightness" in cmd and cmd["brightness"] is not None:
                        try:
                            cur["brightness"] = max(
                                0, min(255, int(cmd["brightness"])))
                        except (TypeError, ValueError):
                            pass
                    if ("backlight_compensation" in cmd
                            and cmd["backlight_compensation"] is not None):
                        cur["backlight_compensation"] = bool(
                            cmd["backlight_compensation"])
                    if cur and cur != prev:
                        s["color_controls"] = cur
                        changed = True
            elif name == "set_texture":
                prev = s.get("texture")
                cur = dict(prev) if isinstance(prev, dict) else {}
                cur["enabled"] = bool(cmd.get("enabled", False))
                if "quality" in cmd and cmd["quality"] is not None:
                    try:
                        cur["quality"] = max(1, min(100, int(cmd["quality"])))
                    except (TypeError, ValueError):
                        pass
                if cur != prev:
                    s["texture"] = cur
                    changed = True
        return changed, clear_bg

    def _on_browser_command(self, cmd, conn=None):
        if not isinstance(cmd, dict):
            return
        name = cmd.get("cmd")
        if name == "xr_pose":
            self._relay_xr_pose(cmd, conn)
            return
        if name in _RELAY_COMMANDS:
            if name == "reload_rig_calib":
                self._load_rig_calib(force=True)
            elif name == "clear_rig_calib":
                self._clear_rig_calib()
            elif name == "record_start":
                self._start_recording(cmd)
            elif name == "record_stop":
                self._stop_recording()
            elif name == "list_recordings":
                self._send_text(conn, self._recordings_message())
            elif name == "delete_recording":
                self._delete_recording(cmd)
            elif name == "set_enhance":
                self._on_set_enhance(cmd)
            elif name == "spawn_branch":
                self._on_spawn_branch(cmd)
            elif name == "clear_branches":
                self._on_clear_branches()
            elif name == "list_avatars":
                self._send_text(conn, self._avatars_message())
            elif name == "fit_avatar":
                self._on_fit_avatar(cmd, conn)
            elif name == "select_avatar":
                self._on_select_avatar(cmd, conn)
            elif name == "delete_avatar":
                self._on_delete_avatar(cmd)
            elif name == "set_client_tier":
                self._on_set_client_tier(cmd, conn)
            elif name == "sync_restart_rig":
                self._on_sync_restart_rig(cmd, conn)
            else:
                self._start_calibration(cmd)
            return
        if name == "set_rotation":
            self._on_set_rotation(cmd, conn)
            return
        if name in _FORWARDED_COMMANDS:
            changed, clear_bg = self._latch_command(cmd)
            # Clear cached bg_captured BEFORE forwarding so an immediate node
            # CSTA reload ack (when a persisted plate still matches shape) is
            # not wiped out by a race.
            if name == "clear_bg" or clear_bg:
                self._node_status.clear()
            n = self.send_to_nodes(cmd)
            print("[preview] forwarded %s to %d node(s)" % (cmd, n))
            if changed:
                self._broadcast_text(self._relay_state_message())
            return
        print("[preview] unknown browser command %r (viewer newer than "
              "relay?)" % (name,))
        if conn is not None:
            self._send_text(conn, {"type": "cmd_error", "cmd": name,
                                   "error": "unknown command"})

    def _enhance_active(self):
        enh = self._depth_enhancer
        return enh is not None and bool(enh.enabled)

    def _on_set_enhance(self, cmd):
        """Handle browser `set_enhance` command and latch in relay_state."""
        enabled = bool(cmd.get("enabled", False))
        hole_fill_px = cmd.get("hole_fill_px")
        smooth_sigma = cmd.get("smooth_sigma")
        try:
            hf = int(hole_fill_px) if hole_fill_px is not None else None
        except (TypeError, ValueError):
            hf = None
        try:
            ss = float(smooth_sigma) if smooth_sigma is not None else None
            if ss is not None and not math.isfinite(ss):
                ss = None
        except (TypeError, ValueError):
            ss = None
        with self._lock:
            if self._depth_enhancer is None:
                self._depth_enhancer = depth_enhance.DepthEnhancer(
                    enabled=enabled,
                    hole_fill_px=2 if hf is None else hf,
                    smooth_sigma=25.0 if ss is None else ss,
                )
            else:
                self._depth_enhancer.configure(
                    enabled=enabled,
                    hole_fill_px=hf,
                    smooth_sigma=ss,
                )
            cfg = self._depth_enhancer.config_dict()
            prev = self._latched_settings.get("enhance")
            changed = cfg != prev
            if changed:
                self._latched_settings["enhance"] = cfg
        if changed:
            print("[preview] depth enhance: %s" % (cfg,))
            self._broadcast_text(self._relay_state_message())

    def _on_spawn_branch(self, cmd):
        """Handle browser `spawn_branch` command and broadcast `motion_branch`."""
        try:
            count = int(cmd.get("count", 2))
        except (TypeError, ValueError):
            count = 2
        style = str(cmd.get("style", "diverge") or "diverge")
        try:
            horizon_s = float(cmd.get("horizon_s", 4.0))
            if not math.isfinite(horizon_s):
                horizon_s = 4.0
        except (TypeError, ValueError):
            horizon_s = 4.0
        msg = self._motion_branch.spawn_branch(
            count=count, style=style, horizon_s=horizon_s)
        self._broadcast_text(msg)

    def _on_clear_branches(self):
        self._motion_branch.clear_branches()
        self._broadcast_text({
            "type": "motion_branch",
            "action": "clear",
            "branches": [],
        })

    # --- 3DGS human avatars ----------------------------------------------

    def _avatars_message(self):
        return {"type": "avatars",
                "items": self._avatar_store.list_avatars()}

    def _on_set_client_tier(self, cmd, conn=None):
        tier = str(cmd.get("tier") or "").strip().lower()
        if tier not in avatar_3dgs.VALID_TIERS:
            if conn is not None:
                self._send_text(conn, {
                    "type": "cmd_error", "cmd": "set_client_tier",
                    "error": "invalid tier (expected standalone or high)",
                })
            return
        if conn is not None:
            with self._lock:
                self._client_tiers[conn] = tier

    def _on_select_avatar(self, cmd, conn=None):
        raw_id = cmd.get("id")
        if raw_id is None or raw_id == "":
            new_id = None
        else:
            aid = avatar_3dgs.safe_avatar_id(raw_id)
            if aid is None or self._avatar_store.read_meta(aid) is None:
                if conn is not None:
                    self._send_text(conn, {
                        "type": "cmd_error", "cmd": "select_avatar",
                        "error": "no such avatar",
                    })
                return
            new_id = aid
        with self._lock:
            had = "avatar_id" in self._latched_settings
            prev = self._latched_settings.get("avatar_id")
            changed = (prev != new_id) or (not had and new_id is not None)
            if changed:
                self._latched_settings["avatar_id"] = new_id
        if changed:
            self._broadcast_text(self._relay_state_message())

    def _on_delete_avatar(self, cmd):
        aid = avatar_3dgs.safe_avatar_id(cmd.get("id"))
        removed = self._avatar_store.delete(aid) if aid is not None else False
        cleared_sel = False
        if removed:
            print("[preview] avatar deleted: %s" % aid)
            with self._lock:
                if self._latched_settings.get("avatar_id") == aid:
                    self._latched_settings["avatar_id"] = None
                    cleared_sel = True
        if cleared_sel:
            self._broadcast_text(self._relay_state_message())
        self._broadcast_text(self._avatars_message())

    def _on_fit_avatar(self, cmd, conn=None):
        take_id = cmd.get("take_id")
        cpr_path = recording.take_path(self.recordings_dir, take_id)
        if not cpr_path or not os.path.isfile(cpr_path):
            err = {
                "type": "avatar_status", "state": "error", "progress": 0.0,
                "message": "recording not found: %s" % (take_id,),
                "take_id": take_id,
            }
            if conn is not None:
                self._send_text(conn, err)
            else:
                self._broadcast_text(err)
            return

        backend = str(cmd.get("backend") or "auto").strip().lower()
        if backend not in avatar_3dgs.VALID_BACKENDS:
            err = {
                "type": "avatar_status", "state": "error", "progress": 0.0,
                "message": "invalid backend: %s" % (backend,),
                "take_id": take_id,
            }
            if conn is not None:
                self._send_text(conn, err)
            else:
                self._broadcast_text(err)
            return

        raw_mf = cmd.get("max_frames", 72)
        try:
            max_frames = max(1, min(300, int(raw_mf))) if raw_mf is not None else 72
        except (TypeError, ValueError):
            max_frames = 72
        name = cmd.get("name")
        if name is not None:
            name = str(name).strip() or None

        with self._avatar_fit_lock:
            if self._avatar_fit_status is not None:
                err = {
                    "type": "avatar_status", "state": "error", "progress": 0.0,
                    "message": "another avatar fit is already in progress",
                    "take_id": take_id,
                }
                if conn is not None:
                    self._send_text(conn, err)
                return
            init_status = {
                "type": "avatar_status", "state": "fitting", "progress": 0.0,
                "message": "Starting 3DGS avatar fit for %s" % take_id,
                "take_id": take_id,
            }
            self._avatar_fit_status = init_status
        self._broadcast_text(dict(init_status))

        threading.Thread(
            target=self._fit_avatar_worker,
            args=(take_id, cpr_path, name, backend, max_frames),
            daemon=True,
        ).start()

    def _fit_avatar_worker(self, take_id, cpr_path, name, backend, max_frames):
        def _progress(prog, msg):
            st = {
                "type": "avatar_status",
                "state": "fitting",
                "progress": round(float(max(0.0, min(0.99, prog))), 3),
                "message": str(msg),
                "take_id": take_id,
            }
            with self._avatar_fit_lock:
                self._avatar_fit_status = st
            self._broadcast_text(dict(st))

        try:
            fitter = (self._avatar_fitter
                      if self._avatar_fitter is not None
                      else avatar_3dgs.CanonicalAvatar3DGSFitter(backend=backend))
            res = fitter.fit_from_recording(
                cpr_path,
                max_frames=max_frames,
                name=name,
                backend=backend,
                progress_cb=_progress,
                store=self._avatar_store,
                overwrite=False,
            )
            if not res.get("ok"):
                reason = ((res.get("metadata") or {}).get("reason")
                          or "avatar fitting failed")
                with self._avatar_fit_lock:
                    self._avatar_fit_status = None
                self._broadcast_text({
                    "type": "avatar_status", "state": "error", "progress": 0.0,
                    "message": str(reason), "take_id": take_id,
                })
                return
            stored = res.get("stored_meta") or self._avatar_store.read_meta(res["id"])
            print("[preview] avatar fitted: %s (%d high splats, %.2f s, %s)"
                  % (res["id"], res.get("num_gaussians", 0),
                     res.get("fit_s", 0.0), res.get("backend", "canonical-pca")))
            with self._avatar_fit_lock:
                self._avatar_fit_status = None
            self._broadcast_text({
                "type": "avatar_status", "state": "done", "progress": 1.0,
                "message": "Fitted %s (%d splats)"
                           % (res.get("name", res["id"]),
                              res.get("num_gaussians", 0)),
                "take_id": take_id,
                "avatar": stored,
            })
            self._broadcast_text(self._avatars_message())
        except Exception as exc:
            print("[preview] avatar fit failed for %s: %s" % (take_id, exc))
            with self._avatar_fit_lock:
                self._avatar_fit_status = None
            self._broadcast_text({
                "type": "avatar_status", "state": "error", "progress": 0.0,
                "message": str(exc), "take_id": take_id,
            })

    def _relay_xr_pose(self, cmd, conn):
        """Fan a presenting viewer's headset/controller pose out to every other
        viewer with a stable per-connection `sid`."""
        msg = dict(cmd)
        msg.pop("cmd", None)
        msg["type"] = "xr_pose"
        with self._lock:
            if conn is not None and conn not in self._xr_sids:
                self._xr_sids[conn] = self._xr_sid_next
                self._xr_sid_next += 1
            msg["sid"] = self._xr_sids.get(conn, -1)
            senders = [s for c, s in self._client_senders.items()
                       if c is not conn]
        frame = websocket.encode_frame(json.dumps(msg).encode("utf-8"),
                                       opcode=websocket.OP_TEXT)
        for sender in senders:
            sender.put_text(frame)

    def send_to_nodes(self, cmd):
        """Send a control command to every connected node. Returns count sent."""
        data = control.encode(cmd)
        with self._lock:
            nodes = list(self._nodes)
        sent = 0
        for conn in nodes:
            try:
                conn.sendall(data)
                sent += 1
            except OSError:
                pass
        return sent

    def _drop(self, conn):
        with self._lock:
            if conn in self._clients:
                self._clients.remove(conn)
            self._xr_sids.pop(conn, None)
            self._client_tiers.pop(conn, None)
            sender = self._client_senders.pop(conn, None)
        if sender is not None:
            sender.close()
        try:
            conn.close()
        except OSError:
            pass

    def _senders(self):
        with self._lock:
            return list(self._client_senders.values())

    def _broadcast(self, sensor_id, payload):
        """Hand a binary cloud frame to every viewer's sender (non-blocking)."""
        frame = websocket.encode_frame(payload, opcode=websocket.OP_BINARY)
        for sender in self._senders():
            sender.put_frame(sensor_id, frame)

    def _flush_bundle(self, items):
        """SceneBundler flush: deliver all sensors' frames as one batch."""
        frames = [(sid, websocket.encode_frame(p, opcode=websocket.OP_BINARY))
                  for sid, p in items]
        for sender in self._senders():
            sender.put_frames(frames)

    def _send_text(self, conn, obj):
        with self._lock:
            sender = self._client_senders.get(conn)
        if sender is not None:
            sender.put_text(websocket.encode_frame(
                json.dumps(obj).encode("utf-8"), opcode=websocket.OP_TEXT))

    def _broadcast_text(self, obj):
        frame = websocket.encode_frame(json.dumps(obj).encode("utf-8"),
                                       opcode=websocket.OP_TEXT)
        for sender in self._senders():
            sender.put_text(frame)

    # --- per-sensor 90-deg orientation & rig extrinsics ------------------

    def _load_sensor_rotations(self):
        path = self._rotations_path
        if not path or not os.path.isfile(path):
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError) as exc:
            print("[preview] sensor rotations %s unreadable (%s); ignoring"
                  % (path, exc))
            return
        if not isinstance(data, dict):
            return
        loaded = {}
        for k, v in data.items():
            try:
                sid = int(k)
            except (TypeError, ValueError):
                continue
            mode = camera_modes.parse_rotation_mode(v)
            if isinstance(mode, int):
                loaded[sid] = mode
        with self._lock:
            self._sensor_rotation = loaded
            if loaded:
                self._latched_settings["rotations"] = {
                    str(k): v for k, v in sorted(loaded.items())}
            else:
                self._latched_settings.pop("rotations", None)
        if loaded:
            print("[preview] loaded manual sensor rotations from %s: %s"
                  % (path, loaded))

    def _save_sensor_rotations(self):
        path = self._rotations_path
        if not path:
            return
        with self._lock:
            snap = {str(k): int(v)
                    for k, v in sorted(self._sensor_rotation.items())}
        if not snap:
            try:
                os.remove(path)
            except OSError:
                pass
            return
        tmp = "%s.tmp.%d" % (path, os.getpid())
        try:
            parent = os.path.dirname(path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(snap, f, indent=2)
                f.write("\n")
            os.replace(tmp, path)
        except OSError as exc:
            print("[preview] failed to save sensor rotations %s: %s"
                  % (path, exc))
            try:
                os.remove(tmp)
            except OSError:
                pass

    def _effective_rotation(self, sid):
        """Effective CW image rotation (0/90/180/270): manual override wins,
        else nearest 90 deg from the sensor's IMU gravity, else 0."""
        manual = self._sensor_rotation.get(sid)
        if manual is not None:
            return manual
        auto = camera_modes.rotation_from_gravity_view(
            self._sensor_gravity.get(sid))
        return 0 if auto is None else auto

    def _display_rig(self, sid):
        """Transform applied to outgoing preview clouds/skeletons/markers: the
        calibrated rig pose when present, else a pure 90-deg roll about Z so
        uncalibrated vertical cameras render upright without counting as
        calibrated."""
        rig = self._rig.get(sid)
        if rig is not None:
            return rig
        rot = self._effective_rotation(sid)
        if not rot:
            return None
        R = np.asarray(camera_modes.roll_matrix_view(rot), dtype=np.float32)
        return (R, np.zeros(3, dtype=np.float32))

    def _on_set_rotation(self, cmd, conn=None):
        raw_sid = cmd.get("sensor")
        try:
            if raw_sid is None or isinstance(raw_sid, bool):
                raise ValueError("missing sensor")
            sid = int(raw_sid)
        except (TypeError, ValueError):
            if conn is not None:
                self._send_text(conn, {
                    "type": "cmd_error", "cmd": "set_rotation",
                    "error": "missing or invalid sensor id"})
            return
        mode = camera_modes.parse_rotation_mode(cmd.get("rotation"))
        if mode is None:
            if conn is not None:
                self._send_text(conn, {
                    "type": "cmd_error", "cmd": "set_rotation",
                    "error": "rotation must be auto, 0, 90, 180, or 270"})
            return
        prev_eff = self._effective_rotation(sid)
        with self._lock:
            prev_mode = self._sensor_rotation.get(sid, "auto")
            if mode == "auto":
                self._sensor_rotation.pop(sid, None)
            else:
                self._sensor_rotation[sid] = mode
            if self._sensor_rotation:
                self._latched_settings["rotations"] = {
                    str(k): v for k, v in sorted(self._sensor_rotation.items())}
            else:
                self._latched_settings.pop("rotations", None)
        changed = (mode != prev_mode)
        if changed:
            self._save_sensor_rotations()
        new_eff = self._effective_rotation(sid)
        worker = self._central_pose.get(sid)
        if worker is not None:
            worker.set_rotation(new_eff)
        fwd = {"cmd": "set_rotation", "sensor": sid, "rotation": mode}
        n = self.send_to_nodes(fwd)
        print("[preview] sensor %d rotation -> %s (effective %d deg CW, "
              "forwarded to %d node(s))" % (sid, mode, new_eff, n))
        if changed or new_eff != prev_eff:
            self._broadcast_sensor_calib(sid)
        if changed:
            self._broadcast_text(self._relay_state_message())

    def _announce_rig_change(self):
        self._broadcast_text(self._rig_poses_message())
        self._broadcast_all_sensor_calibs(update_recording=False)

    def _load_rig_calib(self, announce=True, force=False):
        """(Re)load rig_calib.json if it appeared/changed; clear if removed."""
        path = self.rig_calib_path
        if not path:
            return
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            if self._rig:
                self._rig, self._rig_meta, self._rig_mtime = {}, None, None
                print("[preview] rig calib %s removed; raw sensor frames"
                      % path)
                if announce:
                    self._announce_rig_change()
            return
        if not force and mtime == self._rig_mtime:
            return
        try:
            transforms, meta = calibration.load_rig_calib(path)
        except (ValueError, KeyError, TypeError, OSError) as e:
            print("[preview] rig calib %s unreadable (%s); keeping previous"
                  % (path, e))
            self._rig_mtime = mtime
            return
        self._rig, self._rig_meta, self._rig_mtime = transforms, meta, mtime
        print("[preview] rig calib %s: tier=%s ref=%s, %d sensor(s)" % (
            path, meta.get("tier"), meta.get("ref"), len(transforms)))
        for sid in sorted(transforms):
            m = meta["sensors"].get(sid, {})
            print("[preview]   sensor %d: rms %.1f mm over %d pairs"
                  % (sid, m.get("rms", 0.0) * 1000, m.get("pairs", 0)))
        if announce:
            self._announce_rig_change()

    def _rig_watch_loop(self):
        while True:
            time.sleep(RIG_CALIB_POLL_S)
            self._load_rig_calib()

    def _rig_poses_message(self):
        """Per-sensor [R|t] camera poses (empty sensors {} resets to origin)."""
        meta = self._rig_meta or {"sensors": {}}
        sensors = {}
        for sid, (R, t) in list(self._rig.items()):
            m = meta["sensors"].get(sid, {})
            sensors[str(sid)] = {
                "R": np.asarray(R, dtype=float).tolist(),
                "t": np.asarray(t, dtype=float).tolist(),
                "rms": m.get("rms"), "pairs": m.get("pairs"),
            }
        return {"type": "rig_poses", "tier": meta.get("tier"),
                "ref": meta.get("ref"), "sensors": sensors}

    def _sensor_calib_message(self, sid):
        """Build the `sensor_calib` JSON payload for CPV3 GPU unprojection, or
        None if depth intrinsics have not arrived for `sid` yet."""
        intr = self._sensor_intr.get(sid)
        if intr is None:
            return None
        fx, fy, cx, cy, dist = intr
        w, h = self._sensor_dims.get(sid, (0, 0))
        ext = self._sensor_extrinsic.get(sid)
        rig = self._rig.get(sid)
        col = self._sensor_color_calib.get(sid)
        return {
            "type": "sensor_calib", "sensor": sid,
            "rotation": self._effective_rotation(sid),
            "rotation_mode": self._sensor_rotation.get(sid, "auto"),
            "depth": {"fx": fx, "fy": fy, "cx": cx, "cy": cy,
                      "dist": [float(c) for c in dist], "w": w, "h": h},
            "extrinsic": (
                {"R": np.asarray(ext[0], dtype=float).reshape(9).tolist(),
                 "t": np.asarray(ext[1], dtype=float).reshape(3).tolist()}
                if ext is not None else None),
            "rig": (
                {"R": np.asarray(rig[0], dtype=float).reshape(9).tolist(),
                 "t": np.asarray(rig[1], dtype=float).reshape(3).tolist()}
                if rig is not None else None),
            "color": (
                {"fx": col["fx"], "fy": col["fy"], "cx": col["cx"],
                 "cy": col["cy"], "dist": [float(c) for c in col["dist"]],
                 "w": col["width"], "h": col["height"],
                 "R": [float(v) for v in col["R"]],
                 "t": [float(v) for v in col["t"]]}
                if col is not None else None),
        }

    def _snapshot_calibrations(self):
        out = {}
        for sid in sorted(self._sensor_intr):
            msg = self._sensor_calib_message(sid)
            if msg is not None:
                out[str(sid)] = msg
        return out

    def _broadcast_sensor_calib(self, sid, update_recording=True):
        msg = self._sensor_calib_message(sid)
        if msg is not None:
            if update_recording:
                self._recorder.update_calibration(sid, msg)
            self._broadcast_text(msg)

    def _broadcast_all_sensor_calibs(self, update_recording=False):
        for sid in sorted(self._sensor_intr):
            self._broadcast_sensor_calib(sid, update_recording=update_recording)

    def _clear_rig_calib(self):
        """Cancel any running calibration session, delete rig_calib.json, and
        return to raw per-camera frames."""
        session = calib_session.cancel_calibration(self)
        path = self.rig_calib_path or "rig_calib.json"
        try:
            os.remove(path)
        except OSError:
            pass
        self._rig, self._rig_meta, self._rig_mtime = {}, None, None
        print("[preview] rig calib cleared; raw sensor frames")
        self._announce_rig_change()
        if session is not None:
            print("[preview] %s calibration cancelled" % session["tier"])
            self._broadcast_text({"type": "calib_status",
                                  "state": "cancelled",
                                  "tier": session["tier"]})

    # --- viewer-driven calibration sessions (central/calib_session.py) ---

    def _start_calibration(self, cmd):
        calib_session.start_calibration(self, cmd)

    def _calibration_loop(self, session):
        calib_session.calibration_loop(self, session)

    def _feed_calibration(self, sensor_id, xyz):
        calib_session.feed_calibration(self, sensor_id, xyz)

    def _finish_calibration(self, session):
        calib_session.finish_calibration(self, session)

    # --- scene recording -------------------------------------------------

    def _recordings_message(self):
        return {"type": "recordings",
                "items": recording.list_recordings(self.recordings_dir)}

    def _start_recording(self, cmd):
        already = self._recorder.recording
        calibs = self._snapshot_calibrations()
        rig_snap = self._rig_poses_message() if self._rig else None
        meta = self._recorder.start(name=cmd.get("name"),
                                    calibrations=calibs,
                                    rig_poses=rig_snap)
        if already:
            self._broadcast_record_status()
            return
        print("[preview] recording started: %s" % meta["id"])
        self._broadcast_record_status()
        threading.Thread(target=self._record_status_loop, daemon=True).start()

    def _record_status_loop(self):
        while self._recorder.recording:
            time.sleep(RECORD_STATUS_EVERY_S)
            self._broadcast_record_status()

    def _broadcast_record_status(self):
        status = self._recorder.status()
        if status is not None:
            self._broadcast_text(dict(status, type="record_status",
                                      state="recording"))

    def _stop_recording(self):
        meta = self._recorder.stop()
        if meta is None:
            self._broadcast_text({"type": "record_status", "state": "idle"})
            return
        print("[preview] recording saved: %s (%d frames, %.1f s, %.1f MB%s)"
              % (meta["id"], meta["frames"], meta.get("duration", 0.0),
                 meta["bytes"] / 1e6,
                 ", %d DROPPED: disk too slow" % meta["dropped"]
                 if meta.get("dropped") else ""))
        self._broadcast_text({"type": "record_status", "state": "saved",
                              "recording": meta})
        self._broadcast_text(self._recordings_message())

    def _delete_recording(self, cmd):
        if recording.delete_recording(self.recordings_dir, cmd.get("id")):
            print("[preview] recording deleted: %s" % cmd.get("id"))
        self._broadcast_text(self._recordings_message())

    # --- node (TCP Frame) side -------------------------------------------

    def _register_node_sensor(self, conn, sid):
        """Associate `sid` with `conn` and emit transient `connected` status
        plus updated `relay_state` when `sid` newly joins the active set."""
        if sid is None:
            return
        sid = int(sid)
        with self._lock:
            conn_sids = self._node_sensors.get(conn)
            if conn_sids is None or sid in conn_sids:
                return
            was_present = any(sid in s for s in self._node_sensors.values())
            conn_sids.add(sid)
            self._node_transport[sid] = self._conn_transport.get(conn, "lan")
            newly_connected = not was_present
        if newly_connected:
            self._broadcast_text({"type": "node_status", "sensor": sid,
                                  "event": "connected"})
            self._broadcast_text(self._relay_state_message())

    def _unregister_node(self, conn):
        """Remove `conn` and emit transient `disconnected` status + updated
        `relay_state` for any sensor no longer served by another connection."""
        disconnected = []
        with self._lock:
            if conn in self._nodes:
                self._nodes.remove(conn)
            gone = self._node_sensors.pop(conn, set())
            self._conn_transport.pop(conn, None)
            if gone:
                still = set()
                for s in self._node_sensors.values():
                    still.update(s)
                disconnected = sorted(gone - still)
                for sid in disconnected:
                    self._node_sync_role.pop(sid, None)
                    self._node_transport.pop(sid, None)
        for sid in disconnected:
            self._clock_aligner.drop_sensor(sid)
            self._skeleton_fuser.drop_sensor(sid)
            self._broadcast_text({"type": "node_status", "sensor": sid,
                                  "event": "disconnected"})
        if disconnected:
            self._broadcast_text(self._relay_state_message())

    def _intrinsics(self, sensor_id, w, h):
        """Per-sensor (fx, fy, cx, cy, dist): node CCAL wins, else --calib,
        else a FOV estimate."""
        if sensor_id in self._sensor_intr:
            return self._sensor_intr[sensor_id]
        key = (w, h)
        if key not in self._intr:
            self._intr[key] = load_intrinsics(self.calib, w, h)
        return self._intr[key]

    def _ray_table(self, sensor_id, full_w, full_h):
        """Distortion-aware ray table for this sensor's full-res grid (cached)."""
        cached = self._ray.get(sensor_id)
        if cached and cached[0] == full_w and cached[1] == full_h:
            return cached[2], cached[3]
        fx, fy, cx, cy, dist = self._intrinsics(sensor_id, full_w, full_h)
        rx, ry = compute_ray_table(full_w, full_h, fx, fy, cx, cy, dist)
        self._ray[sensor_id] = (full_w, full_h, rx, ry)
        return rx, ry

    def _finish_frame(self, frame, depth, ns, ray_x, ray_y, cgrid,
                      extrinsic, rig, gravity, texture=None, ccalib=None,
                      color_bbox=None, raw_rgb=None):
        """Stateless per-frame stage: extract/unproject -> optional rig ->
        CPV1/CPV2/CPV3/CPV4 bytes. Returns (out_bytes, npoints, xyz_raw_or_None)."""
        # CPV4 on-demand re-pack path (used when server-side denoise, stride,
        # max_points, or central pose_model decoded the frame; the fast zero-
        # copy pass-through bypasses _finish_frame in _serve_node). Even while
        # a calibration session is active we keep CPV4 on the wire and only do
        # a lightweight raw XYZ-only unproject (no RGB, no UV, no 2.5 MB CPV2
        # serialization) for _feed_calibration.
        if self.wire_format == "cpv4":
            ir_cfg = self._latched_settings.get("ir")
            ir_gray = bool(ir_cfg.get("enabled")) if isinstance(ir_cfg, dict) else False
            xyz_calib = None
            if self._calib_session is not None:
                cal_stride = 2 if (frame.width * frame.height) > 100_000 else 1
                xyz_calib, _, _ = unproject(
                    depth, frame.width, frame.height, ray_x, ray_y,
                    cal_stride, ns, None, extrinsic, max_points=0)
            if self.stride == 1 and self.max_points == 0:
                d_arr = np.frombuffer(depth, dtype=np.uint16).reshape(
                    frame.height, frame.width)
                n_valid = int(np.count_nonzero(d_arr))
                d_rvl = rvl.compress(d_arr)
                if cgrid is not None and not frame.color_jpeg:
                    cbytes = np.ascontiguousarray(
                        cgrid[d_arr != 0], dtype=np.uint8).tobytes()
                    cjpeg = False
                    crect = (0, 0, 0, 0)
                else:
                    cbytes, cjpeg, crect, _ = _extract_passthrough_color(frame)
                out = build_message_v4(
                    frame.sensor_id, frame.frame_id, d_rvl,
                    frame.width, frame.height,
                    step_u=ns, step_v=ns, count=n_valid, depth_rvl=True,
                    color_bytes=cbytes, color_jpeg=cjpeg, color_rect=crect,
                    ir_gray=ir_gray, gravity=gravity,
                    texture=texture, color_calib=ccalib)
                return out, n_valid, xyz_calib
            sub, m, su, sv = _coarsen_depth_grid(
                depth, frame.width, frame.height, self.stride, self.max_points)
            gh, gw = sub.shape
            n_valid = int(np.count_nonzero(m))
            d_rvl = rvl.compress(np.ascontiguousarray(sub, dtype=np.uint16))
            cbytes = (np.ascontiguousarray(cgrid[::sv, ::su][m], dtype=np.uint8).tobytes()
                      if cgrid is not None else b"")
            out = build_message_v4(
                frame.sensor_id, frame.frame_id, d_rvl, gw, gh,
                step_u=su * ns, step_v=sv * ns, count=n_valid, depth_rvl=True,
                color_bytes=cbytes, color_jpeg=False, ir_gray=ir_gray,
                gravity=gravity, texture=texture, color_calib=ccalib)
            return out, n_valid, xyz_calib

        # CPV3 ships raw depth + bitmap + optional rgb + pre-rig view-frame
        # gravity; the browser unprojects and applies extrinsic + rig on GPU.
        # While a calibration session is active, fall through to CPV2 so one
        # relay-side unproject feeds both the wire and the tracker.
        if self.wire_format == "cpv3" and self._calib_session is None:
            dvals, gw, gh, mask, su, sv, rgb = extract_depth_grid_mask(
                depth, frame.width, frame.height, self.stride, ns,
                max_points=self.max_points, color_grid=cgrid,
                color_bbox=color_bbox, raw_rgb=raw_rgb)
            out = build_message_v3(
                frame.sensor_id, frame.frame_id, dvals, gw, gh,
                None, su, sv, gravity=gravity, texture=texture, rgb=rgb,
                mask=mask)
            return out, int(len(dvals)), None

        uv = None
        want_uv = texture is not None and ccalib is not None
        if want_uv:
            xyz, rgb, grid, uv = unproject(
                depth, frame.width, frame.height, ray_x, ray_y,
                self.stride, ns, cgrid, extrinsic,
                max_points=self.max_points, color_calib=ccalib)
        else:
            xyz, rgb, grid = unproject(
                depth, frame.width, frame.height, ray_x, ray_y,
                self.stride, ns, cgrid, extrinsic,
                max_points=self.max_points)
        if want_uv and uv is not None:
            uv = _remap_uv_to_crop(uv, texture.get("crop"))
        # Calibration must consume the RAW (pre-rig) view-frame cloud so a fine
        # pass after rough solves the full raw->world transform, not a residual.
        xyz_calib = xyz
        if rig is not None:
            R, t = rig
            xyz = xyz.dot(R.T) + t
            if gravity is not None:
                g = R.dot(np.asarray(gravity, dtype=np.float32))
                gravity = (float(g[0]), float(g[1]), float(g[2]))
        fmt = "cpv2" if self.wire_format in ("cpv3", "cpv4") else self.wire_format
        out = build_message(frame.sensor_id, frame.frame_id, xyz, rgb, gravity,
                            grid if self.send_grid else None,
                            fmt=fmt,
                            uv=uv if want_uv else None,
                            texture=texture if want_uv else None)
        return out, xyz.shape[0], xyz_calib

    def _finish_timed(self, *job):
        t0 = time.perf_counter()
        out, npts, xyz = self._finish_frame(*job)
        return out, npts, xyz, time.perf_counter() - t0

    def _emit(self, frame, out, npts, win):
        """Broadcast one finished frame, tee it to any active recording, and
        update/print the per-sensor throughput window."""
        aligned_ts_ns, clock_spread_ns = self._clock_aligner.align(
            frame.sensor_id, frame.timestamp_ns)
        if self._bundler is not None:
            # When active hosts' OS clocks differ by > 15 ms (e.g. Windows PC
            # vs NTP Jetsons), node-local `frame_id` values also differ by
            # N frames; pass `frame_id=None` so SceneBundler locks directly on
            # the unified `aligned_ts_ns` in `cap` mode instead of mis-pairing.
            bundle_fid = (None if clock_spread_ns > 15_000_000
                          else frame.frame_id)
            self._bundler.add(frame.sensor_id, out, aligned_ts_ns,
                              frame_id=bundle_fid)
        else:
            self._broadcast(frame.sensor_id, out)
        self._recorder.add_frame(out, timestamp_ns=aligned_ts_ns)
        self.frames_relayed += 1
        win["n"] += 1
        win["pts"] += npts
        win["bytes"] += len(out)
        if win["n"] >= 30:
            dt = max(1e-6, time.time() - win["t"])
            with self._lock:
                nclients = len(self._clients)
            n = win["n"]
            print("[preview] sensor %d: %.1f fps in | %d pts | "
                  "%.0f KB/f | %d stale skipped | dec %.1f den %.1f col %.1f "
                  "fin %.1f ms/f | wait %.1f oth %.1f max %.0f | "
                  "%d viewer(s)" % (
                      frame.sensor_id, n / dt,
                      win["pts"] // n,
                      win["bytes"] / n / 1024.0,
                      win["drop"],
                      win["dec"] / n * 1000, win["den"] / n * 1000,
                      win["col"] / n * 1000, win["fin"] / n * 1000,
                      win["wait"] / n * 1000, win["oth"] / n * 1000,
                      win["othmax"] * 1000,
                      nclients))
            dropped = sum(s.dropped for s in self._senders())
            if dropped - self._sender_dropped_seen >= 100:
                self._sender_dropped_seen = dropped
                print("[preview] viewer send backlog: %d stale cloud frame(s) "
                      "skipped total (slow viewer link/tab)" % dropped)
            win = dict(_WIN_ZERO, t=time.time())
        return win

    def _handle_node_control(self, kind, payload):
        """Apply a non-frame node -> central message (called by both the main
        read loop and the drop-stale drain so control messages stay ordered)."""
        if kind == "calib":
            sid = payload["sensor_id"]
            d = payload.get("dist", (0.0,) * 8)
            self._sensor_intr[sid] = (
                payload["fx"], payload["fy"], payload["cx"], payload["cy"], d)
            self._sensor_dims[sid] = (payload["width"], payload["height"])
            self._ray.pop(sid, None)
            self._broadcast_sensor_calib(sid)
            print("[preview] sensor %d intrinsics from node: "
                  "fx=%.1f fy=%.1f cx=%.1f cy=%.1f dist=[%s]" % (
                      sid, payload["fx"], payload["fy"],
                      payload["cx"], payload["cy"],
                      " ".join("%.3f" % c for c in d)))
        elif kind == "imu":
            sid = payload["sensor_id"]
            prev_rot = self._effective_rotation(sid)
            g = gravity_to_view(payload["gravity"])
            self._sensor_gravity[sid] = g
            new_rot = self._effective_rotation(sid)
            worker = self._central_pose.get(sid)
            if worker is not None:
                worker.set_rotation(new_rot)
            if new_rot != prev_rot:
                self._broadcast_sensor_calib(sid)
            print("[preview] sensor %d gravity(view) = %s (rot=%d deg)" % (
                sid, None if g is None else "(%.3f, %.3f, %.3f)" % g,
                new_rot))
        elif kind == "pose":
            self._node_pose_seen[payload["sensor_id"]] = time.time()
            self._on_pose(payload)
        elif kind == "extrinsic":
            sid = payload["sensor_id"]
            R = np.asarray(payload["R"], dtype=np.float32).reshape(3, 3)
            t = np.asarray(payload["t"], dtype=np.float32).reshape(3)
            if (np.allclose(R, np.eye(3), atol=1e-6)
                    and np.allclose(t, 0.0, atol=1e-6)):
                self._sensor_extrinsic[sid] = None
            else:
                self._sensor_extrinsic[sid] = (R, t)
            self._broadcast_sensor_calib(sid)
            print("[preview] sensor %d grid->depth extrinsic %s" % (
                sid, "identity" if self._sensor_extrinsic[sid] is None
                else "set (registers to depth frame)"))
        elif kind == "color_calib":
            sid = payload["sensor_id"]
            self._sensor_color_calib[sid] = payload
            self._broadcast_sensor_calib(sid)
            print("[preview] sensor %d colour calib for textured mesh "
                  "(%dx%d, fx=%.1f)" % (sid, payload["width"],
                                        payload["height"], payload["fx"]))
        elif kind == "texture":
            buf = self._pending_texture.get(payload["sensor_id"])
            if buf is None:
                buf = collections.deque(maxlen=TEXTURE_BUFFER)
                self._pending_texture[payload["sensor_id"]] = buf
            buf.append((payload.get("frame_id", 0), payload))
        elif kind == "status":
            sid = payload["sensor_id"]
            event = _STATUS_EVENT_NAMES.get(
                payload.get("event"), "event_%s" % payload.get("event"))
            # Only durable bg_captured is cached for replay to new viewers.
            if event == "bg_captured":
                self._node_status[sid] = event
            sync_role_changed = False
            if event in ("sync_standalone", "sync_master", "sync_sub"):
                role = event[5:]
                with self._lock:
                    if self._node_sync_role.get(sid) != role:
                        self._node_sync_role[sid] = role
                        sync_role_changed = True
            print("[preview] sensor %d status: %s" % (sid, event))
            self._broadcast_text({"type": "node_status", "sensor": sid,
                                  "event": event})
            if sync_role_changed:
                self._broadcast_text(self._relay_state_message())

    def _take_texture(self, sensor_id, frame_id):
        """Pick the buffered JPEG whose capture frame_id is nearest `frame_id`,
        bounded strictly to MAX_TEXTURE_SKEW frames so async CTEX encoding
        never smears stale RGB photos onto fast-moving 3D geometry."""
        buf = self._pending_texture.get(sensor_id)
        if not buf:
            return None
        best_fid, best_tex = min(buf, key=lambda ft: abs(ft[0] - frame_id))
        if abs(best_fid - frame_id) > MAX_TEXTURE_SKEW:
            if best_fid < frame_id - TEXTURE_BUFFER:
                buf.clear()
            return None
        while buf and buf[0][0] < best_fid:
            buf.popleft()
        is_exact = (best_fid == frame_id)
        if bool(best_tex.get("synced")) != is_exact:
            best_tex = dict(best_tex)
            best_tex["synced"] = is_exact
        return best_tex

    _auto_exposure_wakeup_delay = 0.35
    _sync_restart_disconnect_timeout = 6.0
    _sync_restart_arm_delay = 9.0
    _sync_restart_reboot_arm_delay = 55.0
    _sync_restart_reconnect_timeout = 35.0
    _sync_restart_reboot_reconnect_timeout = 120.0

    def _pick_sync_restart_plan(self, sids, explicit_master=None):
        """Partition connected `sids` into `(sub_sids, master_sid)` so
        subordinates always restart and arm on SYNC IN before the master."""
        ordered = sorted(set(int(s) for s in sids))
        if not ordered:
            return [], None
        master_sid = None
        if explicit_master is not None:
            try:
                cand = int(explicit_master)
                if cand in ordered:
                    master_sid = cand
            except (TypeError, ValueError):
                pass
        if master_sid is None:
            with self._lock:
                roles = dict(self._node_sync_role)
            for sid in ordered:
                if roles.get(sid) == "master":
                    master_sid = sid
                    break
        if master_sid is None:
            master_sid = ordered[0]
        subs = [sid for sid in ordered if sid != master_sid]
        return subs, master_sid

    def _on_sync_restart_rig(self, cmd, conn=None):
        """Smart hardware-sync restart/reboot orchestrator:
          1. Restart/reboot all Subordinate nodes first so they pull latest code
             and arm in SUBORDINATE mode waiting on SYNC IN.
          2. Wait for subordinates to disconnect + arm.
          3. Restart/reboot the Master node last so its initial hardware trigger
             pulse locks all subordinates simultaneously at 30 fps.
        """
        action = str(cmd.get("action") or "restart").lower()
        if action not in ("restart", "reboot"):
            action = "restart"
        sids = self._connected_sensors()
        if not sids:
            self._broadcast_text({
                "type": "sync_restart_status",
                "state": "error",
                "action": action,
                "message": "No connected sensors to restart.",
            })
            return
        with self._lock:
            if self._sync_restart_active:
                self._broadcast_text({
                    "type": "sync_restart_status",
                    "state": "busy",
                    "action": action,
                    "message": "Sync restart already in progress...",
                })
                return
            self._sync_restart_active = True
        sub_sids, master_sid = self._pick_sync_restart_plan(
            sids, explicit_master=cmd.get("master"))
        self._broadcast_text(self._relay_state_message())
        threading.Thread(
            target=self._sync_restart_worker,
            args=(action, sub_sids, master_sid),
            daemon=True,
        ).start()

    def _sync_restart_worker(self, action, sub_sids, master_sid):
        """Coordinate a glitch-free hardware-sync restart/reboot:
          1. Stop Master FIRST so it stops emitting old pulses and enters its
             boot/restart silence window (`--master-start-delay 8.0`).
          2. As soon as Master disconnects (never leaving Master to be killed
             after subordinates already locked!), restart all Subordinates so
             they arm on SYNC IN during Master's silence (or lock cleanly onto
             Master's fresh pulse train if a subordinate boots slightly slower).
          3. Wait for all sensors to reconnect and report `sync_master`/`sync_sub`.
        """
        verb = "Rebooting" if action == "reboot" else "Restarting"
        verb_l = "reboot" if action == "reboot" else "restart"
        try:
            disc_to = (20.0 if action == "reboot"
                       else float(self._sync_restart_disconnect_timeout))
            if master_sid is not None:
                m_msg = ("%s master K%d first (8s silence window)..."
                         % (verb, master_sid))
                print("[preview] sync_%s: %s" % (verb_l, m_msg))
                self._broadcast_text({
                    "type": "sync_restart_status",
                    "state": "restarting_master",
                    "action": action,
                    "master": master_sid,
                    "subs": list(sub_sids),
                    "message": m_msg,
                })
                self.send_to_nodes({
                    "cmd": "node_admin",
                    "action": action,
                    "sensor": int(master_sid),
                })
                t_md = time.monotonic() + max(0.0, disc_to)
                while time.monotonic() < t_md:
                    if master_sid not in self._connected_sensors():
                        break
                    time.sleep(0.05)

            if sub_sids:
                sub_lbl = ", ".join("K%d" % s for s in sub_sids)
                msg = ("Master silent -- %s subordinates (%s) to arm on SYNC IN..."
                       % (verb.lower(), sub_lbl))
                print("[preview] sync_%s: %s" % (verb_l, msg))
                self._broadcast_text({
                    "type": "sync_restart_status",
                    "state": "restarting_subs",
                    "action": action,
                    "master": master_sid,
                    "subs": list(sub_sids),
                    "message": msg,
                })
                for sid in sub_sids:
                    self.send_to_nodes({
                        "cmd": "node_admin",
                        "action": action,
                        "sensor": int(sid),
                    })
                t_sd = time.monotonic() + max(0.0, disc_to)
                while time.monotonic() < t_sd:
                    cur = set(self._connected_sensors())
                    if all(s not in cur for s in sub_sids):
                        break
                    time.sleep(0.05)

            # Wait for all sensors to reconnect and report hardware sync roles.
            target = sorted(set(sub_sids + ([master_sid] if master_sid is not None else [])))
            reconn_to = float(self._sync_restart_reboot_reconnect_timeout
                              if action == "reboot"
                              else self._sync_restart_reconnect_timeout)
            self._broadcast_text({
                "type": "sync_restart_status",
                "state": "arming_subs",
                "action": action,
                "master": master_sid,
                "subs": list(sub_sids),
                "message": "Waiting for Master + Subordinates to lock hardware sync...",
            })
            t_end = time.monotonic() + max(0.0, reconn_to)
            while time.monotonic() < t_end:
                cur = set(self._connected_sensors())
                with self._lock:
                    roles = dict(self._node_sync_role)
                if all(s in cur for s in target) and (
                        len(target) <= 1 or all(s in roles for s in target)):
                    break
                time.sleep(0.1)

            with self._lock:
                roles = dict(self._node_sync_role)
            cur = set(self._connected_sensors())
            locked = (len(target) > 1
                      and all(s in cur for s in target)
                      and any(roles.get(s) == "master" for s in target)
                      and sum(1 for s in target if roles.get(s) == "sub") >= len(target) - 1)
            role_summary = ", ".join(
                "K%d %s" % (s, roles.get(s, "online" if s in cur else "offline"))
                for s in target)
            if locked:
                done_msg = "Hardware sync locked (%s)." % role_summary
            elif all(s in cur for s in target):
                done_msg = "All sensors back online (%s)." % role_summary
            else:
                done_msg = "Sync %s finished (%s)." % (verb_l, role_summary)
            print("[preview] sync_%s: %s" % (verb_l, done_msg))
            self._broadcast_text({
                "type": "sync_restart_status",
                "state": "done",
                "locked": bool(locked),
                "action": action,
                "master": master_sid,
                "subs": list(sub_sids),
                "roles": {str(k): v for k, v in sorted(roles.items())},
                "message": done_msg,
            })
        finally:
            with self._lock:
                self._sync_restart_active = False
            self._broadcast_text(self._relay_state_message())

    def _wakeup_node_exposure(self, conn, addr):
        """Work around the Azure Kinect Linux/UVC dark-on-connect ISP quirk by
        nudging a newly connected node through Manual (30 ms, gain 128) -> Auto
        when no manual exposure is latched. Runs off the ingest loop so connect
        latency stays zero and aborts immediately if manual mode is chosen or
        the socket closes."""
        delay = float(getattr(self, "_auto_exposure_wakeup_delay", 0.35))
        if delay > 0.0:
            time.sleep(delay)
        with self._lock:
            if conn not in self._nodes:
                return
            cc = self._latched_settings.get("color_controls")
            if isinstance(cc, dict) and cc.get("auto_exposure") is False:
                return
            brightness = (cc.get("brightness") if isinstance(cc, dict)
                          and cc.get("brightness") is not None else 128)
        try:
            conn.sendall(control.encode({
                "cmd": "set_color_controls",
                "auto_exposure": False,
                "exposure_us": 30000,
                "gain": 128,
                "brightness": brightness,
            }))
        except Exception:
            return
        if delay > 0.0:
            time.sleep(delay)
        with self._lock:
            if conn not in self._nodes:
                return
            cc = self._latched_settings.get("color_controls")
            if isinstance(cc, dict) and cc.get("auto_exposure") is False:
                return
            restore = {"cmd": "set_color_controls", "auto_exposure": True}
            if isinstance(cc, dict):
                for key in ("powerline", "brightness", "backlight_compensation"):
                    if cc.get(key) is not None:
                        restore[key] = cc[key]
            if "brightness" not in restore:
                restore["brightness"] = 128
        try:
            conn.sendall(control.encode(restore))
            print("[preview] node %s: auto-exposure wake-up (manual 30ms -> auto)"
                  % (addr[0],))
        except Exception:
            return

    def _serve_node(self, conn, addr):
        peer = str(addr[0]) if addr else ""
        transport = "usb" if peer in ("127.0.0.1", "::1", "localhost") else "lan"
        print("[preview] node connected %s (%s)" % (peer, transport))
        with self._lock:
            self._nodes.append(conn)
            self._node_sensors[conn] = set()
            self._conn_transport[conn] = transport
            latched_cc = copy.deepcopy(
                self._latched_settings.get("color_controls"))
            latched_tex = copy.deepcopy(
                self._latched_settings.get("texture"))
            latched_rots = dict(self._sensor_rotation)
        if isinstance(latched_cc, dict) and latched_cc:
            try:
                replay_cmd = dict(latched_cc)
                replay_cmd["cmd"] = "set_color_controls"
                conn.sendall(control.encode(replay_cmd))
            except OSError:
                pass
        if isinstance(latched_tex, dict) and latched_tex.get("enabled"):
            try:
                tex_cmd = dict(latched_tex)
                tex_cmd["cmd"] = "set_texture"
                conn.sendall(control.encode(tex_cmd))
            except OSError:
                pass
        if not (isinstance(latched_cc, dict)
                and latched_cc.get("auto_exposure") is False):
            threading.Thread(
                target=self._wakeup_node_exposure, args=(conn, addr),
                daemon=True).start()
        for r_sid, r_deg in sorted(latched_rots.items()):
            try:
                conn.sendall(control.encode({
                    "cmd": "set_rotation", "sensor": int(r_sid),
                    "rotation": int(r_deg),
                }))
            except OSError:
                break
        seen_sids = set()
        win = dict(_WIN_ZERO, t=time.time())
        pool = self._pool
        inflight = collections.deque()   # (frame, future) in submission order
        pending = None                   # 1-frame read-ahead tolerance
        prev_end = None
        rvl_buf = None
        td_out_buf = None
        decompress_into = getattr(rvl, "decompress_into", None)
        td_supports_out = (self._temporal_denoise is not None
                           and hasattr(self._temporal_denoise, "_filter_numpy"))

        def _note_sid(sid):
            if sid is not None and sid not in seen_sids:
                seen_sids.add(sid)
                self._register_node_sensor(conn, sid)

        try:
            while True:
                wait_s = 0.0
                if pending is not None:
                    frame, pending = pending, None
                else:
                    _tr = time.perf_counter()
                    msg = read_message(conn)
                    wait_s = time.perf_counter() - _tr
                    if msg is None:
                        break
                    kind, payload = msg
                    if kind != "frame":
                        if isinstance(payload, dict):
                            _note_sid(payload.get("sensor_id"))
                        self._handle_node_control(kind, payload)
                        continue
                    frame = payload
                    _note_sid(frame.sensor_id)
                    if not frame.depth_rvl:
                        continue
                win["wait"] += wait_s

                # Drop-stale ingest (disabled while recording): peek only
                # COMPLETE buffered messages and tolerate a 1-frame read-ahead
                # so transient scheduler jitter does not discard synced frames.
                if not self._recorder.recording:
                    while (select.select((conn,), (), (), 0)[0]
                           and message_buffered(conn)):
                        nxt = read_message(conn)
                        if nxt is None:
                            break
                        nkind, npayload = nxt
                        if nkind != "frame":
                            if isinstance(npayload, dict):
                                _note_sid(npayload.get("sensor_id"))
                            self._handle_node_control(nkind, npayload)
                        else:
                            _note_sid(npayload.sensor_id)
                            if not npayload.depth_rvl:
                                pass
                            elif pending is None:
                                pending = npayload
                            else:
                                win["drop"] += 1
                                frame, pending = pending, npayload

                ns = frame.stride or 1
                enhance_on = self._enhance_active()
                # True zero-copy CPV4 pass-through: forward RVL depth + cropped
                # JPEG color + optional CTEX verbatim with 0 RVL/JPEG decode.
                # When a calibration session is active, KEEP CPV4 passthrough on
                # the wire (preventing the 2.5 MB/f CPV2 CPU/WS bottleneck that
                # dropped sensors from 30 fps to 6 fps) and perform ONLY a fast
                # raw XYZ-only unproject directly into _feed_calibration().
                if (self.wire_format == "cpv4"
                        and self.pose_model is None
                        and self.stride == 1
                        and self.max_points == 0
                        and self._temporal_denoise is None
                        and self._spatial_denoise is None
                        and not enhance_on):
                    ray_x, ray_y = self._ray_table(
                        frame.sensor_id, frame.width * ns, frame.height * ns)
                    t0 = time.perf_counter()
                    if self._calib_session is not None:
                        npix = frame.width * frame.height
                        if frame.depth_rvl:
                            if decompress_into is not None:
                                if rvl_buf is None or rvl_buf.size != npix:
                                    rvl_buf = np.empty(npix, dtype=np.uint16)
                                decompress_into(frame.depth, rvl_buf)
                                depth_cal = rvl_buf
                            else:
                                depth_cal = rvl.decompress(frame.depth, npix)
                        else:
                            depth_cal = frame.depth
                        cal_stride = 2 if npix > 100_000 else 1
                        xyz_raw, _, _ = unproject(
                            depth_cal, frame.width, frame.height,
                            ray_x, ray_y, cal_stride, ns, None,
                            self._sensor_extrinsic.get(frame.sensor_id),
                            max_points=0)
                        self._feed_calibration(frame.sensor_id, xyz_raw)
                    cbytes, cjpeg, crect, chint = _extract_passthrough_color(frame)
                    texture = self._take_texture(frame.sensor_id, frame.frame_id)
                    ccalib = (self._sensor_color_calib.get(frame.sensor_id)
                              if texture is not None else None)
                    ir_cfg = self._latched_settings.get("ir")
                    ir_gray = (bool(ir_cfg.get("enabled"))
                               if isinstance(ir_cfg, dict) else False)
                    out = build_message_v4(
                        frame.sensor_id, frame.frame_id, frame.depth,
                        frame.width, frame.height,
                        step_u=ns, step_v=ns, count=chint, depth_rvl=bool(frame.depth_rvl),
                        color_bytes=cbytes, color_jpeg=cjpeg, color_rect=crect,
                        ir_gray=ir_gray,
                        gravity=self._sensor_gravity.get(frame.sensor_id),
                        texture=texture, color_calib=ccalib)
                    dt_fin = time.perf_counter() - t0
                    win["fin"] += dt_fin
                    win = self._emit(frame, out, chint, win)
                    _tend = time.perf_counter()
                    if prev_end is not None:
                        oth = (_tend - prev_end) - wait_s - dt_fin
                        if oth > 0.0:
                            win["oth"] += oth
                            if oth > win["othmax"]:
                                win["othmax"] = oth
                    prev_end = _tend
                    continue

                use_inline = (pool is None
                              or self._calib_session is not None
                              or self.wire_format in ("cpv3", "cpv4"))
                npix = frame.width * frame.height
                t0 = time.perf_counter()
                if decompress_into is not None:
                    if rvl_buf is None or rvl_buf.size != npix:
                        rvl_buf = np.empty(npix, dtype=np.uint16)
                    decompress_into(frame.depth, rvl_buf)
                    depth = (rvl_buf if (use_inline
                                         or self._temporal_denoise is not None
                                         or self._spatial_denoise is not None
                                         or enhance_on)
                             else rvl_buf.copy())
                else:
                    depth = rvl.decompress(frame.depth, npix)
                t1 = time.perf_counter()
                # If raw aligned RGB is present and DepthEnhancer will modify
                # the valid mask (hole fill / outlier reject), scatter color
                # against the pre-enhanced mask before running enhancement.
                cgrid_pre = None
                if (enhance_on and frame.color_aligned and frame.color
                        and not frame.color_jpeg):
                    cgrid_pre = aligned_color_grid(
                        frame.color, depth, frame.width, frame.height)
                if self._temporal_denoise is not None:
                    if (td_supports_out and use_inline
                            and self._spatial_denoise is None and not enhance_on):
                        if td_out_buf is None or td_out_buf.shape != (frame.height, frame.width):
                            td_out_buf = np.empty((frame.height, frame.width), dtype=np.uint16)
                        depth = self._temporal_denoise.filter(
                            frame.sensor_id, depth, frame.width, frame.height,
                            out=td_out_buf)
                    else:
                        depth = self._temporal_denoise.filter(
                            frame.sensor_id, depth, frame.width, frame.height)
                if self._spatial_denoise is not None:
                    depth = self._spatial_denoise.filter(
                        frame.sensor_id, depth, frame.width, frame.height)
                if enhance_on:
                    depth = self._depth_enhancer.enhance(
                        frame.sensor_id, depth, frame.width, frame.height)
                t2 = time.perf_counter()

                ray_x, ray_y = self._ray_table(
                    frame.sensor_id, frame.width * ns, frame.height * ns)
                cgrid = cgrid_pre
                color_bbox = None
                raw_rgb = None
                cpv4_skip_color_decode = (
                    self.wire_format == "cpv4"
                    and self.pose_model is None
                    and self.stride == 1
                    and self.max_points == 0
                    and (frame.color_jpeg or not enhance_on)
                )
                if (cgrid is None and frame.color_aligned and frame.color
                        and not cpv4_skip_color_decode):
                    cpv3_fast = (self.wire_format == "cpv3"
                                 and self.pose_model is None
                                 and self._calib_session is None
                                 and not enhance_on)
                    if frame.color_jpeg:
                        if cpv3_fast:
                            color_bbox = jpeg_color_bbox(
                                frame.color, frame.width, frame.height)
                        else:
                            cgrid = jpeg_color_grid(frame.color,
                                                    frame.width, frame.height)
                    else:
                        if cpv3_fast and self.stride == 1 and self.max_points == 0:
                            raw_rgb = frame.color
                        else:
                            cgrid = aligned_color_grid(frame.color, depth,
                                                       frame.width, frame.height)
                t3 = time.perf_counter()
                win["dec"] += t1 - t0
                win["den"] += t2 - t1
                win["col"] += t3 - t2

                if self.pose_model and cgrid is not None:
                    self._central_pose_submit(frame.sensor_id, depth, cgrid,
                                              frame.width, frame.height, ns)

                texture = self._take_texture(frame.sensor_id, frame.frame_id)
                ccalib = (self._sensor_color_calib.get(frame.sensor_id)
                          if texture is not None else None)
                job = (frame, depth, ns, ray_x, ray_y, cgrid,
                       self._sensor_extrinsic.get(frame.sensor_id),
                       self._display_rig(frame.sensor_id),
                       self._sensor_gravity.get(frame.sensor_id),
                       texture, ccalib, color_bbox, raw_rgb)

                if use_inline:
                    while inflight:
                        f0, fut0 = inflight.popleft()
                        o0, n0, _, dt0 = fut0.result()
                        win["fin"] += dt0
                        win = self._emit(f0, o0, n0, win)
                    out, npts, xyz, dt = self._finish_timed(*job)
                    win["fin"] += dt
                    if self._calib_session is not None and xyz is not None:
                        self._feed_calibration(frame.sensor_id, xyz)
                    win = self._emit(frame, out, npts, win)
                else:
                    inflight.append(
                        (frame, pool.submit(self._finish_timed, *job)))
                    while inflight and inflight[0][1].done():
                        f0, fut0 = inflight.popleft()
                        o0, n0, _, dt0 = fut0.result()
                        win["fin"] += dt0
                        win = self._emit(f0, o0, n0, win)
                    while len(inflight) >= self.workers:
                        f0, fut0 = inflight.popleft()
                        o0, n0, _, dt0 = fut0.result()
                        win["fin"] += dt0
                        win = self._emit(f0, o0, n0, win)

                _tend = time.perf_counter()
                if prev_end is not None:
                    oth = (_tend - prev_end) - wait_s - (t3 - t0)
                    if oth > 0.0:
                        win["oth"] += oth
                        if oth > win["othmax"]:
                            win["othmax"] = oth
                prev_end = _tend
        except OSError as exc:
            print("[preview] node %s socket error: %s" % (addr[0], exc))
        finally:
            if pool is not None:
                for f0, fut0 in inflight:
                    try:
                        o0, n0, _, _dt = fut0.result()
                    except Exception:
                        continue
                    win = self._emit(f0, o0, n0, win)
            self._unregister_node(conn)
            try:
                conn.close()
            except OSError:
                pass
            print("[preview] node disconnected %s" % (addr[0],))

    # --- central-side pose fallback & skeleton fusion --------------------

    def _central_pose_submit(self, sid, depth_u16, cgrid, w, h, node_stride):
        if time.time() - self._node_pose_seen.get(sid, 0.0) < NODE_POSE_QUIET_S:
            return
        worker = self._central_pose.get(sid)
        if worker is None:
            if sid in self._central_pose:
                return
            worker = self._central_pose_start(sid)
            if worker is None:
                return
        self._central_stride[sid] = node_stride
        worker.set_rotation(self._effective_rotation(sid))
        depth = np.frombuffer(depth_u16, dtype=np.uint16).reshape(h, w)
        worker.submit(cgrid, depth)

    def _central_pose_start(self, sid):
        try:
            from node.pose import MINIMAL_JOINTS, MoveNetEstimator, PoseWorker
            est = MoveNetEstimator(self.pose_model, threads=2,
                                   trt=self.pose_trt)
        except Exception as exc:
            print("[preview] central pose disabled for sensor %d (%s)"
                  % (sid, exc))
            self._central_pose[sid] = None
            return None
        print("[preview] sensor %d: central pose fallback (%s on %s)" % (
            sid, self.pose_model,
            "/".join(p.replace("ExecutionProvider", "")
                     for p in est.providers)))
        worker = PoseWorker(
            est, lambda kps, s=sid: self._on_central_pose(s, kps),
            joints=MINIMAL_JOINTS, label="central pose s%d" % sid)
        self._central_pose[sid] = worker
        return worker

    def _on_central_pose(self, sid, kps):
        ns = self._central_stride.get(sid, 1)
        self._on_pose({"sensor_id": sid,
                       "keypoints": [(j, u * ns, v * ns, z, c)
                                     for j, u, v, z, c in kps]})

    def _on_pose(self, payload):
        """Unproject a node's 2D pose keypoints (CPOS) through the sensor's ray
        table, feed any active rough calibration session (pre-rig), apply rig,
        and broadcast per-sensor + fused world-frame skeletons."""
        sid = payload["sensor_id"]
        cached = self._ray.get(sid)
        if cached is None:
            return
        full_w, full_h, rx, ry = cached
        extrinsic = self._sensor_extrinsic.get(sid)
        joints = []
        for jid, u, v, z, conf in payload["keypoints"]:
            if z <= 0:
                continue
            ui = min(max(int(round(u)), 0), full_w - 1)
            vi = min(max(int(round(v)), 0), full_h - 1)
            xo, yo, zo = float(rx[vi, ui]) * z, float(ry[vi, ui]) * z, z
            if extrinsic is not None:
                R, t = extrinsic
                xo, yo, zo = (float(R[0, 0]) * xo + float(R[0, 1]) * yo
                              + float(R[0, 2]) * zo + float(t[0]),
                              float(R[1, 0]) * xo + float(R[1, 1]) * yo
                              + float(R[1, 2]) * zo + float(t[1]),
                              float(R[2, 0]) * xo + float(R[2, 1]) * yo
                              + float(R[2, 2]) * zo + float(t[2]))
            joints.append((int(jid), (xo, -yo, -zo), float(conf)))
        if not joints:
            return
        now = time.time()
        calib_session.feed_joints(self, sid, now, joints)
        rig = self._rig.get(sid)
        disp_rig = self._display_rig(sid)
        out = {}
        world_joints = []
        for jid, p, conf in joints:
            if disp_rig is not None:
                R, t = disp_rig
                p = (float(R[0, 0] * p[0] + R[0, 1] * p[1] + R[0, 2] * p[2]
                           + t[0]),
                     float(R[1, 0] * p[0] + R[1, 1] * p[1] + R[1, 2] * p[2]
                           + t[1]),
                     float(R[2, 0] * p[0] + R[2, 1] * p[1] + R[2, 2] * p[2]
                           + t[2]))
            world_joints.append((jid, p, conf))
            out[str(jid)] = [round(p[0], 4), round(p[1], 4), round(p[2], 4),
                             round(conf, 2)]
        self._broadcast_text({"type": "skeleton", "sensor": sid,
                              "joints": out})
        fused = self._skeleton_fuser.add(sid, now, world_joints,
                                         registered=rig is not None)
        if fused:
            self._motion_branch.push_skeleton(fused, timestamp_s=now)
            fj = {str(jid): [round(p[0], 4), round(p[1], 4),
                             round(p[2], 4), round(conf, 2)]
                  for jid, (p, conf) in fused.items()}
            self._recorder.record_skeleton(now, fj)
            self._broadcast_text({"type": "skeleton", "sensor": "fused",
                                  "joints": fj,
                                  "n": self._skeleton_fuser.last_sensors})

    def _start_local_usb(self, bound_port):
        if not self._local_usb or self._usb_supervisor is not None:
            return
        sup = local_usb_mod.LocalUsbSupervisor(
            node_port=bound_port,
            rig_calib_path=self.rig_calib_path,
            explicit_sensor_id=self._usb_sensor_id,
            sync_mode=self._usb_sync,
            sub_delay_us=self._usb_sub_delay_us,
            pose_model=self._usb_pose_model,
            reserved_sensors_fn=self._connected_sensors,
        )
        if sup.start():
            self._usb_supervisor = sup
            print("[preview] local USB supervisor ON (auto-detecting USB Azure Kinects)")
        else:
            print("[preview] local USB supervisor skipped (Azure Kinect SDK DLL not found)")

    def stop_local_usb(self):
        sup = self._usb_supervisor
        self._usb_supervisor = None
        if sup is not None:
            sup.stop()

    def _node_accept_loop(self, host, port):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((host, port))
        srv.listen(8)
        bound_port = srv.getsockname()[1]
        print("[preview] node ingest on %s:%d" % (host, bound_port))
        self._start_local_usb(bound_port)
        while True:
            conn, addr = srv.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            # Large receive buffer so drop-stale can see queued frames locally.
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 << 20)
            threading.Thread(target=self._serve_node, args=(conn, addr),
                             daemon=True).start()

    def run(self, node_host, node_port, ws_host, ws_port):
        threading.Thread(target=self._ws_accept_loop, args=(ws_host, ws_port),
                         daemon=True).start()
        if self.rig_calib_path:
            threading.Thread(target=self._rig_watch_loop, daemon=True).start()
        try:
            self._node_accept_loop(node_host, node_port)
        finally:
            self.stop_local_usb()


def _resolve_workers(val, wire="cpv1"):
    """Resolve --workers. 'auto' uses 1 for CPV3/CPV4 (avoids ThreadPoolExecutor
    dispatch/GIL regression on lightweight packing/pass-through) and
    cpu_count - 2 capped at 8 for CPV1/CPV2; an integer forces the count."""
    if str(val).strip().lower() == "auto":
        if str(wire).strip().lower() in ("cpv3", "cpv4"):
            return 1
        return max(1, min((os.cpu_count() or 2) - 2, 8))
    try:
        return max(1, int(val))
    except (TypeError, ValueError):
        return 1


def _default_web_dir():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cand = os.path.join(repo_root, "web")
    return cand if os.path.isdir(cand) else ""


def _resolve_static_dirs(web_dir_arg, demo_dir_arg):
    web_dir = web_dir_arg or None
    if demo_dir_arg is None:
        cand = os.path.join(web_dir, "data") if web_dir else ""
        demo_dir = cand if (cand and os.path.isdir(cand)) else None
    else:
        demo_dir = demo_dir_arg or None
    return web_dir, demo_dir


def _build_arg_parser():
    ap = argparse.ArgumentParser(description="crypt-capture live preview relay")
    ap.add_argument("--node-host", default="0.0.0.0")
    ap.add_argument("--node-port", type=int, default=9000)
    ap.add_argument("--ws-host", default="0.0.0.0")
    ap.add_argument("--ws-port", type=int, default=8080)
    ap.add_argument("--calib", help="calib.json (fx,fy,cx,cy); else FOV estimate")
    ap.add_argument("--stride", type=int, default=1,
                    help="additional relay-side downsample on top of the node's "
                         "--preview-stride (1 = none; total = node*relay)")
    ap.add_argument("--max-points", type=int, default=0,
                    help="cap points per frame by coarsening the grid stride "
                         "(keeps the mesh connected). 0 = uncapped (default)")
    ap.add_argument("--workers", default="auto",
                    help="threads for the relay's stateless per-frame stage "
                         "(unproject + build). 'auto' (default) uses "
                         "cpu_count - 2 capped at 8; 1 = single-threaded")
    ap.add_argument("--no-grid", action="store_true",
                    help="omit the depth-grid index block (FLAG_GRID) from "
                         "CPV1/CPV2 frames (points only, no mesh)")
    ap.add_argument("--wire", default="cpv4",
                    choices=("cpv1", "cpv2", "cpv3", "cpv4"),
                    help="point-cloud wire format. 'cpv4' (default): zero-copy "
                         "pass-through of RVL depth + cropped JPEG color for "
                         "browser GPU depth pipeline. 'cpv3': depth + bitmap + "
                         "raw RGB. 'cpv2': uint16 quant + bitmap. 'cpv1': f32")
    ap.add_argument("--web-dir", default=_default_web_dir(),
                    help="static viewer directory served on the browser port "
                         "(default: <repo>/web if present; '' disables)")
    ap.add_argument("--demo-dir", default=None,
                    help="offline demo dataset directory served under /data/* "
                         "(default: <web-dir>/data if present; '' disables)")
    ap.add_argument("--recordings-dir", default="recordings",
                    help="where scene recordings are written and served from "
                         "(HTTP GET /recordings on the ws port)")
    ap.add_argument("--avatars-dir", default="avatars",
                    help="where fitted 3DGS CPG1 avatars are stored and served "
                         "from (HTTP GET /avatars on the ws port)")
    ap.add_argument("--rig-calib", default="rig_calib.json",
                    help="per-sensor rig extrinsics file; loaded if present, "
                         "watched for changes, and written by viewer-driven "
                         "calibration. '' disables")
    ap.add_argument("--rig-id", default=discovery.DEFAULT_RIG_ID,
                    help="discovery rig id nodes use to find this relay")
    ap.add_argument("--discovery-port", type=int,
                    default=discovery.DISCOVERY_PORT)
    ap.add_argument("--no-discovery", action="store_true",
                    help="don't answer LAN discovery broadcasts")
    ap.add_argument("--pose-model",
                    help="central-side MoveNet ONNX pose fallback for sensors "
                         "that do not send CPOS (requires onnxruntime)")
    ap.add_argument("--pose-trt", action="store_true",
                    help="prefer the TensorRT provider for --pose-model")
    ap.add_argument("--temporal-denoise", dest="temporal_denoise",
                    action="store_true",
                    help="per-pixel One-Euro low-pass over raw depth on relay "
                         "(default OFF for cpv4 since browser GPU filters; "
                         "default ON for cpv1/cpv2/cpv3)")
    ap.add_argument("--no-temporal-denoise", dest="temporal_denoise",
                    action="store_false",
                    help="disable relay-side temporal depth denoise")
    ap.set_defaults(temporal_denoise=None)
    ap.add_argument("--denoise-min-cutoff", type=float, default=1.0,
                    help="temporal denoise baseline smoothing cutoff (Hz)")
    ap.add_argument("--denoise-beta", type=float, default=0.01,
                    help="temporal denoise speed responsiveness coefficient")
    ap.add_argument("--spatial-denoise", action="store_true",
                    help="EXPERIMENTAL: edge-preserving bilateral smoothing "
                         "across neighbouring depth pixels (off by default)")
    ap.add_argument("--spatial-radius", type=int, default=1,
                    help="spatial denoise half-window in pixels (1 = 3x3)")
    ap.add_argument("--spatial-sigma-depth", type=float, default=30.0,
                    help="spatial denoise edge-preservation threshold in mm")
    ap.add_argument("--enhance", action="store_true",
                    help="enable PC-side real-data depth enhancer (outlier "
                         "rejection, edge-preserving hole fill, bilateral "
                         "smoothing; default OFF to preserve CPV4 zero-copy)")
    ap.add_argument("--enhance-hole-fill", type=int, default=2,
                    help="hole infill pass radius in pixels (0..5, default 2)")
    ap.add_argument("--enhance-smooth-sigma", type=float, default=25.0,
                    help="enhancer bilateral range sigma in mm (0 = off)")
    ap.add_argument("--no-scene-sync", dest="scene_sync", action="store_false",
                    help="disable scene-coherent broadcast (SceneBundler)")
    ap.set_defaults(scene_sync=True)
    ap.add_argument("--scene-sync-timeout", type=float, default=36.0,
                    help="max ms between SceneBundler flushes")
    ap.add_argument("--tls-cert",
                    help="PEM certificate for the browser port (wss:// + "
                         "https://); pair with --tls-key")
    ap.add_argument("--tls-key",
                    help="PEM private key for --tls-cert")
    ap.add_argument("--local-usb", default="auto",
                    choices=("auto", "on", "off"),
                    help="auto-discover and supervise locally attached USB "
                         "Azure Kinects alongside Ethernet nodes (default: auto)")
    ap.add_argument("--no-local-usb", action="store_true",
                    help="disable local USB Azure Kinect auto-discovery")
    ap.add_argument("--usb-sensor-id", type=int, default=None,
                    help="explicit sensor ID for the first locally attached "
                         "USB Kinect (default: persistent auto-assigned K<n>)")
    ap.add_argument("--usb-sync", default="auto",
                    choices=("auto", "standalone", "master", "sub"),
                    help="hardware sync mode for locally attached USB Kinects "
                         "(default: auto jack sensing)")
    ap.add_argument("--usb-sub-delay-us", type=int, default=0,
                    help="explicit subordinate depth delay in microseconds for "
                         "local USB Kinects (0 = auto 160 us * sensor_id)")
    return ap


def main(argv=None):
    ap = _build_arg_parser()
    args = ap.parse_args(argv)
    if bool(args.tls_cert) != bool(args.tls_key):
        ap.error("--tls-cert and --tls-key must be given together")
    workers = _resolve_workers(args.workers, wire=args.wire)
    web_dir, demo_dir = _resolve_static_dirs(args.web_dir, args.demo_dir)

    use_temporal = (args.temporal_denoise
                    if args.temporal_denoise is not None
                    else (args.wire != "cpv4"))
    denoise = None
    if use_temporal:
        from central.temporal_denoise import TemporalDepthFilter
        denoise = TemporalDepthFilter(min_cutoff=args.denoise_min_cutoff,
                                      beta=args.denoise_beta)
        print("[preview] temporal denoise ON (%s, min_cutoff=%.2f beta=%.3f; "
              "--no-temporal-denoise to disable)" % (
                  denoise.backend, args.denoise_min_cutoff, args.denoise_beta))
    else:
        reason = ("default for cpv4 (GPU denoises)"
                  if args.temporal_denoise is None
                  else "--no-temporal-denoise")
        print("[preview] temporal denoise OFF (%s)" % reason)

    spatial = None
    if args.spatial_denoise:
        from central.spatial_denoise import SpatialDepthFilter
        spatial = SpatialDepthFilter(radius=args.spatial_radius,
                                     sigma_depth=args.spatial_sigma_depth)
        print("[preview] spatial denoise ON (radius=%d sigma_depth=%.1fmm; "
              "EXPERIMENTAL)" % (args.spatial_radius, args.spatial_sigma_depth))

    local_usb_on = (args.local_usb != "off") and (not args.no_local_usb)
    server = PreviewServer(
        calib=args.calib, stride=args.stride, max_points=args.max_points,
        rig_calib=args.rig_calib, pose_model=args.pose_model,
        pose_trt=args.pose_trt, send_grid=not args.no_grid,
        recordings_dir=args.recordings_dir,
        avatars_dir=args.avatars_dir,
        temporal_denoise=denoise, spatial_denoise=spatial,
        workers=workers, wire=args.wire,
        tls_cert=args.tls_cert, tls_key=args.tls_key,
        scene_sync=args.scene_sync,
        scene_sync_timeout=args.scene_sync_timeout / 1000.0,
        web_dir=web_dir, demo_dir=demo_dir,
        enhance=args.enhance,
        enhance_hole_fill_px=args.enhance_hole_fill,
        enhance_smooth_sigma=args.enhance_smooth_sigma,
        local_usb=local_usb_on,
        usb_sensor_id=args.usb_sensor_id,
        usb_sync=args.usb_sync,
        usb_sub_delay_us=args.usb_sub_delay_us,
    )
    if args.enhance:
        print("[preview] depth enhance ON (hole_fill_px=%d smooth_sigma=%.1fmm)"
              % (args.enhance_hole_fill, args.enhance_smooth_sigma))
    if args.tls_cert:
        print("[preview] TLS ON (browser port serves wss:// + https://)")
    print("[preview] wire format: %s%s" % (
        args.wire, {"cpv2": " (uint16 quant + bitmap grid)",
                    "cpv3": " (depth + bitmap; browser GPU unprojects)",
                    "cpv4": " (zero-copy RVL depth + cropped JPEG pass-through)"}
        .get(args.wire, " (float32 + u32 grid)")))
    print("[preview] static web_dir=%s demo_dir=%s (has_demo=%s)" % (
        web_dir or "disabled", demo_dir or "disabled",
        has_demo_data(demo_dir)))
    print("[preview] workers: %d%s (--workers %s, %d CPUs)" % (
        workers,
        " (parallel unproject+build)" if workers > 1 else " (single-threaded)",
        args.workers, os.cpu_count() or 0))
    dec = rvl.decoder_name()
    print("[preview] rvl decode: %s%s" % (
        dec, "" if dec == "numba"
        else " (pip install numba for ~10x JIT decode)"))

    # Log CPython GC pauses >= 20 ms alongside per-sensor skip stats.
    _gc_t0 = [0.0]

    def _gc_cb(phase, info):
        if phase == "start":
            _gc_t0[0] = time.perf_counter()
        else:
            _gc_ms = (time.perf_counter() - _gc_t0[0]) * 1000.0
            if _gc_ms >= 20.0:
                print("[preview] gc pause %.0f ms (gen %d, %d collected)" % (
                    _gc_ms, info.get("generation", -1),
                    info.get("collected", 0)))
    gc.callbacks.append(_gc_cb)

    print("[preview] scene sync: %s" % (
        "ON (timeout %.0f ms; --no-scene-sync to disable)"
        % args.scene_sync_timeout if args.scene_sync
        else "OFF (--no-scene-sync)"))
    if not args.no_discovery:
        discovery.start_responder(args.node_port, rig_id=args.rig_id,
                                  port=args.discovery_port)
        print("[preview] discovery responder on udp:%d (rig '%s')"
              % (args.discovery_port, args.rig_id))
    try:
        server.run(args.node_host, args.node_port, args.ws_host, args.ws_port)
    except KeyboardInterrupt:
        print("\n[preview] stopped (%d frames relayed)" % server.frames_relayed)


if __name__ == "__main__":
    main()
