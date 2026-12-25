"""
Tests for modernized relay HTTP serving, CPR1 sidecar metadata, latched
relay_state, transient node_status connect/disconnect, sensor_calib
rebroadcasts, and CLI defaults.

Run: python3 -m tests.test_relay_modern
"""

import base64
import gzip
import json
import os
import shutil
import socket
import struct
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from central import calib_session, calibration, preview_server as ps, recording
from central.preview_server import PreviewServer, build_message, build_message_v3
from protocol import control, websocket
from protocol.frame import (
    STATUS_BG_CAPTURED,
    encode_calib,
    encode_color_calib,
    encode_extrinsic,
    encode_status,
)


def _read_one_http_response(sock, buf, head_only=False):
    """Read exactly one framed HTTP/1.1 response from `sock` using Content-Length
    (supports Keep-Alive without waiting for EOF)."""
    while b"\r\n\r\n" not in buf:
        chunk = sock.recv(65536)
        if not chunk:
            raise EOFError("EOF reading HTTP response head")
        buf.extend(chunk)
    idx = buf.index(b"\r\n\r\n")
    head = bytes(buf[:idx]).decode("latin-1")
    del buf[:idx + 4]
    lines = head.split("\r\n")
    headers = {}
    for line in lines[1:]:
        k, v = line.split(":", 1)
        headers[k.strip().lower()] = v.strip()
    status_code = int(lines[0].split()[1]) if len(lines[0].split()) > 1 else 0
    clen = int(headers.get("content-length", "0"))
    if head_only or status_code in (204, 304) or clen == 0:
        return lines[0], headers, b""
    while len(buf) < clen:
        chunk = sock.recv(65536)
        if not chunk:
            break
        buf.extend(chunk)
    body = bytes(buf[:clen])
    del buf[:clen]
    return lines[0], headers, body


def _raw_http(server, raw_request_bytes, head_only=False):
    """Drive a full HTTP request through PreviewServer._serve_client so
    websocket.read_http_request header parsing (including Range) is exercised."""
    cli, srv = socket.socketpair()
    t = threading.Thread(target=server._serve_client, args=(srv, ("127.0.0.1", 0)))
    t.start()
    cli.settimeout(3.0)
    cli.sendall(raw_request_bytes)
    buf = bytearray()
    status, headers, body = _read_one_http_response(cli, buf, head_only=head_only)
    cli.close()
    t.join(timeout=3.0)
    return status, headers, body


def _http(server, method, target, extra_headers=None):
    lines = ["%s %s HTTP/1.1" % (method, target), "Host: localhost"]
    has_conn = False
    if extra_headers:
        for k, v in extra_headers.items():
            if k.lower() == "connection":
                has_conn = True
            lines.append("%s: %s" % (k, v))
    if not has_conn:
        lines.append("Connection: close")
    req = ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1")
    return _raw_http(server, req, head_only=(method.upper() == "HEAD"))


class _BufferedWsClient:
    """Minimal WS client over a socketpair that preserves any frame bytes
    coalesced right after the 101 response header."""

    def __init__(self, sock):
        self.sock = sock
        self.sock.settimeout(3.0)
        self.buf = bytearray()

    def handshake(self):
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            "GET / HTTP/1.1\r\n"
            "Host: localhost\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            "Sec-WebSocket-Key: %s\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n" % key
        ).encode("ascii")
        self.sock.sendall(req)
        while b"\r\n\r\n" not in self.buf:
            chunk = self.sock.recv(4096)
            assert chunk, "EOF during WS handshake"
            self.buf.extend(chunk)
        idx = self.buf.index(b"\r\n\r\n")
        head = bytes(self.buf[:idx]).decode("latin-1")
        del self.buf[:idx + 4]
        assert "101" in head.split("\r\n", 1)[0], head

    def _read_n(self, n):
        while len(self.buf) < n:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise EOFError("EOF reading WS frame")
            self.buf.extend(chunk)
        out = bytes(self.buf[:n])
        del self.buf[:n]
        return out

    def read_json(self):
        b0, b1 = self._read_n(2)
        opcode = b0 & 0x0F
        length = b1 & 0x7F
        if length == 126:
            length = struct.unpack(">H", self._read_n(2))[0]
        elif length == 127:
            length = struct.unpack(">Q", self._read_n(8))[0]
        payload = self._read_n(length) if length else b""
        assert opcode == websocket.OP_TEXT, "expected TEXT, got %d" % opcode
        return json.loads(payload.decode("utf-8"))

    def send_json(self, obj):
        data = json.dumps(obj).encode("utf-8")
        self.sock.sendall(websocket.encode_frame(
            data, opcode=websocket.OP_TEXT, mask=True))

    def close(self):
        try:
            self.sock.sendall(websocket.encode_frame(
                b"", opcode=websocket.OP_CLOSE, mask=True))
        except OSError:
            pass
        self.sock.close()


def _cpv3_payload(sid=0, fid=0):
    dvals = np.array([1200, 1300, 1400], dtype=np.uint16)
    idx = np.array([0, 1, 5], dtype=np.uint32)
    return build_message_v3(sid, fid, dvals, 4, 4, idx, 1, 1,
                            gravity=(0.0, -1.0, 0.0))


def _wait_until(pred, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.01)
    return pred()


def test_static_http_and_ranges():
    root = tempfile.mkdtemp()
    try:
        web = os.path.join(root, "web")
        demo = os.path.join(root, "demo")
        recs = os.path.join(root, "recs")
        os.makedirs(os.path.join(web, "js"))
        os.makedirs(demo)
        os.makedirs(recs)

        secret = os.path.join(root, "secret.txt")
        with open(secret, "wb") as f:
            f.write(b"TOP_SECRET")

        html = b"<!doctype html><title>crypt</title>"
        with open(os.path.join(web, "index.html"), "wb") as f:
            f.write(html)
        with open(os.path.join(web, "js", "app.js"), "wb") as f:
            f.write(b"export const x = 1;\n")
        with open(os.path.join(web, "js", "mod.mjs"), "wb") as f:
            f.write(b"export default 2;\n")
        with open(os.path.join(web, "style.css"), "wb") as f:
            f.write(b"body{}")
        with open(os.path.join(web, "k.wasm"), "wb") as f:
            f.write(b"\x00asm\x01\x00\x00\x00")
        with open(os.path.join(web, "icon.svg"), "wb") as f:
            f.write(b"<svg/>")
        with open(os.path.join(web, "img.png"), "wb") as f:
            f.write(b"\x89PNG")
        with open(os.path.join(web, "img.jpg"), "wb") as f:
            f.write(b"\xff\xd8\xff\xd9")
        with open(os.path.join(web, "mesh.ply"), "wb") as f:
            f.write(b"ply\n")
        with open(os.path.join(web, "raw.k4as"), "wb") as f:
            f.write(b"K4AS")
        # Symlink escaping web_dir.
        os.symlink(secret, os.path.join(web, "escape.txt"))
        os.symlink(secret, os.path.join(demo, "escape.txt"))

        gz_bytes = gzip.compress(b"K4AS-demo-payload-" * 50)
        with open(os.path.join(demo, "walk_nfov_unbinned.k4as.gz"), "wb") as f:
            f.write(gz_bytes)

        srv = PreviewServer(rig_calib="", wire="cpv3", recordings_dir=recs,
                            web_dir=web, demo_dir=demo, scene_sync=False)

        # Health before calibration.json exists -> has_demo False.
        st, hdr, body = _http(srv, "GET", "/api/health")
        assert "200" in st and hdr["content-type"] == "application/json"
        assert json.loads(body) == {
            "ok": True, "wire": "cpv3", "sensors": [], "has_demo": False}

        with open(os.path.join(demo, "calibration.json"), "wb") as f:
            f.write(b'{"cameras":[]}')
        st, hdr, body = _http(srv, "GET", "/api/health")
        assert json.loads(body)["has_demo"] is True

        # GET / and HEAD /
        st, hdr, body = _http(srv, "GET", "/?v=1")
        assert "200" in st and body == html
        assert hdr["content-type"] == "text/html; charset=utf-8"
        assert hdr["cache-control"] == "no-cache"
        assert hdr["x-content-type-options"] == "nosniff"
        assert hdr["access-control-allow-origin"] == "*"

        st, hdr, body = _http(srv, "HEAD", "/")
        assert "200" in st and body == b""
        assert int(hdr["content-length"]) == len(html)

        # Explicit MIME types
        expected_mimes = {
            "/js/app.js": "text/javascript; charset=utf-8",
            "/js/mod.mjs": "text/javascript; charset=utf-8",
            "/style.css": "text/css; charset=utf-8",
            "/k.wasm": "application/wasm",
            "/icon.svg": "image/svg+xml",
            "/img.png": "image/png",
            "/img.jpg": "image/jpeg",
            "/mesh.ply": "application/octet-stream",
            "/raw.k4as": "application/octet-stream",
            "/data/calibration.json": "application/json; charset=utf-8",
        }
        for path, mime in expected_mimes.items():
            st, hdr, _ = _http(srv, "GET", path)
            assert "200" in st, (path, st)
            assert hdr["content-type"] == mime, (path, hdr["content-type"])

        # .gz served as application/gzip with NO Content-Encoding header.
        st, hdr, body = _http(srv, "GET", "/data/walk_nfov_unbinned.k4as.gz")
        assert "200" in st and body == gz_bytes
        assert hdr["content-type"] == "application/gzip"
        assert "content-encoding" not in hdr
        assert hdr["accept-ranges"] == "bytes"

        # Range 206 on .gz (closed, open-ended, suffix, HEAD, 416).
        st, hdr, body = _http(srv, "GET", "/data/walk_nfov_unbinned.k4as.gz",
                              {"Range": "bytes=4-19"})
        assert "206" in st and body == gz_bytes[4:20]
        assert hdr["content-range"] == "bytes 4-19/%d" % len(gz_bytes)
        assert int(hdr["content-length"]) == 16
        assert "content-encoding" not in hdr

        st, hdr, body = _http(srv, "HEAD", "/data/walk_nfov_unbinned.k4as.gz",
                              {"Range": "bytes=4-19"})
        assert "206" in st and body == b"" and int(hdr["content-length"]) == 16

        st, hdr, body = _http(srv, "GET", "/data/walk_nfov_unbinned.k4as.gz",
                              {"Range": "bytes=-10"})
        assert "206" in st and body == gz_bytes[-10:]

        st, hdr, body = _http(srv, "GET", "/data/walk_nfov_unbinned.k4as.gz",
                              {"Range": "bytes=%d-" % (len(gz_bytes) - 5)})
        assert "206" in st and body == gz_bytes[-5:]

        st, hdr, _ = _http(srv, "GET", "/data/walk_nfov_unbinned.k4as.gz",
                           {"Range": "bytes=999999-1000000"})
        assert "416" in st and hdr["content-range"] == "bytes */%d" % len(gz_bytes)

        # Missing favicon -> 204; missing file -> 404.
        st, _, body = _http(srv, "GET", "/favicon.ico")
        assert "204" in st and body == b""
        st, _, _ = _http(srv, "GET", "/missing.js")
        assert "404" in st
        st, _, _ = _http(srv, "GET", "/data/missing.gz")
        assert "404" in st

        # Traversal & symlink escape -> 403; null byte -> 400.
        for bad in ("/../secret.txt", "/%2e%2e/secret.txt",
                    "/js/%2e%2e/%2e%2e/secret.txt", "/%2e%2e%2fsecret.txt",
                    "/..\\secret.txt", "/escape.txt",
                    "/data/../secret.txt", "/data/%2e%2e/secret.txt",
                    "/data/escape.txt"):
            st, _, body = _http(srv, "GET", bad)
            assert "403" in st, (bad, st)
            assert b"TOP_SECRET" not in body
        st, _, _ = _http(srv, "GET", "/index.html%00.js")
        assert "400" in st

        # /recordings traversal stays 404 (matches tests/test_recording.py).
        st, _, _ = _http(srv, "GET", "/recordings/../secret.txt")
        assert "404" in st
        st, _, _ = _http(srv, "GET", "/recordings/nope/meta")
        assert "404" in st

        # Methods.
        st, _, _ = _http(srv, "POST", "/")
        assert "405" in st
        st, hdr, _ = _http(srv, "OPTIONS", "/api/health")
        assert "204" in st and "HEAD" in hdr["access-control-allow-methods"]

        # Disabled web_dir / demo_dir -> 404.
        srv_off = PreviewServer(rig_calib="", recordings_dir=recs,
                                web_dir="", demo_dir="", scene_sync=False)
        assert "404" in _http(srv_off, "GET", "/")[0]
        assert "404" in _http(srv_off, "GET", "/data/calibration.json")[0]
        print("static HTTP + ranges + traversal: OK")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_cpr1_sidecar_calib_and_meta_endpoint():
    root = tempfile.mkdtemp()
    try:
        recs = os.path.join(root, "recs")
        rig_path = os.path.join(root, "rig_calib.json")
        R1 = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
        calibration.save_rig_calib(rig_path, {
            0: {"R": np.eye(3), "t": [0.0, 1.2, 2.0], "rms": 0.0, "pairs": 10},
            1: {"R": R1, "t": [1.5, 1.2, 0.0], "rms": 0.002, "pairs": 12},
        }, tier="fine", ref=0)

        srv = PreviewServer(rig_calib=rig_path, wire="cpv3",
                            recordings_dir=recs, scene_sync=False)
        # Sensor 0 known before recording starts.
        srv._handle_node_control("calib", {
            "sensor_id": 0, "width": 640, "height": 576,
            "fx": 504.0, "fy": 505.0, "cx": 320.0, "cy": 288.0,
            "dist": (0.1, 0.2, 0.001, 0.002, 0.0, 0.0, 0.0, 0.0),
        })
        srv._on_browser_command({"cmd": "record_start", "name": "cpv3-take"})
        srv._recorder.add_frame(_cpv3_payload(0, 0))

        # Sensor 1 arrives mid-take with CCAL + CEXT + CCLR.
        srv._handle_node_control("calib", {
            "sensor_id": 1, "width": 320, "height": 288,
            "fx": 252.0, "fy": 252.5, "cx": 160.0, "cy": 144.0,
            "dist": (0.0,) * 8,
        })
        srv._handle_node_control("extrinsic", {
            "sensor_id": 1,
            "R": (1.0, 0.0, 0.0, 0.0, 0.998, -0.06, 0.0, 0.06, 0.998),
            "t": (0.032, 0.0, 0.0),
        })
        srv._handle_node_control("color_calib", {
            "sensor_id": 1, "width": 320, "height": 288,
            "fx": 252.0, "fy": 252.5, "cx": 160.0, "cy": 144.0,
            "dist": (0.0,) * 8,
            "R": (1, 0, 0, 0, 1, 0, 0, 0, 1), "t": (0, 0, 0),
        })
        # Also mix a CPV2 frame (e.g. calibration fallback) to check sorting.
        xyz = np.array([[0.0, 1.0, -1.5]], dtype=np.float32)
        srv._recorder.add_frame(build_message(1, 1, xyz, fmt="cpv2"))
        srv._recorder.add_frame(_cpv3_payload(1, 2))
        srv._on_browser_command({"cmd": "record_stop"})
        # Double stop is safe.
        assert srv._recorder.stop() is None

        # No leftover .tmp files from atomic sidecar write.
        names = os.listdir(recs)
        assert not any(".tmp." in n for n in names), names

        items = recording.list_recordings(recs)
        assert len(items) == 1
        rec_id = items[0]["id"]

        # Binary header is CPR2 v2 with zlib GOP flag + Seek Index in sidecar.
        cpr_bytes = open(os.path.join(recs, rec_id + ".cpr"), "rb").read()
        magic, ver, flags = struct.unpack_from("<4sHH", cpr_bytes, 0)
        assert (magic, ver, flags) == (b"CPR2", 2, 1)

        # GET /recordings/<id>/meta matches sidecar and list_recordings item.
        st, hdr, body = _http(srv, "GET", "/recordings/%s/meta" % rec_id)
        assert "200" in st and hdr["content-type"] == "application/json"
        meta = json.loads(body.decode("utf-8"))
        assert meta == items[0]
        assert meta["format"] == "CPR2" and meta["seek_index"]
        assert meta["calib_offset"] == 32 and meta["calib_len"] > 0
        assert meta["wire_formats"] == ["CPV2", "CPV3"]
        assert meta["rig_poses"]["tier"] == "fine"
        assert set(meta["calibrations"].keys()) == {"0", "1"}
        assert meta["calibrations"]["0"]["extrinsic"] is None
        assert meta["calibrations"]["1"]["extrinsic"]["t"][0] > 0.03
        assert meta["calibrations"]["1"]["color"]["w"] == 320
        assert meta["calibrations"]["1"]["rig"] is not None

        # Range 206 on .cpr download.
        st, hdr, body = _http(srv, "GET", "/recordings/%s" % rec_id,
                              {"Range": "bytes=0-7"})
        assert "206" in st and body == cpr_bytes[:8]
        assert hdr["accept-ranges"] == "bytes"
        assert hdr["content-range"] == "bytes 0-7/%d" % len(cpr_bytes)
        print("CPR1 sidecar + /meta + Range: OK")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_relay_state_and_node_status_lifecycle():
    root = tempfile.mkdtemp()
    try:
        srv = PreviewServer(rig_calib="", wire="cpv3",
                            recordings_dir=root,
                            avatars_dir=os.path.join(root, "avatars"),
                            scene_sync=False)

        # Connect viewer 1 over real WS handshake.
        v1_cli, v1_srv = socket.socketpair()
        t_v1 = threading.Thread(target=srv._serve_client,
                                args=(v1_srv, ("127.0.0.1", 0)), daemon=True)
        t_v1.start()
        v1 = _BufferedWsClient(v1_cli)
        v1.handshake()

        # Initial greeting includes relay_state with EMPTY settings (no defaults).
        m1 = v1.read_json()
        m2 = v1.read_json()
        m3 = v1.read_json()
        by_type = {m["type"]: m for m in (m1, m2, m3)}
        assert by_type["relay_state"] == {
            "type": "relay_state", "wire": "cpv3", "sensors": [], "settings": {}}
        assert by_type["recordings"] == {"type": "recordings", "items": []}
        assert by_type["avatars"] == {"type": "avatars", "items": []}

        # Latch commands: only observed keys are stored.
        v1.send_json({"cmd": "set_ir", "enabled": True})
        rs = v1.read_json()
        assert rs["type"] == "relay_state"
        assert rs["settings"] == {"ir": {"enabled": True}}  # no invented gamma

        v1.send_json({"cmd": "set_ir", "enabled": True, "gamma": 1.4})
        rs = v1.read_json()
        assert rs["settings"]["ir"] == {"enabled": True, "gamma": 1.4}

        # Turning IR off keeps previously observed gamma; NaN gamma ignored.
        v1.send_json({"cmd": "set_ir", "enabled": False, "gamma": "nan"})
        rs = v1.read_json()
        assert rs["settings"]["ir"] == {"enabled": False, "gamma": 1.4}

        v1.send_json({"cmd": "set_bg_margin", "mm": 75})
        assert v1.read_json()["settings"]["bg_margin_mm"] == 75
        v1.send_json({"cmd": "set_denoise", "min_neighbors": 3})
        assert v1.read_json()["settings"]["denoise"] == 3
        v1.send_json({"cmd": "set_erode", "px": 2})
        assert v1.read_json()["settings"]["erode_px"] == 2
        v1.send_json({"cmd": "set_texture", "enabled": True, "quality": 90})
        assert v1.read_json()["settings"]["texture"] == {
            "enabled": True, "quality": 90}
        v1.send_json({"cmd": "set_camera", "depth_mode": "NFOV_UNBINNED"})
        assert v1.read_json()["settings"]["camera"] == {
            "depth_mode": "NFOV_UNBINNED"}
        v1.send_json({"cmd": "set_camera", "fps": 15, "depth_mode": "BOGUS"})
        assert v1.read_json()["settings"]["camera"] == {
            "depth_mode": "NFOV_UNBINNED", "fps": 15}

        # Connect a node for sensor 0 and send CCAL + CSTA bg_captured.
        n_srv, n_cli = socket.socketpair()
        t_n = threading.Thread(target=srv._serve_node,
                               args=(n_srv, ("127.0.0.1", 0)), daemon=True)
        t_n.start()
        n_cli.sendall(encode_calib(0, 640, 576, 500.0, 500.0, 320.0, 288.0))
        n_cli.sendall(encode_status(0, STATUS_BG_CAPTURED))

        got = [v1.read_json() for _ in range(4)]
        assert got[0] == {"type": "node_status", "sensor": 0, "event": "connected"}
        assert got[1]["type"] == "relay_state" and got[1]["sensors"] == [0]
        assert got[2]["type"] == "sensor_calib" and got[2]["sensor"] == 0
        assert got[3] == {"type": "node_status", "sensor": 0, "event": "bg_captured"}
        assert srv._node_status == {0: "bg_captured"}

        # /api/health reports connected sensor 0.
        _, _, hbody = _http(srv, "GET", "/api/health")
        assert json.loads(hbody)["sensors"] == [0]

        # Overlapping reconnect for sensor 0: closing old conn must NOT emit
        # disconnected while new conn still serves sensor 0.
        n2_srv, n2_cli = socket.socketpair()
        t_n2 = threading.Thread(target=srv._serve_node,
                                args=(n2_srv, ("127.0.0.1", 0)), daemon=True)
        t_n2.start()
        n2_cli.sendall(encode_calib(0, 640, 576, 500.0, 500.0, 320.0, 288.0))
        assert v1.read_json()["type"] == "sensor_calib"
        n_cli.shutdown(socket.SHUT_WR)
        t_n.join(timeout=2.0)
        n_cli.close()
        assert srv._connected_sensors() == [0]

        # Now disconnect the second conn -> disconnected + relay_state sensors=[],
        # while cached bg_captured is NOT stomped!
        n2_cli.shutdown(socket.SHUT_WR)
        t_n2.join(timeout=2.0)
        n2_cli.close()
        d1 = v1.read_json()
        d2 = v1.read_json()
        assert d1 == {"type": "node_status", "sensor": 0, "event": "disconnected"}
        assert d2["type"] == "relay_state" and d2["sensors"] == []
        assert srv._node_status == {0: "bg_captured"}

        # New viewer 2 connects: receives cached bg_captured (NOT connected or
        # disconnected) and the full latched relay_state.
        v2_cli, v2_srv = socket.socketpair()
        t_v2 = threading.Thread(target=srv._serve_client,
                                args=(v2_srv, ("127.0.0.1", 0)), daemon=True)
        t_v2.start()
        v2 = _BufferedWsClient(v2_cli)
        v2.handshake()
        greet = [v2.read_json() for _ in range(5)]
        types = [m["type"] for m in greet]
        assert types == ["sensor_calib", "node_status", "relay_state", "recordings", "avatars"], types
        assert greet[1] == {"type": "node_status", "sensor": 0, "event": "bg_captured"}
        assert greet[2]["settings"]["bg_margin_mm"] == 75
        assert greet[2]["settings"]["texture"] == {"enabled": True, "quality": 90}

        # fps-only set_camera keeps bg_captured; grid-changing set_camera clears it.
        srv._on_browser_command({"cmd": "set_camera", "fps": 30})
        assert srv._node_status == {0: "bg_captured"}
        srv._on_browser_command({"cmd": "set_camera", "depth_mode": "NFOV_2X2BINNED"})
        assert srv._node_status == {}

        # Duplicate command does not emit another relay_state.
        seen = []
        srv._broadcast_text = seen.append
        srv._on_browser_command({"cmd": "set_erode", "px": 2})
        assert seen == []

        v1.close()
        v2.close()
        t_v1.join(timeout=2.0)
        t_v2.join(timeout=2.0)
        print("relay_state + node_status lifecycle: OK")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_sensor_calib_rebroadcast_on_rig_changes():
    root = tempfile.mkdtemp()
    try:
        rig_path = os.path.join(root, "rig_calib.json")
        srv = PreviewServer(rig_calib=rig_path, wire="cpv3",
                            recordings_dir=root, scene_sync=False)
        msgs = []
        srv._broadcast_text = msgs.append

        for sid in (0, 2):
            srv._handle_node_control("calib", {
                "sensor_id": sid, "width": 640, "height": 576,
                "fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 288.0,
            })
        msgs.clear()

        # Write rig_calib.json and reload -> rig_poses + sensor_calib for 0 and 2.
        calibration.save_rig_calib(rig_path, {
            0: {"R": np.eye(3), "t": [0.0, 1.0, 0.0], "rms": 0.0, "pairs": 5},
            2: {"R": np.eye(3), "t": [2.0, 1.0, 0.0], "rms": 0.001, "pairs": 5},
        }, tier="fine", ref=0)
        srv._on_browser_command({"cmd": "reload_rig_calib"})
        assert [m["type"] for m in msgs] == [
            "rig_poses", "sensor_calib", "sensor_calib"]
        assert [m["sensor"] for m in msgs[1:]] == [0, 2]
        assert msgs[2]["rig"]["t"] == [2.0, 1.0, 0.0]
        assert len(msgs[2]["rig"]["R"]) == 9

        # Clear rig -> rig_poses (empty) + sensor_calib with rig=None for 0 and 2.
        msgs.clear()
        srv._on_browser_command({"cmd": "clear_rig_calib"})
        assert [m["type"] for m in msgs] == [
            "rig_poses", "sensor_calib", "sensor_calib"]
        assert msgs[0]["sensors"] == {}
        assert msgs[1]["rig"] is None and msgs[2]["rig"] is None

        # External file removal detected by _load_rig_calib also rebroadcasts.
        calibration.save_rig_calib(rig_path, {
            0: {"R": np.eye(3), "t": [0.0, 0.5, 0.0], "rms": 0.0, "pairs": 3},
        }, tier="rough", ref=0)
        srv._load_rig_calib(announce=True, force=True)
        msgs.clear()
        os.remove(rig_path)
        srv._load_rig_calib(announce=True)
        assert [m["type"] for m in msgs] == [
            "rig_poses", "sensor_calib", "sensor_calib"]
        assert msgs[1]["rig"] is None
        print("sensor_calib rig-change rebroadcast: OK")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_cli_defaults_vs_api_defaults():
    srv = PreviewServer(rig_calib="", scene_sync=False)
    assert srv.wire_format == "cpv1"
    assert srv.web_dir is None and srv.demo_dir is None

    ap = ps._build_arg_parser()
    args = ap.parse_args([])
    assert args.wire == "cpv4"
    web_dir, demo_dir = ps._resolve_static_dirs(args.web_dir, args.demo_dir)
    repo_web = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web")
    if os.path.isdir(repo_web):
        assert web_dir == repo_web
        if os.path.isdir(os.path.join(repo_web, "data")):
            assert demo_dir == os.path.join(repo_web, "data")
    args_off = ap.parse_args(["--web-dir", "", "--demo-dir", ""])
    assert ps._resolve_static_dirs(args_off.web_dir, args_off.demo_dir) == (
        None, None)
    print("CLI vs API defaults: OK")


def test_http_keepalive_etag_304_and_immutable_cache():
    """HTTP/1.1 Keep-Alive serves multiple sequential requests on one socket,
    completed recordings emit immutable Cache-Control + ETag + 304 Not Modified,
    while /api/health, /recordings list, /meta, and web static stay no-cache."""
    root = tempfile.mkdtemp()
    try:
        web = os.path.join(root, "web")
        recs = os.path.join(root, "recs")
        os.makedirs(web)
        os.makedirs(recs)
        with open(os.path.join(web, "index.html"), "wb") as f:
            f.write(b"<h1>hi</h1>")

        srv = PreviewServer(rig_calib="", wire="cpv3", recordings_dir=recs,
                            web_dir=web, scene_sync=False)
        srv.http_keepalive_timeout = 2.0

        # Create one completed take (with sidecar) and one active take (no sidecar).
        srv._recorder.start(name="done")
        srv._recorder.add_frame(_cpv3_payload(0, 0))
        done_meta = srv._recorder.stop()
        done_id = done_meta["id"]
        cpr_bytes = open(os.path.join(recs, done_id + ".cpr"), "rb").read()

        srv._recorder.start(name="active")
        srv._recorder.add_frame(_cpv3_payload(0, 1))
        active_id = srv._recorder.status()["id"]

        cli, s_conn = socket.socketpair()
        t = threading.Thread(target=srv._serve_client,
                             args=(s_conn, ("127.0.0.1", 0)))
        t.start()
        cli.settimeout(3.0)
        buf = bytearray()

        # 1. GET /api/health (Keep-Alive default in HTTP/1.1, no-cache)
        cli.sendall(b"GET /api/health HTTP/1.1\r\nHost: localhost\r\n\r\n")
        st, hdr, body = _read_one_http_response(cli, buf)
        assert "200" in st and hdr["connection"] == "keep-alive"
        assert hdr["cache-control"] == "no-cache"
        assert json.loads(body)["ok"] is True

        # 2. Same socket: GET / (static web stays no-cache)
        cli.sendall(b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n")
        st, hdr, body = _read_one_http_response(cli, buf)
        assert "200" in st and body == b"<h1>hi</h1>"
        assert hdr["cache-control"] == "no-cache"
        assert hdr["connection"] == "keep-alive"

        # 3. Same socket: GET /recordings (list stays no-cache)
        cli.sendall(b"GET /recordings HTTP/1.1\r\nHost: localhost\r\n\r\n")
        st, hdr, _ = _read_one_http_response(cli, buf)
        assert "200" in st and hdr["cache-control"] == "no-cache"

        # 4. Same socket: GET /recordings/<done_id>/meta (meta stays no-cache)
        cli.sendall(("GET /recordings/%s/meta HTTP/1.1\r\nHost: localhost\r\n\r\n"
                     % done_id).encode("ascii"))
        st, hdr, _ = _read_one_http_response(cli, buf)
        assert "200" in st and hdr["cache-control"] == "no-cache"

        # 5. Same socket: GET /recordings/<done_id> -> immutable + ETag
        cli.sendall(("GET /recordings/%s HTTP/1.1\r\nHost: localhost\r\n\r\n"
                     % done_id).encode("ascii"))
        st, hdr, body = _read_one_http_response(cli, buf)
        assert "200" in st and body == cpr_bytes
        assert "immutable" in hdr["cache-control"]
        assert "max-age=31536000" in hdr["cache-control"]
        etag = hdr.get("etag")
        assert etag and etag.startswith('"') and etag.endswith('"'), hdr

        # 6. Same socket: conditional GET with If-None-Match -> 304 Not Modified
        cli.sendall(("GET /recordings/%s HTTP/1.1\r\nHost: localhost\r\n"
                     "If-None-Match: %s\r\n\r\n" % (done_id, etag)).encode("ascii"))
        st, hdr, body = _read_one_http_response(cli, buf)
        assert "304" in st and body == b""
        assert hdr["etag"] == etag
        assert "immutable" in hdr["cache-control"]
        assert hdr["connection"] == "keep-alive"

        # 7. Same socket: Range 206 on completed take
        cli.sendall(("GET /recordings/%s HTTP/1.1\r\nHost: localhost\r\n"
                     "Range: bytes=0-7\r\n\r\n" % done_id).encode("ascii"))
        st, hdr, body = _read_one_http_response(cli, buf)
        assert "206" in st and body == cpr_bytes[:8]
        assert hdr["etag"] == etag

        # 8. Same socket: in-progress recording stays no-cache (no ETag)
        cli.sendall(("GET /recordings/%s HTTP/1.1\r\nHost: localhost\r\n\r\n"
                     % active_id).encode("ascii"))
        st, hdr, _ = _read_one_http_response(cli, buf)
        assert "200" in st and hdr["cache-control"] == "no-cache"
        assert "etag" not in hdr

        # 9. Final request with Connection: close -> server closes socket cleanly
        cli.sendall(b"GET /api/health HTTP/1.1\r\nHost: localhost\r\n"
                    b"Connection: close\r\n\r\n")
        st, hdr, _ = _read_one_http_response(cli, buf)
        assert "200" in st and hdr["connection"] == "close"
        assert cli.recv(16) == b"", "server did not close after Connection: close"

        cli.close()
        t.join(timeout=2.0)
        srv._recorder.stop()
        print("HTTP Keep-Alive + ETag/304 + immutable cache: OK")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_set_rotation_persistence_replay_and_display_rig():
    """set_rotation validates, persists to sensor_rotations.json, replays on
    node connect, keeps sensor_calib.rig None, rotates uncalibrated CPV1/pose
    without marking SkeletonFuser registered or polluting calibration, survives
    clear_rig_calib, and removes the file when reset to 'auto'."""
    root = tempfile.mkdtemp()
    try:
        rig_path = os.path.join(root, "rig_calib.json")
        rot_path = os.path.join(root, "sensor_rotations.json")
        srv = PreviewServer(rig_calib=rig_path, wire="cpv1",
                            recordings_dir=root, scene_sync=False)
        msgs = []
        srv._broadcast_text = msgs.append
        direct = []
        srv._send_text = lambda conn, obj: direct.append(obj)

        srv._handle_node_control("calib", {
            "sensor_id": 0, "width": 640, "height": 576,
            "fx": 500.0, "fy": 500.0, "cx": 320.0, "cy": 288.0,
        })
        msgs.clear()

        # Invalid rotation -> cmd_error, no file written.
        srv._on_browser_command({"cmd": "set_rotation", "sensor": 0, "rotation": 45},
                                conn=object())
        assert direct and direct[-1]["type"] == "cmd_error", direct
        assert not os.path.exists(rot_path)

        # Valid manual rotation -> sensor_calib (rig stays None) + relay_state + persisted.
        srv._on_browser_command({"cmd": "set_rotation", "sensor": 0, "rotation": 90})
        assert [m["type"] for m in msgs] == ["sensor_calib", "relay_state"], msgs
        assert msgs[0]["rotation"] == 90 and msgs[0]["rotation_mode"] == 90
        assert msgs[0]["rig"] is None
        assert msgs[1]["settings"]["rotations"] == {"0": 90}
        assert os.path.exists(rot_path)

        # Reloading a fresh server restores sensor_rotations.json.
        srv2 = PreviewServer(rig_calib=rig_path, wire="cpv3",
                             recordings_dir=root, scene_sync=False)
        assert srv2._relay_state_message()["settings"]["rotations"] == {"0": 90}

        # Node connect replays latched set_rotation.
        n_cli, n_srv = socket.socketpair()
        t_node = threading.Thread(target=srv2._serve_node,
                                  args=(n_srv, ("127.0.0.1", 0)), daemon=True)
        t_node.start()
        try:
            n_cli.settimeout(2.0)
            replayed = control.read_command(n_cli)
            assert replayed == {"cmd": "set_rotation", "sensor": 0, "rotation": 90}, replayed
        finally:
            n_cli.close()
            t_node.join(timeout=2.0)

        # _on_pose rotates outgoing joints via _display_rig, keeps registered=False,
        # and feeds RAW joints to calib_session.
        fuser_calls = []
        srv._skeleton_fuser.add = lambda sid, now, j, registered=False: (
            fuser_calls.append((sid, registered, j)))
        raw_fed = []
        orig_feed = calib_session.feed_joints
        calib_session.feed_joints = lambda s, sid, now, j: raw_fed.append(j)
        try:
            msgs.clear()
            srv._ray_table(0, 640, 576)
            # Pixel right of center (u=570, v=288) at z=2m -> raw view (+1, 0, -2).
            # Rolled 90 CW (R_z(-90)) -> display (0, -1, -2).
            srv._on_pose({"sensor_id": 0, "timestamp_ns": 1,
                          "keypoints": [(0, 570.0, 288.0, 2.0, 0.9)]})
        finally:
            calib_session.feed_joints = orig_feed
        assert raw_fed and abs(raw_fed[0][0][1][0] - 1.0) < 0.02
        assert fuser_calls and fuser_calls[0][1] is False
        sk = [m for m in msgs if m["type"] == "skeleton"][0]
        jx, jy, jz = sk["joints"]["0"][:3]
        assert abs(jx) < 0.02 and abs(jy + 1.0) < 0.02 and abs(jz + 2.0) < 0.02, (jx, jy, jz)

        # clear_rig_calib preserves sensor_rotations.json.
        srv._on_browser_command({"cmd": "clear_rig_calib"})
        assert os.path.exists(rot_path)
        assert srv._effective_rotation(0) == 90

        # Resetting to 'auto' clears latched key and removes file; IMU drives auto.
        srv._handle_node_control("imu", {"sensor_id": 0, "gravity": (-1.0, 0.0, 0.0)})
        msgs.clear()
        srv._on_browser_command({"cmd": "set_rotation", "sensor": 0, "rotation": "auto"})
        assert not os.path.exists(rot_path)
        assert "rotations" not in srv._relay_state_message()["settings"]
        assert msgs[0]["rotation"] == 270 and msgs[0]["rotation_mode"] == "auto"
        print("set_rotation persistence/replay/display_rig: OK")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_calibrate_floor_seeded_and_imu_refresh():
    """calibrate_floor sends set_imu once=True and emits floor_y=0.0 + seeded."""
    root = tempfile.mkdtemp()
    try:
        rig_path = os.path.join(root, "rig_calib.json")
        srv = PreviewServer(rig_calib=rig_path, wire="cpv3",
                            recordings_dir=root, scene_sync=False)
        sent_nodes = []
        srv.send_to_nodes = lambda cmd: (sent_nodes.append(cmd) or 1)
        msgs = []
        srv._broadcast_text = msgs.append

        # Vertical 90 CW camera: floor lies at raw view x = +1.2 m.
        rng = np.random.RandomState(7)
        pts = np.column_stack([
            1.2 + rng.normal(scale=0.003, size=600),
            rng.uniform(-1.0, 1.0, 600),
            rng.uniform(-3.0, -1.0, 600),
        ]).astype(np.float32)
        srv._sensor_rotation[0] = 90
        calib_session.start_calibration(srv, {
            "cmd": "calibrate_floor",
            "seconds": 30.0,
            "seeds": {"0": [1.2, 0.0, -2.0]},
        })
        assert {"cmd": "set_imu", "once": True} in sent_nodes, sent_nodes
        session = srv._calib_session
        assert session is not None and session["seeds"] == {0: (1.2, 0.0, -2.0)}
        calib_session.feed_calibration(srv, 0, pts)
        calib_session.finish_calibration(srv, session)

        done = [m for m in msgs if m.get("type") == "calib_status" and m.get("state") == "done"]
        assert len(done) == 1, msgs
        assert done[0]["floor_y"] == 0.0 and done[0]["seeded"] is True
        assert done[0]["unsolved"] == []
        R, t = srv._rig[0]
        leveled = pts.dot(R.T) + t
        assert abs(float(np.median(leveled[:, 1]))) < 0.01
        print("calibrate_floor seeded + imu refresh: OK")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_rough_after_floor_preserves_y0():
    """Pick Floor followed by Rough Align (skeleton upgrade + repeated rough)
    must keep every camera's floor glued to y = 0 and persist floor_y/floor_sensors."""
    from node.sim_node import parse_pose
    root = tempfile.mkdtemp()
    try:
        rig_path = os.path.join(root, "rig_calib.json")
        srv = PreviewServer(rig_calib=rig_path, wire="cpv4",
                            recordings_dir=root, scene_sync=False)
        srv.send_to_nodes = lambda cmd: 2
        msgs = []
        srv._broadcast_text = msgs.append

        rng = np.random.RandomState(11)
        floor_w = np.column_stack([
            rng.uniform(-1.5, 1.5, 900),
            rng.normal(scale=0.003, size=900),
            rng.uniform(-1.5, 1.5, 900),
        ])
        poses = {
            0: parse_pose("0,0.0,1.4,2.2,-18,90"),
            1: parse_pose("115,1.8,1.25,-1.0,-15,-90"),
        }
        poses = {s: (np.array(R), np.array(t)) for s, (R, t) in poses.items()}
        raw_floors = {}
        seeds = {}
        for sid, (R_vw, t_vw) in poses.items():
            R_wv, t_wv = R_vw.T, -R_vw.T.dot(t_vw)
            raw_floors[sid] = (floor_w.dot(R_wv.T) + t_wv).astype(np.float32)
            seed_pt = R_wv.dot(np.array([0.0, 0.0, 0.0])) + t_wv
            seeds[str(sid)] = [float(seed_pt[0]), float(seed_pt[1]), float(seed_pt[2])]
            srv._sensor_rotation[sid] = 90 if sid == 0 else 270
            g = R_vw.T.dot([0.0, -1.0, 0.0])
            srv._sensor_gravity[sid] = (float(g[0]), float(g[1]), float(g[2]))

        # 1) Seeded floor calibration (Pick Floor)
        calib_session.start_calibration(srv, {
            "cmd": "calibrate_floor", "seconds": 30.0, "seeds": seeds,
        })
        sess = srv._calib_session
        for sid in (0, 1):
            calib_session.feed_calibration(srv, sid, raw_floors[sid])
        calib_session.finish_calibration(srv, sess)
        assert srv._rig_meta["tier"] == "floor"
        assert srv._rig_meta["floor_y"] == 0.0
        assert srv._rig_meta["floor_sensors"] == [0, 1]

        # 2) Rough Align (auto-upgrades to skeleton) — run TWICE to verify
        # repeated rough passes still preserve y = 0.
        joint_offsets = np.array([
            [0.0, 1.6, 0.0], [-0.2, 1.35, 0.0], [0.2, 1.35, 0.0],
            [-0.15, 0.9, 0.0], [0.15, 0.9, 0.0], [0.0, 0.45, 0.05],
        ])
        for run_idx in range(2):
            msgs.clear()
            calib_session.start_calibration(srv, {
                "cmd": "calibrate_rough", "seconds": 30.0, "min_joint_pairs": 40,
            })
            sess = srv._calib_session
            t0 = time.time()
            for k in range(25):
                tk = t0 + k * 0.03
                center = np.array([-0.5 + 0.04 * k, 0.0, -0.3 + 0.03 * (k % 8)])
                for sid, (R_vw, t_vw) in poses.items():
                    R_wv, t_wv = R_vw.T, -R_vw.T.dot(t_vw)
                    joints = []
                    for jid, off in enumerate(joint_offsets):
                        pw = center + off + rng.normal(scale=0.03, size=3)
                        joints.append((jid, R_wv.dot(pw) + t_wv, 0.9))
                    calib_session.feed_joints(srv, sid, tk, joints)
            calib_session.finish_calibration(srv, sess)

            done = [m for m in msgs
                    if m.get("type") == "calib_status" and m.get("state") == "done"]
            assert len(done) == 1, msgs
            assert done[0]["tier"] == "skeleton", done[0]
            assert done[0].get("floor_y") == 0.0, done[0]
            assert srv._rig_meta["floor_y"] == 0.0
            assert srv._rig_meta["floor_sensors"] == [0, 1]

            # Both sensors' floors stay glued to y = 0 AND subject aligns.
            test_w = np.array([0.1, 1.0, 0.2])
            mapped = {}
            for sid, (R_vw, t_vw) in poses.items():
                R, t = srv._rig[sid]
                fl = raw_floors[sid].dot(R.T) + t
                assert abs(float(np.median(fl[:, 1]))) < 0.01, (
                    "run %d sensor %d floor drifted to y=%.3f"
                    % (run_idx, sid, float(np.median(fl[:, 1]))))
                p_raw = R_vw.T.dot(test_w - t_vw)
                mapped[sid] = R.dot(p_raw) + t
            err = float(np.linalg.norm(mapped[1] - mapped[0]))
            assert err < 0.08, "run %d inter-sensor err=%.3f m" % (run_idx, err)
            # Capture volume center between the cameras is anchored near (0, 0) XZ.
            R0, t0 = srv._rig[0]
            R1, t1 = srv._rig[1]
            # The cameras' viewing rays converge near (0, 0) XZ (not at K0=[0,0]).
            assert float(np.hypot(t0[0], t0[2])) > 0.5, (t0, t1)
            f0 = R0.dot([0.0, 0.0, -1.0])
            d0 = -t0[0] * f0[0] - t0[2] * f0[2]
            assert d0 > 0.5, (t0, f0)
        print("rough after floor preserves y=0: OK")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    test_static_http_and_ranges()
    test_cpr1_sidecar_calib_and_meta_endpoint()
    test_relay_state_and_node_status_lifecycle()
    test_sensor_calib_rebroadcast_on_rig_changes()
    test_cli_defaults_vs_api_defaults()
    test_http_keepalive_etag_304_and_immutable_cache()
    test_set_rotation_persistence_replay_and_display_rig()
    test_calibrate_floor_seeded_and_imu_refresh()
    test_rough_after_floor_preserves_y0()
    print("all relay modern tests passed")
