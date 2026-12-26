"""
CPR2 seekable GOP container tests (Phase 2 locked contract).

Covers:
  - Byte-exact CPR2 32B header, embedded calib JSON at offset 32, 4-byte
    aligned zlib-1 GOPs, 16B <dII> frame records + 4-byte aligned payloads,
    trailing Seek Index (K * 24B <dQIHH>), and 24B 2RPC Footer with CRC32.
  - Bundle-aligned 1.0 s GOP boundaries (multi-sensor bundle never split).
  - HTTP /recordings/<id>/meta sidecar seek_index + HTTP 206 Range single-GOP
    fetch & decode.
  - CRC32 corruption detection.
  - CPR1 backward compatibility + convert_cpr1_to_cpr2() (both verbatim and
    CPV4 re-encode) without touching original files.

Run: python3 -m tests.test_cpr2
"""

import json
import os
import shutil
import socket
import struct
import sys
import tempfile
import threading
import time
import zlib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from central import preview_server as ps, recording, wire_preview as wp
from protocol import rvl


def _cpv4_frame(sid, fid, seed=0):
    w, h = 32, 24
    rng = np.random.RandomState(seed + sid * 100 + fid)
    d = np.zeros((h, w), dtype=np.uint16)
    d[4:20, 6:26] = rng.randint(1200, 2200, (16, 20), dtype=np.uint16)
    d_rvl = rvl.compress(d)
    rgb = rng.randint(0, 255, (int(np.count_nonzero(d)), 3), dtype=np.uint8).tobytes()
    return wp.build_message_v4(
        sensor_id=sid, frame_id=fid, depth_bytes=d_rvl,
        grid_w=w, grid_h=h, count=int(np.count_nonzero(d)),
        depth_rvl=True, color_bytes=rgb, color_jpeg=False,
        gravity=(0.0, -1.0, 0.0),
    )


def _http_req(server, method, path, headers=None):
    cli, srv = socket.socketpair()
    t = threading.Thread(target=server._serve_client,
                         args=(srv, ("127.0.0.1", 0)))
    t.start()
    lines = ["%s %s HTTP/1.1" % (method, path), "Host: localhost",
             "Connection: close"]
    if headers:
        for k, v in headers.items():
            lines.append("%s: %s" % (k, v))
    cli.sendall(("\r\n".join(lines) + "\r\n\r\n").encode("ascii"))
    chunks = []
    cli.settimeout(3.0)
    while True:
        c = cli.recv(65536)
        if not c:
            break
        chunks.append(c)
    cli.close()
    t.join(timeout=3.0)
    raw = b"".join(chunks)
    head, body = raw.split(b"\r\n\r\n", 1)
    hl = head.decode("latin-1").split("\r\n")
    hdrs = {}
    for line in hl[1:]:
        k, v = line.split(":", 1)
        hdrs[k.strip().lower()] = v.strip()
    return hl[0], hdrs, body


def test_cpr2_binary_contract_gops_alignment_and_crc():
    d = tempfile.mkdtemp()
    try:
        rec = recording.TakeRecorder(d, fmt="CPR2", gop_ms=500, compress_gops=True)
        calibs = {"0": {"type": "sensor_calib", "sensor": 0, "depth": {"w": 32, "h": 24}}}
        rig = {"type": "rig_poses", "tier": "fine", "ref": 0, "sensors": {}}
        rec.start(name="cpr2-spec", calibrations=calibs, rig_poses=rig)

        # Feed 3 bundles across 1.2 s (2+ GOPs at gop_ms=500) with 2 sensors each.
        base_ns = int(time.time() * 1e9)
        sent = []
        for b_idx, dt_ms in enumerate((0, 250, 520, 800, 1080)):
            ts = base_ns + dt_ms * 1_000_000
            for sid in (0, 1):
                p = _cpv4_frame(sid, b_idx)
                rec.add_frame(p, timestamp_ns=ts + sid * 1_000_000)
                sent.append(p)
        final = rec.stop()
        assert final["format"] == "CPR2" and final["version"] == 2
        assert final["frames"] == len(sent)
        assert final["sensors"] == [0, 1]
        assert final["wire_formats"] == ["CPV4"]
        assert final["calib_offset"] == 32 and final["calib_len"] > 0
        assert len(final["seek_index"]) >= 2, final["seek_index"]

        path = os.path.join(d, final["id"] + ".cpr")
        raw = open(path, "rb").read()
        assert len(raw) == final["bytes"]

        # Verify 32-byte Header
        (magic, ver, flags, gop_ms, n_sens,
         calib_off, calib_len, res) = struct.unpack_from("<4sHHIIQII", raw, 0)
        assert magic == b"CPR2" and ver == 2 and flags == 1
        assert gop_ms == 500 and n_sens == 2
        assert calib_off == 32 and calib_len == final["calib_len"] and res == 0

        # Verify embedded Calib JSON parses cleanly
        calib_obj = json.loads(raw[calib_off:calib_off + calib_len].decode("utf-8"))
        assert calib_obj["sensors"] == [0, 1]
        assert calib_obj["wire_formats"] == ["CPV4"]
        assert "0" in calib_obj["calibrations"]

        # Verify 24-byte Footer + CRC32 over Seek Index
        idx_off, idx_len, num_gops, fmagic, crc = struct.unpack_from(
            "<QII4sI", raw, len(raw) - 24)
        assert fmagic == b"2RPC"
        assert num_gops == len(final["seek_index"])
        assert idx_len == num_gops * 24
        assert idx_off % 4 == 0
        idx_bytes = raw[idx_off:idx_off + idx_len]
        assert (zlib.crc32(idx_bytes) & 0xFFFFFFFF) == crc

        # Verify each GOP starts 4-byte aligned, is valid zlib, has 4-byte aligned
        # frame records, and never splits a 2-sensor bundle across GOPs!
        total_nf = 0
        for e in final["seek_index"]:
            assert e["offset"] % 4 == 0
            assert e["flags"] == 1
            assert e["frames"] % 2 == 0, "bundle split across GOP: %r" % (e,)
            total_nf += e["frames"]
            uncomp = zlib.decompress(raw[e["offset"]:e["offset"] + e["len"]])
            # Check inner 4-byte alignment of every frame record
            off = 0
            cnt = 0
            while off < len(uncomp):
                assert off % 4 == 0
                _t, plen, fres = struct.unpack_from("<dII", uncomp, off)
                assert fres == 0
                off += 16
                assert off % 4 == 0
                off += plen + ((4 - (plen & 3)) & 3)
                cnt += 1
            assert cnt == e["frames"]
        assert total_nf == len(sent)

        # Round-trip via read_take() matches verbatim
        got = [p for _t, p in recording.read_take(path)]
        assert got == sent

        # HTTP /meta + Range fetch of GOP 1 decodes cleanly!
        srv = ps.PreviewServer(rig_calib="", recordings_dir=d, scene_sync=False)
        st, _h, body = _http_req(srv, "GET", "/recordings/%s/meta" % final["id"])
        assert "200" in st
        meta = json.loads(body.decode("utf-8"))
        assert meta["format"] == "CPR2" and meta["seek_index"] == final["seek_index"]
        gop1 = meta["seek_index"][1]
        st, hdr, gbody = _http_req(
            srv, "GET", "/recordings/%s" % final["id"],
            {"Range": "bytes=%d-%d" % (gop1["offset"], gop1["offset"] + gop1["len"] - 1)})
        assert "206" in st and len(gbody) == gop1["len"]
        assert "immutable" in hdr["cache-control"]
        gop1_frames = list(recording.iter_cpr2_gop(gbody, gop1["flags"]))
        assert len(gop1_frames) == gop1["frames"]

        # Corrupting 1 byte in Seek Index fails CRC check cleanly
        corrupt = bytearray(raw)
        corrupt[idx_off] ^= 0x01
        bad_path = os.path.join(d, "bad_crc.cpr")
        with open(bad_path, "wb") as f:
            f.write(corrupt)
        try:
            recording.read_cpr2_info(bad_path)
            assert False, "corrupt CRC accepted"
        except ValueError as exc:
            assert "CRC" in str(exc)
        print("cpr2 binary contract + GOP alignment + HTTP Range + CRC: OK")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_convert_cpr1_to_cpr2_and_cpr1_compat():
    d = tempfile.mkdtemp()
    try:
        # Write a CPR1 take (explicit fmt='CPR1') and verify read_take + converter
        rec1 = recording.TakeRecorder(d, fmt="CPR1")
        rec1.start(name="legacy-cpr1")
        w, h = 32, 24
        depth = np.zeros((h, w), dtype=np.uint16)
        depth[4:20, 6:26] = 1500
        valid = depth != 0
        rgb = np.full((int(valid.sum()), 3), 180, dtype=np.uint8)
        idx = np.flatnonzero(valid).astype(np.uint32)
        p_v3 = wp.build_message_v3(0, 1, depth[valid], w, h, idx, 1, 1, rgb=rgb)
        for i in range(4):
            rec1.add_frame(p_v3)
            time.sleep(0.005)
        m1 = rec1.stop()
        assert m1["format"] == "CPR1"
        src = os.path.join(d, m1["id"] + ".cpr")
        assert len(list(recording.read_take(src))) == 4

        # Convert verbatim (CPV3 inside CPR2)
        dst_v3 = os.path.join(d, "conv_v3.cpr")
        m2 = recording.convert_cpr1_to_cpr2(src, dst_v3, reencode_cpv4=False)
        assert m2["format"] == "CPR2" and m2["frames"] == 4
        assert m2["wire_formats"] == ["CPV3"]
        assert [p for _, p in recording.read_take(dst_v3)] == [p_v3] * 4

        # Convert with CPV4 re-encode (RVL + JPEG/RGB inside CPR2)
        dst_v4 = os.path.join(d, "conv_v4.cpr")
        m4 = recording.convert_cpr1_to_cpr2(src, dst_v4, reencode_cpv4=True,
                                            write_meta=True)
        assert m4["format"] == "CPR2" and m4["frames"] == 4
        assert m4["wire_formats"] == ["CPV4"]
        frames_v4 = list(recording.read_take(dst_v4))
        assert len(frames_v4) == 4 and all(p[:4] == b"CPV4" for _, p in frames_v4)
        assert os.path.isfile(os.path.join(d, "conv_v4.json"))
        # Source CPR1 file untouched!
        assert os.path.isfile(src) and open(src, "rb").read(4) == b"CPR1"
        print("convert_cpr1_to_cpr2 + CPR1 backward compat: OK")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_cpr2_gop_keeps_same_frame_id_together():
    """When K0's NTP clock sits +9 ms ahead of K1/K2 across a GOP boundary,
    TakeRecorder keeps all sensors of the same hardware frame_id in the SAME GOP."""
    d = tempfile.mkdtemp()
    try:
        rec = recording.TakeRecorder(d, fmt="CPR2", gop_ms=200)
        rec.start(name="gop-fid-grouping")
        w, h = 16, 16
        depth = np.zeros((h, w), dtype=np.uint16)
        depth[4:12, 4:12] = 1400
        rvl_bytes = rvl.compress(depth)
        base_ns = int(time.time() * 1e9)
        # 24 frames at 33.333 ms cadence (~800 ms, ~4 GOPs of 200 ms).
        # Sensor 1 & 2 arrive at t_ns; Sensor 0 arrives at t_ns + 9 ms on SAME frame_id!
        for i in range(24):
            fid = 100 + i
            t_ns = base_ns + i * 33_333_333
            for sid, skew_ns in ((1, 0), (2, 200_000), (0, 9_000_000)):
                payload = wp.build_message_v4(
                    sensor_id=sid, frame_id=fid, depth_bytes=rvl_bytes,
                    grid_w=w, grid_h=h, count=64, depth_rvl=True,
                )
                rec.add_frame(payload, timestamp_ns=t_ns + skew_ns)
        meta = rec.stop()
        path = os.path.join(d, meta["id"] + ".cpr")
        info = recording.read_cpr2_info(path)
        assert len(info["seek_index"]) >= 3, info["seek_index"]

        # Decode each GOP independently and verify ZERO frame_ids span two GOPs!
        fid_to_gops = {}
        with open(path, "rb") as f:
            for gi, entry in enumerate(info["seek_index"]):
                f.seek(entry["offset"])
                gop_blob = f.read(entry["len"])
                raw_gop = zlib.decompress(gop_blob) if (entry["flags"] & recording.CPR2_FLAG_ZLIB_GOPS) else gop_blob
                pos = 0
                while pos + recording._CPR2_FRAME.size <= len(raw_gop):
                    _t, plen, _r = recording._CPR2_FRAME.unpack_from(raw_gop, pos)
                    pos += recording._CPR2_FRAME.size
                    payload = raw_gop[pos:pos + plen]
                    pos += plen + recording._pad4(plen)
                    fid = recording._peek_cpv_fid(payload)
                    fid_to_gops.setdefault(fid, set()).add(gi)
        splits = {fid: g for fid, g in fid_to_gops.items() if len(g) > 1}
        assert not splits, f"Same frame_id split across GOPs: {splits}"
        print("cpr2 GOP frame_id boundary grouping: OK")
    finally:
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    test_cpr2_binary_contract_gops_alignment_and_crc()
    test_convert_cpr1_to_cpr2_and_cpr1_compat()
    test_cpr2_gop_keeps_same_frame_id_together()
    print("all cpr2 tests passed")
