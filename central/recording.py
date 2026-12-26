"""
Scene recording: capture the LIVE preview stream to disk, replayable in the
viewer (docs/preview_protocol.md, "Scene recording").

Supports both legacy `CPR1` (linear sequential frames) and modernized `CPR2`
(default: 1.0 s bundle-aligned zlib-1 GOPs, 4-byte aligned payloads, embedded
calibration JSON, trailing Seek Index + CRC32 footer for instant-start HTTP
Range streaming and <20 ms scrubbing).

Seamlessness contract: `add_frame` is called from the node handler threads and
must NEVER block or slow them -- it appends to an in-memory queue (a reference,
no copy) and returns; a dedicated writer thread drains the queue to disk. If
the disk can't keep up past a generous buffer cap, frames are DROPPED AND
COUNTED (reported in the meta + status) rather than stalling the live path.
"""

import bisect
import copy
import io
import json
import math
import os
import re
import struct
import threading
import time
import zlib

RECORDING_MAGIC = b"CPR1"
RECORDING_VERSION = 1
_FILE_HEADER = struct.Struct("<4sHH")      # magic, version, reserved
_FRAME_HEADER = struct.Struct("<dI")       # t (s since start), payload length

CPR2_MAGIC = b"CPR2"
CPR2_FOOTER_MAGIC = b"2RPC"
CPR2_VERSION = 2
CPR2_FLAG_ZLIB_GOPS = 0x1
CPR2_DEFAULT_GOP_MS = 1000
_CPR2_HEADER = struct.Struct("<4sHHIIQII")      # 32B
_CPR2_FRAME = struct.Struct("<dII")             # 16B: t_s, payload_len, reserved
_CPR2_INDEX_ENTRY = struct.Struct("<dQIHH")     # 24B: t_start, off, len, nf, flags
_CPR2_FOOTER = struct.Struct("<QII4sI")         # 24B: idx_off, idx_len, n_gops, 2RPC, crc32
_PAD4 = (b"", b"\x00", b"\x00\x00", b"\x00\x00\x00")
_CPR2_MIN_CALIB_SLOT = 8192
_CPR2_BUNDLE_EPS_S = 0.016

# Take ids are generated (timestamps) and validated on lookup so an id from
# the network can never traverse paths.
_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")

# In-memory backlog cap: past this the writer is falling behind the stream
# (dead/slow disk) and we drop-and-count instead of growing unbounded or
# backpressuring the live path. ~35 s of a subtracted 4-cam stream.
MAX_BUFFER_BYTES = 512 * 1024 * 1024


def _pad4(n):
    return (4 - (n & 3)) & 3


def _safe_id(rec_id):
    """A recording id usable as a filename, or None."""
    if (isinstance(rec_id, str) and rec_id != "."
            and _ID_RE.match(rec_id) and ".." not in rec_id):
        return rec_id
    return None


def take_path(directory, rec_id):
    """Path of a take's data file for a (validated) id, or None."""
    rid = _safe_id(rec_id)
    if rid is None:
        return None
    if not rid.endswith(".cpr"):
        rid += ".cpr"
    return os.path.join(directory, rid)


def skeleton_path(directory, rec_id):
    """Path of a take's companion `.skel.json` track for a validated id, or None."""
    rid = _safe_id(rec_id)
    if rid is None:
        return None
    if rid.endswith(".skel.json"):
        rid = rid[:-len(".skel.json")]
    elif rid.endswith(".cpr"):
        rid = rid[:-4]
    elif rid.endswith(".json"):
        rid = rid[:-5]
    if not rid or rid == ".":
        return None
    return os.path.join(directory, rid + ".skel.json")


MAX_SKELETON_SAMPLES = 200000


def _normalize_skeleton_joints(joints):
    """Normalize COCO-17 joints into compact `{str(jid): [x, y, z, conf]}`."""
    out = {}
    if isinstance(joints, dict):
        items = joints.items()
    elif isinstance(joints, (list, tuple)):
        items = enumerate(joints)
    else:
        return out
    for k, val in items:
        if val is None:
            continue
        try:
            jid = int(k)
        except (TypeError, ValueError):
            continue
        if jid < 0 or jid > 16:
            continue
        try:
            if (isinstance(val, (tuple, list)) and len(val) == 2
                    and hasattr(val[0], "__len__")):
                p = val[0]
                if len(p) < 3:
                    continue
                x, y, z = float(p[0]), float(p[1]), float(p[2])
                conf = float(val[1])
            elif hasattr(val, "__len__") and len(val) >= 3:
                x, y, z = float(val[0]), float(val[1]), float(val[2])
                conf = float(val[3]) if len(val) >= 4 else 1.0
            else:
                continue
        except (TypeError, ValueError, IndexError):
            continue
        if not (math.isfinite(x) and math.isfinite(y)
                and math.isfinite(z) and math.isfinite(conf)):
            continue
        out[str(jid)] = [round(x, 5), round(y, 5), round(z, 5), round(conf, 4)]
    return out


def read_meta(directory, rec_id):
    """Load a take's JSON sidecar for a (validated) id, or None if missing."""
    rid = _safe_id(rec_id)
    if rid is None:
        return None
    if rid.endswith(".cpr"):
        rid = rid[:-4]
    elif rid.endswith(".json"):
        rid = rid[:-5]
    if not rid or rid == ".":
        return None
    path = os.path.join(directory, rid + ".json")
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, ValueError):
        return None
    if isinstance(meta, dict) and meta.get("id"):
        return meta
    return None


def _peek_cpv_meta(payload):
    """Extract (magic_str_or_None, sensor_id_or_None, count_or_None) from any
    CPV1/CPV2/CPV3/CPV4 payload (all place sensor_id at offset 8 and count at
    offset 16)."""
    magic_s = None
    sid = None
    count = None
    if len(payload) >= 4:
        magic = bytes(payload[:4])
        if all(32 <= b < 127 for b in magic):
            magic_s = magic.decode("ascii")
    if len(payload) >= 20:
        sid, = struct.unpack_from("<I", payload, 8)
        count, = struct.unpack_from("<I", payload, 16)
    return magic_s, sid, count


def _peek_cpv_fid(payload):
    """Extract frame_id (u32 at offset 12) from any CPV1/CPV2/CPV3/CPV4 payload."""
    if len(payload) >= 16:
        fid, = struct.unpack_from("<I", payload, 12)
        return fid
    return None


def _pack_cpr2_gop(frames, compress=True):
    """Encode a list of `(t_s, payload)` tuples into `(gop_bytes, gop_flags)`."""
    parts = []
    for t_s, payload in frames:
        plen = len(payload)
        parts.append(_CPR2_FRAME.pack(float(t_s), plen, 0))
        parts.append(payload)
        p = _pad4(plen)
        if p:
            parts.append(_PAD4[p])
    raw = b"".join(parts)
    if compress:
        return zlib.compress(raw, 1), CPR2_FLAG_ZLIB_GOPS
    return raw, 0


def _encode_cpr2_calib_json(calibs, rig_poses, sensors, wire_formats):
    obj = {
        "calibrations": calibs or {},
        "rig_poses": rig_poses,
        "sensors": sorted(sensors),
        "wire_formats": sorted(wire_formats),
    }
    return json.dumps(obj, separators=(",", ":"), sort_keys=True).encode("utf-8")


def iter_cpr2_gop(gop_bytes, gop_flags):
    """Decode one CPR2 GOP payload (decompressed if `gop_flags & 1`) and yield
    `(t_s, payload)` for each frame record inside it."""
    raw = zlib.decompress(gop_bytes) if (gop_flags & CPR2_FLAG_ZLIB_GOPS) else gop_bytes
    mv = memoryview(raw)
    off = 0
    total = len(raw)
    while off + _CPR2_FRAME.size <= total:
        t_s, plen, _res = _CPR2_FRAME.unpack_from(mv, off)
        off += _CPR2_FRAME.size
        if off + plen > total:
            return
        payload = bytes(mv[off:off + plen])
        off += plen + _pad4(plen)
        yield t_s, payload


def read_cpr2_info(path):
    """Read a CPR2 file's header, embedded calibration JSON, footer, and
    CRC32-verified Seek Index. Raises ValueError on invalid magic/CRC."""
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        if size < _CPR2_HEADER.size + _CPR2_FOOTER.size:
            raise ValueError("truncated CPR2 take: %s" % path)
        head = f.read(_CPR2_HEADER.size)
        (magic, ver, flags, gop_ms, n_sensors,
         calib_off, calib_len, _res) = _CPR2_HEADER.unpack(head)
        if magic != CPR2_MAGIC:
            raise ValueError("bad CPR2 magic %r in %s" % (magic, path))
        if ver > CPR2_VERSION:
            raise ValueError("CPR2 version %d newer than reader" % ver)
        f.seek(calib_off)
        calib_raw = f.read(calib_len)
        calib_obj = json.loads(calib_raw.decode("utf-8")) if calib_raw else {}

        f.seek(size - _CPR2_FOOTER.size)
        foot = f.read(_CPR2_FOOTER.size)
        idx_off, idx_len, num_gops, fmagic, crc = _CPR2_FOOTER.unpack(foot)
        if fmagic != CPR2_FOOTER_MAGIC:
            raise ValueError("bad CPR2 footer magic %r in %s" % (fmagic, path))
        if idx_len != num_gops * _CPR2_INDEX_ENTRY.size:
            raise ValueError("CPR2 index length mismatch in %s" % path)
        f.seek(idx_off)
        idx_bytes = f.read(idx_len)
        if len(idx_bytes) != idx_len:
            raise ValueError("truncated CPR2 seek index in %s" % path)
        actual_crc = zlib.crc32(idx_bytes) & 0xFFFFFFFF
        if actual_crc != crc:
            raise ValueError("CPR2 seek index CRC mismatch in %s" % path)
        seek_index = []
        for i in range(num_gops):
            t0, off, blen, nf, gflags = _CPR2_INDEX_ENTRY.unpack_from(
                idx_bytes, i * _CPR2_INDEX_ENTRY.size)
            seek_index.append({
                "t": t0, "offset": off, "len": blen,
                "frames": nf, "flags": gflags,
            })
        return {
            "format": "CPR2", "version": ver, "flags": flags,
            "gop_ms": gop_ms, "n_sensors": n_sensors,
            "calib_offset": calib_off, "calib_len": calib_len,
            "calib": calib_obj, "seek_index": seek_index,
            "index_offset": idx_off, "index_len": idx_len, "crc32": crc,
        }


class TakeRecorder:
    """Records the relay's outgoing CPV stream to one `.cpr` take at a time.

    Defaults to `CPR2` (1.0 s bundle-aligned zlib-1 GOPs + embedded calib JSON
    + Seek Index + `2RPC` CRC32 footer). Pass `fmt="CPR1"` for legacy linear
    CPR1 output.

    start() / add_frame() / stop(); `add_frame` is thread-safe and
    non-blocking (node handler threads call it inline). One writer thread per
    active take drains the queue to disk and finalizes the sidecar on stop.
    """

    def __init__(self, directory="recordings",
                 max_buffer_bytes=MAX_BUFFER_BYTES,
                 fmt="CPR2", gop_ms=CPR2_DEFAULT_GOP_MS,
                 compress_gops=True):
        self.directory = directory
        self.max_buffer_bytes = max_buffer_bytes
        self.fmt = "CPR1" if str(fmt).upper() == "CPR1" else "CPR2"
        self.gop_ms = max(100, int(gop_ms))
        self.compress_gops = bool(compress_gops)
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._active = None                # state dict while recording
        self._thread = None

    @property
    def recording(self):
        return self._active is not None

    def start(self, name=None, calibrations=None, rig_poses=None, rec_id=None):
        """Begin a new take. Returns its meta dict, or the CURRENT take's meta
        if one is already recording (idempotent -- a second Record press from
        another viewer must not clobber a running take).

        `calibrations` (optional {str(sid): sensor_calib_dict}) and `rig_poses`
        (optional rig_poses message dict) are snapshotted into both the sidecar
        JSON and (in CPR2) the file's embedded calib block. Optional `rec_id`
        selects a deterministic validated take id (for offline generators)."""
        with self._lock:
            if self._active is not None:
                return dict(self._active["meta"])
            os.makedirs(self.directory, exist_ok=True)
            t0 = time.time()
            if rec_id is not None:
                rid = _safe_id(rec_id)
                if rid is not None and rid.endswith(".cpr"):
                    rid = rid[:-4]
                if not rid or rid == ".":
                    raise ValueError("invalid recording id: %r" % (rec_id,))
                rec_id = rid
                path = os.path.join(self.directory, rec_id + ".cpr")
            else:
                rec_id = time.strftime("take-%Y%m%d-%H%M%S", time.localtime(t0))
                path = os.path.join(self.directory, rec_id + ".cpr")
                n = 1
                while os.path.exists(path):       # same-second restart
                    n += 1
                    rec_id_n = "%s-%d" % (rec_id, n)
                    path = os.path.join(self.directory, rec_id_n + ".cpr")
                if n > 1:
                    rec_id = "%s-%d" % (rec_id, n)
            is_cpr2 = self.fmt == "CPR2"
            meta = {
                "id": rec_id,
                "name": str(name) if name else rec_id,
                "format": "CPR2" if is_cpr2 else "CPR1",
                "version": CPR2_VERSION if is_cpr2 else RECORDING_VERSION,
                "created": t0,
            }
            if is_cpr2:
                meta["gop_ms"] = self.gop_ms
            calib_snap = {}
            if calibrations:
                for sid, cdict in calibrations.items():
                    if cdict is not None:
                        calib_snap[str(sid)] = copy.deepcopy(cdict)
            rig_snap = copy.deepcopy(rig_poses) if rig_poses is not None else None
            f = open(path, "w+b")
            calib_slot = 0
            try:
                if is_cpr2:
                    init_calib = _encode_cpr2_calib_json(
                        calib_snap, rig_snap, [], [])
                    raw_slot = max(_CPR2_MIN_CALIB_SLOT, len(init_calib) + 4096)
                    calib_slot = raw_slot + _pad4(raw_slot)
                    hdr_flags = CPR2_FLAG_ZLIB_GOPS if self.compress_gops else 0
                    f.write(_CPR2_HEADER.pack(
                        CPR2_MAGIC, CPR2_VERSION, hdr_flags, self.gop_ms,
                        len(calib_snap), _CPR2_HEADER.size, calib_slot, 0))
                    f.write(init_calib + b" " * (calib_slot - len(init_calib)))
                else:
                    f.write(_FILE_HEADER.pack(RECORDING_MAGIC, RECORDING_VERSION, 0))
            except BaseException:
                f.close()
                raise
            self._active = {
                "meta": meta, "path": path, "file": f, "t0": t0,
                "is_cpr2": is_cpr2, "calib_slot": calib_slot,
                "gop_ms": self.gop_ms, "compress_gops": self.compress_gops,
                "seek_index": [], "calib_len": calib_slot,
                "ts_origin_ns": None, "ts_origin_wall": 0.0,
                "queue": [], "queued_bytes": 0, "stopping": False,
                "frames": 0, "bytes": 0, "dropped": 0,
                "sensors": set(), "wire_formats": set(),
                "calibrations": calib_snap, "rig_poses": rig_snap,
                "max_count": 0, "last_t": 0.0,
                "skeletons": [],
            }
            self._thread = threading.Thread(target=self._writer,
                                            args=(self._active,), daemon=True)
            self._thread.start()
            return dict(meta)

    def update_calibration(self, sid, calib_dict):
        """Record or refresh a sensor's calibration snapshot for the active
        take (for sensors seen or receiving CEXT/CCLR mid-take). No-op when
        idle or when `calib_dict` is None."""
        if calib_dict is None:
            return
        state = self._active
        if state is None:
            return
        snap = copy.deepcopy(calib_dict)
        with self._cv:
            if self._active is not state or state["stopping"]:
                return
            state["calibrations"][str(sid)] = snap

    def add_frame(self, payload, timestamp_ns=None, t_sec=None):
        """Tee one outgoing CPV message into the active take. Non-blocking:
        stores a reference + timestamp; the writer thread does the disk I/O.
        No-op when not recording (guard is one attribute read).

        When explicit `t_sec` (take-relative seconds) is given, it is used
        directly (useful for offline synthetic take generators). Otherwise,
        when hardware `timestamp_ns` (nanoseconds, >= 1 ms) is provided and
        stays within 2.0 s of wall-clock arrival, it is normalized to recording
        start so takes record smooth capture cadence instead of arrival jitter.
        Unsynced or missing timestamps fall back cleanly to wall-clock time."""
        state = self._active
        if state is None:
            return
        wall_t = max(0.0, time.time() - state["t0"])
        with self._cv:
            if state["stopping"]:
                return
            t = wall_t
            if t_sec is not None:
                tf = float(t_sec)
                if math.isfinite(tf):
                    t = max(0.0, tf)
            elif timestamp_ns is not None and timestamp_ns >= 1_000_000:
                ts_ns = int(timestamp_ns)
                if state["ts_origin_ns"] is None:
                    state["ts_origin_ns"] = ts_ns
                    state["ts_origin_wall"] = wall_t
                else:
                    t_hw = (state["ts_origin_wall"]
                            + (ts_ns - state["ts_origin_ns"]) * 1e-9)
                    if abs(t_hw - wall_t) <= 2.0:
                        t = max(0.0, t_hw)
            if state["queued_bytes"] + len(payload) > self.max_buffer_bytes:
                state["dropped"] += 1     # disk too slow -- never stall live
                return
            state["queue"].append((t, payload))
            state["queued_bytes"] += len(payload)
            self._cv.notify()

    def record_skeleton(self, t_sec, joints):
        """Append one fused COCO-17 3D skeleton sample to the active take's
        companion `<take_id>.skel.json` track (leaving CPR1/CPR2 binary bytes
        100% unchanged). Non-blocking; no-op when not recording.

        `t_sec` may be take-relative seconds, a wall-clock Unix epoch timestamp
        (> 1e8, normalized against recording start `t0`), or None (uses now)."""
        state = self._active
        if state is None:
            return
        norm = _normalize_skeleton_joints(joints)
        if not norm:
            return
        if t_sec is None:
            t = max(0.0, time.time() - state["t0"])
        else:
            try:
                tf = float(t_sec)
            except (TypeError, ValueError):
                return
            if not math.isfinite(tf):
                return
            t = max(0.0, tf - state["t0"]) if tf > 1e8 else max(0.0, tf)
        with self._cv:
            if self._active is not state or state["stopping"]:
                return
            skels = state["skeletons"]
            if len(skels) < MAX_SKELETON_SAMPLES:
                skels.append({"t": round(t, 5), "joints": norm})

    def status(self):
        """Live stats for the record_status broadcast (None when idle)."""
        state = self._active
        if state is None:
            return None
        return {
            "id": state["meta"]["id"],
            "name": state["meta"]["name"],
            "seconds": round(time.time() - state["t0"], 1),
            "frames": state["frames"] + len(state["queue"]),
            "bytes": state["bytes"] + state["queued_bytes"],
            "dropped": state["dropped"],
        }

    def stop(self):
        """Finish the active take: drain the queue, finalize CPR2 index/footer,
        write the sidecar atomically, return the final meta dict."""
        with self._cv:
            state = self._active
            if state is None:
                return None
            state["stopping"] = True
            self._active = None            # add_frame stops seeing it now
            thread = self._thread
            self._thread = None
            self._cv.notify()
        if thread is not None and thread is not threading.current_thread():
            thread.join()
        calibs = copy.deepcopy(state["calibrations"])
        rig_poses = copy.deepcopy(state["rig_poses"])
        meta = state["meta"]
        meta.update({
            "duration": round(state["last_t"], 3),
            "frames": state["frames"],
            "bytes": state["bytes"],
            "sensors": sorted(state["sensors"]),
            "max_count": state["max_count"],
            "dropped": state["dropped"],
            "wire_formats": sorted(state["wire_formats"]),
            "calibrations": calibs,
            "rig_poses": rig_poses,
        })
        if state["is_cpr2"]:
            meta["calib_offset"] = _CPR2_HEADER.size
            meta["calib_len"] = state["calib_len"]
            meta["seek_index"] = list(state["seek_index"])
        skels = list(state.get("skeletons") or ())
        if skels:
            skels.sort(key=lambda s: s["t"])
            skel_path = os.path.join(self.directory, meta["id"] + ".skel.json")
            skel_tmp = "%s.tmp.%d.%d" % (skel_path, os.getpid(),
                                         threading.get_ident())
            skel_obj = {
                "format": "CPSK1",
                "version": 1,
                "take_id": meta["id"],
                "joint_format": "coco17",
                "frames": skels,
            }
            try:
                with open(skel_tmp, "w", encoding="utf-8") as sf:
                    json.dump(skel_obj, sf, separators=(",", ":"))
                    sf.flush()
                os.replace(skel_tmp, skel_path)
            except BaseException:
                try:
                    os.remove(skel_tmp)
                except OSError:
                    pass
                raise
            meta["has_skeleton"] = True
            meta["skeleton_frames"] = len(skels)
        sidecar = os.path.join(self.directory, meta["id"] + ".json")
        tmp_path = "%s.tmp.%d.%d" % (sidecar, os.getpid(),
                                     threading.get_ident())
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2, sort_keys=True)
                f.flush()
            os.replace(tmp_path, sidecar)
        except BaseException:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
            raise
        return copy.deepcopy(meta)

    def _flush_cpr2_gop(self, f, state, gop_frames):
        if not gop_frames:
            return
        gop_bytes, gflags = _pack_cpr2_gop(
            gop_frames, compress=state["compress_gops"])
        off = f.tell()
        pad_pre = _pad4(off)
        if pad_pre:
            f.write(_PAD4[pad_pre])
            off += pad_pre
        f.write(gop_bytes)
        pad_post = _pad4(len(gop_bytes))
        if pad_post:
            f.write(_PAD4[pad_post])
        state["seek_index"].append({
            "t": round(float(gop_frames[0][0]), 6),
            "offset": off,
            "len": len(gop_bytes),
            "frames": len(gop_frames),
            "flags": gflags,
        })

    def _finalize_cpr2(self, f, state):
        # Write trailing Seek Index + 24-byte 2RPC Footer with CRC32.
        idx_off = f.tell()
        pad_pre = _pad4(idx_off)
        if pad_pre:
            f.write(_PAD4[pad_pre])
            idx_off += pad_pre
        idx_parts = [
            _CPR2_INDEX_ENTRY.pack(
                float(e["t"]), int(e["offset"]), int(e["len"]),
                int(e["frames"]) & 0xFFFF, int(e["flags"]) & 0xFFFF)
            for e in state["seek_index"]
        ]
        idx_bytes = b"".join(idx_parts)
        crc = zlib.crc32(idx_bytes) & 0xFFFFFFFF
        f.write(idx_bytes)
        f.write(_CPR2_FOOTER.pack(
            idx_off, len(idx_bytes), len(state["seek_index"]),
            CPR2_FOOTER_MAGIC, crc))

        # Backpatch final Calib JSON + 32-byte Header.
        final_calib = _encode_cpr2_calib_json(
            state["calibrations"], state["rig_poses"],
            state["sensors"], state["wire_formats"])
        hdr_flags = CPR2_FLAG_ZLIB_GOPS if state["compress_gops"] else 0
        calib_slot = state["calib_slot"]
        if len(final_calib) <= calib_slot:
            padded = final_calib + b" " * (calib_slot - len(final_calib))
            f.seek(0)
            f.write(_CPR2_HEADER.pack(
                CPR2_MAGIC, CPR2_VERSION, hdr_flags, state["gop_ms"],
                len(state["sensors"]), _CPR2_HEADER.size, calib_slot, 0))
            f.write(padded)
            f.flush()
            state["calib_len"] = calib_slot
            state["bytes"] = os.fstat(f.fileno()).st_size
            return

        # Rare overflow (>8 KB calib): rewrite atomically with exact calib size.
        f.flush()
        gop_start_old = _CPR2_HEADER.size + calib_slot
        new_calib_len = len(final_calib)
        new_calib_pad = _pad4(new_calib_len)
        gop_start_new = _CPR2_HEADER.size + new_calib_len + new_calib_pad
        delta = gop_start_new - gop_start_old

        f.seek(gop_start_old)
        gop_region_len = idx_off - gop_start_old
        tmp_cpr = "%s.tmp.%d.%d" % (state["path"], os.getpid(),
                                    threading.get_ident())
        new_index = []
        for e in state["seek_index"]:
            new_index.append(dict(e, offset=e["offset"] + delta))
        new_idx_off = idx_off + delta
        new_idx_bytes = b"".join(
            _CPR2_INDEX_ENTRY.pack(
                float(e["t"]), int(e["offset"]), int(e["len"]),
                int(e["frames"]) & 0xFFFF, int(e["flags"]) & 0xFFFF)
            for e in new_index
        )
        new_crc = zlib.crc32(new_idx_bytes) & 0xFFFFFFFF
        with open(tmp_cpr, "wb") as out_f:
            out_f.write(_CPR2_HEADER.pack(
                CPR2_MAGIC, CPR2_VERSION, hdr_flags, state["gop_ms"],
                len(state["sensors"]), _CPR2_HEADER.size, new_calib_len, 0))
            out_f.write(final_calib)
            if new_calib_pad:
                out_f.write(_PAD4[new_calib_pad])
            rem = gop_region_len
            while rem > 0:
                chunk = f.read(min(262144, rem))
                if not chunk:
                    break
                out_f.write(chunk)
                rem -= len(chunk)
            out_f.write(new_idx_bytes)
            out_f.write(_CPR2_FOOTER.pack(
                new_idx_off, len(new_idx_bytes), len(new_index),
                CPR2_FOOTER_MAGIC, new_crc))
            out_f.flush()
            final_size = os.fstat(out_f.fileno()).st_size
        f.close()
        os.replace(tmp_cpr, state["path"])
        state["seek_index"] = new_index
        state["calib_len"] = new_calib_len
        state["bytes"] = final_size

    def _writer(self, state):
        """Writer thread: drain the queue to disk until stop() drains us dry."""
        f = state["file"]
        is_cpr2 = state["is_cpr2"]
        gop_s = state["gop_ms"] / 1000.0
        gop_frames = []
        gop_t0 = None
        last_bundle_sids = set()
        last_bundle_fid = None
        last_t_in_gop = None
        try:
            while True:
                with self._cv:
                    while not state["queue"] and not state["stopping"]:
                        self._cv.wait()
                    batch = state["queue"]
                    state["queue"] = []
                    state["queued_bytes"] = 0
                    done = state["stopping"] and not batch
                if done:
                    break
                for t, payload in batch:
                    magic_s, sid, count = _peek_cpv_meta(payload)
                    fid = _peek_cpv_fid(payload) if is_cpr2 else None
                    if is_cpr2:
                        if gop_frames:
                            same_fid = (
                                fid is not None and fid > 0
                                and last_bundle_fid is not None
                                and fid == last_bundle_fid
                                and last_t_in_gop is not None
                                and abs(t - last_t_in_gop) <= 0.045
                            )
                            same_bundle = (
                                sid is not None
                                and sid not in last_bundle_sids
                                and (
                                    same_fid
                                    or (
                                        last_t_in_gop is not None
                                        and abs(t - last_t_in_gop) <= _CPR2_BUNDLE_EPS_S
                                    )
                                )
                            )
                            if (((t - gop_t0) >= gop_s and not same_bundle)
                                    or len(gop_frames) >= 60000):
                                try:
                                    self._flush_cpr2_gop(f, state, gop_frames)
                                except OSError:
                                    state["dropped"] += len(gop_frames)
                                gop_frames = []
                                gop_t0 = None
                                last_bundle_sids = set()
                                last_bundle_fid = None
                                last_t_in_gop = None
                        if gop_t0 is None:
                            gop_t0 = t
                        new_bundle = (
                            last_t_in_gop is None
                            or (
                                abs(t - last_t_in_gop) > _CPR2_BUNDLE_EPS_S
                                and not (
                                    fid is not None and fid > 0
                                    and last_bundle_fid == fid
                                    and abs(t - last_t_in_gop) <= 0.045
                                )
                            )
                            or (sid is not None and sid in last_bundle_sids)
                        )
                        if new_bundle:
                            last_bundle_sids = set()
                            last_bundle_fid = fid if (fid is not None and fid > 0) else None
                        if sid is not None:
                            last_bundle_sids.add(sid)
                        last_t_in_gop = t
                        gop_frames.append((t, payload))
                    else:
                        try:
                            f.write(_FRAME_HEADER.pack(t, len(payload)))
                            f.write(payload)
                        except OSError:
                            state["dropped"] += 1
                            continue
                    state["frames"] += 1
                    state["bytes"] += len(payload)
                    if t > state["last_t"]:
                        state["last_t"] = t
                    if magic_s is not None:
                        state["wire_formats"].add(magic_s)
                    if sid is not None:
                        state["sensors"].add(sid)
                    if count is not None and count > state["max_count"]:
                        state["max_count"] = count
            if is_cpr2:
                try:
                    if gop_frames:
                        self._flush_cpr2_gop(f, state, gop_frames)
                    self._finalize_cpr2(f, state)
                except OSError:
                    pass
        finally:
            try:
                if not f.closed:
                    f.close()
            except OSError:
                pass


def read_take(path):
    """Yield (t, payload) for every frame of a `.cpr` take (auto-detects CPR1
    and CPR2). Raises ValueError on a bad header; truncated CPR1 tails end
    iteration cleanly."""
    with open(path, "rb") as f:
        magic = f.read(4)
        if len(magic) < 4:
            raise ValueError("not a CPR1/CPR2 take: %s" % path)
        if magic == RECORDING_MAGIC:
            rest = f.read(_FILE_HEADER.size - 4)
            if len(rest) < _FILE_HEADER.size - 4:
                raise ValueError("not a CPR1 take: %s" % path)
            version, _ = struct.unpack("<HH", rest)
            if version > RECORDING_VERSION:
                raise ValueError("take version %d newer than reader" % version)
            while True:
                fh = f.read(_FRAME_HEADER.size)
                if len(fh) < _FRAME_HEADER.size:
                    return
                t, length = _FRAME_HEADER.unpack(fh)
                payload = f.read(length)
                if len(payload) < length:
                    return                     # truncated tail
                yield t, payload
            return
        if magic != CPR2_MAGIC:
            raise ValueError("bad magic %r in %s" % (magic, path))

    # CPR2 path: verify footer + CRC32 Seek Index, then stream each GOP.
    info = read_cpr2_info(path)
    with open(path, "rb") as f:
        for entry in info["seek_index"]:
            f.seek(entry["offset"])
            gop_bytes = f.read(entry["len"])
            if len(gop_bytes) < entry["len"]:
                return
            for item in iter_cpr2_gop(gop_bytes, entry["flags"]):
                yield item


def _transcode_frame_to_cpv4(payload, jpeg_quality=80):
    """Convert a CPV1 or CPV3 frame payload into a compact CPV4 frame (RVL depth
    + cropped JPEG color). Existing CPV4 payloads pass through unchanged."""
    if len(payload) >= 4 and payload[:4] == b"CPV4":
        return payload
    import numpy as np
    from PIL import Image
    from central import wire_preview
    from protocol import rvl

    magic, flags, sid, fid, count = wire_preview._PREVIEW_HEADER.unpack_from(
        payload, 0)
    if magic not in (b"CPV1", b"CPV3"):
        return payload

    off = 20
    step_u = step_v = 1
    if magic == b"CPV3":
        step_u, step_v = struct.unpack_from("<HH", payload, off)
        off += 4
        dvals = np.frombuffer(payload, dtype="<u2", count=count, offset=off)
        off += count * 2
    else:
        xyz = np.frombuffer(payload, dtype="<f4", count=count * 3, offset=off).reshape(count, 3)
        off += count * 12
        dvals = np.clip(np.round(-xyz[:, 2] * 1000.0), 0, 65535).astype(np.uint16)

    rgb = None
    if flags & wire_preview.FLAG_RGB:
        rgb = np.frombuffer(payload, dtype=np.uint8, count=count * 3, offset=off).reshape(count, 3)
        off += count * 3

    gravity = None
    if flags & wire_preview.FLAG_GRAVITY:
        gravity = struct.unpack_from("<fff", payload, off)
        off += 12

    if not (flags & wire_preview.FLAG_GRID):
        return payload
    gw, gh = struct.unpack_from("<HH", payload, off)
    off += 4
    depth = np.zeros((gh, gw), dtype=np.uint16)
    if magic == b"CPV3":
        nbytes = (gw * gh + 7) // 8
        bm = np.unpackbits(
            np.frombuffer(payload, dtype=np.uint8, count=nbytes, offset=off),
            bitorder="little")[:gw * gh]
        valid = bm.astype(bool).reshape(gh, gw)
        depth[valid] = dvals
    else:
        idx = np.frombuffer(payload, dtype="<u4", count=count, offset=off)
        depth.ravel()[idx] = dvals
        valid = depth != 0

    depth_rvl = rvl.compress(depth)
    color_bytes = b""
    color_jpeg = False
    color_rect = (0, 0, 0, 0)
    if rgb is not None and count > 0:
        cgrid = np.zeros((gh, gw, 3), dtype=np.uint8)
        cgrid[valid] = rgb
        ys, xs = np.where(valid)
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        crop = cgrid[y0:y1, x0:x1].copy()
        # Mean-fill background pixels inside bbox for cleaner/smaller JPEG.
        crop_valid = valid[y0:y1, x0:x1]
        if not crop_valid.all():
            mean_rgb = rgb.mean(axis=0).astype(np.uint8)
            crop[~crop_valid] = mean_rgb
        buf = io.BytesIO()
        Image.fromarray(crop).save(buf, format="JPEG", quality=int(jpeg_quality))
        jpg = buf.getvalue()
        raw_bytes = rgb.tobytes()
        if len(jpg) < len(raw_bytes):
            color_bytes = jpg
            color_jpeg = True
            color_rect = (x0, y0, x1 - x0, y1 - y0)
        else:
            color_bytes = raw_bytes
            color_jpeg = False

    return wire_preview.build_message_v4(
        sensor_id=sid, frame_id=fid, depth_bytes=depth_rvl,
        grid_w=gw, grid_h=gh, step_u=step_u, step_v=step_v, count=count,
        depth_rvl=True, color_bytes=color_bytes, color_jpeg=color_jpeg,
        color_rect=color_rect, gravity=gravity,
    )


def convert_cpr1_to_cpr2(src_path, dst_path, meta=None, reencode_cpv4=False,
                         jpeg_quality=80, gop_ms=CPR2_DEFAULT_GOP_MS,
                         compress_gops=True, write_meta=False):
    """Convert a CPR1 take on disk into a seekable CPR2 GOP container.

    Does NOT modify or delete `src_path`. If `meta` is None and a sibling
    `<src_stem>.json` exists, loads calibrations/rig_poses/name from it.
    Returns the finalized CPR2 sidecar metadata dict."""
    if os.path.abspath(src_path) == os.path.abspath(dst_path):
        raise ValueError("dst_path must differ from src_path")
    src_meta = copy.deepcopy(meta) if meta is not None else None
    if src_meta is None:
        stem = src_path[:-4] if src_path.endswith(".cpr") else src_path
        sidecar_in = stem + ".json"
        if os.path.isfile(sidecar_in):
            try:
                with open(sidecar_in, "r", encoding="utf-8") as sf:
                    src_meta = json.load(sf)
            except (OSError, ValueError):
                src_meta = {}
        else:
            src_meta = {}

    calibs = copy.deepcopy(src_meta.get("calibrations") or {})
    rig_poses = copy.deepcopy(src_meta.get("rig_poses"))

    frames = []
    sensors = set()
    wire_formats = set()
    max_count = 0
    last_t = 0.0
    for t, payload in read_take(src_path):
        out_p = (_transcode_frame_to_cpv4(payload, jpeg_quality=jpeg_quality)
                 if reencode_cpv4 else payload)
        magic_s, sid, count = _peek_cpv_meta(out_p)
        if magic_s is not None:
            wire_formats.add(magic_s)
        if sid is not None:
            sensors.add(sid)
        if count is not None and count > max_count:
            max_count = count
        if t > last_t:
            last_t = t
        frames.append((t, out_p, sid))

    gop_s = max(100, int(gop_ms)) / 1000.0
    gops = []
    cur = []
    gop_t0 = None
    last_bundle_sids = set()
    last_t_in_gop = None
    for t, out_p, sid in frames:
        if cur:
            same_bundle = (
                last_t_in_gop is not None
                and abs(t - last_t_in_gop) <= _CPR2_BUNDLE_EPS_S
                and sid is not None
                and sid not in last_bundle_sids
            )
            if (((t - gop_t0) >= gop_s and not same_bundle)
                    or len(cur) >= 60000):
                gops.append(cur)
                cur = []
                gop_t0 = None
                last_bundle_sids = set()
                last_t_in_gop = None
        if gop_t0 is None:
            gop_t0 = t
        if last_t_in_gop is None or abs(t - last_t_in_gop) > _CPR2_BUNDLE_EPS_S:
            last_bundle_sids = set()
        if sid is not None:
            last_bundle_sids.add(sid)
        last_t_in_gop = t
        cur.append((t, out_p))
    if cur:
        gops.append(cur)

    calib_bytes = _encode_cpr2_calib_json(calibs, rig_poses, sensors, wire_formats)
    calib_len = len(calib_bytes)
    calib_pad = _pad4(calib_len)
    hdr_flags = CPR2_FLAG_ZLIB_GOPS if compress_gops else 0

    parent = os.path.dirname(os.path.abspath(dst_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    seek_index = []
    with open(dst_path, "wb") as f:
        f.write(_CPR2_HEADER.pack(
            CPR2_MAGIC, CPR2_VERSION, hdr_flags, int(gop_ms),
            len(sensors), _CPR2_HEADER.size, calib_len, 0))
        f.write(calib_bytes)
        if calib_pad:
            f.write(_PAD4[calib_pad])
        for gframes in gops:
            gbytes, gflags = _pack_cpr2_gop(gframes, compress=compress_gops)
            off = f.tell()
            p0 = _pad4(off)
            if p0:
                f.write(_PAD4[p0])
                off += p0
            f.write(gbytes)
            p1 = _pad4(len(gbytes))
            if p1:
                f.write(_PAD4[p1])
            seek_index.append({
                "t": round(float(gframes[0][0]), 6),
                "offset": off,
                "len": len(gbytes),
                "frames": len(gframes),
                "flags": gflags,
            })
        idx_off = f.tell()
        p0 = _pad4(idx_off)
        if p0:
            f.write(_PAD4[p0])
            idx_off += p0
        idx_bytes = b"".join(
            _CPR2_INDEX_ENTRY.pack(
                float(e["t"]), int(e["offset"]), int(e["len"]),
                int(e["frames"]) & 0xFFFF, int(e["flags"]) & 0xFFFF)
            for e in seek_index
        )
        crc = zlib.crc32(idx_bytes) & 0xFFFFFFFF
        f.write(idx_bytes)
        f.write(_CPR2_FOOTER.pack(
            idx_off, len(idx_bytes), len(seek_index),
            CPR2_FOOTER_MAGIC, crc))
        f.flush()
        total_bytes = os.fstat(f.fileno()).st_size

    dst_id = os.path.basename(dst_path)
    if dst_id.endswith(".cpr"):
        dst_id = dst_id[:-4]
    out_meta = {
        "id": dst_id,
        "name": src_meta.get("name") or dst_id,
        "format": "CPR2",
        "version": CPR2_VERSION,
        "gop_ms": int(gop_ms),
        "created": src_meta.get("created", time.time()),
        "duration": round(last_t, 3),
        "frames": len(frames),
        "bytes": total_bytes,
        "sensors": sorted(sensors),
        "max_count": max_count,
        "dropped": int(src_meta.get("dropped", 0)),
        "wire_formats": sorted(wire_formats),
        "calibrations": calibs,
        "rig_poses": rig_poses,
        "calib_offset": _CPR2_HEADER.size,
        "calib_len": calib_len,
        "seek_index": seek_index,
    }
    if write_meta:
        sidecar_out = (dst_path[:-4] if dst_path.endswith(".cpr") else dst_path) + ".json"
        with open(sidecar_out, "w", encoding="utf-8") as sf:
            json.dump(out_meta, sf, indent=2, sort_keys=True)
    return out_meta


def read_skeleton_track(path):
    """Load a take's companion `.skel.json` track (accepts `.cpr`, `.json`, or
    `.skel.json` path). Returns a timestamp-sorted list of
    `{"t": float, "joints": {str(jid): [x, y, z, conf]}}` (empty if absent)."""
    if path.endswith(".skel.json"):
        skel_path = path
    elif path.endswith(".cpr"):
        skel_path = path[:-4] + ".skel.json"
    elif path.endswith(".json"):
        skel_path = path[:-5] + ".skel.json"
    else:
        skel_path = path + ".skel.json"
    if not os.path.isfile(skel_path):
        return []
    try:
        with open(skel_path, "r", encoding="utf-8") as f:
            obj = json.load(f)
    except (OSError, ValueError):
        return []
    raw_frames = obj.get("frames") if isinstance(obj, dict) else obj
    if not isinstance(raw_frames, list):
        return []
    out = []
    for entry in raw_frames:
        if not isinstance(entry, dict) or "t" not in entry:
            continue
        try:
            t = float(entry["t"])
        except (TypeError, ValueError):
            continue
        if not math.isfinite(t):
            continue
        joints = _normalize_skeleton_joints(entry.get("joints"))
        if joints:
            out.append({"t": t, "joints": joints})
    out.sort(key=lambda s: s["t"])
    return out


def read_take_context(cpr_path):
    """Load a take's sidecar metadata, per-sensor calibrations, rig_poses, and
    companion skeleton track. For CPR2 takes, falls back to the embedded
    calibration JSON block when the sidecar is absent or lacks calibrations."""
    stem = cpr_path[:-4] if cpr_path.endswith(".cpr") else cpr_path
    sidecar = stem + ".json"
    meta = {}
    if os.path.isfile(sidecar):
        try:
            with open(sidecar, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                meta = loaded
        except (OSError, ValueError):
            meta = {}

    calibs = copy.deepcopy(meta.get("calibrations") or {})
    rig_poses = copy.deepcopy(meta.get("rig_poses"))

    if (not calibs or rig_poses is None) and os.path.isfile(cpr_path):
        try:
            with open(cpr_path, "rb") as f:
                magic = f.read(4)
            if magic == CPR2_MAGIC:
                info = read_cpr2_info(cpr_path)
                emb = info.get("calib") or {}
                if not calibs and isinstance(emb.get("calibrations"), dict):
                    calibs = copy.deepcopy(emb["calibrations"])
                if rig_poses is None and emb.get("rig_poses") is not None:
                    rig_poses = copy.deepcopy(emb["rig_poses"])
        except (OSError, ValueError):
            pass

    # Ensure each sensor_calib has its `rig` entry filled from `rig_poses` if
    # missing (keeps downstream unprojection consistent).
    rig_sensors = (rig_poses.get("sensors")
                   if isinstance(rig_poses, dict) else None)
    if isinstance(rig_sensors, dict):
        for sid_s, rinfo in rig_sensors.items():
            if not isinstance(rinfo, dict) or "R" not in rinfo or "t" not in rinfo:
                continue
            cdict = calibs.get(str(sid_s))
            if isinstance(cdict, dict) and cdict.get("rig") is None:
                cdict["rig"] = {"R": rinfo["R"], "t": rinfo["t"]}

    return {
        "meta": meta,
        "calibrations": calibs,
        "rig_poses": rig_poses,
        "skeletons": read_skeleton_track(cpr_path),
    }


def decode_cpv_frame(payload, decode_color=True):
    """Decode one `CPV1`, `CPV2`, `CPV3`, or `CPV4` binary preview payload.

    Returns a dict with keys:
      `wire, sensor_id, frame_id, count, depth_u16, rgb_u8, xyz_world,
       grid_w, grid_h, step_u, step_v, gravity, ir_gray, grid_indices`.
    For `CPV3`/`CPV4`, `depth_u16` is `(grid_h, grid_w)` uint16 (mm) and
    `rgb_u8` is `(grid_h, grid_w, 3)` uint8 (or None), `xyz_world` is None.
    For `CPV1`/`CPV2`, `xyz_world` is `(count, 3)` float32 (already in the
    relay's emitted view/world frame), `rgb_u8` is `(count, 3)` uint8 (or
    None), and `depth_u16` is None.
    """
    import numpy as np
    from central import geometry, wire_preview
    from protocol import rvl

    if len(payload) < 20:
        raise ValueError("truncated CPV payload (%d bytes)" % len(payload))
    magic = bytes(payload[:4])

    if magic == wire_preview.PREVIEW_MAGIC_V4:
        if len(payload) < wire_preview._CPV4_HEADER.size:
            raise ValueError("truncated CPV4 header")
        (_m, ver, flags, sid, fid, count, gw, gh,
         su, sv, _res) = wire_preview._CPV4_HEADER.unpack_from(payload, 0)
        if ver != wire_preview.CPV4_VERSION:
            raise ValueError("unsupported CPV4 version %d" % ver)
        off = wire_preview._CPV4_HEADER.size
        gravity = None
        if flags & wire_preview.CPV4_FLAG_HAS_GRAVITY:
            gravity = wire_preview._CPV4_GRAVITY.unpack_from(payload, off)
            off += wire_preview._CPV4_GRAVITY.size
        dlen, clen, cx0, cy0, cbw, cbh = wire_preview._CPV4_DESC.unpack_from(
            payload, off)
        off += wire_preview._CPV4_DESC.size
        if off + dlen > len(payload):
            raise ValueError("truncated CPV4 depth section")
        dbytes = bytes(payload[off:off + dlen])
        off += dlen + (_pad4(dlen) if dlen else 0)
        cbytes = b""
        if clen:
            if off + clen > len(payload):
                raise ValueError("truncated CPV4 color section")
            cbytes = bytes(payload[off:off + clen])
        depth = np.zeros((gh, gw), dtype=np.uint16)
        if gw > 0 and gh > 0 and dlen > 0:
            if flags & wire_preview.CPV4_FLAG_DEPTH_RVL:
                rvl.decompress_into(dbytes, depth)
            elif dlen >= gw * gh * 2:
                depth = np.frombuffer(
                    dbytes, dtype="<u2", count=gw * gh).reshape(gh, gw).copy()
        rgb = None
        if decode_color and clen > 0 and (flags & wire_preview.CPV4_FLAG_HAS_RGB):
            if flags & wire_preview.CPV4_FLAG_COLOR_JPEG:
                img = geometry._decode_jpeg_rgb(cbytes)
                if img is not None:
                    if (cbw > 0 and cbh > 0 and cx0 + cbw <= gw
                            and cy0 + cbh <= gh and img.shape[:2] == (cbh, cbw)):
                        rgb = np.zeros((gh, gw, 3), dtype=np.uint8)
                        rgb[cy0:cy0 + cbh, cx0:cx0 + cbw] = img
                    elif img.shape[:2] == (gh, gw):
                        rgb = np.ascontiguousarray(img, dtype=np.uint8)
            else:
                valid = depth != 0
                n_valid = int(np.count_nonzero(valid))
                if clen == n_valid * 3:
                    rgb = np.zeros((gh, gw, 3), dtype=np.uint8)
                    rgb[valid] = np.frombuffer(
                        cbytes, dtype=np.uint8).reshape(n_valid, 3)
                elif clen == gw * gh * 3:
                    rgb = np.frombuffer(
                        cbytes, dtype=np.uint8).reshape(gh, gw, 3).copy()
        return {
            "wire": "CPV4",
            "sensor_id": int(sid),
            "frame_id": int(fid),
            "count": int(count) if count else int(np.count_nonzero(depth)),
            "depth_u16": depth,
            "rgb_u8": rgb,
            "xyz_world": None,
            "grid_w": int(gw),
            "grid_h": int(gh),
            "step_u": max(1, int(su)),
            "step_v": max(1, int(sv)),
            "gravity": gravity,
            "ir_gray": bool(flags & wire_preview.CPV4_FLAG_IR_GRAY),
            "grid_indices": None,
        }

    _m, flags, sid, fid, count = wire_preview._PREVIEW_HEADER.unpack_from(
        payload, 0)
    off = wire_preview._PREVIEW_HEADER.size

    if magic == wire_preview.PREVIEW_MAGIC_V3:
        su, sv = struct.unpack_from("<HH", payload, off)
        off += 4
        dvals = np.frombuffer(payload, dtype="<u2", count=count, offset=off)
        off += count * 2
        rgb_pts = None
        if flags & wire_preview.FLAG_RGB:
            if decode_color:
                rgb_pts = np.frombuffer(
                    payload, dtype=np.uint8, count=count * 3,
                    offset=off).reshape(count, 3)
            off += count * 3
        gravity = None
        if flags & wire_preview.FLAG_GRAVITY:
            gravity = struct.unpack_from("<fff", payload, off)
            off += 12
        if not (flags & wire_preview.FLAG_GRID):
            raise ValueError("CPV3 frame missing FLAG_GRID")
        gw, gh = struct.unpack_from("<HH", payload, off)
        off += 4
        nbytes = (gw * gh + 7) // 8
        bm = np.unpackbits(
            np.frombuffer(payload, dtype=np.uint8, count=nbytes, offset=off),
            bitorder="little")[:gw * gh]
        valid = bm.astype(bool).reshape(gh, gw)
        depth = np.zeros((gh, gw), dtype=np.uint16)
        depth[valid] = dvals
        rgb = None
        if rgb_pts is not None:
            rgb = np.zeros((gh, gw, 3), dtype=np.uint8)
            rgb[valid] = rgb_pts
        return {
            "wire": "CPV3",
            "sensor_id": int(sid),
            "frame_id": int(fid),
            "count": int(count),
            "depth_u16": depth,
            "rgb_u8": rgb,
            "xyz_world": None,
            "grid_w": int(gw),
            "grid_h": int(gh),
            "step_u": max(1, int(su)),
            "step_v": max(1, int(sv)),
            "gravity": gravity,
            "ir_gray": False,
            "grid_indices": None,
        }

    if magic in (wire_preview.PREVIEW_MAGIC, wire_preview.PREVIEW_MAGIC_V2):
        is_v2 = magic == wire_preview.PREVIEW_MAGIC_V2
        if is_v2:
            ox, oy, oz, scale = wire_preview._CPV2_QUANT.unpack_from(payload, off)
            off += wire_preview._CPV2_QUANT.size
            q = np.frombuffer(
                payload, dtype="<u2", count=count * 3,
                offset=off).reshape(count, 3)
            off += count * 6
            xyz = (q.astype(np.float32) * np.float32(scale)
                   + np.array((ox, oy, oz), dtype=np.float32))
        else:
            xyz = np.frombuffer(
                payload, dtype="<f4", count=count * 3,
                offset=off).reshape(count, 3).astype(np.float32, copy=True)
            off += count * 12
        rgb = None
        if flags & wire_preview.FLAG_RGB:
            if decode_color:
                rgb = np.frombuffer(
                    payload, dtype=np.uint8, count=count * 3,
                    offset=off).reshape(count, 3).copy()
            off += count * 3
        gravity = None
        if flags & wire_preview.FLAG_GRAVITY:
            gravity = struct.unpack_from("<fff", payload, off)
            off += 12
        gw = gh = 0
        grid_indices = None
        if flags & wire_preview.FLAG_GRID:
            gw, gh = struct.unpack_from("<HH", payload, off)
            off += 4
            if is_v2:
                nbytes = (gw * gh + 7) // 8
                bm = np.unpackbits(
                    np.frombuffer(payload, dtype=np.uint8, count=nbytes,
                                  offset=off),
                    bitorder="little")[:gw * gh]
                grid_indices = np.flatnonzero(bm).astype(np.uint32)
            else:
                grid_indices = np.frombuffer(
                    payload, dtype="<u4", count=count,
                    offset=off).astype(np.uint32, copy=True)
        return {
            "wire": "CPV2" if is_v2 else "CPV1",
            "sensor_id": int(sid),
            "frame_id": int(fid),
            "count": int(count),
            "depth_u16": None,
            "rgb_u8": rgb,
            "xyz_world": xyz,
            "grid_w": int(gw),
            "grid_h": int(gh),
            "step_u": 1,
            "step_v": 1,
            "gravity": gravity,
            "ir_gray": False,
            "grid_indices": grid_indices,
        }

    raise ValueError("unsupported CPV magic %r" % (magic,))


def _nearest_skeleton(skeletons, skel_ts, t, max_dt):
    if not skeletons:
        return None, None, None
    pos = bisect.bisect_left(skel_ts, t)
    best_i = None
    best_dt = None
    for cand in (pos - 1, pos):
        if 0 <= cand < len(skel_ts):
            dt = abs(skel_ts[cand] - t)
            if best_dt is None or dt < best_dt:
                best_dt = dt
                best_i = cand
    if best_i is None:
        return None, None, None
    if max_dt is not None and best_dt > max_dt:
        return None, None, None
    entry = skeletons[best_i]
    return entry["joints"], entry["t"], best_dt


def iter_take_frames(cpr_path, max_skel_dt=0.25, decode_color=True,
                     frame_indices=None):
    """Stream decoded `CPV1/CPV2/CPV3/CPV4` frames from a `CPR1`/`CPR2` take,
    enriched with sidecar/embedded `calibrations`, `rig_poses`, and the
    nearest companion `.skel.json` skeleton sample within `max_skel_dt` s.

    Optional `frame_indices` (iterable of 0-based indices) skips decoding
    unselected frames for fast subsampling of long takes.
    """
    ctx = read_take_context(cpr_path)
    calibs = ctx["calibrations"]
    rig_poses = ctx["rig_poses"]
    skeletons = ctx["skeletons"]
    skel_ts = [s["t"] for s in skeletons]
    want = set(frame_indices) if frame_indices is not None else None
    max_want = max(want) if want else -1

    for idx, (t, payload) in enumerate(read_take(cpr_path)):
        if want is not None:
            if idx > max_want:
                break
            if idx not in want:
                continue
        decoded = decode_cpv_frame(payload, decode_color=decode_color)
        sid_s = str(decoded["sensor_id"])
        joints, sk_t, sk_dt = _nearest_skeleton(
            skeletons, skel_ts, t, max_skel_dt)
        decoded["t"] = float(t)
        decoded["calibration"] = calibs.get(sid_s)
        decoded["calibrations"] = calibs
        decoded["rig_poses"] = rig_poses
        decoded["skeleton_joints"] = joints
        decoded["skeleton_t"] = sk_t
        decoded["skeleton_dt"] = sk_dt
        yield decoded


def list_recordings(directory="recordings"):
    """All finished takes (sidecar metas), newest first."""
    items = []
    try:
        names = os.listdir(directory)
    except OSError:
        return items
    for name in names:
        if not name.endswith(".json") or name.endswith(".skel.json"):
            continue
        try:
            with open(os.path.join(directory, name)) as f:
                meta = json.load(f)
        except (OSError, ValueError):
            continue
        if isinstance(meta, dict) and meta.get("id"):
            items.append(meta)
    items.sort(key=lambda m: m.get("created", 0), reverse=True)
    return items


def delete_recording(directory, rec_id):
    """Remove a take's data file + sidecar. Returns True if anything went."""
    rid = _safe_id(rec_id)
    if rid is None:
        return False
    removed = False
    for suffix in (".cpr", ".json", ".skel.json"):
        try:
            os.remove(os.path.join(directory, rid + suffix))
            removed = True
        except OSError:
            pass
    return removed
