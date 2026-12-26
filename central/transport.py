"""
Browser-facing transport primitives for the central live-preview relay:
  - ClientSender: per-viewer writer thread with a latest-frame-per-sensor mailbox
    for binary clouds and an ordered, lossless queue for JSON text frames.
  - SceneBundler: barrier-with-metronome-deadline frame bundler for coherent
    multi-sensor presentation.
  - serve_http_request: plain HTTP handler sharing the WebSocket port for
    /recordings, /recordings/<id>, /recordings/<id>/meta, /api/health, /data/*,
    and static viewer files from web_dir.
"""

import collections
import json
import os
import ssl
import threading
import time
import urllib.parse

from central import recording


class ClientSender:
    """Per-viewer sender thread with a latest-frame mailbox.

    Every viewer socket gets its own writer thread so one slow or stalled viewer
    cannot block the node stream or other viewers. Binary cloud frames overwrite
    a per-sensor slot (freshness beats completeness). TEXT/JSON messages are
    queued in order and never dropped. Being the socket's sole writer also
    serialises frames without a separate per-client write lock.
    """

    def __init__(self, conn, on_error):
        self.conn = conn
        self._on_error = on_error
        self._cv = threading.Condition()
        self._texts = collections.deque()
        self._bundle = None                      # newest atomic bundle (list[bytes])
        self._frames = {}                        # legacy single-frame mailbox
        self._frame_order = collections.deque()  # legacy pending sensor ids
        self._closed = False
        self.dropped = 0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def put_frame(self, sensor_id, ws_frame):
        """Queue a single binary cloud frame; overwrites any unsent one for the
        sensor (legacy / --no-scene-sync callers)."""
        with self._cv:
            if self._closed:
                return
            self._put_frame_locked(sensor_id, ws_frame)
            self._cv.notify()

    def put_frames(self, frames):
        """Queue an entire scene bundle atomically: the newest whole bundle
        replaces any unsent pending bundle so sensors from two different
        bundles are never spliced together into one batch."""
        if not frames:
            return
        with self._cv:
            if self._closed:
                return
            if self._bundle is not None:
                self.dropped += len(self._bundle)
            if self._frames:
                self.dropped += len(self._frames)
                self._frames.clear()
                self._frame_order.clear()
            self._bundle = [ws_frame for _sid, ws_frame in frames]
            self._cv.notify()

    def _put_frame_locked(self, sensor_id, ws_frame):
        if sensor_id in self._frames:
            self.dropped += 1
        else:
            self._frame_order.append(sensor_id)
        self._frames[sensor_id] = ws_frame

    def put_text(self, ws_frame):
        """Queue a TEXT frame; ordered, never dropped."""
        with self._cv:
            if self._closed:
                return
            self._texts.append(ws_frame)
            self._cv.notify()

    def close(self):
        with self._cv:
            self._closed = True
            self._cv.notify()

    def _run(self):
        while True:
            with self._cv:
                while not (self._closed or self._texts
                           or self._bundle is not None or self._frame_order):
                    self._cv.wait()
                if self._closed:
                    return
                batch = list(self._texts)
                self._texts.clear()
                if self._bundle is not None:
                    batch.extend(self._bundle)
                    self._bundle = None
                while self._frame_order:
                    batch.append(self._frames.pop(self._frame_order.popleft()))
            try:
                if len(batch) == 1:
                    self.conn.sendall(batch[0])
                elif batch:
                    self.conn.sendall(b"".join(batch))
            except OSError:
                self._on_error(self.conn)
                return


class SceneBundler:
    """Presentation-coherent broadcast: hold each sensor's freshest finished
    frame and release all active sensors' frames together.

    Matching policy (prevents permanent 1-frame cross-camera phase-lock):
      1. Synced `frame_id` mode: when active sensors share hardware-synced
         `frame_id`s (spread <= FID_SYNC_MAX_DIFF), frames are bucketed by
         `frame_id` and late frames with `frame_id <= last_flushed_fid` are
         dropped instead of contaminating the next cycle.
      2. `capture_ns` fallback (+/-16 ms): when nodes have independent local
         `frame_id` counters (or `frame_id is None`) but share a wall/PTP
         clock (real nanosecond timestamps within 1 s), frames are clustered
         into +/-16 ms buckets and late frames belonging to an already-flushed
         instant are dropped.
      3. Latest-slot fallback: when neither `frame_id` nor shared `capture_ns`
         is available (e.g. unsynced clocks or synthetic `capture_ns=0`), falls
         back to per-sensor latest-slot barrier semantics.

    Flush policy: flush immediately when any bucket (newest preferred) has all
    active sensors, or at `max(last_flush + timeout, first_pending + GRACE_S)`,
    whichever comes first. A sensor silent for ACTIVE_TTL leaves the barrier.
    """

    ACTIVE_TTL = 1.5                # s without frames -> sensor leaves barrier
    REPORT_EVERY_S = 5.0            # sync-quality log cadence
    GRACE_S = 0.003                 # min wait after a bundle's first frame
    FID_SYNC_MAX_DIFF = 8           # max fid spread to treat fids as synced
    FID_RESET_DROP_MAX = 30         # drop late fids up to this many behind
    FID_SKEW_FALLBACK_FAILS = 8     # incomplete/late streak -> cap/latest
    FID_SKEW_COOLDOWN_S = 60.0      # re-probe fid mode after 60 s
    SYNC_CAP_WINDOW_NS = 16_000_000 # +/-16 ms capture_ns matching window
    CAP_CLOCK_MAX_DIFF_NS = 25_000_000     # 25 ms max spread for shared clock
    CAP_SKEW_FALLBACK_FAILS = 8            # incomplete/late streak -> latest
    CAP_SKEW_COOLDOWN_S = 60.0             # re-probe cap mode after 60 s
    CAP_MIN_REAL_NS = 5_000_000     # >= 5 ms distinguishes real ns timestamps
    CAP_RESET_BACK_NS = 2_000_000_000      # >2s backwards jump -> clock reset
    MAX_BUCKETS = 2

    def __init__(self, flush_fn, timeout=0.036, label="scene sync"):
        self._flush_fn = flush_fn
        self.timeout = timeout
        self.label = label
        self._cv = threading.Condition()
        self._buckets = []             # [[key, first_arr_t, {sid: (p,c,a,f)}]]
        self._mode = "latest"
        self._last_seen = {}           # sid -> monotonic time of last add
        self._last_fid = {}            # sid -> last non-None frame_id
        self._last_cap = {}            # sid -> last capture_ns
        self._last_flushed_fid = None
        self._last_flushed_cap = None
        self._last_flushed_sids = set()
        self._fid_skew_fails = 0
        self._fid_bad_until = 0.0
        self._cap_skew_fails = 0
        self._cap_clock_bad_until = 0.0
        self._last_flush = time.monotonic()
        self._closed = False
        self._stat = {"n": 0, "complete": 0, "late_dropped": 0,
                      "arr": 0.0, "arr_max": 0.0,
                      "cap": 0.0, "cap_max": 0.0}
        self._last_report = time.monotonic()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _detect_mode(self, now):
        active = self._active(now)
        if not active:
            return "latest"
        if len(active) == 1:
            sid = active[0]
            if self._last_fid.get(sid) is not None:
                return "fid"
            if self._last_cap.get(sid, 0) >= self.CAP_MIN_REAL_NS:
                return "cap"
            return "latest"
        fids = [self._last_fid.get(s) for s in active]
        if now >= self._fid_bad_until and all(f is not None for f in fids):
            if (max(fids) - min(fids)) <= self.FID_SYNC_MAX_DIFF:
                return "fid"
        caps = [self._last_cap.get(s, 0) for s in active]
        if (now >= self._cap_clock_bad_until
                and all(c >= self.CAP_MIN_REAL_NS for c in caps)
                and (max(caps) - min(caps)) <= self.CAP_CLOCK_MAX_DIFF_NS):
            return "cap"
        return "latest"

    def _switch_mode_if_needed(self, new_mode):
        if new_mode == self._mode:
            return
        # Re-bucket any currently pending entries into the new mode cleanly.
        old_entries = []
        for _k, _ft, entries in self._buckets:
            for sid, item in entries.items():
                old_entries.append((sid, item))
        self._buckets = []
        self._mode = new_mode
        if new_mode != "fid":
            self._last_flushed_fid = None
        if new_mode != "cap":
            self._last_flushed_cap = None
            self._last_flushed_sids = set()
        for sid, (payload, capture_ns, arr_t, fid) in old_entries:
            self._insert_bucket(sid, payload, capture_ns, arr_t, fid)

    def _insert_bucket(self, sensor_id, payload, capture_ns, now, frame_id):
        if self._mode == "fid" and frame_id is not None:
            for b in self._buckets:
                if b[0] == frame_id:
                    b[2][sensor_id] = (payload, capture_ns, now, frame_id)
                    return
            self._buckets.append([frame_id, now,
                                  {sensor_id: (payload, capture_ns, now, frame_id)}])
            self._buckets.sort(key=lambda b: b[0])
            if len(self._buckets) > self.MAX_BUCKETS:
                self._buckets = self._buckets[-self.MAX_BUCKETS:]
        elif self._mode == "cap" and capture_ns >= self.CAP_MIN_REAL_NS:
            best = None
            best_diff = self.SYNC_CAP_WINDOW_NS + 1
            for b in self._buckets:
                diff = abs(capture_ns - b[0])
                if diff <= self.SYNC_CAP_WINDOW_NS and diff < best_diff:
                    best = b
                    best_diff = diff
            if best is not None:
                best[2][sensor_id] = (payload, capture_ns, now, frame_id)
                return
            self._buckets.append([capture_ns, now,
                                  {sensor_id: (payload, capture_ns, now, frame_id)}])
            self._buckets.sort(key=lambda b: b[0])
            if len(self._buckets) > self.MAX_BUCKETS:
                self._buckets = self._buckets[-self.MAX_BUCKETS:]
        else:
            if not self._buckets:
                self._buckets.append([0, now, {}])
            self._buckets[0][2][sensor_id] = (payload, capture_ns, now, frame_id)

    def add(self, sensor_id, payload, capture_ns, frame_id=None):
        now = time.monotonic()
        cap = int(capture_ns) if capture_ns is not None else 0
        fid = int(frame_id) if frame_id is not None else None
        with self._cv:
            if self._closed:
                return
            self._last_seen[sensor_id] = now
            if fid is not None:
                self._last_fid[sensor_id] = fid
            if cap > 0:
                self._last_cap[sensor_id] = cap
            mode = self._detect_mode(now)
            self._switch_mode_if_needed(mode)

            # Drop late frames belonging to an already-flushed (or older)
            # instant so a single delayed packet never phase-locks the rig.
            if self._mode == "fid" and fid is not None and self._last_flushed_fid is not None:
                behind = self._last_flushed_fid - fid
                if 0 <= behind <= self.FID_RESET_DROP_MAX:
                    self._stat["late_dropped"] += 1
                    self._fid_skew_fails += 1
                    if self._fid_skew_fails >= self.FID_SKEW_FALLBACK_FAILS:
                        self._fid_bad_until = now + self.FID_SKEW_COOLDOWN_S
                        self._fid_skew_fails = 0
                        self._switch_mode_if_needed(self._detect_mode(now))
                        self._insert_bucket(sensor_id, payload, cap, now, fid)
                        self._cv.notify()
                    return
                if behind > self.FID_RESET_DROP_MAX:
                    # Counter wrapped or node restarted from 0: reset anchor.
                    self._last_flushed_fid = None
            elif (self._mode == "cap" and cap >= self.CAP_MIN_REAL_NS
                  and self._last_flushed_cap is not None):
                if cap < self._last_flushed_cap - self.CAP_RESET_BACK_NS:
                    # Replay loop or clock reset: clear anchor.
                    self._last_flushed_cap = None
                    self._last_flushed_sids = set()
                elif (cap < self._last_flushed_cap - self.SYNC_CAP_WINDOW_NS
                      or (cap <= self._last_flushed_cap + self.SYNC_CAP_WINDOW_NS
                          and sensor_id not in self._last_flushed_sids)):
                    self._stat["late_dropped"] += 1
                    self._cap_skew_fails += 1
                    if self._cap_skew_fails >= self.CAP_SKEW_FALLBACK_FAILS:
                        self._cap_clock_bad_until = now + self.CAP_SKEW_COOLDOWN_S
                        self._cap_skew_fails = 0
                        self._switch_mode_if_needed("latest")
                        self._insert_bucket(sensor_id, payload, cap, now, fid)
                        self._cv.notify()
                    return

            self._insert_bucket(sensor_id, payload, cap, now, fid)
            self._cv.notify()

    def close(self):
        with self._cv:
            self._closed = True
            self._cv.notify()

    def _active(self, now):
        return [s for s, t in self._last_seen.items()
                if now - t < self.ACTIVE_TTL]

    def _select_flush_bucket(self, active, now):
        """Return the bucket index to flush now, or None to keep waiting."""
        if not self._buckets:
            return None
        # Prefer the newest complete bucket (every active sensor present).
        for idx in range(len(self._buckets) - 1, -1, -1):
            entries = self._buckets[idx][2]
            if active and all(s in entries for s in active):
                return idx
        first_t = min(b[1] for b in self._buckets)
        due = max(self._last_flush + self.timeout, first_t + self.GRACE_S)
        if now >= due:
            # On timeout, flush the bucket with the most sensors (tie-break: newest).
            best_idx = len(self._buckets) - 1
            best_len = len(self._buckets[best_idx][2])
            for idx in range(len(self._buckets) - 2, -1, -1):
                blen = len(self._buckets[idx][2])
                if blen > best_len:
                    best_len = blen
                    best_idx = idx
            return best_idx
        return None

    def _run(self):
        while True:
            with self._cv:
                while True:
                    if self._closed:
                        return
                    now = time.monotonic()
                    if self._buckets:
                        active = self._active(now)
                        pick = self._select_flush_bucket(active, now)
                        if pick is not None:
                            break
                        first_t = min(b[1] for b in self._buckets)
                        due = max(self._last_flush + self.timeout,
                                  first_t + self.GRACE_S)
                        self._cv.wait(max(0.0, due - now))
                    else:
                        self._cv.wait()
                flushed_key, _ft, entries = self._buckets[pick]
                if self._mode == "fid":
                    self._last_flushed_fid = flushed_key
                    self._buckets = [b for b in self._buckets
                                     if b[0] > flushed_key]
                    if len(active) > 1:
                        if len(entries) >= len(active):
                            self._fid_skew_fails = 0
                        else:
                            self._fid_skew_fails += 1
                            if self._fid_skew_fails >= self.FID_SKEW_FALLBACK_FAILS:
                                self._fid_bad_until = now + self.FID_SKEW_COOLDOWN_S
                                self._fid_skew_fails = 0
                                self._switch_mode_if_needed(self._detect_mode(now))
                elif self._mode == "cap":
                    caps = [c for (_p, c, _a, _f) in entries.values() if c > 0]
                    ref_cap = max(caps) if caps else flushed_key
                    self._last_flushed_cap = ref_cap
                    self._last_flushed_sids = set(entries.keys())
                    cutoff = ref_cap + self.SYNC_CAP_WINDOW_NS
                    self._buckets = [b for b in self._buckets if b[0] > cutoff]
                    if len(active) > 1:
                        if len(entries) >= len(active):
                            self._cap_skew_fails = 0
                        else:
                            self._cap_skew_fails += 1
                            if self._cap_skew_fails >= self.CAP_SKEW_FALLBACK_FAILS:
                                self._cap_clock_bad_until = now + self.CAP_SKEW_COOLDOWN_S
                                self._cap_skew_fails = 0
                                self._switch_mode_if_needed("latest")
                else:
                    self._buckets = []
                batch = sorted(entries.items())
                self._last_flush = time.monotonic()
                n_active = len(self._active(self._last_flush))
            items = [(sid, p) for sid, (p, _c, _a, _f) in batch]
            self._record_stats(batch, n_active)
            self._flush_fn(items)

    def _record_stats(self, batch, n_active):
        s = self._stat
        s["n"] += 1
        if len(batch) >= n_active:
            s["complete"] += 1
        if len(batch) > 1:
            arrs = [a for _sid, (_p, _c, a, _f) in batch]
            arr = (max(arrs) - min(arrs)) * 1000.0
            s["arr"] += arr
            s["arr_max"] = max(s["arr_max"], arr)
            caps = [c for _sid, (_p, c, _a, _f) in batch if c]
            if len(caps) == len(batch):
                cap = (max(caps) - min(caps)) / 1e6
                s["cap"] += cap
                s["cap_max"] = max(s["cap_max"], cap)
        now = time.monotonic()
        if now - self._last_report >= self.REPORT_EVERY_S and s["n"]:
            print("[preview] %s [%s]: %.1f bundles/s | %d%% complete | %d late drop | "
                  "arrival spread avg %.1f max %.1f ms | capture spread avg "
                  "%.1f max %.1f ms (node clocks)" % (
                      self.label, self._mode, s["n"] / (now - self._last_report),
                      100 * s["complete"] // s["n"],
                      s["late_dropped"],
                      s["arr"] / s["n"], s["arr_max"],
                      s["cap"] / s["n"], s["cap_max"]))
            self._stat = {"n": 0, "complete": 0, "late_dropped": 0,
                          "arr": 0.0, "arr_max": 0.0,
                          "cap": 0.0, "cap_max": 0.0}
            self._last_report = now


# --- Plain HTTP serving on the browser port ---------------------------------

HTTP_CORS = (
    "Access-Control-Allow-Origin: *\r\n"
    "Access-Control-Allow-Methods: GET, HEAD, OPTIONS\r\n"
    "Access-Control-Allow-Headers: *\r\n"
    "Access-Control-Expose-Headers: Content-Length, Content-Range, "
    "Accept-Ranges, ETag\r\n"
)

HTTP_IMMUTABLE_CACHE = "public, max-age=31536000, immutable"
HTTP_KEEPALIVE_TIMEOUT = 15.0

# Explicit MIME types (never rely on mimetypes.guess_type, which can tag .gz
# with Content-Encoding: gzip and break client-side DecompressionStream).
MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".htm": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".wasm": "application/wasm",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
    ".txt": "text/plain; charset=utf-8",
    ".md": "text/plain; charset=utf-8",
    ".glsl": "text/plain; charset=utf-8",
    ".gz": "application/gzip",
    ".ply": "application/octet-stream",
    ".k4as": "application/octet-stream",
    ".cpr": "application/octet-stream",
    ".cpg1": "application/octet-stream",
    ".bin": "application/octet-stream",
}

_CHUNK_SIZE = 65536


def content_type_for(path):
    """Return the explicit MIME type for `path` (defaults to octet-stream)."""
    ext = os.path.splitext(path)[1].lower()
    return MIME_TYPES.get(ext, "application/octet-stream")


def has_demo_data(demo_dir):
    """True when `demo_dir` holds calibration.json and a .k4as(.gz) dataset."""
    if not demo_dir or not os.path.isdir(demo_dir):
        return False
    if not os.path.isfile(os.path.join(demo_dir, "calibration.json")):
        return False
    try:
        return any(name.endswith((".k4as", ".k4as.gz"))
                   for name in os.listdir(demo_dir))
    except OSError:
        return False


def _header_get(headers, name):
    if not headers:
        return None
    target = name.lower()
    if target in headers:
        return headers[target]
    for k, v in headers.items():
        if k.lower() == target:
            return v
    return None


def _parse_byte_range(range_header, size):
    """Parse a single HTTP `Range: bytes=...` header against a file of `size`.

    Returns:
      - None: no range (or unsupported unit / multi-range -> serve full 200)
      - "unsatisfiable": malformed or out-of-bounds range -> serve 416
      - (start, end): inclusive byte offsets with 0 <= start <= end < size
    """
    if not range_header:
        return None
    val = range_header.strip()
    if not val.lower().startswith("bytes="):
        return None
    spec = val[6:].strip()
    if "," in spec:
        return None
    if "-" not in spec:
        return "unsatisfiable"
    start_s, end_s = (p.strip() for p in spec.split("-", 1))
    if not start_s and not end_s:
        return "unsatisfiable"
    if not start_s:
        if not end_s.isdigit():
            return "unsatisfiable"
        suffix = int(end_s)
        if suffix <= 0 or size <= 0:
            return "unsatisfiable"
        return (max(0, size - suffix), size - 1)
    if not start_s.isdigit():
        return "unsatisfiable"
    start = int(start_s)
    if start >= size:
        return "unsatisfiable"
    if not end_s:
        return (start, size - 1)
    if not end_s.isdigit():
        return "unsatisfiable"
    end = int(end_s)
    if end < start:
        return "unsatisfiable"
    return (start, min(end, size - 1))


def should_keep_alive(request_line, headers=None):
    """RFC 9112 persistence decision: HTTP/1.1 defaults to keep-alive unless
    `Connection: close` is sent; HTTP/1.0 requires `Connection: keep-alive`."""
    parts = request_line.split()
    version = parts[2].upper() if len(parts) >= 3 else "HTTP/1.0"
    conn_hdr = _header_get(headers, "connection") or ""
    tokens = {tok.strip().lower() for tok in conn_hdr.split(",") if tok.strip()}
    if "close" in tokens:
        return False
    if version == "HTTP/1.1":
        return True
    return "keep-alive" in tokens


def _etag_matches(if_none_match, etag):
    """True when `If-None-Match` matches `etag` (handles `*`, weak `W/`, lists)."""
    if not if_none_match or not etag:
        return False
    target = etag.strip()
    if target.startswith("W/"):
        target = target[2:]
    for raw in if_none_match.split(","):
        tok = raw.strip()
        if tok == "*":
            return True
        if tok.startswith("W/"):
            tok = tok[2:]
        if tok == target:
            return True
    return False


def http_respond(conn, status, ctype, body, head_only=False,
                 extra_headers=None, keep_alive=False,
                 cache_control="no-cache"):
    """Write a complete HTTP/1.1 response with CORS, Cache-Control, and nosniff.
    Returns True if the write succeeded (and keep-alive may continue)."""
    lines = [
        "HTTP/1.1 %s\r\n" % status,
        HTTP_CORS,
        "Cache-Control: %s\r\n" % cache_control,
        "X-Content-Type-Options: nosniff\r\n",
        "Connection: %s\r\n" % ("keep-alive" if keep_alive else "close"),
    ]
    if ctype:
        lines.append("Content-Type: %s\r\n" % ctype)
    if extra_headers:
        for k, v in extra_headers:
            lines.append("%s: %s\r\n" % (k, v))
    lines.append("Content-Length: %d\r\n\r\n" % len(body))
    payload = "".join(lines).encode("ascii")
    if not head_only and body:
        payload += body
    try:
        conn.sendall(payload)
        return True
    except OSError:
        return False


def http_send_file(conn, path, ctype="application/octet-stream",
                   head_only=False, range_header=None, allow_range=False,
                   keep_alive=False, immutable=False, if_none_match=None,
                   emit_etag=False, extra_headers=None):
    """Stream a file over HTTP/1.1 (supports HEAD, optional byte Range,
    optional ETag/304 (immutable or revalidated no-cache), Keep-Alive, and
    zero-copy `socket.sendfile()` on plain TCP sockets with clean TLS/fallback
    loop). Never emits Content-Encoding: gzip so .gz files arrive verbatim."""
    try:
        f = open(path, "rb")
    except OSError:
        return http_respond(conn, "404 Not Found", "text/plain", b"not found",
                            head_only=head_only, keep_alive=keep_alive)
    with f:
        st = os.fstat(f.fileno())
        size = st.st_size
        cache_ctrl = HTTP_IMMUTABLE_CACHE if immutable else "no-cache"
        extra = list(extra_headers) if extra_headers else []
        etag = None
        if immutable or emit_etag:
            etag = '"%x-%x"' % (size, st.st_mtime_ns)
            extra.append(("ETag", etag))
            if _etag_matches(if_none_match, etag):
                hdrs = [("ETag", etag)]
                if allow_range:
                    hdrs.append(("Accept-Ranges", "bytes"))
                return http_respond(
                    conn, "304 Not Modified", None, b"",
                    head_only=True, extra_headers=hdrs,
                    keep_alive=keep_alive, cache_control=cache_ctrl)

        status = "200 OK"
        start = 0
        length = size
        if allow_range:
            extra.append(("Accept-Ranges", "bytes"))
            parsed = _parse_byte_range(range_header, size)
            if parsed == "unsatisfiable":
                return http_respond(
                    conn, "416 Range Not Satisfiable", "text/plain",
                    b"range not satisfiable", head_only=head_only,
                    extra_headers=[("Accept-Ranges", "bytes"),
                                   ("Content-Range", "bytes */%d" % size)],
                    keep_alive=keep_alive, cache_control=cache_ctrl)
            if parsed is not None:
                start, end = parsed
                length = end - start + 1
                status = "206 Partial Content"
                extra.append(("Content-Range",
                              "bytes %d-%d/%d" % (start, end, size)))
        lines = [
            "HTTP/1.1 %s\r\n" % status,
            HTTP_CORS,
            "Content-Type: %s\r\n" % ctype,
            "Cache-Control: %s\r\n" % cache_ctrl,
            "X-Content-Type-Options: nosniff\r\n",
            "Connection: %s\r\n" % ("keep-alive" if keep_alive else "close"),
        ]
        for k, v in extra:
            lines.append("%s: %s\r\n" % (k, v))
        lines.append("Content-Length: %d\r\n\r\n" % length)
        try:
            conn.sendall("".join(lines).encode("ascii"))
            if head_only or length == 0:
                return True
            if not isinstance(conn, ssl.SSLSocket) and hasattr(conn, "sendfile"):
                try:
                    sent = conn.sendfile(f, offset=start, count=length)
                    if sent == length:
                        return True
                    # Partial sendfile (rare): finish remainder via read loop.
                    start += sent
                    length -= sent
                except (AttributeError, NotImplementedError):
                    pass
            if start:
                f.seek(start)
            remaining = length
            while remaining > 0:
                chunk = f.read(min(_CHUNK_SIZE, remaining))
                if not chunk:
                    break
                conn.sendall(chunk)
                remaining -= len(chunk)
            return True
        except OSError:
            return False


def _resolve_safe_path(root_dir, rel_path):
    """Resolve an already-unquoted relative URL path under `root_dir`.

    Returns ("ok", abs_path), ("forbidden", None) on traversal/symlink escape,
    or ("missing", None) if the target does not exist as a regular file.
    """
    if "\x00" in rel_path or "\\" in rel_path:
        return ("forbidden", None)
    rel = rel_path.lstrip("/")
    if any(seg == ".." for seg in rel.split("/")):
        return ("forbidden", None)
    if not rel:
        return ("missing", None)
    root_real = os.path.realpath(root_dir)
    target_real = os.path.realpath(os.path.join(root_real, rel))
    try:
        inside = os.path.commonpath([root_real, target_real]) == root_real
    except ValueError:
        return ("forbidden", None)
    if not inside or target_real == root_real:
        return ("forbidden", None)
    if not os.path.isfile(target_real):
        return ("missing", None)
    return ("ok", target_real)


def _serve_static(conn, root_dir, rel_path, head_only, range_header,
                  keep_alive=False):
    kind, target = _resolve_safe_path(root_dir, rel_path)
    if kind == "forbidden":
        ok = http_respond(conn, "403 Forbidden", "text/plain", b"forbidden",
                          head_only=head_only, keep_alive=keep_alive)
        return True, ok
    if kind == "missing":
        return False, True
    ctype = content_type_for(target)
    ext = os.path.splitext(target)[1].lower()
    allow_range = ext in (".gz", ".cpr", ".cpg1", ".k4as", ".bin", ".ply")
    ok = http_send_file(conn, target, ctype=ctype, head_only=head_only,
                        range_header=range_header, allow_range=allow_range,
                        keep_alive=keep_alive)
    return True, ok


def _serve_avatars(conn, path, raw_query, avatars_dir, head_only,
                   range_header, if_none_match, keep_alive):
    """Serve GET/HEAD /avatars, /avatars/<id>?tier=high|standalone,
    /avatars/<id>/meta, and /avatars/<id>.ply with CORS, ETag, and strict
    path-traversal / symlink-escape protection."""
    from central import avatar_3dgs

    store = avatar_3dgs.AvatarStore(avatars_dir)
    if path in ("/avatars", "/avatars/"):
        body = json.dumps(store.list_avatars()).encode("utf-8")
        return http_respond(conn, "200 OK", "application/json", body,
                            head_only=head_only, keep_alive=keep_alive)

    rest = path[len("/avatars/"):]
    if "\\" in rest or any(seg == ".." for seg in rest.split("/")):
        return http_respond(conn, "403 Forbidden", "text/plain", b"forbidden",
                            head_only=head_only, keep_alive=keep_alive)

    if rest.endswith("/meta"):
        raw_id = rest[:-len("/meta")]
        if "/" in raw_id or avatar_3dgs.safe_avatar_id(raw_id) is None:
            return http_respond(conn, "403 Forbidden" if ("/" in raw_id or ".." in raw_id)
                                else "404 Not Found",
                                "text/plain", b"invalid avatar id",
                                head_only=head_only, keep_alive=keep_alive)
        if not avatars_dir or not os.path.isdir(avatars_dir):
            return http_respond(conn, "404 Not Found", "text/plain",
                                b"no such avatar", head_only=head_only,
                                keep_alive=keep_alive)
        kind, _target = _resolve_safe_path(avatars_dir, "%s/meta.json" % raw_id)
        if kind == "forbidden":
            return http_respond(conn, "403 Forbidden", "text/plain",
                                b"forbidden", head_only=head_only,
                                keep_alive=keep_alive)
        meta = store.read_meta(raw_id)
        if meta is None:
            return http_respond(conn, "404 Not Found", "text/plain",
                                b"no such avatar", head_only=head_only,
                                keep_alive=keep_alive)
        body = json.dumps(meta).encode("utf-8")
        return http_respond(conn, "200 OK", "application/json", body,
                            head_only=head_only, keep_alive=keep_alive)

    if "/" in rest:
        return http_respond(conn, "404 Not Found", "text/plain",
                            b"no such avatar", head_only=head_only,
                            keep_alive=keep_alive)

    if rest.endswith(".ply"):
        raw_id = rest[:-len(".ply")]
        aid = avatar_3dgs.safe_avatar_id(raw_id)
        if aid is None:
            return http_respond(conn, "404 Not Found", "text/plain",
                                b"no such avatar", head_only=head_only,
                                keep_alive=keep_alive)
        if not avatars_dir or not os.path.isdir(avatars_dir):
            return http_respond(conn, "404 Not Found", "text/plain",
                                b"no such avatar", head_only=head_only,
                                keep_alive=keep_alive)
        kind, target = _resolve_safe_path(
            avatars_dir, "%s/avatar_high.ply" % aid)
        if kind == "forbidden":
            return http_respond(conn, "403 Forbidden", "text/plain",
                                b"forbidden", head_only=head_only,
                                keep_alive=keep_alive)
        if kind == "missing":
            return http_respond(conn, "404 Not Found", "text/plain",
                                b"no such avatar ply", head_only=head_only,
                                keep_alive=keep_alive)
        return http_send_file(
            conn, target, ctype="application/octet-stream",
            head_only=head_only, range_header=range_header,
            allow_range=True, keep_alive=keep_alive,
            emit_etag=True, if_none_match=if_none_match,
            extra_headers=[("Content-Disposition",
                            'attachment; filename="%s.ply"' % aid)],
        )

    raw_id = rest[:-len(".cpg1")] if rest.endswith(".cpg1") else rest
    aid = avatar_3dgs.safe_avatar_id(raw_id)
    if aid is None:
        return http_respond(conn, "404 Not Found", "text/plain",
                            b"no such avatar", head_only=head_only,
                            keep_alive=keep_alive)
    qs = urllib.parse.parse_qs(raw_query, keep_blank_values=False)
    tier = (qs.get("tier", ["high"])[0] or "high").strip().lower()
    if tier not in avatar_3dgs.VALID_TIERS:
        return http_respond(conn, "400 Bad Request", "text/plain",
                            b"invalid tier (expected high or standalone)",
                            head_only=head_only, keep_alive=keep_alive)
    if not avatars_dir or not os.path.isdir(avatars_dir):
        return http_respond(conn, "404 Not Found", "text/plain",
                            b"no such avatar", head_only=head_only,
                            keep_alive=keep_alive)
    kind, target = _resolve_safe_path(
        avatars_dir, "%s/avatar_%s.cpg1" % (aid, tier))
    if kind == "forbidden":
        return http_respond(conn, "403 Forbidden", "text/plain",
                            b"forbidden", head_only=head_only,
                            keep_alive=keep_alive)
    if kind == "missing":
        return http_respond(conn, "404 Not Found", "text/plain",
                            b"no such avatar", head_only=head_only,
                            keep_alive=keep_alive)
    return http_send_file(
        conn, target, ctype="application/octet-stream",
        head_only=head_only, range_header=range_header,
        allow_range=True, keep_alive=keep_alive,
        emit_etag=True, if_none_match=if_none_match,
    )


def serve_http_request(conn, request_line, headers=None,
                       recordings_dir="recordings", web_dir=None,
                       demo_dir=None, health_fn=None, keep_alive=False,
                       avatars_dir="avatars"):
    """Handle one plain HTTP/1.1 request on the relay's browser port.
    Returns True if the response succeeded and the connection may stay open."""
    parts = request_line.split()
    method = parts[0].upper() if parts else ""
    raw_target = parts[1] if len(parts) > 1 else ""
    no_frag = raw_target.split("#", 1)[0]
    raw_path, _sep, raw_query = no_frag.partition("?")

    if method == "OPTIONS":
        return http_respond(conn, "204 No Content", None, b"",
                            keep_alive=keep_alive)
    if method not in ("GET", "HEAD"):
        return http_respond(conn, "405 Method Not Allowed", "text/plain",
                            b"GET or HEAD only", keep_alive=keep_alive)
    head_only = method == "HEAD"

    if "\x00" in raw_path:
        return http_respond(conn, "400 Bad Request", "text/plain", b"bad path",
                            head_only=head_only, keep_alive=keep_alive)
    path = urllib.parse.unquote(raw_path)
    if "\x00" in path or not path.startswith("/"):
        return http_respond(conn, "400 Bad Request", "text/plain", b"bad path",
                            head_only=head_only, keep_alive=keep_alive)

    range_header = _header_get(headers, "range")
    if_none_match = _header_get(headers, "if-none-match")

    if path == "/api/health":
        if health_fn is not None:
            info = health_fn()
        else:
            info = {"ok": True, "wire": "cpv1", "sensors": [],
                    "has_demo": has_demo_data(demo_dir)}
        body = json.dumps(info).encode("utf-8")
        return http_respond(conn, "200 OK", "application/json", body,
                            head_only=head_only, keep_alive=keep_alive)

    if path in ("/recordings", "/recordings/"):
        body = json.dumps(
            recording.list_recordings(recordings_dir)).encode("utf-8")
        return http_respond(conn, "200 OK", "application/json", body,
                            head_only=head_only, keep_alive=keep_alive)

    if path.startswith("/recordings/"):
        rest = path[len("/recordings/"):]
        if rest.endswith("/meta"):
            rec_id = rest[:-len("/meta")]
            meta = recording.read_meta(recordings_dir, rec_id)
            if meta is not None:
                body = json.dumps(meta).encode("utf-8")
                return http_respond(conn, "200 OK", "application/json", body,
                                    head_only=head_only, keep_alive=keep_alive)
            return http_respond(conn, "404 Not Found", "text/plain",
                                b"no such recording", head_only=head_only,
                                keep_alive=keep_alive)
        if rest.endswith("/skeleton"):
            rec_id = rest[:-len("/skeleton")]
            skel = recording.skeleton_path(recordings_dir, rec_id)
            if skel and os.path.isfile(skel):
                return http_send_file(
                    conn, skel, ctype="application/json",
                    head_only=head_only, range_header=range_header,
                    allow_range=False, keep_alive=keep_alive,
                    immutable=True, if_none_match=if_none_match)
            return http_respond(conn, "404 Not Found", "text/plain",
                                b"no skeleton track", head_only=head_only,
                                keep_alive=keep_alive)
        take = recording.take_path(recordings_dir, rest)
        if take and os.path.isfile(take):
            # A finished take has an atomic JSON sidecar and is immutable on
            # disk; in-progress takes stay no-cache.
            is_completed = recording.read_meta(recordings_dir, rest) is not None
            return http_send_file(
                conn, take, ctype="application/octet-stream",
                head_only=head_only, range_header=range_header,
                allow_range=True, keep_alive=keep_alive,
                immutable=is_completed, if_none_match=if_none_match)
        return http_respond(conn, "404 Not Found", "text/plain",
                            b"no such recording", head_only=head_only,
                            keep_alive=keep_alive)

    if path == "/avatars" or path.startswith("/avatars/"):
        return _serve_avatars(
            conn, path, raw_query, avatars_dir, head_only,
            range_header, if_none_match, keep_alive)

    if path == "/data" or path.startswith("/data/"):
        if demo_dir and os.path.isdir(demo_dir):
            rel = path[len("/data"):]
            handled, ok = _serve_static(conn, demo_dir, rel, head_only,
                                        range_header, keep_alive=keep_alive)
            if handled:
                return ok
        return http_respond(conn, "404 Not Found", "text/plain", b"not found",
                            head_only=head_only, keep_alive=keep_alive)

    if web_dir and os.path.isdir(web_dir):
        rel = "index.html" if path == "/" else path
        handled, ok = _serve_static(conn, web_dir, rel, head_only,
                                    range_header, keep_alive=keep_alive)
        if handled:
            return ok
        if path == "/favicon.ico":
            return http_respond(conn, "204 No Content", None, b"",
                                head_only=head_only, keep_alive=keep_alive)
        return http_respond(conn, "404 Not Found", "text/plain", b"not found",
                            head_only=head_only, keep_alive=keep_alive)

    return http_respond(conn, "404 Not Found", "text/plain",
                        b"try /recordings", head_only=head_only,
                        keep_alive=keep_alive)
