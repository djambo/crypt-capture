// Zero-dependency CPR1 scene-recording container indexer and playback controller
// (see docs/preview_protocol.md and central/recording.py).
//
// CPR1 binary layout (little-endian):
//   header: magic "CPR1" (4s) | u16 version (= 1) | u16 reserved
//   frame:  f64 t (seconds since start) | u32 len | verbatim CPV1/CPV2/CPV3 frame
//
// `parseCpr1` builds a zero-copy frame index over the input buffer and cleanly
// tolerates a truncated tail (e.g. a crash mid-write), stopping at the last
// intact frame. `CprPlayer` supports CPV1, CPV2, and standalone CPV3 takes
// (using `meta.calibrations`, with optional `setFallbackCalibs` for older CPV3
// takes lacking sidecar calibration).

import { CpvScratchPool, parseFrame, peekHeader } from './cpv.js';
import { normalizeSensorCalib } from './k4a_data.js';

export const CPR1_MAGIC = 0x43505231; // "CPR1" big-endian u32
export const CPR1_HEADER_BYTES = 8;
export const CPR1_FRAME_HEADER_BYTES = 12; // f64 t + u32 len
export const DEFAULT_BUNDLE_WINDOW_SEC = 0.016; // 16 ms coherent multi-cam bundle window

// CPR2 Seekable GOP Container constants (locked Phase 2 contract #26).
export const CPR2_MAGIC = 0x43505232; // "CPR2" big-endian u32
export const CPR2_FOOTER_MAGIC = 0x32525043; // "2RPC" big-endian u32
export const CPR2_HEADER_BYTES = 32; // <4sHHIIQII>
export const CPR2_RECORD_HEADER_BYTES = 16; // <dII> t_s, payload_len, reserved
export const CPR2_SEEK_ENTRY_BYTES = 24; // <dQIHH>
export const CPR2_FOOTER_BYTES = 24; // <QII4sI>
export const CPR2_FLAG_ZLIB_GOPS = 0x01;

const DEFAULT_MAX_CACHED_GOPS = 24;
const DEFAULT_MAX_CACHE_BYTES = 20 * 1024 * 1024;
const DEFAULT_PREFETCH_GOPS = 2;

function pad4(n) {
  return (4 - (n & 3)) & 3;
}

// IEEE 802.3 CRC-32 table matching Python's `zlib.crc32`.
const CRC32_TABLE = (() => {
  const tbl = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let j = 0; j < 8; j++) {
      c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    }
    tbl[i] = c >>> 0;
  }
  return tbl;
})();

export function crc32(bytes) {
  const u8 = bytes instanceof Uint8Array
    ? bytes
    : (ArrayBuffer.isView(bytes)
        ? new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength)
        : new Uint8Array(bytes));
  let crc = 0xffffffff;
  for (let i = 0; i < u8.length; i++) {
    crc = CRC32_TABLE[(crc ^ u8[i]) & 0xff] ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function readU64LE(dv, off) {
  const lo = dv.getUint32(off, true);
  const hi = dv.getUint32(off + 4, true);
  return hi * 4294967296 + lo;
}

export async function decompressZlibBytes(bytes) {
  const u8 = bytes instanceof Uint8Array
    ? bytes
    : (ArrayBuffer.isView(bytes)
        ? new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength)
        : new Uint8Array(bytes));
  if (typeof DecompressionStream !== 'undefined') {
    const ds = new DecompressionStream('deflate');
    const stream = new Blob([u8]).stream().pipeThrough(ds);
    return new Response(stream).arrayBuffer();
  }
  throw new Error('DecompressionStream(deflate) is not supported in this environment');
}

/**
 * Parse a complete `CPR2` ArrayBuffer's 32B header, embedded calibration JSON,
 * 24B `2RPC` footer, and CRC32-validated Seek Index.
 */
export function parseCpr2Meta(arrayBuffer) {
  let buf;
  let baseOffset = 0;
  let byteLength = 0;
  if (arrayBuffer instanceof ArrayBuffer) {
    buf = arrayBuffer;
    byteLength = buf.byteLength;
  } else if (ArrayBuffer.isView(arrayBuffer)) {
    buf = arrayBuffer.buffer;
    baseOffset = arrayBuffer.byteOffset;
    byteLength = arrayBuffer.byteLength;
  } else {
    throw new Error('Invalid CPR2 buffer');
  }
  if (byteLength < CPR2_HEADER_BYTES + CPR2_FOOTER_BYTES) {
    throw new Error('CPR2 buffer too short');
  }
  const dv = new DataView(buf, baseOffset, byteLength);
  if (dv.getUint32(0, false) !== CPR2_MAGIC) {
    throw new Error('Invalid CPR2 magic header');
  }
  const version = dv.getUint16(4, true);
  if (version !== 2) {
    throw new Error(`Unsupported CPR2 version: ${version}`);
  }
  const flags = dv.getUint16(6, true);
  const gopMs = dv.getUint32(8, true);
  const nSensors = dv.getUint32(12, true);
  const calibOffset = readU64LE(dv, 16);
  const calibLen = dv.getUint32(24, true);

  let calibJson = null;
  if (calibLen > 0) {
    if (calibOffset + calibLen > byteLength) {
      throw new Error('CPR2 calibration JSON out of bounds');
    }
    const rawJson = new Uint8Array(buf, baseOffset + calibOffset, calibLen);
    const text = new TextDecoder('utf-8').decode(rawJson);
    calibJson = JSON.parse(text);
  }

  const footerOff = byteLength - CPR2_FOOTER_BYTES;
  const indexOffset = readU64LE(dv, footerOff);
  const indexLen = dv.getUint32(footerOff + 8, true);
  const numGops = dv.getUint32(footerOff + 12, true);
  const footerMagic = dv.getUint32(footerOff + 16, false);
  const expectedCrc = dv.getUint32(footerOff + 20, true);
  if (footerMagic !== CPR2_FOOTER_MAGIC) {
    throw new Error('Invalid CPR2 footer magic (expected 2RPC)');
  }
  if (indexOffset + indexLen > footerOff || indexLen < numGops * CPR2_SEEK_ENTRY_BYTES) {
    throw new Error('CPR2 seek index out of bounds');
  }
  const indexBytes = new Uint8Array(buf, baseOffset + indexOffset, indexLen);
  const actualCrc = crc32(indexBytes);
  if (actualCrc !== expectedCrc) {
    throw new Error(`CPR2 seek index CRC32 mismatch (got ${actualCrc}, expected ${expectedCrc})`);
  }

  const seekIndex = [];
  let totalFrames = 0;
  for (let i = 0; i < numGops; i++) {
    const off = indexOffset + i * CPR2_SEEK_ENTRY_BYTES;
    const t = dv.getFloat64(off, true);
    const offset = readU64LE(dv, off + 8);
    const len = dv.getUint32(off + 16, true);
    const frames = dv.getUint16(off + 20, true);
    const gopFlags = dv.getUint16(off + 22, true);
    seekIndex.push({ t, offset, len, frames, flags: gopFlags });
    totalFrames += frames;
  }

  return {
    format: 'CPR2',
    version,
    flags,
    gopMs,
    nSensors,
    calibOffset,
    calibLen,
    calibJson,
    seekIndex,
    totalFrames,
    sensors: (calibJson && Array.isArray(calibJson.sensors)) ? calibJson.sensors : [],
    wireFormats: (calibJson && Array.isArray(calibJson.wire_formats)) ? calibJson.wire_formats : [],
    calibrations: (calibJson && calibJson.calibrations) || null,
    rig_poses: (calibJson && calibJson.rig_poses) || null,
  };
}

/**
 * Parse an uncompressed `CPR2` GOP body into zero-copy frame index entries.
 * Each record: `<dII>` (t_s f64, payload_len u32, reserved u32) + payload + pad4(payload_len).
 */
export function parseCpr2Gop(buffer, byteOffset = 0, byteLength = undefined) {
  let buf;
  let base = 0;
  let len = 0;
  if (buffer instanceof ArrayBuffer) {
    buf = buffer;
    base = byteOffset;
    len = byteLength === undefined ? buf.byteLength - byteOffset : byteLength;
  } else if (ArrayBuffer.isView(buffer)) {
    buf = buffer.buffer;
    base = buffer.byteOffset + byteOffset;
    len = byteLength === undefined ? buffer.byteLength - byteOffset : byteLength;
  } else {
    throw new Error('Invalid CPR2 GOP buffer');
  }
  const dv = new DataView(buf, base, len);
  const frames = [];
  let rel = 0;
  let prevT = -Infinity;
  let needsSort = false;
  while (rel + CPR2_RECORD_HEADER_BYTES <= len) {
    const t = dv.getFloat64(rel, true);
    const payloadLen = dv.getUint32(rel + 8, true);
    const start = rel + CPR2_RECORD_HEADER_BYTES;
    if (!Number.isFinite(t) || start + payloadLen > len) break;
    const absOffset = base + start;
    const hdr = peekHeader(buf, absOffset, payloadLen);
    if (hdr) {
      if (t < prevT) needsSort = true;
      prevT = t;
      frames.push({
        t,
        sensorId: hdr.sensorId,
        frameId: hdr.frameId,
        count: hdr.count,
        magic: hdr.magic,
        offset: absOffset,
        length: payloadLen,
      });
    }
    rel = start + payloadLen + pad4(payloadLen);
  }
  if (needsSort) frames.sort((a, b) => a.t - b.t);
  return { frames, buffer: buf, byteLength: len };
}

function findGopIndexForTime(seekIndex, tSec) {
  if (!seekIndex || seekIndex.length === 0) return -1;
  let lo = 0;
  let hi = seekIndex.length - 1;
  let ans = 0;
  while (lo <= hi) {
    const mid = (lo + hi) >>> 1;
    if (seekIndex[mid].t <= tSec) {
      ans = mid;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  return ans;
}

function upperBoundTime(frames, t) {
  let lo = 0;
  let hi = frames.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (frames[mid].t <= t) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

function hasUsableDepthCalib(calib) {
  return Boolean(calib && calib.depth && calib.depth.w > 0 && calib.depth.h > 0);
}

/**
 * Parse a `CPR1` binary recording into a zero-copy frame index.
 * Throws an `Error` if the header is too short, magic is not `CPR1`, or the
 * container version is unsupported. Truncated trailing records are ignored and
 * flagged via `truncated: true`.
 */
export function parseCpr1(arrayBuffer) {
  let buf;
  let baseOffset;
  let byteLength;
  if (arrayBuffer instanceof ArrayBuffer) {
    buf = arrayBuffer;
    baseOffset = 0;
    byteLength = arrayBuffer.byteLength;
  } else if (typeof SharedArrayBuffer !== 'undefined' && arrayBuffer instanceof SharedArrayBuffer) {
    buf = arrayBuffer;
    baseOffset = 0;
    byteLength = arrayBuffer.byteLength;
  } else if (ArrayBuffer.isView(arrayBuffer)) {
    buf = arrayBuffer.buffer;
    baseOffset = arrayBuffer.byteOffset;
    byteLength = arrayBuffer.byteLength;
  } else {
    throw new TypeError('parseCpr1 expects an ArrayBuffer or ArrayBufferView');
  }

  if (byteLength < CPR1_HEADER_BYTES) {
    throw new Error(`CPR1 buffer too short (${byteLength} bytes)`);
  }

  const dv = new DataView(buf, baseOffset, byteLength);
  if (dv.getUint32(0, false) !== CPR1_MAGIC) {
    throw new Error('Invalid CPR1 magic header');
  }
  const version = dv.getUint16(4, true);
  if (version !== 1) {
    throw new Error(`Unsupported CPR1 version: ${version}`);
  }

  const frames = [];
  const sensorSet = new Set();
  const formatSet = new Set();
  let maxCount = 0;
  let maxT = 0;
  let prevT = -Infinity;
  let needsSort = false;
  let truncated = false;
  let rel = CPR1_HEADER_BYTES;

  while (rel + CPR1_FRAME_HEADER_BYTES <= byteLength) {
    const t = dv.getFloat64(rel, true);
    const len = dv.getUint32(rel + 8, true);
    const start = rel + CPR1_FRAME_HEADER_BYTES;
    if (!Number.isFinite(t) || start + len > byteLength) {
      truncated = true;
      break;
    }

    const absOffset = baseOffset + start;
    const hdr = peekHeader(buf, absOffset, len);
    if (hdr) {
      if (t < prevT) needsSort = true;
      prevT = t;
      frames.push({
        t,
        sensorId: hdr.sensorId,
        frameId: hdr.frameId,
        count: hdr.count,
        magic: hdr.magic,
        offset: absOffset,
        length: len,
      });
      sensorSet.add(hdr.sensorId);
      formatSet.add(hdr.magic);
      if (hdr.count > maxCount) maxCount = hdr.count;
      if (t > maxT) maxT = t;
    }
    rel = start + len;
  }

  if (rel < byteLength) {
    truncated = true;
  }

  if (needsSort) {
    frames.sort((a, b) => a.t - b.t);
  }

  const sensors = Array.from(sensorSet).sort((a, b) => a - b);
  const wireFormats = Array.from(formatSet).sort();
  const duration = frames.length > 0 ? Math.max(0, maxT) : 0;

  return {
    version,
    frames,
    duration,
    sensors,
    maxCount,
    wireFormats,
    truncated,
    buffer: buf,
  };
}

/**
 * Source-agnostic `CPR1` playback controller driven by `update(dtSec, onFrame)`.
 *
 * Emits at most the latest frame per sensor crossed in `[prevT, t]` during
 * playback. On `seek(tSec)` and `step(deltaFrames)`, emits the latest frame for
 * EACH sensor at or before the target position (immediately if an optional
 * `onFrame` callback is supplied, otherwise on the next `update()` call even
 * while paused or stopped).
 */
export class CprPlayer {
  constructor({ onEnded = null, loop = true, speed = 1.0, bundleWindowSec = DEFAULT_BUNDLE_WINDOW_SEC } = {}) {
    this._onEnded = onEnded;
    this._take = null;
    this._stream = null;
    this._meta = null;
    this._loadId = 0;
    this._calibs = new Map();
    this._fallbackCalibs = new Map();
    this._cpv3Sensors = [];
    this._cpvPool = new CpvScratchPool(4);
    this._bundleWindowSec =
      Number.isFinite(bundleWindowSec) && bundleWindowSec >= 0
        ? bundleWindowSec
        : DEFAULT_BUNDLE_WINDOW_SEC;

    this._playing = false;
    this._paused = false;
    this._loop = Boolean(loop);
    this._speed = Number.isFinite(speed) && speed >= 0 ? speed : 1.0;
    this._time = 0;
    this._cursor = 0;
    this._frameIndex = 0;
    this._pendingSnapshot = null;
    this._cpvPool.clear();
  }

  _loadCalibsFromMeta(meta) {
    this._calibs.clear();
    const rawCalibs = meta && meta.calibrations;
    const rigSensors =
      meta && meta.rig_poses && meta.rig_poses.sensors
        ? meta.rig_poses.sensors
        : null;
    if (rawCalibs && typeof rawCalibs === 'object') {
      const entries =
        rawCalibs instanceof Map ? rawCalibs.entries() : Object.entries(rawCalibs);
      for (const [k, raw] of entries) {
        if (!raw || typeof raw !== 'object') continue;
        const sid = Number(raw.sensorId ?? raw.sensor ?? k);
        if (!Number.isFinite(sid)) continue;
        let source = raw;
        if (raw.rig == null && rigSensors && rigSensors[String(sid)]) {
          source = { ...raw, sensor: sid, rig: rigSensors[String(sid)] };
        } else if (raw.sensor === undefined && raw.sensorId === undefined) {
          source = { ...raw, sensor: sid };
        }
        const norm = normalizeSensorCalib(source, raw.key ? raw : null);
        if (norm) {
          this._calibs.set(sid, norm);
        }
      }
    }
  }

  /**
   * Load a `CPR1` buffer and optional sidecar metadata (including
   * `meta.calibrations` and `meta.rig_poses`). Returns `getState()`.
   */
  load(arrayBuffer, meta = null) {
    const take = parseCpr1(arrayBuffer);
    this._loadId++;
    this._stream = null;
    this._take = take;
    this._meta = meta && typeof meta === 'object' ? meta : null;
    this._playing = false;
    this._paused = false;
    this._time = 0;
    this._cursor = 0;
    this._frameIndex = 0;
    this._pendingSnapshot = null;

    const cpv3Set = new Set();
    for (let i = 0; i < take.frames.length; i++) {
      const m = take.frames[i].magic;
      if (m === 'CPV3' || m === 'CPV4') {
        cpv3Set.add(take.frames[i].sensorId);
      }
    }
    this._cpv3Sensors = Array.from(cpv3Set).sort((a, b) => a - b);
    this._loadCalibsFromMeta(this._meta);

    return this.getState();
  }

  /**
   * Initialize instant-start `CPR2` GOP streaming playback from sidecar `/meta`
   * (containing `seek_index`) + a `fetchRangeFn(startByte, endByteInclusive)`
   * Range fetcher. Fetches ONLY GOP 0 to start (<150 ms) and prefetches ahead
   * into a bounded LRU cache.
   */
  async loadStreaming(
    meta,
    fetchRangeFn,
    {
      decodeWorker = null,
      maxCachedGops = DEFAULT_MAX_CACHED_GOPS,
      maxCacheBytes = DEFAULT_MAX_CACHE_BYTES,
      prefetchGops = DEFAULT_PREFETCH_GOPS,
    } = {}
  ) {
    if (!meta || !Array.isArray(meta.seek_index) || meta.seek_index.length === 0) {
      throw new Error('CPR2 streaming requires meta.seek_index with at least 1 GOP');
    }
    if (typeof fetchRangeFn !== 'function') {
      throw new Error('CPR2 streaming requires a fetchRangeFn(start, end) callback');
    }

    const loadId = ++this._loadId;
    this._take = null;
    this._meta = meta;
    this._playing = false;
    this._paused = false;
    this._time = 0;
    this._cursor = 0;
    this._frameIndex = 0;
    this._pendingSnapshot = null;
    this._cpvPool.clear();

    const seekIndex = meta.seek_index.map((g, idx) => ({
      index: idx,
      t: Number(g.t) || 0,
      offset: Number(g.offset) || 0,
      len: Number(g.len) || 0,
      frames: Number(g.frames) || 0,
      flags: Number(g.flags) || 0,
    }));
    const gopStartFrame = new Array(seekIndex.length);
    let totalFrames = 0;
    for (let i = 0; i < seekIndex.length; i++) {
      gopStartFrame[i] = totalFrames;
      totalFrames += seekIndex[i].frames;
    }

    const sensors = Array.isArray(meta.sensors)
      ? meta.sensors.map(Number).filter(Number.isFinite).sort((a, b) => a - b)
      : [];
    const wireFormats = Array.isArray(meta.wire_formats)
      ? meta.wire_formats.slice()
      : (Array.isArray(meta.wireFormats) ? meta.wireFormats.slice() : []);
    const duration = Number(meta.duration_s ?? meta.duration ?? 0);

    this._stream = {
      loadId,
      seekIndex,
      gopStartFrame,
      totalFrames,
      duration,
      sensors,
      wireFormats,
      maxCount: Number(meta.max_count ?? meta.maxCount ?? 0),
      fetchRange: fetchRangeFn,
      decodeWorker,
      maxCachedGops: Math.max(2, maxCachedGops | 0),
      maxCacheBytes: Math.max(1024 * 1024, maxCacheBytes | 0),
      prefetchGops: Math.max(0, prefetchGops | 0),
      cache: new Map(), // gopIdx -> { frames, buffer, bytes, lastUsed }
      inFlight: new Map(), // gopIdx -> Promise
      cacheBytes: 0,
      lruTick: 0,
      curGopIdx: 0,
      curCursor: 0,
      pendingSeek: null, // { t, gopIdx, onFrame }
    };

    const needsCalib = wireFormats.includes('CPV3') || wireFormats.includes('CPV4');
    this._cpv3Sensors = needsCalib ? sensors.slice() : [];
    this._loadCalibsFromMeta(meta);

    // Fetch GOP 0 immediately for instant start, then kick off background prefetch.
    const gop0 = await this.ensureGop(0);
    if (!this._stream || this._stream.loadId !== loadId) {
      return this.getState();
    }
    if (gop0 && gop0.frames.length > 0) {
      this._discoverStreamMetadataFromGop(gop0);
      if (this._stream.duration <= 0) {
        const last = gop0.frames[gop0.frames.length - 1];
        this._stream.duration = Math.max(0, last.t);
      }
    }
    this._prefetchAhead(0);
    return this.getState();
  }

  _discoverStreamMetadataFromGop(gop) {
    const st = this._stream;
    if (!st || !gop) return;
    const sensorSet = new Set(st.sensors);
    const fmtSet = new Set(st.wireFormats);
    for (let i = 0; i < gop.frames.length; i++) {
      const f = gop.frames[i];
      sensorSet.add(f.sensorId);
      fmtSet.add(f.magic);
      if (f.count > st.maxCount) st.maxCount = f.count;
    }
    st.sensors = Array.from(sensorSet).sort((a, b) => a - b);
    st.wireFormats = Array.from(fmtSet).sort();
    if (st.wireFormats.includes('CPV3') || st.wireFormats.includes('CPV4')) {
      this._cpv3Sensors = st.sensors.slice();
    }
  }

  async ensureGop(gopIdx) {
    const st = this._stream;
    if (!st || gopIdx < 0 || gopIdx >= st.seekIndex.length) return null;
    const cached = st.cache.get(gopIdx);
    if (cached) {
      cached.lastUsed = ++st.lruTick;
      return cached;
    }
    const existing = st.inFlight.get(gopIdx);
    if (existing) return existing;

    const entry = st.seekIndex[gopIdx];
    const loadId = st.loadId;
    const job = (async () => {
      try {
        if (entry.len <= 0) {
          return { frames: [], buffer: new ArrayBuffer(0), bytes: 0, lastUsed: ++st.lruTick };
        }
        const rawBuf = await st.fetchRange(entry.offset, entry.offset + entry.len - 1);
        if (!this._stream || this._stream.loadId !== loadId) return null;
        let gopBuf = rawBuf;
        if (entry.flags & CPR2_FLAG_ZLIB_GOPS) {
          gopBuf = st.decodeWorker && typeof st.decodeWorker.decompressZlibAsync === 'function'
            ? await st.decodeWorker.decompressZlibAsync(rawBuf, { transfer: true })
            : await decompressZlibBytes(rawBuf);
        }
        if (!this._stream || this._stream.loadId !== loadId) return null;
        const parsed = parseCpr2Gop(gopBuf);
        const rec = {
          frames: parsed.frames,
          buffer: parsed.buffer,
          bytes: parsed.byteLength,
          lastUsed: ++st.lruTick,
        };
        st.cache.set(gopIdx, rec);
        st.cacheBytes += rec.bytes;
        this._discoverStreamMetadataFromGop(rec);
        this._evictLruGops(gopIdx);
        return rec;
      } finally {
        if (this._stream && this._stream.loadId === loadId) {
          this._stream.inFlight.delete(gopIdx);
        }
      }
    })();

    st.inFlight.set(gopIdx, job);
    return job;
  }

  _evictLruGops(pinnedGopIdx) {
    const st = this._stream;
    if (!st) return;
    while (
      st.cache.size > 1 &&
      (st.cache.size > st.maxCachedGops || st.cacheBytes > st.maxCacheBytes)
    ) {
      let victimKey = -1;
      let victimTick = Infinity;
      for (const [k, rec] of st.cache.entries()) {
        if (k === pinnedGopIdx || k === st.curGopIdx) continue;
        if (rec.lastUsed < victimTick) {
          victimTick = rec.lastUsed;
          victimKey = k;
        }
      }
      if (victimKey < 0) break;
      const victim = st.cache.get(victimKey);
      st.cache.delete(victimKey);
      st.cacheBytes = Math.max(0, st.cacheBytes - (victim ? victim.bytes : 0));
    }
  }

  _prefetchAhead(gopIdx) {
    const st = this._stream;
    if (!st || st.prefetchGops <= 0) return;
    const total = st.seekIndex.length;
    for (let d = 1; d <= st.prefetchGops; d++) {
      let target = gopIdx + d;
      if (target >= total) {
        if (!this._loop) break;
        target = target % total;
      }
      if (!st.cache.has(target) && !st.inFlight.has(target)) {
        void this.ensureGop(target).catch(() => {});
      }
    }
  }

  isStreaming() {
    return Boolean(this._stream);
  }

  /** Release the loaded recording buffer and reset playback state. */
  unload() {
    this._loadId++;
    this._take = null;
    if (this._stream) {
      this._stream.cache.clear();
      this._stream.inFlight.clear();
      this._stream = null;
    }
    this._meta = null;
    this._calibs.clear();
    this._cpv3Sensors = [];
    this._playing = false;
    this._paused = false;
    this._time = 0;
    this._cursor = 0;
    this._frameIndex = 0;
    this._pendingSnapshot = null;
    this._cpvPool.clear();
  }

  dispose() {
    this.unload();
    this._fallbackCalibs.clear();
  }

  /**
   * Provide fallback `SensorCalib` (or raw `sensor_calib`) entries for older
   * `CPV3` takes that lack sidecar `meta.calibrations`. Accepts a `Map`, plain
   * object, or `null` to clear. Sidecar calibrations always take precedence.
   */
  setFallbackCalibs(map) {
    this._fallbackCalibs.clear();
    if (!map || typeof map !== 'object') return;
    const entries = map instanceof Map ? map.entries() : Object.entries(map);
    for (const [k, raw] of entries) {
      if (!raw || typeof raw !== 'object') continue;
      const sid = Number(raw.sensorId ?? raw.sensor ?? k);
      if (!Number.isFinite(sid)) continue;
      const source =
        raw.sensor === undefined && raw.sensorId === undefined
          ? { ...raw, sensor: sid }
          : raw;
      const norm = normalizeSensorCalib(source, raw.key ? raw : null);
      if (norm) {
        this._fallbackCalibs.set(sid, norm);
      }
    }
  }

  getCalib(sensorId) {
    return this._calibs.get(sensorId) || this._fallbackCalibs.get(sensorId) || null;
  }

  /**
   * Return a `Map<number, SensorCalib>` of all calibrations applicable to the
   * loaded take (sidecar entries overriding fallback entries).
   */
  getAllCalibs() {
    const out = new Map();
    const sensors = this._take ? this._take.sensors : (this._stream ? this._stream.sensors : []);
    for (const sid of sensors) {
      const fb = this._fallbackCalibs.get(sid);
      if (fb) out.set(sid, fb);
    }
    for (const [sid, calib] of this._calibs) {
      out.set(sid, calib);
    }
    return out;
  }

  play({ fromStart = false } = {}) {
    if (this._stream) {
      if (this._stream.seekIndex.length === 0) return false;
      if (fromStart || this._time >= this._stream.duration) {
        this._time = 0;
        this._frameIndex = 0;
        this._stream.curGopIdx = 0;
        this._stream.curCursor = 0;
        this._stream.pendingSeek = null;
        this._pendingSnapshot = null;
      }
      this._playing = true;
      this._paused = false;
      return true;
    }
    if (!this._take || this._take.frames.length === 0) return false;
    if (fromStart || this._cursor >= this._take.frames.length) {
      this._time = 0;
      this._cursor = 0;
      this._frameIndex = 0;
      this._pendingSnapshot = null;
    }
    this._playing = true;
    this._paused = false;
    return true;
  }

  pause() {
    if (!this._playing || this._paused) return;
    this._paused = true;
  }

  resume() {
    if (!this._playing || !this._paused) return;
    this._paused = false;
  }

  stop() {
    this._playing = false;
    this._paused = false;
    this._time = 0;
    this._cursor = 0;
    this._frameIndex = 0;
    this._pendingSnapshot = null;
    if (this._stream) {
      this._stream.curGopIdx = 0;
      this._stream.curCursor = 0;
      this._stream.pendingSeek = null;
    }
    this._cpvPool.clear();
  }

  setLoop(loop) {
    this._loop = Boolean(loop);
  }

  setSpeed(mult) {
    if (Number.isFinite(mult) && mult >= 0) {
      this._speed = mult;
    }
  }

  _buildSnapshotUpTo(lastIdx) {
    const snapshot = new Map();
    if (!this._take || lastIdx < 0) return snapshot;
    const frames = this._take.frames;
    const targetSensors = this._take.sensors.length;
    for (let i = lastIdx; i >= 0; i--) {
      const sid = frames[i].sensorId;
      if (!snapshot.has(sid)) {
        snapshot.set(sid, i);
        if (snapshot.size >= targetSensors) break;
      }
    }
    return snapshot;
  }

  _emitIndexMap(indexMap, onFrame) {
    if (!this._take || indexMap.size === 0 || typeof onFrame !== 'function') {
      return 0;
    }
    const indices = Array.from(indexMap.values()).sort((a, b) => a - b);
    const frames = this._take.frames;
    const buf = this._take.buffer;
    let emitted = 0;
    for (let i = 0; i < indices.length; i++) {
      const idx = indices[i];
      const entry = frames[idx];
      const parsed = parseFrame(buf, entry.offset, entry.length, {
        frameKey: `cpr:${this._loadId}:${idx}`,
        pool: this._cpvPool,
      });
      if (parsed) {
        onFrame(parsed, this.getCalib(entry.sensorId), entry);
        emitted++;
      }
    }
    return emitted;
  }

  _emitGopIndexMap(gop, gopIdx, indexMap, onFrame) {
    if (!gop || indexMap.size === 0 || typeof onFrame !== 'function') return 0;
    const indices = Array.from(indexMap.values()).sort((a, b) => a - b);
    let emitted = 0;
    for (let i = 0; i < indices.length; i++) {
      const idx = indices[i];
      const entry = gop.frames[idx];
      const parsed = parseFrame(gop.buffer, entry.offset, entry.length, {
        frameKey: `cpr2:${this._loadId}:${gopIdx}:${idx}`,
        pool: this._cpvPool,
      });
      if (parsed) {
        onFrame(parsed, this.getCalib(entry.sensorId), entry);
        emitted++;
      }
    }
    return emitted;
  }

  _emitStreamBundleMap(bundleMap, onFrame) {
    if (!bundleMap || bundleMap.size === 0 || typeof onFrame !== 'function') return 0;
    const items = Array.from(bundleMap.values()).sort(
      (a, b) => (a.gopIdx - b.gopIdx) || (a.idx - b.idx)
    );
    let emitted = 0;
    for (let i = 0; i < items.length; i++) {
      const item = items[i];
      const entry = item.entry;
      const parsed = parseFrame(item.gop.buffer, entry.offset, entry.length, {
        frameKey: `cpr2:${this._loadId}:${item.gopIdx}:${item.idx}`,
        pool: this._cpvPool,
      });
      if (parsed) {
        onFrame(parsed, this.getCalib(entry.sensorId), entry);
        emitted++;
      }
    }
    return emitted;
  }

  _emitStreamSnapshotAt(gop, gopIdx, t, onFrame) {
    const st = this._stream;
    if (!st || !gop || gop.frames.length === 0) return 0;
    const endIdx = upperBoundTime(gop.frames, t);
    st.curGopIdx = gopIdx;
    st.curCursor = endIdx;
    this._frameIndex = (st.gopStartFrame[gopIdx] || 0) + (endIdx > 0 ? endIdx - 1 : 0);

    const bundle = new Map();
    const targetSensors = Math.max(1, st.sensors.length);
    if (endIdx > 0) {
      for (let i = endIdx - 1; i >= 0; i--) {
        const fr = gop.frames[i];
        if (!bundle.has(fr.sensorId)) {
          bundle.set(fr.sensorId, { gop, gopIdx, idx: i, entry: fr });
          if (bundle.size >= targetSensors) break;
        }
      }
      // If seek landed mid-bundle (e.g., K1/K2 at fid F and K0 at fid F-1 with
      // K0(fid F) arriving ~8 ms ahead or at start of next cached GOP), pull
      // the matching same-frameId sibling so seek starts frame-locked.
      if (targetSensors > 1 && this._bundleWindowSec > 0 && bundle.size > 0) {
        let maxFid = 0;
        let maxT = -Infinity;
        for (const item of bundle.values()) {
          if (item.entry.frameId > maxFid) maxFid = item.entry.frameId;
          if (item.entry.t > maxT) maxT = item.entry.t;
        }
        const maxLookahead = Math.max(this._bundleWindowSec, 0.030);
        const pullMissing = (curGop, curGopIdx, startIdx) => {
          const frames = curGop.frames;
          let i = startIdx;
          while (i < frames.length) {
            const next = frames[i];
            if (next.t - maxT > maxLookahead) break;
            const prev = bundle.get(next.sensorId);
            const sameSyncedFid = maxFid > 0 && next.frameId === maxFid && (!prev || prev.entry.frameId !== maxFid);
            const missingInWin = !prev && (next.t - maxT <= this._bundleWindowSec);
            if (!sameSyncedFid && !missingInWin) break;
            bundle.set(next.sensorId, { gop: curGop, gopIdx: curGopIdx, idx: i, entry: next });
            st.curGopIdx = curGopIdx;
            st.curCursor = i + 1;
            this._frameIndex = (st.gopStartFrame[curGopIdx] || 0) + i;
            i++;
          }
        };
        pullMissing(gop, gopIdx, endIdx);
        if (st.curGopIdx === gopIdx && st.curCursor >= gop.frames.length && gopIdx + 1 < st.seekIndex.length) {
          const nextGop = st.cache.get(gopIdx + 1);
          if (nextGop && nextGop.frames.length > 0) {
            nextGop.lastUsed = ++st.lruTick;
            pullMissing(nextGop, gopIdx + 1, 0);
          }
        }
      }
    } else {
      const firstT = gop.frames[0].t;
      for (let i = 0; i < gop.frames.length; i++) {
        const fr = gop.frames[i];
        if (i > 0 && fr.t - firstT > 0.04) break;
        if (!bundle.has(fr.sensorId)) {
          bundle.set(fr.sensorId, { gop, gopIdx, idx: i, entry: fr });
        }
      }
    }
    return this._emitStreamBundleMap(bundle, onFrame);
  }

  /**
   * Seek to `tSec` (clamped to `[0, duration]`) and emit the latest frame for
   * each sensor with `frame.t <= tSec` (immediately if `onFrame` is passed, or
   * on the next `update()` call). In `CPR2` streaming mode, fetches ONLY the
   * target GOP via HTTP `Range` if not already in the LRU cache.
   */
  seek(tSec, onFrame = null) {
    if (this._stream) {
      const st = this._stream;
      const dur = st.duration;
      const rawT = Number.isFinite(tSec) ? tSec : 0;
      const t = rawT < 0 ? 0 : (dur > 0 && rawT > dur ? dur : rawT);
      const gopIdx = findGopIndexForTime(st.seekIndex, t);
      this._time = t;
      st.curGopIdx = gopIdx >= 0 ? gopIdx : 0;
      const cached = st.cache.get(st.curGopIdx);
      if (cached) {
        cached.lastUsed = ++st.lruTick;
        st.pendingSeek = null;
        if (typeof onFrame === 'function') {
          this._emitStreamSnapshotAt(cached, st.curGopIdx, t, onFrame);
        } else {
          st.pendingSeek = { t, gopIdx: st.curGopIdx, onFrame: null };
        }
      } else {
        st.pendingSeek = { t, gopIdx: st.curGopIdx, onFrame: typeof onFrame === 'function' ? onFrame : null };
        const loadId = st.loadId;
        const targetGop = st.curGopIdx;
        void this.ensureGop(targetGop).then((gop) => {
          if (!this._stream || this._stream.loadId !== loadId || !gop) return;
          const ps = this._stream.pendingSeek;
          if (ps && ps.gopIdx === targetGop && ps.t === t && typeof ps.onFrame === 'function') {
            this._stream.pendingSeek = null;
            this._emitStreamSnapshotAt(gop, targetGop, t, ps.onFrame);
          }
        }).catch(() => {});
      }
      this._prefetchAhead(st.curGopIdx);
      return this.getState();
    }
    if (!this._take || this._take.frames.length === 0) return this.getState();
    const dur = this._take.duration;
    const rawT = Number.isFinite(tSec) ? tSec : 0;
    const t = rawT < 0 ? 0 : (rawT > dur ? dur : rawT);
    const endIdx = upperBoundTime(this._take.frames, t);
    this._time = t;
    this._cursor = endIdx;
    this._frameIndex = endIdx > 0 ? endIdx - 1 : 0;

    // When seeking to 0 before the first recorded frame (TakeRecorder records
    // elapsed time since start(), so frames[0].t is slightly > 0), emit the
    // opening frame of each sensor arriving within 40 ms of frames[0].t so
    // scrubbing to the start does not leave a stale or blank scene.
    let snapshot;
    if (endIdx > 0) {
      snapshot = this._buildSnapshotUpTo(endIdx - 1);
    } else {
      snapshot = new Map();
      const firstT = this._take.frames[0].t;
      for (let i = 0; i < this._take.frames.length; i++) {
        const fr = this._take.frames[i];
        if (i > 0 && fr.t - firstT > 0.04) break;
        if (!snapshot.has(fr.sensorId)) snapshot.set(fr.sensorId, i);
      }
    }
    if (typeof onFrame === 'function') {
      this._pendingSnapshot = null;
      this._emitIndexMap(snapshot, onFrame);
    } else {
      this._pendingSnapshot = snapshot;
    }
    return this.getState();
  }

  /**
   * Step by `deltaFrames` (clamped to `[0, frameCount - 1]`), pausing active
   * playback, and emit the latest frame for each sensor at or before the new
   * frame index (immediately if `onFrame` is passed, or on the next `update()`).
   */
  step(deltaFrames = 1, onFrame = null) {
    if (this._stream) {
      const st = this._stream;
      if (this._playing) this._paused = true;
      const delta = Number.isFinite(deltaFrames) ? Math.trunc(deltaFrames) : 0;
      const gop = st.cache.get(st.curGopIdx);
      if (!gop || gop.frames.length === 0) return this.getState();
      const localIdx = Math.max(
        0,
        Math.min(gop.frames.length - 1, (st.curCursor > 0 ? st.curCursor - 1 : 0) + delta)
      );
      this._time = gop.frames[localIdx].t;
      if (typeof onFrame === 'function') {
        this._emitStreamSnapshotAt(gop, st.curGopIdx, this._time, onFrame);
      } else {
        st.pendingSeek = { t: this._time, gopIdx: st.curGopIdx, onFrame: null };
      }
      return this.getState();
    }
    if (!this._take || this._take.frames.length === 0) return this.getState();
    if (this._playing) this._paused = true;

    const n = this._take.frames.length;
    const delta = Number.isFinite(deltaFrames) ? Math.trunc(deltaFrames) : 0;
    const targetIdx = Math.max(0, Math.min(n - 1, this._frameIndex + delta));
    this._frameIndex = targetIdx;
    this._cursor = targetIdx + 1;
    this._time = this._take.frames[targetIdx].t;

    const snapshot = this._buildSnapshotUpTo(targetIdx);
    if (typeof onFrame === 'function') {
      this._pendingSnapshot = null;
      this._emitIndexMap(snapshot, onFrame);
    } else {
      this._pendingSnapshot = snapshot;
    }
    return this.getState();
  }

  _updateStreaming(dtSec, onFrame) {
    const st = this._stream;
    if (!st || st.seekIndex.length === 0) return 0;

    if (st.pendingSeek) {
      const ps = st.pendingSeek;
      const gop = st.cache.get(ps.gopIdx);
      if (gop) {
        gop.lastUsed = ++st.lruTick;
        st.pendingSeek = null;
        return this._emitStreamSnapshotAt(gop, ps.gopIdx, ps.t, onFrame || ps.onFrame);
      }
      void this.ensureGop(ps.gopIdx).catch(() => {});
      return 0;
    }

    if (!this._playing || this._paused) return 0;

    const gop = st.cache.get(st.curGopIdx);
    if (!gop) {
      // Hold playhead cleanly while waiting for Range fetch of current GOP.
      void this.ensureGop(st.curGopIdx).catch(() => {});
      return 0;
    }
    gop.lastUsed = ++st.lruTick;
    this._prefetchAhead(st.curGopIdx);

    const dt = Number.isFinite(dtSec) && dtSec > 0 ? dtSec : 0;
    this._time += dt * this._speed;

    let ended = false;
    // Track latest consumed frame per sensor across GOP boundaries so a
    // multi-camera bundle spanning a 1 s GOP seam emits atomically in one batch.
    const latest = new Map(); // sensorId -> { gop, gopIdx, idx, entry }
    let emitGop = gop;
    let emitGopIdx = st.curGopIdx;
    let lastConsumedT = -Infinity;
    let consumedAny = false;

    const consumeDueFromGop = (curGop, gopIdx) => {
      const frames = curGop.frames;
      const n = frames.length;
      while (st.curCursor < n && frames[st.curCursor].t <= this._time) {
        const entry = frames[st.curCursor];
        latest.set(entry.sensorId, { gop: curGop, gopIdx, idx: st.curCursor, entry });
        this._frameIndex = (st.gopStartFrame[gopIdx] || 0) + st.curCursor;
        lastConsumedT = entry.t;
        st.curCursor++;
        consumedAny = true;
      }
    };

    const advanceToNextCachedGop = () => {
      const nextIdx = st.curGopIdx + 1;
      if (nextIdx >= st.seekIndex.length) return false;
      const nextGop = st.cache.get(nextIdx);
      if (!nextGop) {
        void this.ensureGop(nextIdx).catch(() => {});
        return false;
      }
      nextGop.lastUsed = ++st.lruTick;
      st.curGopIdx = nextIdx;
      st.curCursor = 0;
      emitGop = nextGop;
      emitGopIdx = nextIdx;
      this._prefetchAhead(nextIdx);
      return true;
    };

    consumeDueFromGop(emitGop, emitGopIdx);
    while (st.curCursor >= emitGop.frames.length) {
      if (!advanceToNextCachedGop()) break;
      consumeDueFromGop(emitGop, emitGopIdx);
    }

    // Coherent multi-camera bundle lookahead (works seamlessly across GOP seams):
    // pulls sibling sensors matching the same hardware-synced frameId (within 30 ms)
    // or arriving within bundleWindowSec (16 ms) so cameras never tear at GOP edges.
    const totalSensors = st.sensors.length;
    if (consumedAny && totalSensors > 1 && this._bundleWindowSec > 0) {
      const maxFidWindow = Math.max(this._bundleWindowSec, 0.030);
      let bundleStartT = lastConsumedT;
      const inBundle = new Set();
      let syncedFid = 0;
      let fidMatches = 0;
      for (const [sid, item] of latest) {
        const ft = item.entry.t;
        if (lastConsumedT - ft <= maxFidWindow) {
          inBundle.add(sid);
          if (ft < bundleStartT) bundleStartT = ft;
          if (item.entry.frameId > 0) {
            if (syncedFid === 0) {
              syncedFid = item.entry.frameId;
              fidMatches = 1;
            } else if (item.entry.frameId === syncedFid) {
              fidMatches++;
            } else if (Math.abs(item.entry.frameId - syncedFid) <= 3) {
              if (item.entry.frameId > syncedFid) {
                syncedFid = item.entry.frameId;
                fidMatches = 1;
              }
            }
          }
        }
      }
      const hasSyncedFid = syncedFid > 0 && (fidMatches >= 2 || inBundle.size === 1);

      while (inBundle.size < totalSensors) {
        if (st.curCursor >= emitGop.frames.length) {
          if (!advanceToNextCachedGop()) break;
        }
        if (st.curCursor >= emitGop.frames.length) break;
        const next = emitGop.frames[st.curCursor];
        if (inBundle.has(next.sensorId)) break;
        const dtBundle = next.t - bundleStartT;
        const sameFid = syncedFid > 0 && next.frameId === syncedFid && dtBundle <= maxFidWindow;
        const nextSyncedBundle = hasSyncedFid && next.frameId > 0 &&
          next.frameId !== syncedFid && Math.abs(next.frameId - syncedFid) <= 3;
        if (!sameFid && (nextSyncedBundle || dtBundle > this._bundleWindowSec)) break;
        latest.set(next.sensorId, { gop: emitGop, gopIdx: emitGopIdx, idx: st.curCursor, entry: next });
        inBundle.add(next.sensorId);
        this._frameIndex = (st.gopStartFrame[emitGopIdx] || 0) + st.curCursor;
        st.curCursor++;
      }
    }

    // Handle end of final GOP (loop or stop).
    if (st.curCursor >= emitGop.frames.length && st.curGopIdx + 1 >= st.seekIndex.length) {
      if (this._time >= st.duration) {
        if (this._loop) {
          const emitted = this._emitStreamBundleMap(latest, onFrame);
          latest.clear();
          this._time = st.duration > 0 && this._time > st.duration ? (this._time % st.duration) : 0;
          st.curGopIdx = 0;
          st.curCursor = 0;
          this._prefetchAhead(0);
          return emitted;
        } else {
          this._time = st.duration;
          this._playing = false;
          this._paused = false;
          ended = true;
        }
      }
    }

    const emitted = this._emitStreamBundleMap(latest, onFrame);
    if (ended && typeof this._onEnded === 'function') {
      this._onEnded();
    }
    return emitted;
  }

  /**
   * Advance playback by `dtSec` seconds (scaled by `speed`) and invoke
   * `onFrame(parsedFrame, calib, entry)` for at most the latest frame per
   * sensor due in this step (plus any pending `seek`/`step` snapshot).
   * Returns the number of emitted frames.
   */
  update(dtSec, onFrame) {
    if (this._stream) return this._updateStreaming(dtSec, onFrame);
    if (!this._take || this._take.frames.length === 0) return 0;

    const latest = new Map();
    if (this._pendingSnapshot) {
      for (const [sid, idx] of this._pendingSnapshot) {
        latest.set(sid, idx);
      }
      this._pendingSnapshot = null;
    }

    let ended = false;
    if (this._playing && !this._paused) {
      const dt = Number.isFinite(dtSec) && dtSec > 0 ? dtSec : 0;
      const frames = this._take.frames;
      const n = frames.length;
      const dur = this._take.duration;

      this._time += dt * this._speed;
      let consumedAny = false;
      while (this._cursor < n && frames[this._cursor].t <= this._time) {
        latest.set(frames[this._cursor].sensorId, this._cursor);
        this._frameIndex = this._cursor;
        this._cursor++;
        consumedAny = true;
      }

      // Coherent multi-camera bundle lookahead: when multiple sensors are in
      // this take and the playhead lands mid-bundle (typical 2-8 ms arrival
      // skew), pull remaining sibling sensors matching the same hardware-synced
      // frameId (within 30 ms) or arriving within bundleWindowSec (16 ms) so
      // all cameras commit atomically on the same render frame.
      const totalSensors = this._take.sensors.length;
      if (consumedAny && totalSensors > 1 && this._bundleWindowSec > 0 && this._cursor < n) {
        const maxFidWindow = Math.max(this._bundleWindowSec, 0.030);
        const lastT = frames[this._cursor - 1].t;
        let bundleStartT = lastT;
        const inBundle = new Set();
        let syncedFid = 0;
        let fidMatches = 0;
        for (const [sid, idx] of latest) {
          const fr = frames[idx];
          if (lastT - fr.t <= maxFidWindow) {
            inBundle.add(sid);
            if (fr.t < bundleStartT) bundleStartT = fr.t;
            if (fr.frameId > 0) {
              if (syncedFid === 0) {
                syncedFid = fr.frameId;
                fidMatches = 1;
              } else if (fr.frameId === syncedFid) {
                fidMatches++;
              } else if (Math.abs(fr.frameId - syncedFid) <= 3 && fr.frameId > syncedFid) {
                syncedFid = fr.frameId;
                fidMatches = 1;
              }
            }
          }
        }
        const hasSyncedFid = syncedFid > 0 && (fidMatches >= 2 || inBundle.size === 1);
        while (this._cursor < n && inBundle.size < totalSensors) {
          const next = frames[this._cursor];
          if (inBundle.has(next.sensorId)) break;
          const dtBundle = next.t - bundleStartT;
          const sameFid = syncedFid > 0 && next.frameId === syncedFid && dtBundle <= maxFidWindow;
          const nextSyncedBundle = hasSyncedFid && next.frameId > 0 &&
            next.frameId !== syncedFid && Math.abs(next.frameId - syncedFid) <= 3;
          if (!sameFid && (nextSyncedBundle || dtBundle > this._bundleWindowSec)) break;
          latest.set(next.sensorId, this._cursor);
          inBundle.add(next.sensorId);
          this._frameIndex = this._cursor;
          this._cursor++;
        }
      }

      if (this._cursor >= n && this._time >= dur) {
        if (this._loop) {
          if (dur > 0) {
            if (this._time > dur) {
              this._time = this._time % dur;
              this._cursor = 0;
              while (this._cursor < n && frames[this._cursor].t <= this._time) {
                latest.set(frames[this._cursor].sensorId, this._cursor);
                this._frameIndex = this._cursor;
                this._cursor++;
              }
            } else {
              // Exact boundary: emit the tail frame(s) on this tick, restart at 0 next tick.
              this._time = 0;
              this._cursor = 0;
            }
          } else {
            this._time = 0;
          }
        } else {
          this._time = dur;
          this._playing = false;
          this._paused = false;
          ended = true;
        }
      }
    }

    const emitted = this._emitIndexMap(latest, onFrame);
    if (ended && typeof this._onEnded === 'function') {
      this._onEnded();
    }
    return emitted;
  }

  getState() {
    if (this._stream) {
      const st = this._stream;
      const missingCpv3 = this._cpv3Sensors.some(
        (sid) => !hasUsableDepthCalib(this.getCalib(sid))
      );
      const hasAnyCalib =
        this._cpv3Sensors.length > 0
          ? !missingCpv3
          : this._calibs.size > 0;
      return {
        loaded: true,
        format: 'CPR2',
        streaming: true,
        id: this._meta && this._meta.id !== undefined ? this._meta.id : null,
        name: this._meta && this._meta.name !== undefined ? this._meta.name : null,
        playing: this._playing,
        paused: this._paused,
        loop: this._loop,
        speed: this._speed,
        time: this._time,
        duration: st.duration,
        frameIndex: this._frameIndex,
        frameCount: st.totalFrames,
        sensors: st.sensors.slice(),
        maxCount: st.maxCount,
        wireFormats: st.wireFormats.slice(),
        hasCalib: hasAnyCalib,
        missingCalib: missingCpv3,
        cachedGops: st.cache.size,
        totalGops: st.seekIndex.length,
      };
    }

    if (!this._take) {
      return {
        loaded: false,
        format: null,
        streaming: false,
        id: null,
        name: null,
        playing: false,
        paused: false,
        loop: this._loop,
        speed: this._speed,
        time: 0,
        duration: 0,
        frameIndex: 0,
        frameCount: 0,
        sensors: [],
        maxCount: 0,
        wireFormats: [],
        hasCalib: false,
        missingCalib: false,
      };
    }

    const missingCpv3 = this._cpv3Sensors.some(
      (sid) => !hasUsableDepthCalib(this.getCalib(sid))
    );
    const hasAnyCalib =
      this._cpv3Sensors.length > 0
        ? !missingCpv3
        : this._calibs.size > 0;

    return {
      loaded: true,
      format: 'CPR1',
      streaming: false,
      id: this._meta && this._meta.id !== undefined ? this._meta.id : null,
      name: this._meta && this._meta.name !== undefined ? this._meta.name : null,
      playing: this._playing,
      paused: this._paused,
      loop: this._loop,
      speed: this._speed,
      time: this._time,
      duration: this._take.duration,
      frameIndex: this._frameIndex,
      frameCount: this._take.frames.length,
      sensors: this._take.sensors.slice(),
      maxCount: this._take.maxCount,
      wireFormats: this._take.wireFormats.slice(),
      hasCalib: hasAnyCalib,
      missingCalib: missingCpv3,
    };
  }
}
