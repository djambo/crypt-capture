// Dedicated module Web Worker + main-thread client for off-thread decoding:
//   1. Brown-Conrady `buildXyTableFromDepth` / `buildXyTable` LUT generation
//      (avoids ~293 ms desktop / ~700 ms Quest 3 main-thread freeze).
//   2. K4AS gzip decompression + `decodeK4as` frame unpacking
//      (avoids ~267 ms demo startup stall).
//   3. CTEX JPEG `createImageBitmap` decoding with zero-copy ImageBitmap
//      transfer back to main thread for atomic geometry + texture commits.
//
// Transparently falls back to main-thread execution when `Worker` is
// unavailable (e.g. Node v22 tests or restricted contexts).

import {
  buildXyTable,
  buildXyTableFromDepth,
  decodeK4as,
} from './k4a_data.js';
import { parseFrame } from './cpv.js';

const IS_WORKER_SCOPE =
  typeof WorkerGlobalScope !== 'undefined' &&
  typeof self !== 'undefined' &&
  self instanceof WorkerGlobalScope;

async function decompressGzipBuffer(buf) {
  const bytes = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
  if (typeof DecompressionStream !== 'undefined') {
    const ds = new DecompressionStream('gzip');
    const decompressed = new Blob([bytes]).stream().pipeThrough(ds);
    return new Response(decompressed).arrayBuffer();
  }
  throw new Error('DecompressionStream is not supported in this environment');
}

async function decompressZlibBuffer(buf) {
  const bytes = buf instanceof Uint8Array ? buf : new Uint8Array(buf);
  if (typeof DecompressionStream !== 'undefined') {
    const ds = new DecompressionStream('deflate');
    const decompressed = new Blob([bytes]).stream().pipeThrough(ds);
    return new Response(decompressed).arrayBuffer();
  }
  throw new Error('DecompressionStream(deflate) is not supported in this environment');
}

async function decodeCpv4FrameLocal(arrayBuffer, byteOffset = 0, byteLength = undefined) {
  const frame = parseFrame(arrayBuffer, byteOffset, byteLength, { copy: true, decodeDepth: true });
  if (!frame || frame.magic !== 'CPV4') return null;

  const canBmp = typeof createImageBitmap === 'function' && typeof Blob === 'function';
  let colorBitmap = null;
  let texBitmap = null;
  const jobs = [];
  if (canBmp && frame.colorJpeg && frame.colorJpeg.byteLength > 0) {
    jobs.push(
      createImageBitmap(new Blob([frame.colorJpeg], { type: 'image/jpeg' }))
        .then((bmp) => { colorBitmap = bmp; })
        .catch(() => { colorBitmap = null; })
    );
  }
  if (canBmp && frame.texture && frame.texture.data && frame.texture.data.byteLength > 0) {
    jobs.push(
      createImageBitmap(new Blob([frame.texture.data], { type: 'image/jpeg' }))
        .then((bmp) => { texBitmap = bmp; })
        .catch(() => { texBitmap = null; })
    );
  }
  if (jobs.length > 0) {
    await Promise.all(jobs);
  }

  frame.colorBitmap = colorBitmap;
  if (frame.texture && texBitmap) {
    frame.texture.bitmap = texBitmap;
  }
  // Drop raw compressed depth bytes after decode to avoid extra transfer/memory.
  frame.depthBytes = null;
  return frame;
}

function collectCpv4Transferables(frame) {
  const seen = new Set();
  const transfers = [];
  const add = (x) => {
    if (!x || seen.has(x)) return;
    seen.add(x);
    transfers.push(x);
  };
  if (frame.depthGrid && frame.depthGrid.buffer) add(frame.depthGrid.buffer);
  if (frame.rgb && frame.rgb.buffer) add(frame.rgb.buffer);
  if (frame.colorJpeg && frame.colorJpeg.buffer) add(frame.colorJpeg.buffer);
  if (frame.texture && frame.texture.data && frame.texture.data.buffer) add(frame.texture.data.buffer);
  if (frame.colorBitmap) add(frame.colorBitmap);
  if (frame.texture && frame.texture.bitmap) add(frame.texture.bitmap);
  return transfers;
}

function collectK4asTransferables(decoded) {
  const transfers = [];
  if (!decoded || !Array.isArray(decoded.frames)) return transfers;
  for (let fi = 0; fi < decoded.frames.length; fi++) {
    const cams = decoded.frames[fi];
    if (!Array.isArray(cams)) continue;
    for (let ci = 0; ci < cams.length; ci++) {
      const f = cams[ci];
      if (!f) continue;
      if (f.u && f.u.buffer) transfers.push(f.u.buffer);
      if (f.v && f.v.buffer) transfers.push(f.v.buffer);
      if (f.cleanMm && f.cleanMm.buffer) transfers.push(f.cleanMm.buffer);
      if (f.noiseDeltaMm && f.noiseDeltaMm.buffer) transfers.push(f.noiseDeltaMm.buffer);
      if (f.ir16 && f.ir16.buffer) transfers.push(f.ir16.buffer);
      if (f.rgb && f.rgb.buffer) transfers.push(f.rgb.buffer);
      if (f.flags && f.flags.buffer) transfers.push(f.flags.buffer);
    }
  }
  return transfers;
}

if (IS_WORKER_SCOPE) {
  self.onmessage = async (event) => {
    const msg = event && event.data;
    if (!msg || typeof msg !== 'object') return;
    const { id, op } = msg;
    try {
      if (op === 'buildXyTableFromDepth') {
        const table = buildXyTableFromDepth(msg.depth);
        if (!table) {
          self.postMessage({ id, ok: true, result: null });
          return;
        }
        const transfers = [];
        if (table.xy && table.xy.buffer) transfers.push(table.xy.buffer);
        if (table.valid && table.valid.buffer) transfers.push(table.valid.buffer);
        self.postMessage({ id, ok: true, result: table }, transfers);
        return;
      }

      if (op === 'buildXyTable') {
        const table = buildXyTable(msg.modeCal);
        const transfers = [];
        if (table && table.xy && table.xy.buffer) transfers.push(table.xy.buffer);
        if (table && table.valid && table.valid.buffer) transfers.push(table.valid.buffer);
        self.postMessage({ id, ok: true, result: table }, transfers);
        return;
      }

      if (op === 'decodeK4as') {
        let rawBuf = msg.buffer;
        if (msg.compressed) {
          rawBuf = await decompressGzipBuffer(rawBuf);
        }
        const decoded = decodeK4as(rawBuf);
        const transfers = collectK4asTransferables(decoded);
        self.postMessage({ id, ok: true, result: decoded }, transfers);
        return;
      }

      if (op === 'decodeJpeg') {
        if (typeof createImageBitmap !== 'function' || typeof Blob !== 'function') {
          throw new Error('createImageBitmap is not available in worker');
        }
        const bytes = msg.bytes instanceof Uint8Array ? msg.bytes : new Uint8Array(msg.bytes);
        const bitmap = await createImageBitmap(new Blob([bytes], { type: 'image/jpeg' }));
        const result = {
          bitmap,
          width: bitmap.width || 0,
          height: bitmap.height || 0,
          crop: msg.crop || [0, 0, 1, 1],
        };
        self.postMessage({ id, ok: true, result }, [bitmap]);
        return;
      }

      if (op === 'decodeCpv4') {
        const frame = await decodeCpv4FrameLocal(msg.buffer, msg.byteOffset || 0, msg.byteLength);
        if (!frame) {
          self.postMessage({ id, ok: true, result: null });
          return;
        }
        const transfers = collectCpv4Transferables(frame);
        self.postMessage({ id, ok: true, result: frame }, transfers);
        return;
      }

      if (op === 'decompressZlib') {
        const outBuf = await decompressZlibBuffer(msg.bytes);
        self.postMessage({ id, ok: true, result: outBuf }, [outBuf]);
        return;
      }

      throw new Error(`Unknown decode_worker op: ${op}`);
    } catch (err) {
      self.postMessage({
        id,
        ok: false,
        error: err && err.message ? err.message : String(err),
      });
    }
  };
}

/**
 * Main-thread RPC wrapper around `decode_worker.js` with automatic fallback
 * when `Worker` is unavailable or fails to start.
 */
export class DecodeWorkerClient {
  constructor({ useWorker = true, WorkerImpl = null } = {}) {
    this._useWorker = Boolean(useWorker);
    this._WorkerImpl = WorkerImpl;
    this._worker = null;
    this._workerFailed = false;
    this._nextId = 1;
    this._pending = new Map();
    this._disposed = false;
  }

  _ensureWorker() {
    if (this._disposed || !this._useWorker || this._workerFailed || IS_WORKER_SCOPE) {
      return null;
    }
    if (this._worker) return this._worker;

    const W = this._WorkerImpl || (typeof globalThis !== 'undefined' ? globalThis.Worker : null);
    if (typeof W !== 'function') {
      this._workerFailed = true;
      return null;
    }

    try {
      const url = new URL('./decode_worker.js', import.meta.url);
      const worker = new W(url, { type: 'module' });
      worker.onmessage = (event) => {
        const msg = event && event.data;
        if (!msg || typeof msg !== 'object') return;
        const entry = this._pending.get(msg.id);
        if (!entry) return;
        this._pending.delete(msg.id);
        if (msg.ok) {
          entry.resolve(msg.result);
        } else {
          entry.reject(new Error(msg.error || 'Decode worker error'));
        }
      };
      worker.onerror = () => {
        // Permanently fall back to main thread if module worker fails to load.
        this._workerFailed = true;
        const prev = this._worker;
        this._worker = null;
        if (prev && typeof prev.terminate === 'function') {
          try { prev.terminate(); } catch { /* ignore */ }
        }
        for (const [id, entry] of Array.from(this._pending.entries())) {
          this._pending.delete(id);
          if (typeof entry.fallback === 'function') {
            Promise.resolve().then(entry.fallback).then(entry.resolve, entry.reject);
          } else {
            entry.reject(new Error('Decode worker terminated'));
          }
        }
      };
      this._worker = worker;
      return worker;
    } catch {
      this._workerFailed = true;
      return null;
    }
  }

  isUsingWorker() {
    return Boolean(this._ensureWorker());
  }

  _call(payload, transfers, fallbackFn) {
    const worker = this._ensureWorker();
    if (!worker) {
      return Promise.resolve().then(fallbackFn);
    }
    return new Promise((resolve, reject) => {
      const id = this._nextId++;
      this._pending.set(id, { resolve, reject, fallback: fallbackFn });
      try {
        worker.postMessage({ id, ...payload }, transfers || []);
      } catch {
        this._pending.delete(id);
        this._workerFailed = true;
        Promise.resolve().then(fallbackFn).then(resolve, reject);
      }
    });
  }

  buildXyTableFromDepthAsync(depth) {
    return this._call(
      { op: 'buildXyTableFromDepth', depth },
      [],
      () => buildXyTableFromDepth(depth)
    );
  }

  buildXyTableAsync(modeCal) {
    return this._call(
      { op: 'buildXyTable', modeCal },
      [],
      () => buildXyTable(modeCal)
    );
  }

  decodeK4asAsync(buffer, { compressed = false, transfer = true } = {}) {
    const u8 = buffer instanceof Uint8Array
      ? buffer
      : (ArrayBuffer.isView(buffer)
          ? new Uint8Array(buffer.buffer, buffer.byteOffset, buffer.byteLength)
          : new Uint8Array(buffer));
    const fallback = async () => {
      let raw = u8;
      if (compressed) {
        raw = await decompressGzipBuffer(u8);
      }
      return decodeK4as(raw);
    };
    const worker = this._ensureWorker();
    if (!worker) {
      return Promise.resolve().then(fallback);
    }
    let ab;
    let transfers;
    if (transfer && u8.byteOffset === 0 && u8.byteLength === u8.buffer.byteLength && u8.buffer instanceof ArrayBuffer) {
      ab = u8.buffer;
      transfers = [ab];
    } else {
      ab = u8.slice().buffer;
      transfers = [ab];
    }
    return this._call(
      { op: 'decodeK4as', buffer: ab, compressed: Boolean(compressed) },
      transfers,
      fallback
    );
  }

  decodeJpegAsync(bytes, crop = [0, 0, 1, 1]) {
    const u8 = bytes instanceof Uint8Array
      ? bytes.slice()
      : new Uint8Array(bytes);
    const normCrop = (crop && crop.length >= 4)
      ? [crop[0], crop[1], crop[2], crop[3]]
      : [0, 0, 1, 1];
    const fallback = async () => {
      if (typeof createImageBitmap !== 'function' || typeof Blob !== 'function') {
        throw new Error('createImageBitmap is not available');
      }
      const bitmap = await createImageBitmap(new Blob([u8], { type: 'image/jpeg' }));
      return {
        bitmap,
        width: bitmap.width || 0,
        height: bitmap.height || 0,
        crop: normCrop,
      };
    };
    const worker = this._ensureWorker();
    if (!worker) {
      return Promise.resolve().then(fallback);
    }
    return this._call(
      { op: 'decodeJpeg', bytes: u8, crop: normCrop },
      [u8.buffer],
      fallback
    );
  }

  /**
   * Decode a single CPV4 frame off-thread in one atomic RPC:
   * RVL -> Uint16Array(gridW * gridH) + cropped JPEG -> ImageBitmap (+ optional CTEX ImageBitmap).
   * Transfers decoded depthGrid buffer and ImageBitmaps back with zero copy.
   */
  decodeCpv4Async(buffer, { byteOffset = 0, byteLength = undefined, transfer = false } = {}) {
    const fallback = () => decodeCpv4FrameLocal(buffer, byteOffset, byteLength);
    const worker = this._ensureWorker();
    if (!worker) {
      return Promise.resolve().then(fallback);
    }
    let ab;
    let off = 0;
    let len;
    if (transfer && buffer instanceof ArrayBuffer && byteOffset === 0 &&
        (byteLength === undefined || byteLength === buffer.byteLength)) {
      ab = buffer;
      len = buffer.byteLength;
    } else if (buffer instanceof ArrayBuffer) {
      const end = byteLength === undefined ? buffer.byteLength : byteOffset + byteLength;
      ab = buffer.slice(byteOffset, end);
      len = ab.byteLength;
    } else if (ArrayBuffer.isView(buffer)) {
      const start = buffer.byteOffset + byteOffset;
      const sliceLen = byteLength === undefined ? buffer.byteLength - byteOffset : byteLength;
      ab = buffer.buffer.slice(start, start + sliceLen);
      len = ab.byteLength;
    } else {
      return Promise.resolve(null);
    }
    return this._call(
      { op: 'decodeCpv4', buffer: ab, byteOffset: off, byteLength: len },
      [ab],
      () => decodeCpv4FrameLocal(ab, 0, len)
    );
  }

  /**
   * Decompress a zlib-compressed CPR2 GOP off-thread via DecompressionStream('deflate').
   */
  decompressZlibAsync(bytes, { transfer = false } = {}) {
    const u8 = bytes instanceof Uint8Array
      ? bytes
      : (ArrayBuffer.isView(bytes)
          ? new Uint8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength)
          : new Uint8Array(bytes));
    const fallback = () => decompressZlibBuffer(u8);
    const worker = this._ensureWorker();
    if (!worker) {
      return Promise.resolve().then(fallback);
    }
    let payload;
    let transfers;
    if (transfer && u8.byteOffset === 0 && u8.byteLength === u8.buffer.byteLength && u8.buffer instanceof ArrayBuffer) {
      payload = u8;
      transfers = [u8.buffer];
    } else {
      payload = u8.slice();
      transfers = [payload.buffer];
    }
    return this._call(
      { op: 'decompressZlib', bytes: payload },
      transfers,
      () => decompressZlibBuffer(payload)
    );
  }

  dispose() {
    this._disposed = true;
    if (this._worker && typeof this._worker.terminate === 'function') {
      try { this._worker.terminate(); } catch { /* ignore */ }
    }
    this._worker = null;
    for (const entry of this._pending.values()) {
      entry.reject(new Error('DecodeWorkerClient disposed'));
    }
    this._pending.clear();
  }
}

let _sharedClient = null;

export function getDecodeWorker() {
  if (!_sharedClient || _sharedClient._disposed) {
    _sharedClient = new DecodeWorkerClient();
  }
  return _sharedClient;
}
