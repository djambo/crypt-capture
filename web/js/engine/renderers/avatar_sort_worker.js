// 16-bit counting depth-sort for rigged 3D Gaussian Splatting avatars, plus a
// zero-dependency module Web Worker and transferable ping-pong client.
//
// Convention (OpenGL/WebGL2 right-handed view space, camera looks down -Z):
//   viewRowZ = row 2 of (viewMat * modelMat) = [mv[2], mv[6], mv[10], mv[14]].
//   z_cam = dot(viewRowZ, [x, y, z, 1]).
//   Farther points have MORE NEGATIVE z_cam, so sorting ascending by z_cam
//   produces strict back-to-front order (farthest first, nearest last).
//
// For rigged avatars, pre-multiplying `r_b = viewRowZ * M_b` once per bone
// (<= 16 bones) computes the exact 4-bone LBS deformed camera-space Z with
// only a single dot product for single-bone splats and zero heap allocations.

const RADIX_BUCKETS = 65536;
const RADIX_MAX_KEY = 65535;
const VIEW_EPS = 1e-5;

const IS_WORKER_SCOPE =
  typeof WorkerGlobalScope !== 'undefined' &&
  typeof self !== 'undefined' &&
  self instanceof WorkerGlobalScope;

function nowMs() {
  if (typeof performance !== 'undefined' && typeof performance.now === 'function') {
    return performance.now();
  }
  return Date.now();
}

/**
 * Compute row 2 (camera-space Z projection row) of `viewMat * modelMat` for
 * column-major 4x4 matrices.
 */
export function computeViewRowZ(viewMat, modelMat = null, out = null) {
  const dst = (out && out.length >= 4) ? out : new Float32Array(4);
  if (!viewMat || viewMat.length < 16) {
    dst[0] = 0;
    dst[1] = 0;
    dst[2] = 1;
    dst[3] = 0;
    return dst;
  }
  const vx = viewMat[2];
  const vy = viewMat[6];
  const vz = viewMat[10];
  const vw = viewMat[14];
  if (!modelMat || modelMat.length < 16) {
    dst[0] = vx;
    dst[1] = vy;
    dst[2] = vz;
    dst[3] = vw;
    return dst;
  }
  dst[0] = vx * modelMat[0] + vy * modelMat[1] + vz * modelMat[2] + vw * modelMat[3];
  dst[1] = vx * modelMat[4] + vy * modelMat[5] + vz * modelMat[6] + vw * modelMat[7];
  dst[2] = vx * modelMat[8] + vy * modelMat[9] + vz * modelMat[10] + vw * modelMat[11];
  dst[3] = vx * modelMat[12] + vy * modelMat[13] + vz * modelMat[14] + vw * modelMat[15];
  return dst;
}

/** Allocate reusable scratch buffers for zero-allocation sorting. */
export function createSortScratch(capacity = 0, maxBones = 16) {
  const cap = Math.max(0, capacity | 0);
  const bones = Math.max(1, maxBones | 0);
  return {
    counts: new Uint32Array(RADIX_BUCKETS),
    depths: new Float32Array(cap),
    keys: new Uint16Array(cap),
    boneRows: new Float64Array(bones * 4),
  };
}

function ensureScratch(scratch, count, numBones) {
  const s = scratch || createSortScratch(count, Math.max(numBones, 16));
  if (!s.counts || s.counts.length < RADIX_BUCKETS) {
    s.counts = new Uint32Array(RADIX_BUCKETS);
  }
  if (!s.depths || s.depths.length < count) {
    s.depths = new Float32Array(count);
  }
  if (!s.keys || s.keys.length < count) {
    s.keys = new Uint16Array(count);
  }
  const needRows = Math.max(1, numBones) * 4;
  if (!s.boneRows || s.boneRows.length < needRows) {
    s.boneRows = new Float64Array(needRows);
  }
  return s;
}

/**
 * Sort `count` Gaussians back-to-front (ascending OpenGL camera-space Z) using
 * a 16-bit counting sort. Performs zero allocations when `outOrder` and
 * `scratch` are pre-sized for `count`.
 *
 * @param {Float32Array} positions Canonical XYZ (length >= count * 3)
 * @param {Uint8Array|null} boneIdx Top-4 bone indices (length >= count * 4)
 * @param {Uint8Array|Float32Array|null} boneWeights Top-4 LBS weights (length >= count * 4)
 * @param {Float32Array|null} boneMats Column-major 4x4 skinning matrices (numBones * 16)
 * @param {number} count Number of Gaussians
 * @param {ArrayLike<number>} viewRowZ `[vx, vy, vz, vw]` (row 2 of view * model)
 * @param {Uint32Array|null} [outOrder] Destination index buffer (length >= count)
 * @param {object|null} [scratch] Reusable scratch from `createSortScratch`
 * @returns {Uint32Array} `outOrder` (or newly allocated `Uint32Array(count)`)
 */
export function sortGaussiansByDepth(
  positions,
  boneIdx,
  boneWeights,
  boneMats,
  count,
  viewRowZ,
  outOrder = null,
  scratch = null
) {
  const n = count > 0 ? (count | 0) : 0;
  const out = (outOrder && outOrder.length >= n) ? outOrder : new Uint32Array(n);
  if (n === 0) return out;
  if (n === 1) {
    out[0] = 0;
    return out;
  }
  if (!positions || positions.length < n * 3 || !viewRowZ || viewRowZ.length < 3) {
    for (let i = 0; i < n; i++) out[i] = i;
    return out;
  }

  const vx = viewRowZ[0];
  const vy = viewRowZ[1];
  const vz = viewRowZ[2];
  const vw = viewRowZ.length >= 4 && Number.isFinite(viewRowZ[3]) ? viewRowZ[3] : 0.0;

  const numBones = (boneMats && boneMats.length >= 16) ? ((boneMats.length / 16) | 0) : 0;
  const useSkin = Boolean(
    numBones > 0 &&
    boneIdx && boneIdx.length >= n * 4 &&
    boneWeights && boneWeights.length >= n * 4
  );

  const s = ensureScratch(scratch, n, numBones);
  const depths = s.depths;
  const keys = s.keys;
  const counts = s.counts;

  let minZ = Infinity;
  let maxZ = -Infinity;

  if (useSkin) {
    const boneRows = s.boneRows;
    for (let b = 0; b < numBones; b++) {
      const m = b * 16;
      const r = b * 4;
      boneRows[r] = vx * boneMats[m] + vy * boneMats[m + 1] + vz * boneMats[m + 2] + vw * boneMats[m + 3];
      boneRows[r + 1] = vx * boneMats[m + 4] + vy * boneMats[m + 5] + vz * boneMats[m + 6] + vw * boneMats[m + 7];
      boneRows[r + 2] = vx * boneMats[m + 8] + vy * boneMats[m + 9] + vz * boneMats[m + 10] + vw * boneMats[m + 11];
      boneRows[r + 3] = vx * boneMats[m + 12] + vy * boneMats[m + 13] + vz * boneMats[m + 14] + vw * boneMats[m + 15];
    }

    const maxBone = numBones - 1;
    for (let i = 0; i < n; i++) {
      const i3 = i * 3;
      const i4 = i * 4;
      const x = positions[i3];
      const y = positions[i3 + 1];
      const z = positions[i3 + 2];

      const w0 = boneWeights[i4];
      const w1 = boneWeights[i4 + 1];
      const w2 = boneWeights[i4 + 2];
      const w3 = boneWeights[i4 + 3];

      let d;
      if (w1 === 0 && w2 === 0 && w3 === 0) {
        if (w0 > 0) {
          let b0 = boneIdx[i4];
          if (b0 > maxBone) b0 = 0;
          const r0 = b0 * 4;
          d = boneRows[r0] * x + boneRows[r0 + 1] * y + boneRows[r0 + 2] * z + boneRows[r0 + 3];
        } else {
          d = vx * x + vy * y + vz * z + vw;
        }
      } else {
        const wSum = w0 + w1 + w2 + w3;
        if (wSum > 0) {
          let acc = 0.0;
          if (w0 > 0) {
            let b0 = boneIdx[i4];
            if (b0 > maxBone) b0 = 0;
            const r0 = b0 * 4;
            acc += w0 * (boneRows[r0] * x + boneRows[r0 + 1] * y + boneRows[r0 + 2] * z + boneRows[r0 + 3]);
          }
          if (w1 > 0) {
            let b1 = boneIdx[i4 + 1];
            if (b1 > maxBone) b1 = 0;
            const r1 = b1 * 4;
            acc += w1 * (boneRows[r1] * x + boneRows[r1 + 1] * y + boneRows[r1 + 2] * z + boneRows[r1 + 3]);
          }
          if (w2 > 0) {
            let b2 = boneIdx[i4 + 2];
            if (b2 > maxBone) b2 = 0;
            const r2 = b2 * 4;
            acc += w2 * (boneRows[r2] * x + boneRows[r2 + 1] * y + boneRows[r2 + 2] * z + boneRows[r2 + 3]);
          }
          if (w3 > 0) {
            let b3 = boneIdx[i4 + 3];
            if (b3 > maxBone) b3 = 0;
            const r3 = b3 * 4;
            acc += w3 * (boneRows[r3] * x + boneRows[r3 + 1] * y + boneRows[r3 + 2] * z + boneRows[r3 + 3]);
          }
          d = acc / wSum;
        } else {
          d = vx * x + vy * y + vz * z + vw;
        }
      }

      depths[i] = d;
      if (d > -Infinity && d < Infinity) {
        if (d < minZ) minZ = d;
        if (d > maxZ) maxZ = d;
      }
    }
  } else {
    for (let i = 0; i < n; i++) {
      const i3 = i * 3;
      const d = vx * positions[i3] + vy * positions[i3 + 1] + vz * positions[i3 + 2] + vw;
      depths[i] = d;
      if (d > -Infinity && d < Infinity) {
        if (d < minZ) minZ = d;
        if (d > maxZ) maxZ = d;
      }
    }
  }

  const span = maxZ - minZ;
  if (!(span > 0) || !Number.isFinite(span)) {
    for (let i = 0; i < n; i++) out[i] = i;
    return out;
  }

  const invSpan = RADIX_MAX_KEY / span;
  if (!Number.isFinite(invSpan)) {
    for (let i = 0; i < n; i++) out[i] = i;
    return out;
  }

  counts.fill(0);
  for (let i = 0; i < n; i++) {
    const d = depths[i];
    let k = 0;
    if (d > -Infinity && d < Infinity) {
      k = ((d - minZ) * invSpan + 0.5) | 0;
      if (k < 0) k = 0;
      else if (k > RADIX_MAX_KEY) k = RADIX_MAX_KEY;
    }
    keys[i] = k;
    counts[k]++;
  }

  // In-place exclusive prefix sum over 65,536 buckets.
  let sum = 0;
  for (let b = 0; b < RADIX_BUCKETS; b++) {
    const c = counts[b];
    counts[b] = sum;
    sum += c;
  }

  for (let i = 0; i < n; i++) {
    out[counts[keys[i]]++] = i;
  }
  return out;
}

/**
 * Create a message handler implementing the worker side of the sort protocol.
 * Exported so unit tests can wire a deterministic mock Worker without spawning
 * a browser thread.
 */
export function createSortWorkerHandler(postMessageFn) {
  let gen = 0;
  let count = 0;
  let positions = null;
  let boneIdx = null;
  let boneWeights = null;
  const scratch = createSortScratch(0, 16);

  return function handleMessage(msg) {
    if (!msg || typeof msg !== 'object') return;
    const { op } = msg;
    try {
      if (op === 'load') {
        gen = msg.gen | 0;
        count = msg.count > 0 ? (msg.count | 0) : 0;
        positions = msg.positions instanceof Float32Array
          ? msg.positions
          : (msg.positions ? new Float32Array(msg.positions) : null);
        boneIdx = msg.boneIdx instanceof Uint8Array
          ? msg.boneIdx
          : (msg.boneIdx ? new Uint8Array(msg.boneIdx) : null);
        boneWeights = msg.boneWeights instanceof Uint8Array
          ? msg.boneWeights
          : (msg.boneWeights ? new Uint8Array(msg.boneWeights) : null);
        ensureScratch(scratch, count, msg.numBones || 16);
        return;
      }

      if (op === 'clear') {
        gen = msg.gen | 0;
        count = 0;
        positions = null;
        boneIdx = null;
        boneWeights = null;
        return;
      }

      if (op === 'sort') {
        if ((msg.gen | 0) !== gen || count <= 0 || !positions) {
          // Return any transferred buffer so caller can reclaim or ignore it.
          const buf = msg.outBuffer instanceof ArrayBuffer ? msg.outBuffer : null;
          postMessageFn(
            { op: 'stale', gen: msg.gen | 0, seq: msg.seq | 0, orderBuffer: buf },
            buf ? [buf] : []
          );
          return;
        }
        const needBytes = count * 4;
        const buf = (msg.outBuffer instanceof ArrayBuffer && msg.outBuffer.byteLength >= needBytes)
          ? msg.outBuffer
          : new ArrayBuffer(needBytes);
        const outOrder = new Uint32Array(buf, 0, count);
        const t0 = nowMs();
        sortGaussiansByDepth(
          positions,
          boneIdx,
          boneWeights,
          msg.boneMats || null,
          count,
          msg.viewRowZ,
          outOrder,
          scratch
        );
        const sortMs = nowMs() - t0;
        postMessageFn(
          {
            op: 'sorted',
            gen,
            seq: msg.seq | 0,
            count,
            orderBuffer: buf,
            sortMs,
          },
          [buf]
        );
      }
    } catch (err) {
      postMessageFn({
        op: 'error',
        gen: msg.gen | 0,
        seq: msg.seq | 0,
        error: err && err.message ? err.message : String(err),
      });
    }
  };
}

if (IS_WORKER_SCOPE) {
  const handler = createSortWorkerHandler((payload, transfers) => {
    self.postMessage(payload, transfers || []);
  });
  self.onmessage = (event) => {
    if (event) handler(event.data);
  };
}

/**
 * Main-thread client managing async 16-bit depth sorting with transferable
 * `Uint32Array` ping-pong, latest-only coalescing, and automatic synchronous
 * fallback (on frame 1 after load, when `forceSync` is set, or when `Worker`
 * is unavailable).
 */
export class AvatarSortClient {
  constructor({ useWorker = true, WorkerImpl = null } = {}) {
    this._useWorker = Boolean(useWorker);
    this._WorkerImpl = WorkerImpl;
    this._worker = null;
    this._workerFailed = false;
    this._workerLoadedGen = -1;
    this._disposed = false;

    this._gen = 0;
    this._count = 0;
    this._numBones = 0;
    this._positions = null;
    this._boneIdx = null;
    this._boneWeights = null;

    this._seq = 0;
    this._latestAppliedSeq = 0;
    this._inFlight = false;
    this._queued = null;
    this._hasSortedOnce = false;

    this._lastReqView = new Float32Array([NaN, NaN, NaN, NaN]);
    this._lastReqPoseVer = -1;
    this._lastReqHasBones = false;

    // Ping-pong pool of recyclable ArrayBuffers (size >= _count * 4) for worker transfers.
    this._freeBufs = [];
    this._readyOrder = null;
    this._readyIsWorkerBuf = false;

    // Dedicated main-thread buffers for sync fallback / frame-1 sort.
    this._syncOrder = null;
    this._syncScratch = null;

    this._sortCount = 0;
    this._syncSortCount = 0;
    this._asyncSortCount = 0;
    this._lastSortMs = 0;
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
      const url = new URL('./avatar_sort_worker.js', import.meta.url);
      const worker = new W(url, { type: 'module' });
      worker.onmessage = (event) => this._onWorkerMessage(event && event.data);
      worker.onerror = () => this._handleWorkerFailure();
      this._worker = worker;
      this._workerLoadedGen = -1;
      return worker;
    } catch {
      this._workerFailed = true;
      return null;
    }
  }

  _handleWorkerFailure() {
    this._workerFailed = true;
    this._inFlight = false;
    const prev = this._worker;
    this._worker = null;
    this._workerLoadedGen = -1;
    if (prev && typeof prev.terminate === 'function') {
      try { prev.terminate(); } catch { /* ignore */ }
    }
    // If a sort was queued, satisfy it synchronously so the renderer stays fresh.
    const q = this._queued;
    this._queued = null;
    if (q && !this._disposed && this._count > 0) {
      this._runSync(q.viewRowZ, q.boneMats, q.seq);
    }
  }

  _recycleBuffer(buf) {
    if (!(buf instanceof ArrayBuffer) || buf.byteLength === 0) return;
    if (this._count <= 0 || buf.byteLength !== this._count * 4) return;
    if (this._freeBufs.length < 2) {
      this._freeBufs.push(buf);
    }
  }

  _takeFreeBuffer() {
    const need = this._count * 4;
    while (this._freeBufs.length > 0) {
      const buf = this._freeBufs.pop();
      if (buf && buf.byteLength === need) return buf;
    }
    return new ArrayBuffer(need);
  }

  _syncWorkerAvatar(worker) {
    if (!worker || this._workerLoadedGen === this._gen) return true;
    if (this._count <= 0 || !this._positions) {
      try {
        worker.postMessage({ op: 'clear', gen: this._gen });
        this._workerLoadedGen = this._gen;
        return true;
      } catch {
        this._handleWorkerFailure();
        return false;
      }
    }
    try {
      // Clone once on avatar load so the main thread retains its copy for
      // frame-1/forceSync sorts and worker-failure fallback.
      const posCopy = this._positions.slice(0, this._count * 3);
      const biCopy = this._boneIdx ? this._boneIdx.slice(0, this._count * 4) : null;
      const bwCopy = this._boneWeights ? this._boneWeights.slice(0, this._count * 4) : null;
      const transfers = [posCopy.buffer];
      if (biCopy) transfers.push(biCopy.buffer);
      if (bwCopy) transfers.push(bwCopy.buffer);
      worker.postMessage(
        {
          op: 'load',
          gen: this._gen,
          count: this._count,
          numBones: this._numBones,
          positions: posCopy,
          boneIdx: biCopy,
          boneWeights: bwCopy,
        },
        transfers
      );
      this._workerLoadedGen = this._gen;
      return true;
    } catch {
      this._handleWorkerFailure();
      return false;
    }
  }

  _onWorkerMessage(msg) {
    if (!msg || typeof msg !== 'object' || this._disposed) return;
    if (msg.op === 'error') {
      this._handleWorkerFailure();
      return;
    }
    if (msg.op !== 'sorted' && msg.op !== 'stale') return;

    this._inFlight = false;
    const buf = msg.orderBuffer instanceof ArrayBuffer ? msg.orderBuffer : null;

    if (msg.op === 'sorted' && msg.gen === this._gen && msg.count === this._count && buf) {
      if (msg.seq >= this._latestAppliedSeq && buf.byteLength >= this._count * 4) {
        if (this._readyOrder && this._readyIsWorkerBuf) {
          this._recycleBuffer(this._readyOrder.buffer);
        }
        this._readyOrder = new Uint32Array(buf, 0, this._count);
        this._readyIsWorkerBuf = true;
        this._latestAppliedSeq = msg.seq;
        this._hasSortedOnce = true;
        this._sortCount++;
        this._asyncSortCount++;
        if (Number.isFinite(msg.sortMs)) this._lastSortMs = msg.sortMs;
      } else {
        this._recycleBuffer(buf);
      }
    } else if (buf && msg.gen === this._gen) {
      this._recycleBuffer(buf);
    }

    if (this._queued && this._count > 0) {
      const next = this._queued;
      this._queued = null;
      this._dispatchToWorker(next.viewRowZ, next.boneMats, next.seq);
    }
  }

  _dispatchToWorker(viewRowZ, boneMats, seq) {
    const worker = this._ensureWorker();
    if (!worker || !this._syncWorkerAvatar(worker)) {
      this._runSync(viewRowZ, boneMats, seq);
      return;
    }
    const outBuffer = this._takeFreeBuffer();
    try {
      this._inFlight = true;
      worker.postMessage(
        {
          op: 'sort',
          gen: this._gen,
          seq,
          viewRowZ,
          boneMats,
          outBuffer,
        },
        [outBuffer]
      );
    } catch {
      this._inFlight = false;
      this._handleWorkerFailure();
      this._runSync(viewRowZ, boneMats, seq);
    }
  }

  _runSync(viewRowZ, boneMats, seq) {
    const n = this._count;
    if (n <= 0 || !this._positions) return;
    if (!this._syncOrder || this._syncOrder.length !== n) {
      this._syncOrder = new Uint32Array(n);
    }
    this._syncScratch = ensureScratch(this._syncScratch, n, Math.max(this._numBones, 16));
    const t0 = nowMs();
    sortGaussiansByDepth(
      this._positions,
      this._boneIdx,
      this._boneWeights,
      boneMats,
      n,
      viewRowZ,
      this._syncOrder,
      this._syncScratch
    );
    const dt = nowMs() - t0;
    if (this._readyOrder && this._readyIsWorkerBuf) {
      this._recycleBuffer(this._readyOrder.buffer);
    }
    this._readyOrder = this._syncOrder;
    this._readyIsWorkerBuf = false;
    this._latestAppliedSeq = seq;
    this._hasSortedOnce = true;
    this._sortCount++;
    this._syncSortCount++;
    this._lastSortMs = dt;
  }

  /** Register canonical avatar arrays for subsequent depth sorts. */
  setAvatar({ count, numBones = 0, positions, boneIdx = null, boneWeights = null } = {}) {
    if (this._disposed) return;
    this._gen = (this._gen + 1) | 0;
    const n = count > 0 ? (count | 0) : 0;
    this._count = n;
    this._numBones = numBones > 0 ? (numBones | 0) : 0;
    this._positions = (n > 0 && positions) ? positions : null;
    this._boneIdx = (n > 0 && boneIdx) ? boneIdx : null;
    this._boneWeights = (n > 0 && boneWeights) ? boneWeights : null;
    this._queued = null;
    this._readyOrder = null;
    this._readyIsWorkerBuf = false;
    this._freeBufs.length = 0;
    this._hasSortedOnce = false;
    this._latestAppliedSeq = this._seq;
    this._lastReqView.fill(NaN);
    this._lastReqPoseVer = -1;
    this._lastReqHasBones = false;

    if (n > 0) {
      if (!this._syncOrder || this._syncOrder.length !== n) {
        this._syncOrder = new Uint32Array(n);
      }
      // Pre-seed worker if already running or eagerly instantiate on load.
      const worker = this._ensureWorker();
      if (worker) {
        this._syncWorkerAvatar(worker);
      }
    } else if (this._worker) {
      this._syncWorkerAvatar(this._worker);
    }
  }

  clear() {
    if (this._disposed) return;
    this._gen = (this._gen + 1) | 0;
    this._count = 0;
    this._numBones = 0;
    this._positions = null;
    this._boneIdx = null;
    this._boneWeights = null;
    this._queued = null;
    this._readyOrder = null;
    this._readyIsWorkerBuf = false;
    this._freeBufs.length = 0;
    this._hasSortedOnce = false;
    this._latestAppliedSeq = this._seq;
    this._lastReqView.fill(NaN);
    this._lastReqPoseVer = -1;
    this._lastReqHasBones = false;
    if (this._worker) {
      this._syncWorkerAvatar(this._worker);
    }
  }

  /**
   * Request a back-to-front depth sort for `viewRowZ` and optional `boneMats`.
   * Runs synchronously on the first frame after `setAvatar`, when `forceSync`
   * is true, or when no Web Worker is available.
   *
   * @returns {boolean} true if a sort was executed or scheduled; false if skipped as unchanged.
   */
  requestSort(viewRowZ, boneMats = null, opts = {}) {
    if (this._disposed || this._count <= 0 || !this._positions || !viewRowZ) {
      return false;
    }
    const forceSync = Boolean(opts && opts.forceSync);
    const hasPoseVer = opts && Number.isInteger(opts.poseVersion);
    const poseVer = hasPoseVer ? opts.poseVersion : -1;
    const hasBones = Boolean(boneMats && boneMats.length >= 16);

    const vx = viewRowZ[0];
    const vy = viewRowZ[1];
    const vz = viewRowZ[2];
    const vw = viewRowZ.length >= 4 && Number.isFinite(viewRowZ[3]) ? viewRowZ[3] : 0;

    // Skip redundant sorts when view row and pose version are unchanged.
    const sameView =
      Math.abs(vx - this._lastReqView[0]) <= VIEW_EPS &&
      Math.abs(vy - this._lastReqView[1]) <= VIEW_EPS &&
      Math.abs(vz - this._lastReqView[2]) <= VIEW_EPS &&
      Math.abs(vw - this._lastReqView[3]) <= VIEW_EPS;
    const samePose = hasPoseVer
      ? (poseVer === this._lastReqPoseVer && hasBones === this._lastReqHasBones)
      : (!hasBones && !this._lastReqHasBones);

    if (this._hasSortedOnce && !forceSync && sameView && samePose) {
      return false;
    }

    // If forceSync matches the already-completed latest state and nothing is in flight, skip.
    if (this._hasSortedOnce && forceSync && sameView && samePose && !this._inFlight && !this._queued) {
      return false;
    }

    this._lastReqView[0] = vx;
    this._lastReqView[1] = vy;
    this._lastReqView[2] = vz;
    this._lastReqView[3] = vw;
    this._lastReqPoseVer = poseVer;
    this._lastReqHasBones = hasBones;

    const seq = ++this._seq;
    const wantSync = forceSync || !this._hasSortedOnce || !this._ensureWorker();
    if (wantSync) {
      this._queued = null;
      this._runSync(viewRowZ, hasBones ? boneMats : null, seq);
      return true;
    }

    const rowCopy = new Float32Array([vx, vy, vz, vw]);
    const matsCopy = hasBones ? new Float32Array(boneMats) : null;
    if (this._inFlight) {
      // Latest-only coalescing avoids queueing stale frames on 90/120 Hz XR.
      this._queued = { viewRowZ: rowCopy, boneMats: matsCopy, seq };
    } else {
      this._dispatchToWorker(rowCopy, matsCopy, seq);
    }
    return true;
  }

  hasReadyOrder() {
    return this._readyOrder !== null;
  }

  hasSortedOnce() {
    return this._hasSortedOnce;
  }

  isUsingWorker() {
    return Boolean(this._worker && !this._workerFailed && !this._disposed);
  }

  /**
   * Invoke `consumer(orderUint32Array, count)` synchronously if a newly
   * completed sort is waiting, then recycle any worker-owned ArrayBuffer back
   * into the ping-pong pool. Returns true if a sort was consumed.
   */
  consumeReadyOrder(consumer) {
    const order = this._readyOrder;
    if (!order) return false;
    const isWorkerBuf = this._readyIsWorkerBuf;
    this._readyOrder = null;
    this._readyIsWorkerBuf = false;
    try {
      if (typeof consumer === 'function') {
        consumer(order, this._count);
      }
    } finally {
      if (isWorkerBuf) {
        this._recycleBuffer(order.buffer);
      }
    }
    return true;
  }

  getStats() {
    return {
      sortCount: this._sortCount,
      syncSortCount: this._syncSortCount,
      asyncSortCount: this._asyncSortCount,
      lastSortMs: this._lastSortMs,
      usingWorker: this.isUsingWorker(),
      inFlight: this._inFlight,
      hasQueued: this._queued !== null,
      pooledBuffers: this._freeBufs.length,
    };
  }

  dispose() {
    if (this._disposed) return;
    this._disposed = true;
    this._inFlight = false;
    this._queued = null;
    this._readyOrder = null;
    this._readyIsWorkerBuf = false;
    this._freeBufs.length = 0;
    this._positions = null;
    this._boneIdx = null;
    this._boneWeights = null;
    this._syncOrder = null;
    this._syncScratch = null;
    if (this._worker && typeof this._worker.terminate === 'function') {
      try { this._worker.terminate(); } catch { /* ignore */ }
    }
    this._worker = null;
  }
}
