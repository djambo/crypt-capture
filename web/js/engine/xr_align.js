// Pure-JS WebXR <-> capture-world 3-DOF (yaw + XZ) alignment solver, offset
// validation/persistence, skeleton head pairing, and Tier X1 stop-and-go session.
//
// Convention matches m4FromYawXZ(yaw, x, z, y) in ./math3d.js (right-handed +Y):
//   x' =  cos(yaw) * x + sin(yaw) * z + tx
//   z' = -sin(yaw) * x + cos(yaw) * z + tz
//
// Canonical `yaw` is in radians; `solveYawXZ` also reports `yawDeg` for display.

import { m4TransformPoint } from './math3d.js';

export const XR_ALIGN_MIN_CAPTURES = 3;
export const XR_ALIGN_TARGET_CAPTURES = 6;
export const XR_ALIGN_MIN_SPREAD_M = 0.4;
export const XR_STILL_WINDOW_MS = 600;
export const XR_STILL_MOVE_M = 0.04;
export const XR_NEW_SPOT_MIN_M = 0.4;
export const XR_HEAD_IDS = [0, 1, 2, 3, 4]; // COCO-17: nose, L/R eye, L/R ear
export const XR_JOINT_MIN_CONF = 0.5;
export const XR_JOINT_MAX_AGE_MS = 400;
export const XR_HEAD_MAX_STD_M = 0.06;
export const XR_REJECT_FLASH_MS = 400;
export const XR_OFFSET_MAX_XZ_M = 15;
export const XR_OFFSET_MAX_Y_M = 5;

const STORAGE_PREFIX = 'crypt_xr_space';
const RAD2DEG = 180 / Math.PI;
const DEG2RAD = Math.PI / 180;
const TWO_PI = Math.PI * 2;

function defaultNowMs() {
  return typeof performance !== 'undefined' && typeof performance.now === 'function'
    ? performance.now()
    : Date.now();
}

function getDefaultStorage() {
  try {
    return typeof globalThis !== 'undefined' ? globalThis.localStorage || null : null;
  } catch {
    return null;
  }
}

function storageKeyFor(hostKey) {
  const k = typeof hostKey === 'string' ? hostKey.trim() : '';
  return k ? `${STORAGE_PREFIX}:${k}` : STORAGE_PREFIX;
}

/** Wrap an angle in radians into [-PI, PI]. */
export function wrapAngleRad(rad) {
  if (!Number.isFinite(rad)) return 0;
  let a = ((rad + Math.PI) % TWO_PI + TWO_PI) % TWO_PI - Math.PI;
  if (a === -Math.PI) a = Math.PI;
  return a;
}

function readXZ(p) {
  if (!p) return null;
  let x, z;
  if (Array.isArray(p) || ArrayBuffer.isView(p)) {
    if (p.length >= 3) {
      x = p[0];
      z = p[2];
    } else if (p.length === 2) {
      x = p[0];
      z = p[1];
    } else {
      return null;
    }
  } else {
    x = p.x;
    z = p.z;
  }
  if (!Number.isFinite(x) || !Number.isFinite(z)) return null;
  return { x, z };
}

function readXYZ(p, fallbackY = 0) {
  if (!p) return null;
  let x, y, z;
  if (Array.isArray(p) || ArrayBuffer.isView(p)) {
    if (p.length >= 3) {
      x = p[0];
      y = p[1];
      z = p[2];
    } else if (p.length === 2) {
      x = p[0];
      y = fallbackY;
      z = p[1];
    } else {
      return null;
    }
  } else {
    x = p.x;
    y = p.y === undefined ? fallbackY : p.y;
    z = p.z;
  }
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) return null;
  return [x, y, z];
}

function computeResiduals(a, b, yaw, tx, tz) {
  const c = Math.cos(yaw);
  const s = Math.sin(yaw);
  const n = a.length;
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const rx = c * a[i].x + s * a[i].z + tx;
    const rz = -s * a[i].x + c * a[i].z + tz;
    out[i] = Math.hypot(rx - b[i].x, rz - b[i].z);
  }
  return out;
}

/**
 * Solve 2D rigid Procrustes (yaw + XZ translation, no scale) minimizing
 * sum |R(yaw) * src[i] + t - dst[i]|^2 using m4FromYawXZ's convention.
 *
 * Points may be `{ x, z }`, `[x, z]`, or `[x, y, z]`.
 *
 * @param {Array} srcPts Source points (e.g. XR reference frame).
 * @param {Array} dstPts Target points (e.g. capture world frame).
 * @param {{ minPairs?: number, minSpread?: number }} [opts]
 */
export function solveYawXZ(srcPts, dstPts, opts = {}) {
  const minPairs = opts.minPairs != null ? opts.minPairs : XR_ALIGN_MIN_CAPTURES;
  const minSpread = opts.minSpread != null ? opts.minSpread : XR_ALIGN_MIN_SPREAD_M;
  if (!Array.isArray(srcPts) || !Array.isArray(dstPts)) {
    return { ok: false, reason: 'missing sample arrays' };
  }
  const n = Math.min(srcPts.length, dstPts.length);
  if (n < minPairs) {
    return { ok: false, reason: `only ${n} spots; capture at least ${minPairs}` };
  }

  const a = new Array(n);
  const b = new Array(n);
  let ax = 0, az = 0, bx = 0, bz = 0;
  let aminX = Infinity, amaxX = -Infinity, aminZ = Infinity, amaxZ = -Infinity;
  let bminX = Infinity, bmaxX = -Infinity, bminZ = Infinity, bmaxZ = -Infinity;

  for (let i = 0; i < n; i++) {
    const pa = readXZ(srcPts[i]);
    const pb = readXZ(dstPts[i]);
    if (!pa || !pb) {
      return { ok: false, reason: 'non-finite sample coordinates' };
    }
    a[i] = pa;
    b[i] = pb;
    ax += pa.x; az += pa.z;
    bx += pb.x; bz += pb.z;
    if (pa.x < aminX) aminX = pa.x;
    if (pa.x > amaxX) amaxX = pa.x;
    if (pa.z < aminZ) aminZ = pa.z;
    if (pa.z > amaxZ) amaxZ = pa.z;
    if (pb.x < bminX) bminX = pb.x;
    if (pb.x > bmaxX) bmaxX = pb.x;
    if (pb.z < bminZ) bminZ = pb.z;
    if (pb.z > bmaxZ) bmaxZ = pb.z;
  }
  ax /= n; az /= n;
  bx /= n; bz /= n;

  const srcSpread = Math.hypot(amaxX - aminX, amaxZ - aminZ);
  const dstSpread = Math.hypot(bmaxX - bminX, bmaxZ - bminZ);
  const spread = Math.min(srcSpread, dstSpread);
  if (spread < minSpread) {
    return {
      ok: false,
      reason: `spots too close (${(spread * 100).toFixed(0)} cm apart); spread them across the volume`,
    };
  }

  let A = 0;
  let B = 0;
  for (let i = 0; i < n; i++) {
    const apx = a[i].x - ax;
    const apz = a[i].z - az;
    const bpx = b[i].x - bx;
    const bpz = b[i].z - bz;
    A += apx * bpx + apz * bpz;
    B += apz * bpx - apx * bpz;
  }
  if (!Number.isFinite(A) || !Number.isFinite(B) || Math.hypot(A, B) < 1e-12) {
    return { ok: false, reason: 'degenerate spot geometry; move to distinct spots' };
  }

  const yaw = wrapAngleRad(Math.atan2(B, A));
  const c = Math.cos(yaw);
  const s = Math.sin(yaw);
  const tx = bx - (c * ax + s * az);
  const tz = bz - (-s * ax + c * az);
  if (!Number.isFinite(tx) || !Number.isFinite(tz)) {
    return { ok: false, reason: 'non-finite translation' };
  }

  let se = 0;
  for (let i = 0; i < n; i++) {
    const rx = c * a[i].x + s * a[i].z + tx;
    const rz = -s * a[i].x + c * a[i].z + tz;
    const dx = rx - b[i].x;
    const dz = rz - b[i].z;
    se += dx * dx + dz * dz;
  }
  const rms = Math.sqrt(se / n);

  return {
    ok: true,
    yaw,
    yawDeg: yaw * RAD2DEG,
    x: tx,
    z: tz,
    rms,
    rmsMeters: rms,
    pairs: n,
    spread: dstSpread,
    dropped: 0,
  };
}

/**
 * Outlier-robust wrapper around `solveYawXZ`.
 * Uses deterministic 2-point least-trimmed-squares seeding (so even a massive
 * outlier that completely twists the initial least-squares fit is rejected),
 * then refits on all inliers within `max(scale * outlierScale, outlierFloor)`.
 *
 * @param {Array} srcPts
 * @param {Array} dstPts
 * @param {{ minPairs?: number, minSpread?: number, outlierFloor?: number, outlierScale?: number }} [opts]
 */
export function solveYawXZRobust(srcPts, dstPts, opts = {}) {
  const minPairs = opts.minPairs != null ? opts.minPairs : XR_ALIGN_MIN_CAPTURES;
  const minSpread = opts.minSpread != null ? opts.minSpread : XR_ALIGN_MIN_SPREAD_M;
  const outlierFloor = opts.outlierFloor != null ? opts.outlierFloor : 0.05;
  const outlierScale = opts.outlierScale != null ? opts.outlierScale : 2.5;

  const first = solveYawXZ(srcPts, dstPts, opts);
  if (!first.ok) return first;

  const n = Math.min(srcPts.length, dstPts.length);
  if (n < Math.max(4, minPairs + 1)) return first;

  const a = new Array(n);
  const b = new Array(n);
  for (let i = 0; i < n; i++) {
    a[i] = readXZ(srcPts[i]);
    b[i] = readXZ(dstPts[i]);
  }

  const firstRes = computeResiduals(a, b, first.yaw, first.x, first.z);
  let maxFirst = 0;
  for (let i = 0; i < n; i++) {
    if (firstRes[i] > maxFirst) maxFirst = firstRes[i];
  }
  if (maxFirst <= outlierFloor) return first;

  // Pick the hypothesis minimizing the sum of the k smallest squared residuals.
  // k = ceil(0.65 * n): 3/4, 4/5, 4/6, 5/7, ...
  const k = Math.min(n - 1, Math.max(minPairs, Math.ceil(n * 0.65)));
  const pairMinSpread = Math.max(0.05, minSpread * 0.5);
  const order = Array.from({ length: n }, (_, i) => i);

  const scoreHyp = (yaw, tx, tz) => {
    const res = computeResiduals(a, b, yaw, tx, tz);
    order.sort((i, j) => res[i] - res[j]);
    let sumSq = 0;
    for (let m = 0; m < k; m++) {
      const r = res[order[m]];
      sumSq += r * r;
    }
    return { sumSq, bestIdx: order.slice(0, k) };
  };

  let best = scoreHyp(first.yaw, first.x, first.z);

  // Exhaustive over all pairs for typical stop-and-go counts (n <= 24);
  // deterministic stride for larger inputs.
  const stride = n <= 24 ? 1 : Math.ceil(n / 20);
  for (let i = 0; i < n; i += stride) {
    for (let j = i + 1; j < n; j += stride) {
      const hyp = solveYawXZ([a[i], a[j]], [b[i], b[j]], {
        minPairs: 2,
        minSpread: pairMinSpread,
      });
      if (!hyp.ok) continue;
      const sc = scoreHyp(hyp.yaw, hyp.x, hyp.z);
      if (sc.sumSq < best.sumSq) best = sc;
    }
  }

  // Refit on the k tightest points to obtain an unbiased scale estimate.
  const seedA = best.bestIdx.map((idx) => a[idx]);
  const seedB = best.bestIdx.map((idx) => b[idx]);
  const seedFit = solveYawXZ(seedA, seedB, { minPairs, minSpread: 0 });
  const baseFit = seedFit.ok ? seedFit : first;

  const res = computeResiduals(a, b, baseFit.yaw, baseFit.x, baseFit.z);
  const sorted = Array.from(res).sort((u, v) => u - v);
  const refScale = sorted[k - 1];
  const thr = Math.max(refScale * outlierScale, outlierFloor);

  const ai = [];
  const bi = [];
  const inlierIndices = [];
  for (let i = 0; i < n; i++) {
    if (res[i] <= thr) {
      ai.push(a[i]);
      bi.push(b[i]);
      inlierIndices.push(i);
    }
  }

  if (ai.length >= minPairs && ai.length < n) {
    const refit = solveYawXZ(ai, bi, { minPairs, minSpread });
    if (refit.ok && refit.rmsMeters < first.rmsMeters) {
      return {
        ...refit,
        dropped: n - ai.length,
        inlierIndices,
      };
    }
  }

  return first;
}

/**
 * Validate an XR space offset `{ x, z, yaw, y? }` (yaw in radians).
 * Requires finite numbers and `|x|, |z| <= 15 m`, `|y| <= 5 m`.
 */
export function validateXrOffset(offset) {
  if (!offset || typeof offset !== 'object' || Array.isArray(offset)) return false;
  const x = offset.x;
  const z = offset.z;
  const y = offset.y === undefined ? 0 : offset.y;
  const yaw = offset.yaw;
  if (
    !Number.isFinite(x) ||
    !Number.isFinite(y) ||
    !Number.isFinite(z) ||
    !Number.isFinite(yaw)
  ) {
    return false;
  }
  if (Math.abs(x) > XR_OFFSET_MAX_XZ_M || Math.abs(z) > XR_OFFSET_MAX_XZ_M) return false;
  if (Math.abs(y) > XR_OFFSET_MAX_Y_M) return false;
  return true;
}

/** Return a normalized `{ x, y, z, yaw }` copy, or `null` when invalid. */
export function normalizeXrOffset(offset) {
  if (!validateXrOffset(offset)) return null;
  return {
    x: offset.x,
    y: offset.y === undefined ? 0 : offset.y,
    z: offset.z,
    yaw: wrapAngleRad(offset.yaw),
  };
}

/**
 * Load a persisted XR offset for `hostKey`. Corrupt or out-of-range entries are
 * cleared from storage and replaced with the zero offset `{ x: 0, y: 0, z: 0, yaw: 0 }`.
 */
export function loadXrOffset(hostKey = '', storage = getDefaultStorage()) {
  const zero = { x: 0, y: 0, z: 0, yaw: 0 };
  if (!storage || typeof storage.getItem !== 'function') return zero;
  const key = storageKeyFor(hostKey);
  let raw = null;
  try {
    raw = storage.getItem(key);
  } catch {
    return zero;
  }
  if (raw == null || raw === '') return zero;

  let parsed = null;
  try {
    parsed = JSON.parse(raw);
  } catch {
    clearXrOffset(hostKey, storage);
    return zero;
  }
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    clearXrOffset(hostKey, storage);
    return zero;
  }

  const candidate = {
    x: parsed.x,
    y: parsed.y === undefined ? 0 : parsed.y,
    z: parsed.z,
    // Support legacy crypt `yawDeg` records when `yaw` (radians) is absent.
    yaw: parsed.yaw !== undefined
      ? parsed.yaw
      : (Number.isFinite(parsed.yawDeg) ? parsed.yawDeg * DEG2RAD : NaN),
  };
  const norm = normalizeXrOffset(candidate);
  if (!norm) {
    clearXrOffset(hostKey, storage);
    return zero;
  }
  return norm;
}

/** Persist a validated XR offset for `hostKey`. Returns `true` if stored. */
export function saveXrOffset(hostKey = '', offset, storage = getDefaultStorage()) {
  const norm = normalizeXrOffset(offset);
  if (!norm || !storage || typeof storage.setItem !== 'function') return false;
  try {
    storage.setItem(storageKeyFor(hostKey), JSON.stringify(norm));
    return true;
  } catch {
    return false;
  }
}

/** Remove the persisted XR offset for `hostKey`. */
export function clearXrOffset(hostKey = '', storage = getDefaultStorage()) {
  if (!storage || typeof storage.removeItem !== 'function') return;
  try {
    storage.removeItem(storageKeyFor(hostKey));
  } catch {
    // Ignore storage errors (e.g. restricted/private mode).
  }
}

/**
 * Compute the confidence-weighted multi-camera average of the COCO-17 head
 * keypoint (nose, eyes, ears; first confident joint per camera) in world space.
 * Always skips `'fused'` so fused joints are never double-counted.
 *
 * @param {Map<number|string, { joints: object, t: number }> | object | null} rawSkeletons
 * @param {Float32Array | null} [captureMat=null] `p_cap -> p_world` transform.
 * @param {number} [nowMs] Current timestamp in ms.
 * @param {{ minConf?: number, maxAgeMs?: number, headIds?: number[] }} [opts]
 * @returns {{ x: number, y: number, z: number, cameras: number } | null}
 */
export function computeSkeletonHeadWorldXZ(
  rawSkeletons,
  captureMat = null,
  nowMs = defaultNowMs(),
  opts = {},
) {
  if (!rawSkeletons) return null;
  const minConf = opts.minConf != null ? opts.minConf : XR_JOINT_MIN_CONF;
  const maxAgeMs = opts.maxAgeMs != null ? opts.maxAgeMs : XR_JOINT_MAX_AGE_MS;
  const headIds = opts.headIds || XR_HEAD_IDS;

  const entries = rawSkeletons instanceof Map
    ? rawSkeletons.entries()
    : Object.entries(rawSkeletons);

  let sx = 0, sy = 0, sz = 0, sw = 0, cameras = 0;
  for (const [sensor, rec] of entries) {
    if (sensor === 'fused' || !rec || !rec.joints) continue;
    if (!Number.isFinite(rec.t) || nowMs - rec.t > maxAgeMs) continue;

    let picked = null;
    for (let i = 0; i < headIds.length; i++) {
      const id = headIds[i];
      const j = rec.joints[id] != null ? rec.joints[id] : rec.joints[String(id)];
      if (
        j &&
        j.length >= 4 &&
        Number.isFinite(j[0]) &&
        Number.isFinite(j[1]) &&
        Number.isFinite(j[2]) &&
        Number.isFinite(j[3]) &&
        j[3] >= minConf
      ) {
        picked = j;
        break;
      }
    }
    if (!picked) continue;

    const wp = captureMat
      ? m4TransformPoint(captureMat, [picked[0], picked[1], picked[2]])
      : [picked[0], picked[1], picked[2]];
    if (!Number.isFinite(wp[0]) || !Number.isFinite(wp[1]) || !Number.isFinite(wp[2])) continue;

    const conf = picked[3];
    sx += wp[0] * conf;
    sy += wp[1] * conf;
    sz += wp[2] * conf;
    sw += conf;
    cameras++;
  }

  if (!(sw > 0)) return null;
  return { x: sx / sw, y: sy / sw, z: sz / sw, cameras };
}

/**
 * Tier X1 stop-and-go XR alignment state machine.
 *
 * The user walks to a spot, holds still across `stillWindowMs` (600 ms), and
 * commits one window-averaged pair (headset in XR reference frame vs. skeleton
 * head or depth centroid in world frame). Stationary holds cancel pipeline
 * latency between the Kinect stream and WebXR tracking.
 */
export class XRAlignSession {
  constructor(opts = {}) {
    this.minCaptures = opts.minCaptures ?? XR_ALIGN_MIN_CAPTURES;
    this.targetCaptures = opts.targetCaptures ?? XR_ALIGN_TARGET_CAPTURES;
    this.minSpreadM = opts.minSpreadM ?? XR_ALIGN_MIN_SPREAD_M;
    this.stillWindowMs = opts.stillWindowMs ?? XR_STILL_WINDOW_MS;
    this.stillMoveM = opts.stillMoveM ?? XR_STILL_MOVE_M;
    this.newSpotMinM = opts.newSpotMinM ?? XR_NEW_SPOT_MIN_M;
    this.headMaxStdM = opts.headMaxStdM ?? XR_HEAD_MAX_STD_M;
    this.rejectFlashMs = opts.rejectFlashMs ?? XR_REJECT_FLASH_MS;

    this.active = false;
    this.captures = 0;
    this.skelSpots = 0;
    this.window = [];
    this.srcPts = [];
    this.dstPts = [];
    this.spots = [];
    this.breadcrumbs = [];
    this.still = false;
    this.readyNew = false;
    this.flashRedUntil = 0;
    this.highlight = 'idle';
    this.status = '';
    this.lastResult = null;
  }

  start() {
    this.active = true;
    this.captures = 0;
    this.skelSpots = 0;
    this.window = [];
    this.srcPts = [];
    this.dstPts = [];
    this.spots = [];
    this.breadcrumbs = [];
    this.still = false;
    this.readyNew = false;
    this.flashRedUntil = 0;
    this.highlight = 'idle';
    this.lastResult = null;
    this.status =
      `XR align: walk to a spot, hold still (gizmo turns green), and pull a trigger. ` +
      `Target ${this.targetCaptures} spots across the volume.`;
    return this.getState();
  }

  cancel(reason = '') {
    if (!this.active) return this.getState();
    this.active = false;
    this.captures = 0;
    this.skelSpots = 0;
    this.window = [];
    this.srcPts = [];
    this.dstPts = [];
    this.spots = [];
    this.breadcrumbs = [];
    this.still = false;
    this.readyNew = false;
    this.flashRedUntil = 0;
    this.highlight = 'idle';
    if (reason) {
      this.status = `XR align cancelled: ${reason}.`;
    }
    return this.getState();
  }

  clearBreadcrumbs() {
    this.breadcrumbs = [];
  }

  _isWindowStill(nowMs) {
    const w = this.window;
    if (w.length < 3) return false;
    if (nowMs - w[0].t < this.stillWindowMs * 0.8) return false;
    const last = w[w.length - 1];
    if (nowMs - last.t > this.stillWindowMs * 0.5) return false;
    let maxD = 0;
    for (let i = 0; i < w.length; i++) {
      const e = w[i];
      const d = Math.hypot(e.ref[0] - last.ref[0], e.ref[1] - last.ref[1], e.ref[2] - last.ref[2]);
      if (d > maxD) maxD = d;
    }
    return maxD < this.stillMoveM;
  }

  _isNewSpot(refX, refZ) {
    for (let i = 0; i < this.spots.length; i++) {
      const p = this.spots[i];
      if (Math.hypot(refX - p.x, refZ - p.z) < this.newSpotMinM) return false;
    }
    return true;
  }

  /**
   * Feed one frame's paired sample while active.
   * @param {{ xrRef, xrWorld?, bodyWorld, headWorld?, head? } | null} sample
   * @param {number} [nowMs]
   */
  tick(sample, nowMs = defaultNowMs()) {
    if (!this.active) return this.getState();

    let pushed = null;
    if (sample) {
      const ref = readXYZ(sample.xrRef, 0);
      const world = sample.xrWorld != null ? readXYZ(sample.xrWorld, ref ? ref[1] : 0) : ref;
      const body = readXYZ(sample.bodyWorld, world ? world[1] : 0);
      const headRaw = sample.headWorld !== undefined ? sample.headWorld : sample.head;
      const head = headRaw ? readXZ(headRaw) : null;
      if (ref && world && body) {
        pushed = { t: nowMs, ref, world, body, head };
        this.window.push(pushed);
      }
    }

    while (this.window.length > 0 && nowMs - this.window[0].t > this.stillWindowMs) {
      this.window.shift();
    }

    this.still = this._isWindowStill(nowMs);
    const isNew = this.still && pushed !== null && this._isNewSpot(pushed.ref[0], pushed.ref[2]);
    this.readyNew = isNew;

    if (this.flashRedUntil > 0 && nowMs < this.flashRedUntil) {
      this.highlight = 'reject';
    } else if (isNew) {
      this.highlight = 'ready';
    } else if (this.still) {
      this.highlight = 'revisit';
    } else {
      this.highlight = 'idle';
    }

    const cue = this.still
      ? (isNew ? 'Hold still, pull trigger.' : 'Move to a new spot.')
      : 'Walk to a spot and hold still.';
    this.status = `XR align: ${this.captures}/${this.targetCaptures} spots. ${cue}`;
    return this.getState();
  }

  /**
   * Commit the current stationary window as one alignment spot (triggered by a
   * single trigger pull in VR). Auto-solves when `targetCaptures` is reached.
   * @param {number} [nowMs]
   */
  commit(nowMs = defaultNowMs()) {
    if (!this.active) {
      return {
        accepted: false,
        done: false,
        reason: 'not-active',
        status: this.status,
        result: null,
        breadcrumb: null,
      };
    }

    if (!this.readyNew || this.window.length === 0) {
      this.flashRedUntil = nowMs + this.rejectFlashMs;
      this.highlight = 'reject';
      const reason = this.still ? 'revisit' : 'not-still';
      this.status = this.still
        ? 'Rejected: too close to a captured spot; move further away.'
        : 'Rejected: hold still until the gizmo turns green, then pull.';
      return {
        accepted: false,
        done: false,
        reason,
        status: this.status,
        result: null,
        breadcrumb: null,
      };
    }

    const w = this.window;
    const n = w.length;
    let rx = 0, ry = 0, rz = 0;
    let hx = 0, hy = 0, hz = 0;
    let bx = 0, bz = 0;
    let hjx = 0, hjz = 0, headN = 0;
    for (let i = 0; i < n; i++) {
      const e = w[i];
      rx += e.ref[0]; ry += e.ref[1]; rz += e.ref[2];
      hx += e.world[0]; hy += e.world[1]; hz += e.world[2];
      bx += e.body[0]; bz += e.body[2];
      if (e.head) {
        hjx += e.head.x;
        hjz += e.head.z;
        headN++;
      }
    }

    // Prefer the skeleton head joint when visible for enough of the hold and
    // steady within headMaxStdM; otherwise fall back to the depth centroid.
    let useHead = false;
    if (headN >= Math.max(3, n * 0.4)) {
      const mhx = hjx / headN;
      const mhz = hjz / headN;
      let hv = 0;
      for (let i = 0; i < n; i++) {
        const hd = w[i].head;
        if (!hd) continue;
        const dx = hd.x - mhx;
        const dz = hd.z - mhz;
        hv += dx * dx + dz * dz;
      }
      useHead = Math.sqrt(hv / headN) <= this.headMaxStdM;
    }

    const xrRef = [rx / n, ry / n, rz / n];
    const xrWorld = [hx / n, hy / n, hz / n];
    const matchX = useHead ? hjx / headN : bx / n;
    const matchZ = useHead ? hjz / headN : bz / n;
    const source = useHead ? 'skeleton' : 'centroid';
    const breadcrumb = {
      xrRef,
      xrWorld,
      bodyWorld: [matchX, xrWorld[1], matchZ],
      source,
    };

    this.srcPts.push({ x: xrRef[0], z: xrRef[2] });
    this.dstPts.push({ x: matchX, z: matchZ });
    this.spots.push({ x: xrRef[0], z: xrRef[2] });
    this.breadcrumbs.push(breadcrumb);
    this.captures++;
    if (useHead) this.skelSpots++;

    // Force a fresh hold for the next spot.
    this.window = [];
    this.still = false;
    this.readyNew = false;
    this.flashRedUntil = 0;
    this.highlight = 'idle';

    if (this.captures >= this.targetCaptures) {
      const result = this.finish();
      return {
        accepted: true,
        done: true,
        source,
        status: this.status,
        result,
        breadcrumb,
      };
    }

    this.status =
      `Captured ${this.captures}/${this.targetCaptures} (${source}). Move to a new spot.`;
    return {
      accepted: true,
      done: false,
      source,
      status: this.status,
      result: null,
      breadcrumb,
    };
  }

  /**
   * End the active run and solve yaw + XZ robustly. Breadcrumbs remain visible
   * for post-run coverage inspection until the next `start()` or `clearBreadcrumbs()`.
   */
  finish() {
    const skelSpots = this.skelSpots;
    this.active = false;
    this.window = [];
    this.still = false;
    this.readyNew = false;
    this.flashRedUntil = 0;
    this.highlight = 'idle';

    const r = solveYawXZRobust(this.srcPts, this.dstPts, {
      minPairs: this.minCaptures,
      minSpread: this.minSpreadM,
    });
    if (!r.ok) {
      this.status = `XR align failed: ${r.reason}. Previous alignment kept.`;
      this.lastResult = { ...r, skelSpots };
      return this.lastResult;
    }
    if (!validateXrOffset({ x: r.x, y: 0, z: r.z, yaw: r.yaw })) {
      this.status =
        'XR align unstable (implausible solve). Previous alignment kept; try again with more spread.';
      this.lastResult = { ok: false, reason: 'implausible offset', skelSpots };
      return this.lastResult;
    }

    const src = skelSpots > 0 ? `${skelSpots} skeleton` : 'centroid';
    const dropped = r.dropped ? `, ${r.dropped} rejected` : '';
    this.status =
      `XR aligned: ${(r.rmsMeters * 100).toFixed(1)} cm rms, ` +
      `${r.pairs} spots (${src}${dropped}). Hold both grips or use sliders to fine-tune.`;
    this.lastResult = { ...r, skelSpots };
    return this.lastResult;
  }

  getState() {
    return {
      active: this.active,
      captures: this.captures,
      minCaptures: this.minCaptures,
      targetCaptures: this.targetCaptures,
      skelSpots: this.skelSpots,
      still: this.still,
      readyNew: this.readyNew,
      highlight: this.highlight,
      status: this.status,
      breadcrumbs: this.breadcrumbs.slice(),
      lastResult: this.lastResult,
    };
  }
}
