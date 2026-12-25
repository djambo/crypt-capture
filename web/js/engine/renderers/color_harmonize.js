// Real-time multi-camera 3D overlap color matrix calibrator (pure JS, zero
// protocol/ imports, zero GL readbacks).
// Samples interior foreground 3D points observed simultaneously by pairs of
// calibrated sensors and solves a Tikhonov-regularized 3x3 linear RGB matrix
// per camera so exposure, white balance, and skin/cloth chromaticity match
// seamlessly across camera seams without flickering.

import { m4InvertRigid } from '../math3d.js';

const SRGB_TO_LIN = (() => {
  const lut = new Float32Array(256);
  for (let i = 0; i < 256; i++) {
    const c = i / 255;
    lut[i] = c <= 0.04045 ? (c / 12.92) : Math.pow((c + 0.055) / 1.055, 2.4);
  }
  return lut;
})();

const SAMPLE_BMP_SIZE = 128;
const SOLVE_INTERVAL_MS = 350;
const MIN_OVERLAP_PAIRS = 16;

let _bmpCanvas = null;
let _bmpCtx = null;

function rasterizeBitmap(bmp) {
  if (!bmp) return null;
  try {
    if (!_bmpCanvas) {
      if (typeof OffscreenCanvas === 'function') {
        _bmpCanvas = new OffscreenCanvas(SAMPLE_BMP_SIZE, SAMPLE_BMP_SIZE);
      } else if (typeof document !== 'undefined' && typeof document.createElement === 'function') {
        _bmpCanvas = document.createElement('canvas');
        _bmpCanvas.width = SAMPLE_BMP_SIZE;
        _bmpCanvas.height = SAMPLE_BMP_SIZE;
      } else {
        return null;
      }
      _bmpCtx = _bmpCanvas.getContext('2d', { willReadFrequently: true });
    }
    if (!_bmpCtx) return null;
    _bmpCtx.clearRect(0, 0, SAMPLE_BMP_SIZE, SAMPLE_BMP_SIZE);
    _bmpCtx.drawImage(bmp, 0, 0, SAMPLE_BMP_SIZE, SAMPLE_BMP_SIZE);
    const data = _bmpCtx.getImageData(0, 0, SAMPLE_BMP_SIZE, SAMPLE_BMP_SIZE).data;
    return { data, w: SAMPLE_BMP_SIZE, h: SAMPLE_BMP_SIZE };
  } catch {
    return null;
  }
}

function projectToDepthGrid(px, py, pz, depthCal, stepU, stepV) {
  if (pz <= 0.20) return null;
  const x = px / pz;
  const y = py / pz;
  const r2 = Math.min(x * x + y * y, 1.5);
  const r4 = r2 * r2;
  const r6 = r4 * r2;
  const d = depthCal.dist || [];
  const k1 = d[0] || 0;
  const k2 = d[1] || 0;
  const p1 = d[2] || 0;
  const p2 = d[3] || 0;
  const k3 = d[4] || 0;
  const k4 = d[5] || 0;
  const k5 = d[6] || 0;
  const k6 = d[7] || 0;
  const num = 1.0 + k1 * r2 + k2 * r4 + k3 * r6;
  const den = Math.max(1.0 + k4 * r2 + k5 * r4 + k6 * r6, 0.1);
  const rad = num / den;
  const xy = x * y;
  const xd = x * rad + 2.0 * p1 * xy + p2 * (r2 + 2.0 * x * x);
  const yd = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * xy;
  const u = (depthCal.fx * xd + depthCal.cx) / Math.max(stepU, 1);
  const v = (depthCal.fy * yd + depthCal.cy) / Math.max(stepV, 1);
  return [u, v, pz];
}

function isInteriorDepth(dg, gw, gh, u, v, zMm) {
  if (u <= 1 || u >= gw - 2 || v <= 1 || v >= gh - 2) return false;
  const idx = v * gw + u;
  const dL = dg[idx - 1];
  const dR = dg[idx + 1];
  const dU = dg[idx - gw];
  const dD = dg[idx + gw];
  if (dL < 200 || dR < 200 || dU < 200 || dD < 200) return false;
  if (
    Math.abs(dL - zMm) > 65 ||
    Math.abs(dR - zMm) > 65 ||
    Math.abs(dU - zMm) > 65 ||
    Math.abs(dD - zMm) > 65
  ) {
    return false;
  }
  return true;
}

function sampleSensorLinearRgb(ctxObj, u, v, pOpt) {
  const f = ctxObj.frame;
  let r = 0;
  let g = 0;
  let b = 0;

  if (ctxObj.ctexImg && ctxObj.g2c && ctxObj.calib && ctxObj.calib.color) {
    const cc = ctxObj.calib.color;
    const R = ctxObj.g2c.R;
    const t = ctxObj.g2c.t;
    const pcx = R[0] * pOpt[0] + R[3] * pOpt[1] + R[6] * pOpt[2] + t[0];
    const pcy = R[1] * pOpt[0] + R[4] * pOpt[1] + R[7] * pOpt[2] + t[1];
    const pcz = R[2] * pOpt[0] + R[5] * pOpt[1] + R[8] * pOpt[2] + t[2];
    if (pcz <= 0.15) return null;
    const uv = projectToDepthGrid(pcx, pcy, pcz, cc, 1, 1);
    if (!uv) return null;
    const uf = uv[0] / Math.max(cc.w || 1, 1);
    const vf = uv[1] / Math.max(cc.h || 1, 1);
    const cr = ctxObj.ctexNormCrop || [0, 0, 1, 1];
    const lu = (uf - cr[0]) / Math.max(cr[2] - cr[0], 1e-5);
    const lv = (vf - cr[1]) / Math.max(cr[3] - cr[1], 1e-5);
    if (lu < 0.01 || lu > 0.99 || lv < 0.01 || lv > 0.99) return null;
    const img = ctxObj.ctexImg;
    const ix = Math.min(img.w - 1, Math.max(0, (lu * img.w) | 0));
    const iy = Math.min(img.h - 1, Math.max(0, (lv * img.h) | 0));
    const o4 = (iy * img.w + ix) * 4;
    r = img.data[o4];
    g = img.data[o4 + 1];
    b = img.data[o4 + 2];
  } else if (ctxObj.cropImg) {
    const crop = ctxObj.colorCrop || [0, 0, f.gridW || 1, f.gridH || 1];
    const lu = (u + 0.5 - crop[0]) / Math.max(crop[2], 1);
    const lv = (v + 0.5 - crop[1]) / Math.max(crop[3], 1);
    if (lu < 0.01 || lu > 0.99 || lv < 0.01 || lv > 0.99) return null;
    const img = ctxObj.cropImg;
    const ix = Math.min(img.w - 1, Math.max(0, (lu * img.w) | 0));
    const iy = Math.min(img.h - 1, Math.max(0, (lv * img.h) | 0));
    const o4 = (iy * img.w + ix) * 4;
    r = img.data[o4];
    g = img.data[o4 + 1];
    b = img.data[o4 + 2];
  } else if (ctxObj.sparseMap) {
    const k = ctxObj.sparseMap.get(v * (f.gridW | 0) + u);
    if (k === undefined) return null;
    const k3 = k * 3;
    r = f.rgb[k3];
    g = f.rgb[k3 + 1];
    b = f.rgb[k3 + 2];
  } else {
    return null;
  }

  const maxC = r > g ? (r > b ? r : b) : (g > b ? g : b);
  if (maxC <= 18 || maxC >= 253) return null;
  const lr = SRGB_TO_LIN[r];
  const lg = SRGB_TO_LIN[g];
  const lb = SRGB_TO_LIN[b];
  const luma = 0.2126 * lr + 0.7152 * lg + 0.0722 * lb;
  if (luma < 0.005 || luma > 0.96) return null;
  return [lr, lg, lb, luma];
}

// Solve 3x3 linear system A * x = b (row-major 9-element A, 3-element b).
export function solve3x3(A, b) {
  const m = [
    [A[0], A[1], A[2], b[0]],
    [A[3], A[4], A[5], b[1]],
    [A[6], A[7], A[8], b[2]],
  ];
  for (let col = 0; col < 3; col++) {
    let piv = col;
    let best = Math.abs(m[col][col]);
    for (let r = col + 1; r < 3; r++) {
      const v = Math.abs(m[r][col]);
      if (v > best) {
        best = v;
        piv = r;
      }
    }
    if (best < 1e-10) return null;
    if (piv !== col) {
      const tmp = m[col];
      m[col] = m[piv];
      m[piv] = tmp;
    }
    const diag = m[col][col];
    for (let r = col + 1; r < 3; r++) {
      const factor = m[r][col] / diag;
      for (let c = col; c < 4; c++) {
        m[r][c] -= factor * m[col][c];
      }
    }
  }
  const x = [0, 0, 0];
  for (let r = 2; r >= 0; r--) {
    let s = m[r][3];
    for (let c = r + 1; c < 3; c++) s -= m[r][c] * x[c];
    x[r] = s / m[r][r];
  }
  if (!Number.isFinite(x[0]) || !Number.isFinite(x[1]) || !Number.isFinite(x[2])) return null;
  return x;
}

function makeDiagMat3ColMajor(gRgb) {
  const r = (gRgb && Number.isFinite(gRgb[0])) ? gRgb[0] : 1.0;
  const g = (gRgb && Number.isFinite(gRgb[1])) ? gRgb[1] : 1.0;
  const b = (gRgb && Number.isFinite(gRgb[2])) ? gRgb[2] : 1.0;
  return new Float32Array([
    r, 0, 0,
    0, g, 0,
    0, 0, b,
  ]);
}

function clampColorMatrixRow(row, ch, fallbackDiag) {
  // Diagonal stays cleanly positive, off-diagonal stays gentle so hue shifts
  // align skin/fabric without ever clipping or inverting dark tones.
  const out = [row[0], row[1], row[2]];
  for (let c = 0; c < 3; c++) {
    if (c === ch) {
      out[c] = Math.max(0.45, Math.min(2.05, out[c]));
    } else {
      out[c] = Math.max(-0.32, Math.min(0.32, out[c]));
    }
  }
  const sum = out[0] + out[1] + out[2];
  if (sum < 0.45 || sum > 2.15) {
    out[0] = ch === 0 ? fallbackDiag : 0;
    out[1] = ch === 1 ? fallbackDiag : 0;
    out[2] = ch === 2 ? fallbackDiag : 0;
  }
  return out;
}

function medianOfArray(arr) {
  if (!arr || arr.length === 0) return 0;
  const s = arr.slice().sort((a, b) => a - b);
  const n = s.length;
  return (n & 1) ? s[n >> 1] : 0.5 * (s[(n >> 1) - 1] + s[n >> 1]);
}

/**
 * Pure functional solver for 3x3 per-camera linear color matrices given
 * multi-camera matched linear RGB pairs.
 * @param {number} camCount
 * @param {Array<{a:number, b:number, ca:number[], cb:number[], w:number}>} pairs
 * @param {Array<number[]>} priorGainRgb per-camera diagonal fallback [r,g,b]
 * @returns {Array<Float32Array>} column-major mat3 per camera
 */
export function solveOverlapColorMatrices(camCount, pairs, priorGainRgb) {
  const out = new Array(camCount);
  for (let i = 0; i < camCount; i++) {
    out[i] = makeDiagMat3ColMajor(priorGainRgb[i]);
  }
  if (camCount < 2 || !pairs || pairs.length < MIN_OVERLAP_PAIRS) {
    return out;
  }

  // Stage 1: Exact pairwise log-exposure ratio on overlapping 3D patches.
  const logRatios = Array.from({ length: camCount }, () => Array.from({ length: camCount }, () => []));
  for (let k = 0; k < pairs.length; k++) {
    const p = pairs[k];
    const la = 0.2126 * p.ca[0] + 0.7152 * p.ca[1] + 0.0722 * p.ca[2];
    const lb = 0.2126 * p.cb[0] + 0.7152 * p.cb[1] + 0.0722 * p.cb[2];
    if (la > 0.005 && lb > 0.005) {
      const lr = Math.log(lb / la);
      if (Math.abs(lr) < 1.8) {
        logRatios[p.a][p.b].push(lr);
        logRatios[p.b][p.a].push(-lr);
      }
    }
  }

  // Iterative Jacobi relaxation for log exposure scale e_i such that
  // e_i - e_j ~= median(log(luma_j / luma_i)) (so exp(e_i) * c_i matches exp(e_j) * c_j).
  const e = new Float64Array(camCount);
  for (let i = 0; i < camCount; i++) {
    const pr = priorGainRgb[i];
    const pg = pr ? (0.2126 * pr[0] + 0.7152 * pr[1] + 0.0722 * pr[2]) : 1.0;
    e[i] = Math.log(Math.max(0.4, Math.min(2.2, pg)));
  }
  for (let iter = 0; iter < 14; iter++) {
    for (let i = 0; i < camCount; i++) {
      let sum = 0;
      let wSum = 0;
      for (let j = 0; j < camCount; j++) {
        if (i === j) continue;
        const arr = logRatios[i][j];
        if (arr.length < 4) continue;
        const med = medianOfArray(arr);
        const w = Math.min(arr.length, 80);
        sum += w * (e[j] + med);
        wSum += w;
      }
      if (wSum > 0) {
        e[i] = 0.35 * e[i] + 0.65 * (sum / wSum);
      }
    }
    // Anchor median log exposure to the median global prior brightness so the
    // studio subject stays evenly bright without darkening dimmer sensors.
    const medE = medianOfArray(Array.from(e));
    const priorLumas = [];
    for (let i = 0; i < camCount; i++) {
      const pr = priorGainRgb[i];
      priorLumas.push(pr ? (0.2126 * pr[0] + 0.7152 * pr[1] + 0.0722 * pr[2]) : 1.0);
    }
    const anchorLog = Math.log(Math.max(0.85, Math.min(1.45, medianOfArray(priorLumas))));
    for (let i = 0; i < camCount; i++) e[i] = e[i] - medE + anchorLog;
  }

  const scales = new Float64Array(camCount);
  for (let i = 0; i < camCount; i++) {
    scales[i] = Math.max(0.56, Math.min(1.75, Math.exp(e[i])));
  }

  // Stage 2: Ridge-regularized 3x3 linear RGB matrix per camera mapping each
  // sensor's overlapping skin/cloth colors to the consensus target color.
  const As = Array.from({ length: camCount }, () => new Float64Array(9));
  const Bs = Array.from({ length: camCount }, () => [
    new Float64Array(3),
    new Float64Array(3),
    new Float64Array(3),
  ]);
  const wSums = new Float64Array(camCount);
  const cnts = new Int32Array(camCount);

  for (let k = 0; k < pairs.length; k++) {
    const p = pairs[k];
    const sa = scales[p.a];
    const sb = scales[p.b];
    const ca = p.ca;
    const cb = p.cb;
    const la = (0.2126 * ca[0] + 0.7152 * ca[1] + 0.0722 * ca[2]) * sa;
    const lb = (0.2126 * cb[0] + 0.7152 * cb[1] + 0.0722 * cb[2]) * sb;
    const ratioDiff = Math.abs(Math.log(Math.max(lb, 1e-4) / Math.max(la, 1e-4)));
    // Soft Huber downweight for cast shadows or specular glare on one sensor.
    let w = p.w * (ratioDiff > 0.55 ? 0.18 : 1.0);
    // Boost chroma-rich patches (skin, beard, hair) so white shirts don't drown out face WB.
    const tr = 0.5 * (sa * ca[0] + sb * cb[0]);
    const tg = 0.5 * (sa * ca[1] + sb * cb[1]);
    const tb = 0.5 * (sa * ca[2] + sb * cb[2]);
    const tMax = Math.max(tr, tg, tb);
    const tMin = Math.min(tr, tg, tb);
    const sat = (tMax - tMin) / (tMax + 0.04);
    w *= (1.0 + 4.5 * sat);

    const accum = (idx, c) => {
      const A = As[idx];
      const B = Bs[idx];
      A[0] += w * c[0] * c[0]; A[1] += w * c[0] * c[1]; A[2] += w * c[0] * c[2];
      A[3] += w * c[1] * c[0]; A[4] += w * c[1] * c[1]; A[5] += w * c[1] * c[2];
      A[6] += w * c[2] * c[0]; A[7] += w * c[2] * c[1]; A[8] += w * c[2] * c[2];
      B[0][0] += w * tr * c[0]; B[0][1] += w * tr * c[1]; B[0][2] += w * tr * c[2];
      B[1][0] += w * tg * c[0]; B[1][1] += w * tg * c[1]; B[1][2] += w * tg * c[2];
      B[2][0] += w * tb * c[0]; B[2][1] += w * tb * c[1]; B[2][2] += w * tb * c[2];
      wSums[idx] += w;
      cnts[idx]++;
    };
    accum(p.a, ca);
    accum(p.b, cb);
  }

  for (let i = 0; i < camCount; i++) {
    if (cnts[i] < MIN_OVERLAP_PAIRS || wSums[i] <= 1e-5) continue;
    const invW = 1.0 / wSums[i];
    const A = new Float64Array(9);
    for (let k = 0; k < 9; k++) A[k] = As[i][k] * invW;
    // Scale ridge regularization proportionally to average channel energy so
    // behavior is consistent in both dim and bright studios.
    const avgE = Math.max(0.015, (A[0] + A[4] + A[8]) / 3.0);
    const reg = avgE * 0.045;
    A[0] += reg;
    A[4] += reg;
    A[8] += reg;

    const s = scales[i];
    // Preserve global per-channel white-balance ratio inside the ridge prior so
    // chromaticity corrections from whole-subject stats are refined, never lost.
    const pr = priorGainRgb[i];
    const prL = pr ? Math.max(0.05, 0.2126 * pr[0] + 0.7152 * pr[1] + 0.0722 * pr[2]) : 1.0;
    const priorDiag = pr
      ? [s * (pr[0] / prL), s * (pr[1] / prL), s * (pr[2] / prL)]
      : [s, s, s];

    const rows = [null, null, null];
    let ok = true;
    for (let ch = 0; ch < 3; ch++) {
      const b = [
        Bs[i][ch][0] * invW + (ch === 0 ? reg * priorDiag[0] : 0),
        Bs[i][ch][1] * invW + (ch === 1 ? reg * priorDiag[1] : 0),
        Bs[i][ch][2] * invW + (ch === 2 ? reg * priorDiag[2] : 0),
      ];
      const sol = solve3x3(A, b);
      if (!sol) {
        ok = false;
        break;
      }
      rows[ch] = clampColorMatrixRow(sol, ch, priorDiag[ch]);
    }
    if (ok) {
      // Pack into column-major mat3 for GLSL `uColorMat * rgbLin`:
      // col 0 = [r0, g0, b0], col 1 = [r1, g1, b1], col 2 = [r2, g2, b2]
      const m = new Float32Array(9);
      m[0] = rows[0][0]; m[1] = rows[1][0]; m[2] = rows[2][0];
      m[3] = rows[0][1]; m[4] = rows[1][1]; m[5] = rows[2][1];
      m[6] = rows[0][2]; m[7] = rows[1][2]; m[8] = rows[2][2];
      out[i] = m;
    } else {
      out[i] = makeDiagMat3ColMajor(priorDiag);
    }
  }
  return out;
}

export class OverlapColorCalibrator {
  constructor() {
    this._lastSolveMs = 0;
    this._lastSig = '';
    this._smoothed = new Map(); // sensorId -> Float32Array(9)
    this._lastPairCount = 0;
  }

  getLastPairCount() {
    return this._lastPairCount;
  }

  clear() {
    this._lastSolveMs = 0;
    this._lastSig = '';
    this._smoothed.clear();
    this._lastPairCount = 0;
  }

  /**
   * Compute (or return cached) smoothed column-major 3x3 linear RGB matrices
   * for active GPU volume items. Throttled to ~2.8 Hz after instant initial seed.
   */
  update(items, enabled, nowMsVal = Date.now()) {
    const result = new Map();
    if (!items || items.length === 0) return result;

    if (!enabled || items.length < 2) {
      for (let i = 0; i < items.length; i++) {
        const it = items[i];
        result.set(it.sensorId, makeDiagMat3ColMajor(enabled ? it.colorGainRgb : [1, 1, 1]));
      }
      return result;
    }

    let sig = '';
    for (let i = 0; i < items.length; i++) {
      const it = items[i];
      sig += `${it.sensorId}:${it.frameSeq}:${it.rigVersion};`;
    }
    const allHaveCached = items.every((it) => this._smoothed.has(it.sensorId));
    const due = !allHaveCached || (sig !== this._lastSig && (nowMsVal - this._lastSolveMs) >= SOLVE_INTERVAL_MS);

    if (!due) {
      for (let i = 0; i < items.length; i++) {
        const it = items[i];
        result.set(it.sensorId, this._smoothed.get(it.sensorId) || makeDiagMat3ColMajor(it.colorGainRgb));
      }
      return result;
    }

    const nCams = items.length;
    const camCtxs = [];
    const priors = [];
    for (let i = 0; i < nCams; i++) {
      const it = items[i];
      const f = it.frame;
      const cal = it.calib;
      const tf = it.transforms;
      const w2g = tf && tf.g2w ? m4InvertRigid(tf.g2w) : null;
      const hasCtexBmp = Boolean(f && f.texture && f.texture.bitmap && it.g2c && cal && cal.color);
      const ctexImg = hasCtexBmp ? rasterizeBitmap(f.texture.bitmap) : null;
      const cropImg = (!ctexImg && f && f.colorBitmap) ? rasterizeBitmap(f.colorBitmap) : null;
      let sparseMap = null;
      if (!ctexImg && !cropImg && f && f.rgb && f.indices && f.count > 0) {
        sparseMap = new Map();
        for (let k = 0; k < f.count; k++) sparseMap.set(f.indices[k], k);
      }
      const cSlot = it.depthGpu && it.depthGpu._colorSlots ? it.depthGpu._colorSlots[it.depthGpu._curr] : null;
      const colorCrop = (cSlot && cSlot.crop) || (f && f.colorCrop) || [0, 0, (f && f.gridW) || 1, (f && f.gridH) || 1];
      const ctexNormCrop = (it.depthGpu && it.depthGpu._ctexNormCrop) || [0, 0, 1, 1];
      camCtxs.push({
        item: it,
        frame: f,
        calib: cal,
        g2w: tf ? tf.g2w : null,
        w2g,
        g2c: it.g2c || null,
        ctexImg,
        cropImg,
        sparseMap,
        colorCrop,
        ctexNormCrop,
      });
      priors.push(it.colorGainRgb || [it.colorGain || 1, it.colorGain || 1, it.colorGain || 1]);
    }

    const pairs = [];
    const GRID_N = 32;
    for (let a = 0; a < nCams; a++) {
      const caCtx = camCtxs[a];
      const fa = caCtx.frame;
      const calA = caCtx.calib;
      if (!fa || !fa.depthGrid || !calA || !calA.xyTable || !calA.xyTable.xy || !caCtx.g2w) continue;
      if (fa.colorIrGray) continue;

      const gwA = fa.gridW | 0;
      const ghA = fa.gridH | 0;
      const dgA = fa.depthGrid;
      const ar = fa.activeRect || [0, 0, gwA, ghA];
      const rx0 = Math.max(2, ar[0] | 0);
      const ry0 = Math.max(2, ar[1] | 0);
      const rw = Math.min(gwA - 2 - rx0, ar[2] | 0);
      const rh = Math.min(ghA - 2 - ry0, ar[3] | 0);
      if (rw <= 2 || rh <= 2) continue;

      const xy = calA.xyTable.xy;
      const xyW = calA.xyTable.width | 0;
      const xyH = calA.xyTable.height | 0;
      const suA = Math.max(1, fa.stepU || 1);
      const svA = Math.max(1, fa.stepV || 1);
      const g2wA = caCtx.g2w;

      for (let gy = 0; gy < GRID_N; gy++) {
        const v = ry0 + Math.min(rh - 1, Math.floor(((gy + 0.5) * rh) / GRID_N));
        const iy = Math.min(xyH - 1, Math.max(0, (v * svA + 0.5) | 0));
        const rowOff = v * gwA;
        const xyRow = iy * xyW;
        for (let gx = 0; gx < GRID_N; gx++) {
          const u = rx0 + Math.min(rw - 1, Math.floor(((gx + 0.5) * rw) / GRID_N));
          const zMm = dgA[rowOff + u];
          if (zMm < 250 || zMm > 4800) continue;
          if (!isInteriorDepth(dgA, gwA, ghA, u, v, zMm)) continue;

          const ix = Math.min(xyW - 1, Math.max(0, (u * suA + 0.5) | 0));
          const o4 = (xyRow + ix) * 4;
          if (xy[o4 + 2] < 0.5) continue;

          const zA = zMm * 0.001;
          const pxA = xy[o4] * zA;
          const pyA = xy[o4 + 1] * zA;
          const colA = sampleSensorLinearRgb(caCtx, u, v, [pxA, pyA, zA]);
          if (!colA) continue;

          const wx = g2wA[0] * pxA + g2wA[4] * pyA + g2wA[8] * zA + g2wA[12];
          const wy = g2wA[1] * pxA + g2wA[5] * pyA + g2wA[9] * zA + g2wA[13];
          const wz = g2wA[2] * pxA + g2wA[6] * pyA + g2wA[10] * zA + g2wA[14];

          for (let b = a + 1; b < nCams; b++) {
            const cbCtx = camCtxs[b];
            const fb = cbCtx.frame;
            const calB = cbCtx.calib;
            if (!fb || !fb.depthGrid || !calB || !calB.depth || !cbCtx.w2g || fb.colorIrGray) continue;

            const w2gB = cbCtx.w2g;
            const pxB = w2gB[0] * wx + w2gB[4] * wy + w2gB[8] * wz + w2gB[12];
            const pyB = w2gB[1] * wx + w2gB[5] * wy + w2gB[9] * wz + w2gB[13];
            const pzB = w2gB[2] * wx + w2gB[6] * wy + w2gB[10] * wz + w2gB[14];
            if (pzB <= 0.25) continue;

            const uvB = projectToDepthGrid(pxB, pyB, pzB, calB.depth, fb.stepU || 1, fb.stepV || 1);
            if (!uvB) continue;
            const gwB = fb.gridW | 0;
            const ghB = fb.gridH | 0;
            const uB = Math.round(uvB[0]);
            const vB = Math.round(uvB[1]);
            if (uB <= 1 || uB >= gwB - 2 || vB <= 1 || vB >= ghB - 2) continue;

            const zMmB = fb.depthGrid[vB * gwB + uB];
            if (zMmB < 250 || zMmB > 4800) continue;
            const dz = Math.abs(zMmB * 0.001 - pzB);
            if (dz > 0.050) continue;
            if (!isInteriorDepth(fb.depthGrid, gwB, ghB, uB, vB, zMmB)) continue;

            const colB = sampleSensorLinearRgb(cbCtx, uB, vB, [pxB, pyB, pzB]);
            if (!colB) continue;

            const w = Math.exp(-dz * 35.0);
            pairs.push({ a, b, ca: colA, cb: colB, w });
          }
        }
      }
    }

    this._lastPairCount = pairs.length;
    const solved = solveOverlapColorMatrices(nCams, pairs, priors);
    this._lastSolveMs = nowMsVal;
    this._lastSig = sig;

    for (let i = 0; i < nCams; i++) {
      const sid = items[i].sensorId;
      const target = solved[i];
      const prev = this._smoothed.get(sid);
      if (!prev) {
        this._smoothed.set(sid, target);
        result.set(sid, target);
      } else {
        const next = new Float32Array(9);
        for (let k = 0; k < 9; k++) {
          next[k] = prev[k] * 0.65 + target[k] * 0.35;
        }
        this._smoothed.set(sid, next);
        result.set(sid, next);
      }
    }
    return result;
  }
}
