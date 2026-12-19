// Zero-dependency Azure Kinect DK (k4a) and OpenCV Brown-Conrady calibration,
// projection/unprojection, K4AS v1 decoder, 2x2 binning, SensorCalib/NormalizedFrame
// adapters, 2D sensor feed rendering (K4AS/CPV3/CPV1/CPV2), and PLY export.
//
// Matches tools/k4a_raycast.cpp and Microsoft Azure Kinect Sensor SDK
// (intrinsic_transformation.c, mode_specific_calibration.c; MIT license).
// Optical frame is OpenCV: +X right, +Y down, +Z forward.
// DEPTH16 stores planar Z-depth in millimeters.
//
// NOTE on K4aDataset / k4aFrameToNormalized `normals`:
// `normals` are unit vectors in the DEPTH-OPTICAL (camera) frame
// (+X right, +Y down, +Z forward), oriented toward the camera with nz <= 0
// (NOT world space and NOT view space). Rotate by the 3x3 rotation of
// composeDepthToWorld(rig, captureMat) to obtain scene-world normals.

import {
  composeGridToWorld,
  depthToWorldToViewRig,
  flattenR9,
  normalizeRotationCw,
  parseRotationMode,
} from '../engine/math3d.js';

const IS_LITTLE_ENDIAN = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;

export const MODE_UNBINNED = 'NFOV_UNBINNED';
export const MODE_BINNED = 'NFOV_2X2BINNED';

const FEED_W = 320;
const FEED_H = 288;
const DEPTH_RAMP_MIN_MM = 1000;
const DEPTH_RAMP_MAX_MM = 3600;
const IR_DISPLAY_REF = 11500;
const FLOOR_MIN_Z_M = 0.50;
const FLOOR_MAX_Z_M = 3.86;
const FLOOR_MAX_RADIUS_M = 1.95;
const FLOOR_MIN_NDV = 0.14;
const FLOOR_IR_NORM_REF = 2000;
const DEPTH_GRID_LRU_MAX = 12;
const NORMAL_JUMP_MM = 50;
const BIN_OUTLIER_MM = 60;

let _nextDatasetId = 1;

// Per-canvas cached scratch buffers for renderNormalizedFrameFeed.
const _feedScratchByCanvas = new WeakMap();

// Precomputed 256-entry perceptual Turbo colormap LUT (Mikhailov 2019, 5th-deg
// polynomial approximation), indexed by normalized [0..1] where 0 = near (warm)
// and 1 = far (cool) when mapped via depthMmToTurboIndex.
const TURBO_LUT = (() => {
  const lut = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    // Map near (t=0) -> warm orange-red (0.90), far (t=1) -> deep cool blue (0.10)
    // so distant 3.6 m floor sits cleanly against dark slate without muddy extremes.
    const x = 0.90 - 0.80 * t;
    const x2 = x * x;
    const x3 = x2 * x;
    const x4 = x2 * x2;
    const x5 = x4 * x;
    const r =
      0.13572138 +
      4.61539260 * x -
      42.66032258 * x2 +
      132.13108234 * x3 -
      152.94239396 * x4 +
      59.28637943 * x5;
    const g =
      0.09140261 +
      2.19418839 * x +
      4.84296658 * x2 -
      14.18503333 * x3 +
      4.27729857 * x4 +
      2.82956604 * x5;
    const b =
      0.10667330 +
      12.64194608 * x -
      60.58204836 * x2 +
      110.36276771 * x3 -
      89.90310912 * x4 +
      27.34824973 * x5;
    lut[i * 3 + 0] = clampByte(Math.round(r * 255));
    lut[i * 3 + 1] = clampByte(Math.round(g * 255));
    lut[i * 3 + 2] = clampByte(Math.round(b * 255));
  }
  return lut;
})();

function clampByte(v) {
  return v < 0 ? 0 : v > 255 ? 255 : v;
}

function normZero(v) {
  return v === 0 ? 0 : v;
}

function isFiniteF32(v) {
  return Number.isFinite(v) && Number.isFinite(Math.fround(v));
}

function depthMmToTurboIndex(zMm, minMm = DEPTH_RAMP_MIN_MM, maxMm = DEPTH_RAMP_MAX_MM) {
  const span = maxMm - minMm;
  const t = span > 0 ? (zMm - minMm) / span : 0;
  if (t <= 0) return 0;
  if (t >= 1) return 255;
  return (t * 255 + 0.5) | 0;
}

function ir16ToByte(ir) {
  if (ir <= 0) return 0;
  const s = Math.sqrt(ir / IR_DISPLAY_REF) * 255;
  return s >= 255 ? 255 : (s + 0.5) | 0;
}

function normalizeDist8(dist) {
  const out = [0, 0, 0, 0, 0, 0, 0, 0];
  if (!dist) return out;
  const n = Math.min(8, dist.length || 0);
  for (let i = 0; i < n; i++) {
    const v = Number(dist[i]);
    out[i] = Number.isFinite(v) ? normZero(v) : 0;
  }
  return out;
}

function normalizeRt(rt) {
  if (!rt || !rt.R || !rt.t) return null;
  const r9 = flattenR9(rt.R);
  if (r9.length < 9 || rt.t.length < 3) return null;
  const R = new Array(9);
  for (let i = 0; i < 9; i++) {
    const v = Number(r9[i]);
    if (!Number.isFinite(v)) return null;
    R[i] = normZero(v);
  }
  const t = [Number(rt.t[0]), Number(rt.t[1]), Number(rt.t[2])];
  if (!Number.isFinite(t[0]) || !Number.isFinite(t[1]) || !Number.isFinite(t[2])) {
    return null;
  }
  t[0] = normZero(t[0]);
  t[1] = normZero(t[1]);
  t[2] = normZero(t[2]);
  return { R, t };
}

function computeDepthCalibKey(depth) {
  const d = depth.dist;
  const mr =
    depth.metricRadius !== undefined &&
    depth.metricRadius !== null &&
    Number.isFinite(depth.metricRadius)
      ? normZero(depth.metricRadius)
      : '';
  return (
    `${depth.w}x${depth.h}|` +
    `${normZero(depth.fx)},${normZero(depth.fy)},${normZero(depth.cx)},${normZero(depth.cy)}|` +
    `${d[0]},${d[1]},${d[2]},${d[3]},${d[4]},${d[5]},${d[6]},${d[7]}|` +
    `${normZero(depth.codx || 0)},${normZero(depth.cody || 0)}|` +
    `${mr}|${depth.applyNfovMask === true ? 1 : 0}`
  );
}

function extractParams(modeCal) {
  const raw = modeCal.parameters || modeCal;
  let p = raw;
  if (raw.k1 === undefined && raw.dist) {
    // OpenCV 8-param order: [k1, k2, p1, p2, k3, k4, k5, k6].
    const d = normalizeDist8(raw.dist);
    p = {
      cx: raw.cx,
      cy: raw.cy,
      fx: raw.fx,
      fy: raw.fy,
      k1: d[0],
      k2: d[1],
      p1: d[2],
      p2: d[3],
      k3: d[4],
      k4: d[5],
      k5: d[6],
      k6: d[7],
      codx: raw.codx || 0,
      cody: raw.cody || 0,
    };
  }
  const mr =
    modeCal.metric_radius !== undefined
      ? modeCal.metric_radius
      : modeCal.metricRadius !== undefined
        ? modeCal.metricRadius
        : raw.metric_radius !== undefined
          ? raw.metric_radius
          : raw.metricRadius;
  const metricRadius = mr !== undefined && mr !== null ? mr : Infinity;
  return { p, metricRadius };
}

/**
 * Exact 14-parameter Brown-Conrady projection from normalized camera ray
 * (x, y, 1) to pixel coordinates (u, v), matching k4a_raycast.cpp.
 * Note: k4a_calibration_intrinsic_parameters_t stores p2 at index 12, p1 at 13.
 * Also accepts an OpenCV-style object with `dist: [k1,k2,p1,p2,k3,k4,k5,k6]`.
 */
export function k4aProject(modeCal, x, y) {
  const { p, metricRadius } = extractParams(modeCal);
  const codx = p.codx || 0;
  const cody = p.cody || 0;
  const xp = x - codx;
  const yp = y - cody;
  const xp2 = xp * xp;
  const yp2 = yp * yp;
  const xyp = xp * yp;
  const rs = xp2 + yp2;
  const mrSq = Number.isFinite(metricRadius) ? metricRadius * metricRadius : Infinity;
  if (!Number.isFinite(rs) || rs > mrSq) {
    return { u: 0, v: 0, valid: false };
  }
  const rss = rs * rs;
  const rsc = rss * rs;
  const a = 1.0 + p.k1 * rs + p.k2 * rss + p.k3 * rsc;
  const b = 1.0 + p.k4 * rs + p.k5 * rss + p.k6 * rsc;
  const bi = b !== 0.0 ? 1.0 / b : 1.0;
  const d = a * bi;
  const rs2xp2 = rs + 2.0 * xp2;
  const rs2yp2 = rs + 2.0 * yp2;
  const xpD = xp * d + rs2xp2 * p.p2 + 2.0 * xyp * p.p1;
  const ypD = yp * d + rs2yp2 * p.p1 + 2.0 * xyp * p.p2;
  const u = (xpD + codx) * p.fx + p.cx;
  const v = (ypD + cody) * p.fy + p.cy;
  return { u, v, valid: Number.isFinite(u) && Number.isFinite(v) };
}

// Allocation-free scratch tuples [x, y, errSq] for unprojection.
const _unprojOut = new Float64Array(3);
const _fallbackOut = new Float64Array(3);

function reprojErrSq(
  cx, cy, fx, fy,
  k1, k2, k3, k4, k5, k6,
  codx, cody, p2, p1,
  x, y, u, v
) {
  const xp = x - codx;
  const yp = y - cody;
  const xp2 = xp * xp;
  const yp2 = yp * yp;
  const rs = xp2 + yp2;
  if (!Number.isFinite(rs)) return Infinity;
  const rss = rs * rs;
  const rsc = rss * rs;
  const a = 1.0 + k1 * rs + k2 * rss + k3 * rsc;
  const b = 1.0 + k4 * rs + k5 * rss + k6 * rsc;
  const bi = b !== 0.0 ? 1.0 / b : 1.0;
  const d = a * bi;
  const xyp = xp * yp;
  const xpD = xp * d + (rs + 2.0 * xp2) * p2 + 2.0 * xyp * p1;
  const ypD = yp * d + (rs + 2.0 * yp2) * p1 + 2.0 * xyp * p2;
  const ex = u - ((xpD + codx) * fx + cx);
  const ey = v - ((ypD + cody) * fy + cy);
  const err = ex * ex + ey * ey;
  return Number.isFinite(err) ? err : Infinity;
}

function unprojectInto(
  cx, cy, fx, fy,
  k1, k2, k3, k4, k5, k6,
  codx, cody, p2, p1, mrSq,
  u, v, out
) {
  const xpD0 = (u - cx) / fx - codx;
  const ypD0 = (v - cy) / fy - cody;
  const rs0 = xpD0 * xpD0 + ypD0 * ypD0;
  if (!Number.isFinite(rs0)) {
    out[0] = 0.0;
    out[1] = 0.0;
    out[2] = Infinity;
    return false;
  }
  const rss0 = rs0 * rs0;
  const rsc0 = rss0 * rs0;
  const a0 = 1.0 + k1 * rs0 + k2 * rss0 + k3 * rsc0;
  const b0 = 1.0 + k4 * rs0 + k5 * rss0 + k6 * rsc0;
  const di = (a0 !== 0.0 ? 1.0 / a0 : 1.0) * b0;
  let x = xpD0 * di;
  let y = ypD0 * di;
  const twoXy = 2.0 * x * y;
  const xx = x * x;
  const yy = y * y;
  x -= (yy + 3.0 * xx) * p2 + twoXy * p1;
  y -= (xx + 3.0 * yy) * p1 + twoXy * p2;
  x += codx;
  y += cody;

  let bestX = 0.0;
  let bestY = 0.0;
  let bestErr = Number.MAX_VALUE;

  for (let pass = 0; pass < 20; pass++) {
    const xp = x - codx;
    const yp = y - cody;
    const xp2 = xp * xp;
    const yp2 = yp * yp;
    const xyp = xp * yp;
    const rs = xp2 + yp2;
    if (!Number.isFinite(rs) || rs > mrSq) {
      out[0] = 0.0;
      out[1] = 0.0;
      out[2] = Infinity;
      return false;
    }
    const rss = rs * rs;
    const rsc = rss * rs;
    const a = 1.0 + k1 * rs + k2 * rss + k3 * rsc;
    const b = 1.0 + k4 * rs + k5 * rss + k6 * rsc;
    const bi = b !== 0.0 ? 1.0 / b : 1.0;
    const d = a * bi;
    const xpD = xp * d + (rs + 2.0 * xp2) * p2 + 2.0 * xyp * p1;
    const ypD = yp * d + (rs + 2.0 * yp2) * p1 + 2.0 * xyp * p2;
    const pu = (xpD + codx) * fx + cx;
    const pv = (ypD + cody) * fy + cy;

    const ex = u - pu;
    const ey = v - pv;
    const err = ex * ex + ey * ey;
    if (!Number.isFinite(err) || err >= bestErr) {
      x = bestX;
      y = bestY;
      break;
    }
    bestErr = err;
    bestX = x;
    bestY = y;
    if (pass + 1 === 20 || bestErr < 1e-22) break;

    const dudrs = k1 + 2.0 * k2 * rs + 3.0 * k3 * rss;
    const dvdrs = k4 + 2.0 * k5 * rs + 3.0 * k6 * rss;
    const dddrs2 = 2.0 * (dudrs * b - a * dvdrs) * bi * bi;
    const xpD2 = xp * dddrs2;
    const ypxpD2 = yp * xpD2;
    const j0 = fx * (d + xp * xpD2 + 6.0 * xp * p2 + 2.0 * yp * p1);
    const j1 = fx * (ypxpD2 + 2.0 * yp * p2 + 2.0 * xp * p1);
    const j2 = fy * (ypxpD2 + 2.0 * xp * p1 + 2.0 * yp * p2);
    const j3 = fy * (d + yp * yp * dddrs2 + 6.0 * yp * p1 + 2.0 * xp * p2);

    const det = j0 * j3 - j1 * j2;
    if (Math.abs(det) < 1e-18 || !Number.isFinite(det)) {
      out[0] = 0.0;
      out[1] = 0.0;
      out[2] = bestErr;
      return false;
    }
    const inv = 1.0 / det;
    x += inv * (j3 * ex - j1 * ey);
    y += inv * (-j2 * ex + j0 * ey);
  }

  out[2] = bestErr;
  if (!Number.isFinite(bestErr) || bestErr > 1e-6) {
    out[0] = 0.0;
    out[1] = 0.0;
    return false;
  }
  out[0] = x;
  out[1] = y;
  return true;
}

/**
 * Fixed-point Brown-Conrady inverse fallback (matching OpenCV / relay
 * compute_ray_table), followed by backtracking-damped Newton polish when
 * the fixed-point iterate is finite but not yet tight (for example, strongly
 * distorted WFOV corners where an undamped initial Newton step overshoots).
 */
function unprojectFixedPointInto(
  cx, cy, fx, fy,
  k1, k2, k3, k4, k5, k6,
  codx, cody, p2, p1,
  u, v, out
) {
  const xd = (u - cx) / fx - codx;
  const yd = (v - cy) / fy - cody;
  if (!isFiniteF32(xd) || !isFiniteF32(yd)) {
    out[0] = 0.0;
    out[1] = 0.0;
    out[2] = Infinity;
    return false;
  }

  let x = xd;
  let y = yd;
  let fpFinite = true;
  for (let i = 0; i < 32; i++) {
    const r2 = x * x + y * y;
    if (!Number.isFinite(r2)) {
      fpFinite = false;
      break;
    }
    const num = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3));
    const den = 1.0 + r2 * (k4 + r2 * (k5 + r2 * k6));
    if (den === 0.0 || num === 0.0 || !Number.isFinite(num) || !Number.isFinite(den)) {
      fpFinite = false;
      break;
    }
    const radial = num / den;
    if (!Number.isFinite(radial) || radial === 0.0) {
      fpFinite = false;
      break;
    }
    const dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
    const dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
    const nx = (xd - dx) / radial;
    const ny = (yd - dy) / radial;
    if (!isFiniteF32(nx) || !isFiniteF32(ny)) {
      fpFinite = false;
      break;
    }
    const stepSq = (nx - x) * (nx - x) + (ny - y) * (ny - y);
    x = nx;
    y = ny;
    if (stepSq < 1e-24) break;
  }

  let bestX = fpFinite ? x + codx : xd + codx;
  let bestY = fpFinite ? y + cody : yd + cody;
  let bestErr = reprojErrSq(
    cx, cy, fx, fy, k1, k2, k3, k4, k5, k6, codx, cody, p2, p1,
    bestX, bestY, u, v
  );

  // If fixed-point drifted worse than the undistorted seed, seed polish at (xd, yd).
  const seedX = xd + codx;
  const seedY = yd + cody;
  const seedErr = reprojErrSq(
    cx, cy, fx, fy, k1, k2, k3, k4, k5, k6, codx, cody, p2, p1,
    seedX, seedY, u, v
  );
  if (seedErr < bestErr) {
    bestX = seedX;
    bestY = seedY;
    bestErr = seedErr;
  }

  // Backtracking-damped Newton refinement if still above 1e-6 px.
  if (bestErr > 1e-12 && Number.isFinite(bestErr)) {
    for (let pass = 0; pass < 24 && bestErr > 1e-20; pass++) {
      const xp = bestX - codx;
      const yp = bestY - cody;
      const xp2 = xp * xp;
      const yp2 = yp * yp;
      const xyp = xp * yp;
      const rs = xp2 + yp2;
      const rss = rs * rs;
      const rsc = rss * rs;
      const a = 1.0 + k1 * rs + k2 * rss + k3 * rsc;
      const b = 1.0 + k4 * rs + k5 * rss + k6 * rsc;
      const bi = b !== 0.0 ? 1.0 / b : 1.0;
      const d = a * bi;
      const xpD = xp * d + (rs + 2.0 * xp2) * p2 + 2.0 * xyp * p1;
      const ypD = yp * d + (rs + 2.0 * yp2) * p1 + 2.0 * xyp * p2;
      const ex = u - ((xpD + codx) * fx + cx);
      const ey = v - ((ypD + cody) * fy + cy);

      const dudrs = k1 + 2.0 * k2 * rs + 3.0 * k3 * rss;
      const dvdrs = k4 + 2.0 * k5 * rs + 3.0 * k6 * rss;
      const dddrs2 = 2.0 * (dudrs * b - a * dvdrs) * bi * bi;
      const xpD2 = xp * dddrs2;
      const ypxpD2 = yp * xpD2;
      const j0 = fx * (d + xp * xpD2 + 6.0 * xp * p2 + 2.0 * yp * p1);
      const j1 = fx * (ypxpD2 + 2.0 * yp * p2 + 2.0 * xp * p1);
      const j2 = fy * (ypxpD2 + 2.0 * xp * p1 + 2.0 * yp * p2);
      const j3 = fy * (d + yp * yp * dddrs2 + 6.0 * yp * p1 + 2.0 * xp * p2);
      const det = j0 * j3 - j1 * j2;
      if (Math.abs(det) < 1e-18 || !Number.isFinite(det)) break;

      const inv = 1.0 / det;
      const sx = inv * (j3 * ex - j1 * ey);
      const sy = inv * (-j2 * ex + j0 * ey);
      if (!Number.isFinite(sx) || !Number.isFinite(sy)) break;

      let accepted = false;
      let alpha = 1.0;
      for (let bt = 0; bt < 10; bt++) {
        const tx = bestX + alpha * sx;
        const ty = bestY + alpha * sy;
        if (isFiniteF32(tx) && isFiniteF32(ty)) {
          const err = reprojErrSq(
            cx, cy, fx, fy, k1, k2, k3, k4, k5, k6, codx, cody, p2, p1,
            tx, ty, u, v
          );
          if (err < bestErr) {
            bestX = tx;
            bestY = ty;
            bestErr = err;
            accepted = true;
            break;
          }
        }
        alpha *= 0.5;
      }
      if (!accepted) break;
    }
  }

  // If fixed-point itself diverged and damped Newton did not converge, mark invalid.
  if (!fpFinite && !(bestErr <= 1e-4)) {
    out[0] = 0.0;
    out[1] = 0.0;
    out[2] = Infinity;
    return false;
  }
  if (!isFiniteF32(bestX) || !isFiniteF32(bestY) || !Number.isFinite(bestErr)) {
    out[0] = 0.0;
    out[1] = 0.0;
    out[2] = Infinity;
    return false;
  }

  out[0] = bestX;
  out[1] = bestY;
  out[2] = bestErr;
  return true;
}

/**
 * Exact 20-pass Gauss-Newton Brown-Conrady unprojection from pixel (u, v) to
 * normalized camera ray (x, y, 1), matching k4a_raycast.cpp.
 */
export function k4aUnproject(modeCal, u, v) {
  const { p, metricRadius } = extractParams(modeCal);
  const mrSq = Number.isFinite(metricRadius) ? metricRadius * metricRadius : Infinity;
  const ok = unprojectInto(
    p.cx, p.cy, p.fx, p.fy,
    p.k1, p.k2, p.k3, p.k4, p.k5, p.k6,
    p.codx || 0, p.cody || 0, p.p2, p.p1,
    mrSq,
    u, v, _unprojOut
  );
  return {
    x: ok ? _unprojOut[0] : 0,
    y: ok ? _unprojOut[1] : 0,
    valid: ok,
    errSq: _unprojOut[2],
  };
}

/**
 * Azure Kinect DK NFOV active-IR diffuser mask, matching k4a_raycast.cpp.
 */
export function nfovIlluminatorValid(x, y, u, v, W, H) {
  const r2 = x * x + y * y;
  if (r2 > 1.25) return false;
  const nx = (u - (W - 1) * 0.5) / (W * 0.5);
  const ny = (v - (H - 1) * 0.5) / (H * 0.5);
  const oct = Math.abs(nx) * 0.72 + Math.abs(ny) * 0.72;
  if (oct > 1.23) return false;
  const rad = nx * nx * 0.86 + ny * ny * 0.86;
  if (rad > 1.38) return false;
  return true;
}

/**
 * Build an SDK-style per-pixel xy_table LUT for a k4a NFOV depth mode calibration.
 * `xy` is RGBA-packed Float32Array(W * H * 4) storing [x, y, valid(0|1), 0]
 * for direct upload as a WebGL2 RGBA32F NEAREST texture.
 */
export function buildXyTable(modeCal) {
  const width = modeCal.resolution_width ?? modeCal.width ?? modeCal.w;
  const height = modeCal.resolution_height ?? modeCal.height ?? modeCal.h;
  const { p, metricRadius } = extractParams(modeCal);
  const { cx, cy, fx, fy, k1, k2, k3, k4, k5, k6, p2, p1 } = p;
  const codx = p.codx || 0;
  const cody = p.cody || 0;
  const mrSq = Number.isFinite(metricRadius) ? metricRadius * metricRadius : Infinity;

  const n = width * height;
  const xy = new Float32Array(n * 4);
  const valid = new Uint8Array(n);
  let validCount = 0;
  let maxErrSq = 0.0;
  const out = _unprojOut;

  for (let v = 0; v < height; v++) {
    const rowOff = v * width;
    for (let u = 0; u < width; u++) {
      if (
        unprojectInto(
          cx, cy, fx, fy,
          k1, k2, k3, k4, k5, k6,
          codx, cody, p2, p1, mrSq,
          u, v, out
        ) &&
        nfovIlluminatorValid(out[0], out[1], u, v, width, height)
      ) {
        const pi = rowOff + u;
        const o4 = pi * 4;
        xy[o4] = out[0];
        xy[o4 + 1] = out[1];
        xy[o4 + 2] = 1.0;
        xy[o4 + 3] = 0.0;
        valid[pi] = 1;
        validCount++;
        if (out[2] > maxErrSq) maxErrSq = out[2];
      }
    }
  }

  return {
    width,
    height,
    xy,
    valid,
    validCount,
    maxReprojErrPx: Math.sqrt(maxErrSq),
  };
}

/**
 * Build an RGBA32F-packed xy_table LUT from a normalized `SensorCalib.depth`
 * (OpenCV 8-param `dist: [k1, k2, p1, p2, k3, k4, k5, k6]`) for any grid
 * resolution (NFOV, WFOV, or 16:9 / 4:3 color grids).
 *
 * Uses the Newton/Jacobian Brown-Conrady inverse from `k4aUnproject` and falls
 * back to fixed-point iteration (+ damped Newton polish) when the undamped
 * Jacobian step fails to converge. `nfovIlluminatorValid` is applied ONLY when
 * `depth.applyNfovMask === true`. Returns `null` when `w <= 0` or `h <= 0`.
 */
export function buildXyTableFromDepth(depth) {
  if (!depth || typeof depth !== 'object') return null;
  const rawW = Number(depth.w ?? depth.width ?? depth.resolution_width ?? 0);
  const rawH = Number(depth.h ?? depth.height ?? depth.resolution_height ?? 0);
  const width = Number.isFinite(rawW) ? Math.trunc(rawW) : 0;
  const height = Number.isFinite(rawH) ? Math.trunc(rawH) : 0;
  if (width <= 0 || height <= 0) return null;

  const fx = Number(depth.fx);
  const fy = Number(depth.fy);
  const cx = Number(depth.cx);
  const cy = Number(depth.cy);
  const d = normalizeDist8(depth.dist);
  // OpenCV order: [k1, k2, p1, p2, k3, k4, k5, k6] (p1 = d[2], p2 = d[3]).
  const k1 = d[0];
  const k2 = d[1];
  const p1 = d[2];
  const p2 = d[3];
  const k3 = d[4];
  const k4 = d[5];
  const k5 = d[6];
  const k6 = d[7];
  const codx = Number.isFinite(Number(depth.codx)) ? Number(depth.codx) : 0;
  const cody = Number.isFinite(Number(depth.cody)) ? Number(depth.cody) : 0;
  const applyNfovMask = depth.applyNfovMask === true;
  const rawMr = depth.metricRadius ?? depth.metric_radius;
  const hasMr = rawMr !== undefined && rawMr !== null && Number.isFinite(Number(rawMr)) && Number(rawMr) > 0;
  const mrSq = hasMr ? Number(rawMr) * Number(rawMr) : Infinity;

  const n = width * height;
  const xy = new Float32Array(n * 4);
  const valid = new Uint8Array(n);
  let validCount = 0;
  let maxErrSq = 0.0;

  const hasBadDist = Boolean(
    depth.dist &&
    Array.from(depth.dist).slice(0, 8).some(
      (v) => v !== undefined && v !== null && !Number.isFinite(Number(v))
    )
  );
  if (
    hasBadDist ||
    !Number.isFinite(fx) || !Number.isFinite(fy) ||
    !Number.isFinite(cx) || !Number.isFinite(cy) ||
    fx === 0 || fy === 0
  ) {
    return { width, height, xy, valid, validCount: 0, maxReprojErrPx: 0 };
  }

  // Fast path for zero-distortion pinhole intrinsics.
  const isPinhole =
    k1 === 0 && k2 === 0 && k3 === 0 &&
    k4 === 0 && k5 === 0 && k6 === 0 &&
    p1 === 0 && p2 === 0;
  if (isPinhole) {
    const invFx = 1.0 / fx;
    const invFy = 1.0 / fy;
    for (let v = 0; v < height; v++) {
      const ry = (v - cy) * invFy;
      const rowOff = v * width;
      for (let u = 0; u < width; u++) {
        const rx = (u - cx) * invFx;
        if (!isFiniteF32(rx) || !isFiniteF32(ry)) continue;
        if (applyNfovMask) {
          const xp = rx - codx;
          const yp = ry - cody;
          if (xp * xp + yp * yp > mrSq) continue;
          if (!nfovIlluminatorValid(rx, ry, u, v, width, height)) continue;
        }
        const pi = rowOff + u;
        const o4 = pi * 4;
        xy[o4] = rx;
        xy[o4 + 1] = ry;
        xy[o4 + 2] = 1.0;
        xy[o4 + 3] = 0.0;
        valid[pi] = 1;
        validCount++;
      }
    }
    return { width, height, xy, valid, validCount, maxReprojErrPx: 0 };
  }

  const out = _unprojOut;
  const fb = _fallbackOut;
  const newtonMrSq = applyNfovMask ? mrSq : Infinity;

  for (let v = 0; v < height; v++) {
    const rowOff = v * width;
    for (let u = 0; u < width; u++) {
      let ok = unprojectInto(
        cx, cy, fx, fy,
        k1, k2, k3, k4, k5, k6,
        codx, cody, p2, p1, newtonMrSq,
        u, v, out
      );
      let rx = out[0];
      let ry = out[1];
      let errSq = out[2];

      if (!ok || errSq > 1e-10 || !isFiniteF32(rx) || !isFiniteF32(ry)) {
        const fbOk = unprojectFixedPointInto(
          cx, cy, fx, fy,
          k1, k2, k3, k4, k5, k6,
          codx, cody, p2, p1,
          u, v, fb
        );
        if (fbOk && (!ok || fb[2] < errSq)) {
          if (applyNfovMask) {
            const xp = fb[0] - codx;
            const yp = fb[1] - cody;
            if (xp * xp + yp * yp <= mrSq && fb[2] <= 1e-6) {
              ok = true;
              rx = fb[0];
              ry = fb[1];
              errSq = fb[2];
            }
          } else {
            ok = true;
            rx = fb[0];
            ry = fb[1];
            errSq = fb[2];
          }
        }
      }

      if (!ok || !isFiniteF32(rx) || !isFiniteF32(ry)) continue;
      if (applyNfovMask && !nfovIlluminatorValid(rx, ry, u, v, width, height)) {
        continue;
      }

      const pi = rowOff + u;
      const o4 = pi * 4;
      xy[o4] = rx;
      xy[o4 + 1] = ry;
      xy[o4 + 2] = 1.0;
      xy[o4 + 3] = 0.0;
      valid[pi] = 1;
      validCount++;
      if (Number.isFinite(errSq) && errSq > maxErrSq) maxErrSq = errSq;
    }
  }

  return {
    width,
    height,
    xy,
    valid,
    validCount,
    maxReprojErrPx: Math.sqrt(maxErrSq),
  };
}

/**
 * Lazily compute and attach `calib.xyTable` from `calib.depth`.
 * Returns the `xyTable`, or `null` if calibration or dimensions are unavailable.
 */
export function ensureCalibXyTable(calib) {
  if (!calib || !calib.depth) return null;
  const w = Math.trunc(Number(calib.depth.w ?? 0));
  const h = Math.trunc(Number(calib.depth.h ?? 0));
  if (!(w > 0 && h > 0)) return null;
  if (
    calib.xyTable &&
    calib.xyTable.width === w &&
    calib.xyTable.height === h &&
    calib.xyTable.xy instanceof Float32Array &&
    calib.xyTable.xy.length === w * h * 4
  ) {
    return calib.xyTable;
  }
  const table = buildXyTableFromDepth(calib.depth);
  if (table) {
    calib.xyTable = table;
  }
  return table;
}

/**
 * Normalize a relay `sensor_calib` JSON message (or sidecar calibration dict)
 * into the shared `SensorCalib` contract. Reuses `existingCalib.xyTable` when
 * the deterministic depth-intrinsics `key` is unchanged.
 */
export function normalizeSensorCalib(msg, existingCalib = null) {
  if (!msg || typeof msg !== 'object' || !msg.depth || typeof msg.depth !== 'object') {
    return null;
  }
  const rawSid = msg.sensorId ?? msg.sensor ?? 0;
  const sensorId = Number(rawSid);
  if (!Number.isFinite(sensorId)) return null;

  const d = msg.depth;
  const rawW = Number(d.w ?? d.width ?? d.resolution_width ?? 0);
  const rawH = Number(d.h ?? d.height ?? d.resolution_height ?? 0);
  const depth = {
    w: Number.isFinite(rawW) && rawW > 0 ? Math.trunc(rawW) : 0,
    h: Number.isFinite(rawH) && rawH > 0 ? Math.trunc(rawH) : 0,
    fx: normZero(Number(d.fx ?? 0)),
    fy: normZero(Number(d.fy ?? 0)),
    cx: normZero(Number(d.cx ?? 0)),
    cy: normZero(Number(d.cy ?? 0)),
    dist: normalizeDist8(d.dist),
    codx: Number.isFinite(Number(d.codx)) ? normZero(Number(d.codx)) : 0,
    cody: Number.isFinite(Number(d.cody)) ? normZero(Number(d.cody)) : 0,
    applyNfovMask: d.applyNfovMask === true,
  };
  const rawMr = d.metricRadius ?? d.metric_radius;
  if (rawMr !== undefined && rawMr !== null && Number.isFinite(Number(rawMr)) && Number(rawMr) > 0) {
    depth.metricRadius = Number(rawMr);
  }

  const key = computeDepthCalibKey(depth);
  const extrinsic = normalizeRt(msg.extrinsic);
  const rig = normalizeRt(msg.rig);

  let color = null;
  if (msg.color && typeof msg.color === 'object') {
    const c = msg.color;
    const cw = Number(c.w ?? c.width ?? 0);
    const ch = Number(c.h ?? c.height ?? 0);
    const rt = normalizeRt(
      c.R && c.t ? { R: c.R, t: c.t } : { R: [1, 0, 0, 0, 1, 0, 0, 0, 1], t: [0, 0, 0] }
    );
    color = {
      w: Number.isFinite(cw) && cw > 0 ? Math.trunc(cw) : 0,
      h: Number.isFinite(ch) && ch > 0 ? Math.trunc(ch) : 0,
      fx: normZero(Number(c.fx ?? 0)),
      fy: normZero(Number(c.fy ?? 0)),
      cx: normZero(Number(c.cx ?? 0)),
      cy: normZero(Number(c.cy ?? 0)),
      dist: normalizeDist8(c.dist),
      R: rt ? rt.R : [1, 0, 0, 0, 1, 0, 0, 0, 1],
      t: rt ? rt.t : [0, 0, 0],
    };
  }

  const calib = {
    sensorId,
    key,
    depth,
    extrinsic,
    rig,
    color,
  };

  const rawRotMode = msg.rotation_mode !== undefined ? msg.rotation_mode : msg.rotationMode;
  const parsedRotMode = parseRotationMode(rawRotMode);
  if (parsedRotMode !== null) {
    calib.rotationMode = parsedRotMode;
  } else if (existingCalib && existingCalib.rotationMode !== undefined) {
    calib.rotationMode = existingCalib.rotationMode;
  }
  if (msg.rotation !== undefined && msg.rotation !== null) {
    calib.rotation = normalizeRotationCw(msg.rotation);
  } else if (typeof calib.rotationMode === 'number') {
    calib.rotation = calib.rotationMode;
  } else if (existingCalib && existingCalib.rotation !== undefined) {
    calib.rotation = normalizeRotationCw(existingCalib.rotation);
  }

  if (existingCalib && existingCalib.key === key && existingCalib.xyTable) {
    calib.xyTable = existingCalib.xyTable;
  } else if (msg.xyTable && msg.key === key) {
    calib.xyTable = msg.xyTable;
  }

  return calib;
}

/**
 * Convert a `calibration.json` camera entry (k4a 14-param Brown-Conrady, where
 * `p2` precedes `p1` in the SDK struct) into a `SensorCalib` for `mode`.
 */
export function k4aCameraToSensorCalib(
  cam,
  mode = MODE_UNBINNED,
  sensorId = 0,
  dataset = null
) {
  if (!cam || !cam.modes || !cam.modes[mode]) {
    throw new Error(`Missing k4a camera calibration for mode: ${mode}`);
  }
  const modeCal = cam.modes[mode];
  const { p, metricRadius } = extractParams(modeCal);
  const depth = {
    w: modeCal.resolution_width ?? modeCal.width,
    h: modeCal.resolution_height ?? modeCal.height,
    fx: normZero(p.fx),
    fy: normZero(p.fy),
    cx: normZero(p.cx),
    cy: normZero(p.cy),
    // Map k4a named parameters into OpenCV order [k1, k2, p1, p2, k3, k4, k5, k6].
    dist: normalizeDist8([p.k1, p.k2, p.p1, p.p2, p.k3, p.k4, p.k5, p.k6]),
    codx: normZero(p.codx || 0),
    cody: normZero(p.cody || 0),
    applyNfovMask: true,
  };
  if (Number.isFinite(metricRadius) && metricRadius > 0) {
    depth.metricRadius = metricRadius;
  }

  const ext = cam.extrinsics;
  const rig =
    ext && ext.depth_to_world_R && ext.depth_to_world_t_m
      ? depthToWorldToViewRig(ext.depth_to_world_R, ext.depth_to_world_t_m)
      : null;

  let xyTable = null;
  if (dataset) {
    let camIdx = -1;
    if (dataset.calibration && Array.isArray(dataset.calibration.cameras)) {
      camIdx = dataset.calibration.cameras.indexOf(cam);
    }
    if (camIdx < 0) camIdx = sensorId;
    if (typeof dataset.getXyTable === 'function') {
      xyTable = dataset.getXyTable(mode, camIdx);
    } else if (dataset.xyTables && dataset.xyTables[mode]) {
      xyTable = dataset.xyTables[mode][camIdx] || null;
    }
  }
  if (!xyTable) {
    xyTable = buildXyTable(modeCal);
  }

  return {
    sensorId,
    key: computeDepthCalibKey(depth),
    depth,
    extrinsic: null,
    rig,
    color: null,
    xyTable,
  };
}

/**
 * Convert a `K4aDataset` (frameIdx, camIdx, mode) into a cached `NormalizedFrame`
 * (`kind: 'depth'`, `magic: 'K4AS'`, `isDemo: true`).
 *
 * `normals` are unit vectors in the depth-optical camera frame
 * (+X right, +Y down, +Z forward) with nz <= 0.
 */
export function k4aFrameToNormalized(dataset, frameIdx, camIdx, mode = MODE_UNBINNED) {
  if (!dataset || typeof dataset.getFrame !== 'function') {
    throw new TypeError('k4aFrameToNormalized expects a K4aDataset');
  }
  dataset._validateMode(mode);
  dataset._validateCamIdx(camIdx);
  const fi = dataset._normFrameIdx(frameIdx);
  const cacheKey = `${mode}:${fi}:${camIdx}`;
  const cached = dataset._normalizedCache.get(cacheKey);
  if (cached) return cached;

  const f = dataset.getFrame(mode, fi, camIdx);
  const count = f.count;
  const gridW = f.width;
  const gridH = f.height;
  const u = f.u;
  const v = f.v;
  const indices = new Uint32Array(count);
  for (let i = 0; i < count; i++) {
    indices[i] = v[i] * gridW + u[i];
  }

  const normalized = {
    kind: 'depth',
    magic: 'K4AS',
    sensorId: camIdx,
    frameId: fi,
    count,
    gridW,
    gridH,
    stepU: 1,
    stepV: 1,
    u,
    v,
    indices,
    depthMm: f.cleanMm,
    noiseDeltaMm: f.noiseDeltaMm,
    ir16: f.ir16,
    rgb: f.rgb,
    flags: f.flags,
    normals: f.normals,
    gravity: null,
    texture: null,
    uv: null,
    isDemo: true,
    frameKey: `k4as:${dataset._id}:${mode}:${fi}:${camIdx}`,
  };
  dataset._normalizedCache.set(cacheKey, normalized);
  return normalized;
}

function readU16Slice(buf, baseOffset, dv, relOffset, count) {
  if (IS_LITTLE_ENDIAN && ((baseOffset + relOffset) & 1) === 0) {
    return new Uint16Array(buf, baseOffset + relOffset, count);
  }
  const out = new Uint16Array(count);
  for (let i = 0; i < count; i++) {
    out[i] = dv.getUint16(relOffset + i * 2, true);
  }
  return out;
}

function readI16Slice(buf, baseOffset, dv, relOffset, count) {
  if (IS_LITTLE_ENDIAN && ((baseOffset + relOffset) & 1) === 0) {
    return new Int16Array(buf, baseOffset + relOffset, count);
  }
  const out = new Int16Array(count);
  for (let i = 0; i < count; i++) {
    out[i] = dv.getInt16(relOffset + i * 2, true);
  }
  return out;
}

/**
 * Decode a K4AS v1 planar scanline-RLE binary buffer into per-(frame, cam)
 * compact typed arrays (detached from the input buffer so it can be GC'd).
 * Uses `(prev + delta) & 0xFFFF` for wrapping uint16 delta decoding of
 * `cleanMm` and `ir16`.
 */
export function decodeK4as(arrayBuffer) {
  let buf;
  let baseOffset;
  let byteLength;
  if (arrayBuffer instanceof ArrayBuffer) {
    buf = arrayBuffer;
    baseOffset = 0;
    byteLength = arrayBuffer.byteLength;
  } else if (ArrayBuffer.isView(arrayBuffer)) {
    buf = arrayBuffer.buffer;
    baseOffset = arrayBuffer.byteOffset;
    byteLength = arrayBuffer.byteLength;
  } else {
    throw new TypeError('decodeK4as expects an ArrayBuffer or ArrayBufferView');
  }

  if (byteLength < 24) {
    throw new Error(`K4AS buffer too short (${byteLength} bytes)`);
  }
  const dv = new DataView(buf, baseOffset, byteLength);
  const bytes = new Uint8Array(buf, baseOffset, byteLength);

  if (
    bytes[0] !== 0x4b ||
    bytes[1] !== 0x34 ||
    bytes[2] !== 0x41 ||
    bytes[3] !== 0x53
  ) {
    throw new Error('Invalid K4AS magic header');
  }

  const version = dv.getUint32(4, true);
  if (version !== 1) {
    throw new Error(`Unsupported K4AS version: ${version}`);
  }
  const nCams = dv.getUint32(8, true);
  const nFrames = dv.getUint32(12, true);
  const width = dv.getUint32(16, true);
  const height = dv.getUint32(20, true);

  let off = 24;
  const frames = new Array(nFrames);

  for (let fi = 0; fi < nFrames; fi++) {
    const camFrames = new Array(nCams);
    for (let ci = 0; ci < nCams; ci++) {
      if (off + 16 > byteLength) {
        throw new Error(`Truncated K4AS frame header at frame=${fi}, cam=${ci}`);
      }
      const count = dv.getUint32(off, true);
      const nRuns = dv.getUint32(off + 4, true);
      const umin = dv.getUint16(off + 8, true);
      const vmin = dv.getUint16(off + 10, true);
      const umax = dv.getUint16(off + 12, true);
      const vmax = dv.getUint16(off + 14, true);
      off += 16;

      const payloadBytes = nRuns * 6 + count * 10;
      if (off + payloadBytes > byteLength) {
        throw new Error(`Truncated K4AS payload at frame=${fi}, cam=${ci}`);
      }

      const rv = readU16Slice(buf, baseOffset, dv, off, nRuns);
      off += nRuns * 2;
      const ru0 = readU16Slice(buf, baseOffset, dv, off, nRuns);
      off += nRuns * 2;
      const rlen = readU16Slice(buf, baseOffset, dv, off, nRuns);
      off += nRuns * 2;

      const u = new Uint16Array(count);
      const v = new Uint16Array(count);
      let dst = 0;
      for (let ri = 0; ri < nRuns; ri++) {
        const row = rv[ri];
        const startU = ru0[ri];
        const len = rlen[ri];
        if (dst + len > count || row >= height || startU + len > width) {
          throw new Error(`Invalid K4AS scanline run at frame=${fi}, cam=${ci}, run=${ri}`);
        }
        for (let k = 0; k < len; k++) {
          u[dst] = startU + k;
          v[dst] = row;
          dst++;
        }
      }
      if (dst !== count) {
        throw new Error(
          `K4AS run length mismatch at frame=${fi}, cam=${ci}: got ${dst}, expected ${count}`
        );
      }

      const dClean = readI16Slice(buf, baseOffset, dv, off, count);
      off += count * 2;
      const dNoise = readI16Slice(buf, baseOffset, dv, off, count);
      off += count * 2;
      const dIr = readI16Slice(buf, baseOffset, dv, off, count);
      off += count * 2;

      const cleanMm = new Uint16Array(count);
      const noiseDeltaMm = new Int16Array(count);
      const ir16 = new Uint16Array(count);
      let prevC = 0;
      let prevIr = 0;
      for (let i = 0; i < count; i++) {
        prevC = (prevC + dClean[i]) & 0xffff;
        prevIr = (prevIr + dIr[i]) & 0xffff;
        cleanMm[i] = prevC;
        noiseDeltaMm[i] = dNoise[i];
        ir16[i] = prevIr;
      }

      const rOff = off;
      const gOff = off + count;
      const bOff = off + count * 2;
      const fOff = off + count * 3;
      off += count * 4;

      const rgb = new Uint8Array(count * 3);
      const flags = new Uint8Array(count);
      let flyingCount = 0;
      let rgbOccCount = 0;
      for (let i = 0; i < count; i++) {
        const i3 = i * 3;
        rgb[i3] = bytes[rOff + i];
        rgb[i3 + 1] = bytes[gOff + i];
        rgb[i3 + 2] = bytes[bOff + i];
        const fl = bytes[fOff + i];
        flags[i] = fl;
        if (fl & 1) flyingCount++;
        if (fl & 2) rgbOccCount++;
      }

      // Advance past 4-byte alignment padding.
      off = (off + 3) & ~3;

      camFrames[ci] = {
        mode: MODE_UNBINNED,
        width,
        height,
        count,
        flyingCount,
        rgbOccCount,
        umin,
        vmin,
        umax,
        vmax,
        u,
        v,
        cleanMm,
        noiseDeltaMm,
        ir16,
        rgb,
        flags,
      };
    }
    frames[fi] = camFrames;
  }

  return { version, nCams, nFrames, width, height, frames };
}

// Estimate unit surface normals in depth-optical (OpenCV camera) coordinates:
// +X right, +Y down, +Z forward, oriented toward the camera with nz <= 0.
function estimateCameraNormals(raw, xyTable, scratchGrid) {
  const { width: W, height: H, count, u, v, cleanMm } = raw;
  const xy = xyTable.xy;
  const grid = scratchGrid;

  // Scatter cleanMm into reusable zeroed grid.
  for (let i = 0; i < count; i++) {
    grid[v[i] * W + u[i]] = cleanMm[i];
  }

  const normals = new Float32Array(count * 3);

  for (let i = 0; i < count; i++) {
    const ui = u[i];
    const vi = v[i];
    const zc = cleanMm[i];
    const i3 = i * 3;
    if (zc === 0) {
      normals[i3 + 2] = -1;
      continue;
    }

    const pi = vi * W + ui;
    const zL = ui > 0 ? grid[pi - 1] : 0;
    const zR = ui + 1 < W ? grid[pi + 1] : 0;
    const hasL = zL > 0 && Math.abs(zL - zc) <= NORMAL_JUMP_MM;
    const hasR = zR > 0 && Math.abs(zR - zc) <= NORMAL_JUMP_MM;
    if (!hasL && !hasR) {
      normals[i3 + 2] = -1;
      continue;
    }

    const zU = vi > 0 ? grid[pi - W] : 0;
    const zD = vi + 1 < H ? grid[pi + W] : 0;
    const hasU = zU > 0 && Math.abs(zU - zc) <= NORMAL_JUMP_MM;
    const hasD = zD > 0 && Math.abs(zD - zc) <= NORMAL_JUMP_MM;
    if (!hasU && !hasD) {
      normals[i3 + 2] = -1;
      continue;
    }

    const c4 = pi * 4;
    const pcx = xy[c4] * zc;
    const pcy = xy[c4 + 1] * zc;
    const pcz = zc;

    let dux, duy, duz;
    if (hasL && hasR) {
      const l4 = (pi - 1) * 4;
      const r4 = (pi + 1) * 4;
      dux = xy[r4] * zR - xy[l4] * zL;
      duy = xy[r4 + 1] * zR - xy[l4 + 1] * zL;
      duz = zR - zL;
    } else if (hasR) {
      const r4 = (pi + 1) * 4;
      dux = xy[r4] * zR - pcx;
      duy = xy[r4 + 1] * zR - pcy;
      duz = zR - pcz;
    } else {
      const l4 = (pi - 1) * 4;
      dux = pcx - xy[l4] * zL;
      duy = pcy - xy[l4 + 1] * zL;
      duz = pcz - zL;
    }

    let dvx, dvy, dvz;
    if (hasU && hasD) {
      const u4 = (pi - W) * 4;
      const d4 = (pi + W) * 4;
      dvx = xy[d4] * zD - xy[u4] * zU;
      dvy = xy[d4 + 1] * zD - xy[u4 + 1] * zU;
      dvz = zD - zU;
    } else if (hasD) {
      const d4 = (pi + W) * 4;
      dvx = xy[d4] * zD - pcx;
      dvy = xy[d4 + 1] * zD - pcy;
      dvz = zD - pcz;
    } else {
      const u4 = (pi - W) * 4;
      dvx = pcx - xy[u4] * zU;
      dvy = pcy - xy[u4 + 1] * zU;
      dvz = pcz - zU;
    }

    // In OpenCV (+X right, +Y down, +Z forward), dP/du x dP/dv points toward +Z
    // (away from camera), so negate it (dP/dv x dP/du) to face the camera.
    let nx = dvy * duz - dvz * duy;
    let ny = dvz * dux - dvx * duz;
    let nz = dvx * duy - dvy * dux;

    if (nx * pcx + ny * pcy + nz * pcz > 0) {
      nx = -nx;
      ny = -ny;
      nz = -nz;
    }
    // Guarantee nz <= 0 even on extreme off-axis grazing silhouettes without
    // inverting the outward tangential direction.
    if (nz > 0) nz = 0;

    const len = Math.hypot(nx, ny, nz);
    if (len > 1e-12 && Number.isFinite(len)) {
      const inv = 1.0 / len;
      normals[i3] = nx * inv;
      normals[i3 + 1] = ny * inv;
      normals[i3 + 2] = nz * inv;
    } else {
      normals[i3] = 0;
      normals[i3 + 1] = 0;
      normals[i3 + 2] = -1;
    }
  }

  // Clear only touched entries so scratchGrid remains zeroed for next call.
  for (let i = 0; i < count; i++) {
    grid[v[i] * W + u[i]] = 0;
  }

  return normals;
}

function binFrame2x2(src, binnedXyTable, idxGrid) {
  const srcW = src.width;
  const bW = binnedXyTable.width;
  const bH = binnedXyTable.height;
  const bValid = binnedXyTable.valid;
  const srcCount = src.count;

  if (srcCount === 0) {
    return {
      mode: MODE_BINNED,
      width: bW,
      height: bH,
      count: 0,
      flyingCount: 0,
      rgbOccCount: 0,
      umin: 0,
      vmin: 0,
      umax: 0,
      vmax: 0,
      u: new Uint16Array(0),
      v: new Uint16Array(0),
      cleanMm: new Uint16Array(0),
      noiseDeltaMm: new Int16Array(0),
      ir16: new Uint16Array(0),
      rgb: new Uint8Array(0),
      flags: new Uint8Array(0),
    };
  }

  const su = src.u;
  const sv = src.v;
  const sClean = src.cleanMm;
  const sNoise = src.noiseDeltaMm;
  const sIr = src.ir16;
  const sRgb = src.rgb;
  const sFlags = src.flags;

  let umin = src.umin;
  let vmin = src.vmin;
  let umax = src.umax;
  let vmax = src.vmax;
  if (umin === undefined || umin > umax) {
    umin = srcW;
    vmin = src.height;
    umax = 0;
    vmax = 0;
    for (let i = 0; i < srcCount; i++) {
      if (su[i] < umin) umin = su[i];
      if (su[i] > umax) umax = su[i];
      if (sv[i] < vmin) vmin = sv[i];
      if (sv[i] > vmax) vmax = sv[i];
    }
  }

  for (let i = 0; i < srcCount; i++) {
    if (sClean[i] > 0) {
      idxGrid[sv[i] * srcW + su[i]] = i;
    }
  }

  const vb0 = Math.max(0, vmin >> 1);
  const vb1 = Math.min(bH - 1, vmax >> 1);
  const ub0 = Math.max(0, umin >> 1);
  const ub1 = Math.min(bW - 1, umax >> 1);
  const maxOut = Math.min(srcCount, (vb1 - vb0 + 1) * (ub1 - ub0 + 1));

  const outU = new Uint16Array(maxOut);
  const outV = new Uint16Array(maxOut);
  const outClean = new Uint16Array(maxOut);
  const outNoise = new Int16Array(maxOut);
  const outIr = new Uint16Array(maxOut);
  const outRgb = new Uint8Array(maxOut * 3);
  const outFlags = new Uint8Array(maxOut);

  const blockIdx = [0, 0, 0, 0];
  const blockZ = [0, 0, 0, 0];
  let outCount = 0;
  let outFlying = 0;
  let outOcc = 0;
  let bUmin = bW;
  let bVmin = bH;
  let bUmax = 0;
  let bVmax = 0;

  for (let vb = vb0; vb <= vb1; vb++) {
    const r0 = (vb * 2) * srcW;
    const r1 = r0 + srcW;
    const bRow = vb * bW;
    for (let ub = ub0; ub <= ub1; ub++) {
      if (!bValid[bRow + ub]) continue;
      const c0 = ub * 2;
      let m = 0;
      const i00 = idxGrid[r0 + c0];
      if (i00 >= 0) { blockIdx[m] = i00; blockZ[m] = sClean[i00]; m++; }
      const i01 = idxGrid[r0 + c0 + 1];
      if (i01 >= 0) { blockIdx[m] = i01; blockZ[m] = sClean[i01]; m++; }
      const i10 = idxGrid[r1 + c0];
      if (i10 >= 0) { blockIdx[m] = i10; blockZ[m] = sClean[i10]; m++; }
      const i11 = idxGrid[r1 + c0 + 1];
      if (i11 >= 0) { blockIdx[m] = i11; blockZ[m] = sClean[i11]; m++; }
      if (m === 0) continue;

      // Insertion-sort up to 4 depths; pick lower median so 2+2 silhouette ties
      // favor the foreground (min) instead of interpolating across a depth gap.
      for (let a = 1; a < m; a++) {
        const tz = blockZ[a];
        const ti = blockIdx[a];
        let b = a - 1;
        while (b >= 0 && blockZ[b] > tz) {
          blockZ[b + 1] = blockZ[b];
          blockIdx[b + 1] = blockIdx[b];
          b--;
        }
        blockZ[b + 1] = tz;
        blockIdx[b + 1] = ti;
      }
      const refZ = blockZ[(m - 1) >> 1];

      let n = 0;
      let nNonFly = 0;
      let nFly = 0;
      let nOcc = 0;
      let nJoint = 0;
      let sumClean = 0;
      let sumNoiseAll = 0;
      let sumNoiseClean = 0;
      let sumIr = 0;
      let sumR = 0;
      let sumG = 0;
      let sumB = 0;

      for (let k = 0; k < m; k++) {
        const z = blockZ[k];
        if (Math.abs(z - refZ) > BIN_OUTLIER_MM) continue;
        const si = blockIdx[k];
        const fl = sFlags[si];
        const nd = sNoise[si];
        n++;
        sumClean += z;
        sumNoiseAll += nd;
        sumIr += sIr[si];
        const s3 = si * 3;
        sumR += sRgb[s3];
        sumG += sRgb[s3 + 1];
        sumB += sRgb[s3 + 2];
        if (fl & 1) {
          nFly++;
        } else {
          nNonFly++;
          sumNoiseClean += nd;
        }
        if (fl & 2) nOcc++;
        if (fl & 4) nJoint++;
      }
      if (n === 0) continue;

      // Averaging n independent zero-mean ToF noise deltas reduces random std
      // by ~1/sqrt(n). When clean pixels strictly outnumber flying pixels,
      // exclude the flying-pixel spike from the binned surface noise delta.
      const isFlying = nFly > 0 && nFly >= nNonFly;
      const noiseAvg = isFlying
        ? Math.round(sumNoiseAll / n)
        : Math.round(sumNoiseClean / nNonFly);

      let fl = 0;
      if (isFlying) { fl |= 1; outFlying++; }
      if (nOcc * 2 >= n) { fl |= 2; outOcc++; }
      if (nJoint * 2 >= n) { fl |= 4; }

      outU[outCount] = ub;
      outV[outCount] = vb;
      outClean[outCount] = Math.round(sumClean / n);
      outNoise[outCount] = Math.max(-32768, Math.min(32767, noiseAvg));
      outIr[outCount] = Math.min(65535, Math.round(sumIr / n));
      const o3 = outCount * 3;
      outRgb[o3] = Math.round(sumR / n);
      outRgb[o3 + 1] = Math.round(sumG / n);
      outRgb[o3 + 2] = Math.round(sumB / n);
      outFlags[outCount] = fl;
      outCount++;

      if (ub < bUmin) bUmin = ub;
      if (ub > bUmax) bUmax = ub;
      if (vb < bVmin) bVmin = vb;
      if (vb > bVmax) bVmax = vb;
    }
  }

  // Restore scratch index grid to -1.
  for (let i = 0; i < srcCount; i++) {
    idxGrid[sv[i] * srcW + su[i]] = -1;
  }

  return {
    mode: MODE_BINNED,
    width: bW,
    height: bH,
    count: outCount,
    flyingCount: outFlying,
    rgbOccCount: outOcc,
    umin: outCount > 0 ? bUmin : 0,
    vmin: outCount > 0 ? bVmin : 0,
    umax: outCount > 0 ? bUmax : 0,
    vmax: outCount > 0 ? bVmax : 0,
    u: outU.slice(0, outCount),
    v: outV.slice(0, outCount),
    cleanMm: outClean.slice(0, outCount),
    noiseDeltaMm: outNoise.slice(0, outCount),
    ir16: outIr.slice(0, outCount),
    rgb: outRgb.slice(0, outCount * 3),
    flags: outFlags.slice(0, outCount),
  };
}

function createOffscreenCanvas(w, h) {
  if (typeof OffscreenCanvas !== 'undefined') {
    return new OffscreenCanvas(w, h);
  }
  if (typeof document !== 'undefined' && document.createElement) {
    const c = document.createElement('canvas');
    c.width = w;
    c.height = h;
    return c;
  }
  return null;
}

function makeImageData(ctx2d, w, h) {
  if (ctx2d && typeof ctx2d.createImageData === 'function') {
    return ctx2d.createImageData(w, h);
  }
  if (typeof ImageData !== 'undefined') {
    return new ImageData(w, h);
  }
  return {
    width: w,
    height: h,
    data: new Uint8ClampedArray(w * h * 4),
  };
}

function fillRgba(data, r, g, b, a = 255) {
  if (IS_LITTLE_ENDIAN && (data.byteOffset & 3) === 0) {
    const u32 = new Uint32Array(data.buffer, data.byteOffset, data.byteLength >> 2);
    u32.fill(((a & 0xff) << 24) | ((b & 0xff) << 16) | ((g & 0xff) << 8) | (r & 0xff));
    return;
  }
  for (let i = 0; i < data.length; i += 4) {
    data[i] = r;
    data[i + 1] = g;
    data[i + 2] = b;
    data[i + 3] = a;
  }
}

function yieldToMain() {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

/**
 * Render a `NormalizedFrame` (`K4AS`, `CPV3`, or `CPV1`/`CPV2` with `grid`)
 * into a 2D `<canvas>` (or 2D context) for the `Feeds` tray.
 *
 * `channel`: `'depth' | 'ir' | 'rgb'`.
 * When `channel === 'ir'` and `frame.ir16` is absent (live `CPV3` / `CPV1` /
 * `CPV2`), renders Rec.709 luminance of `frame.rgb` (exact active-IR grey when
 * node IR mode is enabled) and returns `hasNativeIr: false` with a `note` tag.
 *
 * Returns `{ rendered, hasNativeIr, hasRgb, hasGrid, width, height, note }`.
 */
export function renderNormalizedFrameFeed(canvas, frame, channel = 'depth', opts = {}) {
  if (channel !== 'depth' && channel !== 'ir' && channel !== 'rgb') {
    throw new Error(`Unsupported sensor feed channel: ${channel}`);
  }
  if (!canvas) {
    return {
      rendered: false,
      hasNativeIr: false,
      hasRgb: false,
      hasGrid: false,
      width: 0,
      height: 0,
      note: 'no-canvas',
    };
  }

  const ctx = typeof canvas.getContext === 'function' ? canvas.getContext('2d') : canvas;
  if (!ctx) {
    return {
      rendered: false,
      hasNativeIr: false,
      hasRgb: false,
      hasGrid: false,
      width: 0,
      height: 0,
      note: 'no-context',
    };
  }
  const targetCanvas = ctx.canvas || canvas;
  const cw = targetCanvas.width > 0 ? targetCanvas.width : FEED_W;
  const ch = targetCanvas.height > 0 ? targetCanvas.height : FEED_H;
  if (typeof canvas.getContext === 'function' && !(targetCanvas.width > 0 && targetCanvas.height > 0)) {
    targetCanvas.width = cw;
    targetCanvas.height = ch;
  }

  const {
    noiseScale = 1.0,
    flyingPixels = true,
    calib = null,
    sensorOrigin = null,
    preserveAspect = true,
    dataset = null,
    mode = null,
    maxWidth = FEED_W,
    maxHeight = FEED_H,
    irMode = false,
    rotation = 0,
  } = opts || {};
  const rotCw = normalizeRotationCw(rotation);

  // Reuse K4aDataset's rich barrel-distorted floor + NFOV mask when provided.
  if (frame && frame.isDemo && frame.magic === 'K4AS' && dataset && typeof dataset.renderSensorFeed2D === 'function') {
    const resolvedMode = mode || (frame.gridW === FEED_W ? MODE_BINNED : MODE_UNBINNED);
    dataset.renderSensorFeed2D(ctx, resolvedMode, frame.frameId, frame.sensorId, channel, {
      noiseScale,
      flyingPixels,
    });
    return {
      rendered: true,
      hasNativeIr: true,
      hasRgb: Boolean(frame.rgb),
      hasGrid: true,
      width: frame.gridW,
      height: frame.gridH,
      note: null,
      viewport: {
        dx: 0,
        dy: 0,
        dw: cw,
        dh: ch,
        cw,
        ch,
        rotCw: 0,
        gridW: frame.gridW,
        gridH: frame.gridH,
      },
    };
  }

  const isDepth = Boolean(frame && frame.kind === 'depth');
  const isXyz = Boolean(frame && frame.kind === 'xyz');
  const gridW = isDepth ? frame.gridW : (isXyz && frame.grid ? frame.grid.width : 0);
  const gridH = isDepth ? frame.gridH : (isXyz && frame.grid ? frame.grid.height : 0);
  const hasColorBitmap = Boolean(
    isDepth && frame.colorBitmap && frame.colorCrop &&
    frame.colorCrop[2] > 0 && frame.colorCrop[3] > 0
  );
  const hasRgb = Boolean((frame && frame.rgb && frame.rgb.length >= frame.count * 3) || hasColorBitmap);
  const hasNativeIr = Boolean(isDepth && frame.ir16 && frame.ir16.length >= frame.count);

  if (!frame || !(gridW > 0 && gridH > 0)) {
    if (typeof ctx.fillRect === 'function') {
      ctx.fillStyle = '#05070a';
      ctx.fillRect(0, 0, cw, ch);
    }
    return {
      rendered: false,
      hasNativeIr,
      hasRgb,
      hasGrid: false,
      width: 0,
      height: 0,
      note: frame ? 'no-grid' : 'no-frame',
    };
  }

  const minMm =
    opts && opts.depthMinMm !== undefined
      ? opts.depthMinMm
      : opts && opts.depthMinM !== undefined
        ? opts.depthMinM * 1000
        : DEPTH_RAMP_MIN_MM;
  const maxMm =
    opts && opts.depthMaxMm !== undefined
      ? opts.depthMaxMm
      : opts && opts.depthMaxM !== undefined
        ? opts.depthMaxM * 1000
        : DEPTH_RAMP_MAX_MM;

  const capW = Math.max(1, Math.trunc(maxWidth || FEED_W));
  const capH = Math.max(1, Math.trunc(maxHeight || FEED_H));
  let bw = gridW;
  let bh = gridH;
  if (gridW > capW || gridH > capH) {
    const scale = Math.min(capW / gridW, capH / gridH);
    bw = Math.max(1, Math.round(gridW * scale));
    bh = Math.max(1, Math.round(gridH * scale));
  }
  const downsampling = bw !== gridW || bh !== gridH;

  let scratch = _feedScratchByCanvas.get(targetCanvas);
  if (!scratch || scratch.w !== bw || scratch.h !== bh) {
    const imageData = makeImageData(ctx, bw, bh);
    const offscreen = scratch && scratch.offscreen ? scratch.offscreen : createOffscreenCanvas(bw, bh);
    if (offscreen && (offscreen.width !== bw || offscreen.height !== bh)) {
      offscreen.width = bw;
      offscreen.height = bh;
    }
    scratch = {
      w: bw,
      h: bh,
      imageData,
      zBuf: new Float32Array(bw * bh),
      offscreen,
      offCtx: offscreen ? offscreen.getContext('2d') : null,
    };
    _feedScratchByCanvas.set(targetCanvas, scratch);
  }

  const dst = scratch.imageData.data;
  const bgR = channel === 'ir' ? 14 : 15;
  const bgG = channel === 'ir' ? 16 : 20;
  const bgB = channel === 'ir' ? 20 : 28;
  fillRgba(dst, bgR, bgG, bgB, 255);

  // Darken masked-out NFOV corners when rendering a demo/NFOV-masked calibration.
  if (calib && calib.depth && calib.depth.applyNfovMask === true && calib.xyTable) {
    const xt = calib.xyTable;
    const xw = xt.width;
    const xh = xt.height;
    const xy = xt.xy;
    for (let py = 0; py < bh; py++) {
      const sy = Math.min(xh - 1, ((py * xh) / bh) | 0);
      const sRow = sy * xw;
      const dRow = py * bw;
      for (let px = 0; px < bw; px++) {
        const sx = Math.min(xw - 1, ((px * xw) / bw) | 0);
        if (xy[(sRow + sx) * 4 + 2] < 0.5) {
          const o4 = (dRow + px) * 4;
          dst[o4] = 5;
          dst[o4 + 1] = 7;
          dst[o4 + 2] = 10;
        }
      }
    }
  }

  const zBuf = scratch.zBuf;
  if (downsampling) {
    zBuf.fill(Infinity);
  }

  const rgb = hasRgb ? frame.rgb : null;
  const count = frame.count;
  const scaleX = bw / gridW;
  const scaleY = bh / gridH;

  const writePixel = (o4, i, zMm, ir16) => {
    if (channel === 'depth') {
      const ti = depthMmToTurboIndex(zMm, minMm, maxMm) * 3;
      dst[o4] = TURBO_LUT[ti];
      dst[o4 + 1] = TURBO_LUT[ti + 1];
      dst[o4 + 2] = TURBO_LUT[ti + 2];
    } else if (channel === 'ir') {
      if (ir16) {
        const lum = ir16ToByte(ir16[i]);
        dst[o4] = lum;
        dst[o4 + 1] = lum;
        dst[o4 + 2] = lum;
      } else if (rgb) {
        const i3 = i * 3;
        const lum = clampByte(
          Math.round(0.2126 * rgb[i3] + 0.7152 * rgb[i3 + 1] + 0.0722 * rgb[i3 + 2])
        );
        dst[o4] = lum;
        dst[o4 + 1] = lum;
        dst[o4 + 2] = lum;
      } else {
        dst[o4] = 190;
        dst[o4 + 1] = 196;
        dst[o4 + 2] = 204;
      }
    } else if (rgb) {
      const i3 = i * 3;
      dst[o4] = rgb[i3];
      dst[o4 + 1] = rgb[i3 + 1];
      dst[o4 + 2] = rgb[i3 + 2];
    } else {
      dst[o4] = 210;
      dst[o4 + 1] = 218;
      dst[o4 + 2] = 228;
    }
    dst[o4 + 3] = 255;
  };

  if (isDepth && frame.depthGrid && !frame.u) {
    const grid = frame.depthGrid;
    // Extract cropped JPEG color pixels only when Feeds tray requests RGB or IR.
    let bmpData = null;
    let bmpW = 0;
    let bmpH = 0;
    let cx0 = 0;
    let cy0 = 0;
    let csx = 1;
    let csy = 1;
    if ((channel === 'rgb' || channel === 'ir') && !rgb && hasColorBitmap) {
      const bmp = frame.colorBitmap;
      bmpW = bmp.width | 0;
      bmpH = bmp.height | 0;
      if (bmpW > 0 && bmpH > 0) {
        if (!scratch.cropCanvas) {
          scratch.cropCanvas = createOffscreenCanvas(bmpW, bmpH);
          scratch.cropCtx = scratch.cropCanvas
            ? scratch.cropCanvas.getContext('2d', { willReadFrequently: true })
            : null;
        }
        if (scratch.cropCanvas && scratch.cropCtx) {
          if (scratch.cropCanvas.width !== bmpW || scratch.cropCanvas.height !== bmpH) {
            scratch.cropCanvas.width = bmpW;
            scratch.cropCanvas.height = bmpH;
          }
          try {
            scratch.cropCtx.drawImage(bmp, 0, 0, bmpW, bmpH);
            bmpData = scratch.cropCtx.getImageData(0, 0, bmpW, bmpH).data;
            cx0 = frame.colorCrop[0] | 0;
            cy0 = frame.colorCrop[1] | 0;
            csx = bmpW / Math.max(1, frame.colorCrop[2] | 0);
            csy = bmpH / Math.max(1, frame.colorCrop[3] | 0);
          } catch {
            bmpData = null;
          }
        }
      }
    }

    let validIdx = 0;
    for (let vi = 0; vi < gridH; vi++) {
      const rowOff = vi * gridW;
      const py = downsampling ? Math.min(bh - 1, (vi * scaleY) | 0) : vi;
      for (let ui = 0; ui < gridW; ui++) {
        const zc = grid[rowOff + ui];
        if (zc === 0) continue;
        const px = downsampling ? Math.min(bw - 1, (ui * scaleX) | 0) : ui;
        const pi = py * bw + px;
        if (!downsampling || zc < zBuf[pi]) {
          if (downsampling) zBuf[pi] = zc;
          const o4 = pi * 4;
          if (bmpData && (channel === 'rgb' || channel === 'ir')) {
            let bx = Math.floor((ui - cx0) * csx);
            let by = Math.floor((vi - cy0) * csy);
            if (bx < 0) bx = 0; else if (bx >= bmpW) bx = bmpW - 1;
            if (by < 0) by = 0; else if (by >= bmpH) by = bmpH - 1;
            const s4 = (by * bmpW + bx) * 4;
            const r = bmpData[s4];
            const g = frame.colorIrGray ? r : bmpData[s4 + 1];
            const b = frame.colorIrGray ? r : bmpData[s4 + 2];
            if (channel === 'ir') {
              const lum = clampByte(Math.round(0.2126 * r + 0.7152 * g + 0.0722 * b));
              dst[o4] = lum; dst[o4 + 1] = lum; dst[o4 + 2] = lum;
            } else {
              dst[o4] = r; dst[o4 + 1] = g; dst[o4 + 2] = b;
            }
            dst[o4 + 3] = 255;
          } else {
            writePixel(o4, validIdx, zc, null);
          }
        }
        validIdx++;
      }
    }
  } else if (isDepth) {
    const { u, v, depthMm, noiseDeltaMm, flags } = frame;
    const ir16 = hasNativeIr ? frame.ir16 : null;
    for (let i = 0; i < count; i++) {
      if (!flyingPixels && flags && (flags[i] & 1) !== 0) continue;
      const zc = depthMm[i];
      if (zc === 0) continue;
      const ui = u[i];
      const vi = v[i];
      if (ui >= gridW || vi >= gridH) continue;
      const px = downsampling ? Math.min(bw - 1, (ui * scaleX) | 0) : ui;
      const py = downsampling ? Math.min(bh - 1, (vi * scaleY) | 0) : vi;
      const pi = py * bw + px;
      if (downsampling) {
        if (zc >= zBuf[pi]) continue;
        zBuf[pi] = zc;
      }
      const zMm = noiseDeltaMm ? zc + noiseDeltaMm[i] * noiseScale : zc;
      writePixel(pi * 4, i, zMm, ir16);
    }
  } else {
    const { positions, grid } = frame;
    const indices = grid.indices;
    const origin = sensorOrigin || (calib && calib.rig && calib.rig.t) || null;
    const ox = origin ? origin[0] : 0;
    const oy = origin ? origin[1] : 0;
    const oz = origin ? origin[2] : 0;
    const totalCells = gridW * gridH;
    for (let i = 0; i < count; i++) {
      const gi = indices[i];
      if (gi >= totalCells) continue;
      const i3 = i * 3;
      const x = positions[i3];
      const y = positions[i3 + 1];
      const z = positions[i3 + 2];
      const distM = origin ? Math.hypot(x - ox, y - oy, z - oz) : Math.abs(z);
      if (!Number.isFinite(distM) || distM <= 0) continue;
      const zMm = distM * 1000.0;
      const ui = gi % gridW;
      const vi = (gi - ui) / gridW;
      const px = downsampling ? Math.min(bw - 1, (ui * scaleX) | 0) : ui;
      const py = downsampling ? Math.min(bh - 1, (vi * scaleY) | 0) : vi;
      const pi = py * bw + px;
      if (downsampling) {
        if (zMm >= zBuf[pi]) continue;
        zBuf[pi] = zMm;
      }
      writePixel(pi * 4, i, zMm, null);
    }
  }

  const swapped = rotCw === 90 || rotCw === 270;
  const rw = swapped ? bh : bw;
  const rh = swapped ? bw : bh;
  let dx = 0;
  let dy = 0;
  let dw = cw;
  let dh = ch;
  if (preserveAspect && !(rotCw === 0 && cw === bw && ch === bh)) {
    const fit = Math.min(cw / rw, ch / rh);
    dw = Math.max(1, Math.round(rw * fit));
    dh = Math.max(1, Math.round(rh * fit));
    dx = Math.floor((cw - dw) * 0.5);
    dy = Math.floor((ch - dh) * 0.5);
  }

  if (rotCw === 0 && cw === bw && ch === bh) {
    ctx.putImageData(scratch.imageData, 0, 0);
  } else if (scratch.offCtx && typeof ctx.drawImage === 'function') {
    scratch.offCtx.putImageData(scratch.imageData, 0, 0);
    const prevSmooth = ctx.imageSmoothingEnabled;
    if ((dx > 0 || dy > 0 || dw < cw || dh < ch) && typeof ctx.fillRect === 'function') {
      ctx.fillStyle = '#05070a';
      ctx.fillRect(0, 0, cw, ch);
    }
    const uw = swapped ? dh : dw;
    const uh = swapped ? dw : dh;
    ctx.imageSmoothingEnabled = uw < bw || uh < bh;
    if (
      rotCw !== 0 &&
      typeof ctx.save === 'function' &&
      typeof ctx.translate === 'function' &&
      typeof ctx.rotate === 'function' &&
      typeof ctx.restore === 'function'
    ) {
      ctx.save();
      ctx.translate(dx + dw * 0.5, dy + dh * 0.5);
      ctx.rotate((rotCw * Math.PI) / 180);
      ctx.drawImage(scratch.offscreen, -uw * 0.5, -uh * 0.5, uw, uh);
      ctx.restore();
    } else {
      ctx.drawImage(scratch.offscreen, dx, dy, dw, dh);
    }
    ctx.imageSmoothingEnabled = prevSmooth;
  } else {
    ctx.putImageData(scratch.imageData, 0, 0);
    dx = 0;
    dy = 0;
    dw = Math.min(cw, bw);
    dh = Math.min(ch, bh);
  }

  let note = null;
  if (channel === 'ir' && !hasNativeIr) {
    note = hasRgb ? (irMode ? 'active-ir-rgb' : 'rgb-luminance') : 'no-ir';
  } else if (channel === 'rgb' && !hasRgb) {
    note = 'no-rgb';
  }

  return {
    rendered: true,
    hasNativeIr,
    hasRgb,
    hasGrid: true,
    width: gridW,
    height: gridH,
    note,
    viewport: { dx, dy, dw, dh, cw, ch, rotCw, gridW, gridH },
  };
}

/**
 * Map a canvas-buffer coordinate `(cx, cy)` inside a rendered 2D feed `viewport`
 * back to unrotated raw grid coordinates `{ u, v, nu, nv }`.
 * Returns `null` when the point lies outside the displayed image rectangle.
 */
export function feedCanvasPointToGrid(cx, cy, viewport) {
  if (!viewport || !Number.isFinite(cx) || !Number.isFinite(cy)) return null;
  const { dx = 0, dy = 0, dw = 0, dh = 0, gridW = 0, gridH = 0 } = viewport;
  if (!(dw > 0 && dh > 0 && gridW > 0 && gridH > 0)) return null;
  const rx = (cx - dx) / dw;
  const ry = (cy - dy) / dh;
  if (rx < 0 || rx > 1 || ry < 0 || ry > 1) return null;

  const rotCw = normalizeRotationCw(viewport.rotCw);
  let nu = rx;
  let nv = ry;
  if (rotCw === 90) {
    nu = ry;
    nv = 1 - rx;
  } else if (rotCw === 180) {
    nu = 1 - rx;
    nv = 1 - ry;
  } else if (rotCw === 270) {
    nu = 1 - ry;
    nv = rx;
  }
  const u = Math.min(gridW - 1, Math.max(0, Math.floor(nu * gridW)));
  const v = Math.min(gridH - 1, Math.max(0, Math.floor(nv * gridH)));
  return { u, v, nu, nv };
}

/**
 * Map normalized unrotated raw grid coordinates `(nu, nv)` in `[0, 1]` to
 * canvas-buffer coordinates `{ x, y }` inside a rendered 2D feed `viewport`.
 */
export function feedGridToCanvasPoint(nu, nv, viewport) {
  if (!viewport || !Number.isFinite(nu) || !Number.isFinite(nv)) return null;
  const { dx = 0, dy = 0, dw = 0, dh = 0 } = viewport;
  if (!(dw > 0 && dh > 0)) return null;

  const rotCw = normalizeRotationCw(viewport.rotCw);
  let rx = nu;
  let ry = nv;
  if (rotCw === 90) {
    rx = 1 - nv;
    ry = nu;
  } else if (rotCw === 180) {
    rx = 1 - nu;
    ry = 1 - nv;
  } else if (rotCw === 270) {
    rx = nv;
    ry = 1 - nu;
  }
  return { x: dx + rx * dw, y: dy + ry * dh };
}

function pickMedianSample(samples, keyFn) {
  if (samples.length === 0) return null;
  const inner = samples.filter((s) => s.d2 <= 9);
  let chosen;
  if (inner.length >= 3) {
    chosen = inner;
  } else {
    samples.sort((a, b) => a.d2 - b.d2);
    chosen = samples.slice(0, Math.min(samples.length, 9));
  }
  chosen.sort((a, b) => keyFn(a) - keyFn(b));
  return chosen[chosen.length >> 1];
}

/**
 * Sample a valid 3D point in the RAW (pre-rig, pre-preview-roll) depth-view
 * frame near normalized unrotated grid coordinates `(nu, nv)`.
 * Supports dense `CPV4` (`depthGrid`), sparse `CPV3` (`u`/`v`/`depthMm`), and
 * `CPV1`/`CPV2` (`kind === 'xyz'`, inverse-transformed by `displayRig`).
 */
export function sampleFrameRawViewPoint(
  frame,
  calib,
  nu,
  nv,
  { displayRig = null, radiusPx = 8 } = {}
) {
  if (!frame || !Number.isFinite(nu) || !Number.isFinite(nv)) return null;
  if (nu < 0 || nu > 1 || nv < 0 || nv > 1) return null;
  const r = Math.max(0, Math.round(Number.isFinite(radiusPx) ? radiusPx : 8));
  const r2 = r * r;

  if (frame.kind === 'depth') {
    const gridW = frame.gridW | 0;
    const gridH = frame.gridH | 0;
    if (!(gridW > 0 && gridH > 0) || !calib) return null;
    const xyTable = ensureCalibXyTable(calib);
    if (!xyTable || !xyTable.xy) return null;

    const u0 = Math.min(gridW - 1, Math.max(0, Math.floor(nu * gridW)));
    const v0 = Math.min(gridH - 1, Math.max(0, Math.floor(nv * gridH)));
    const stepU = frame.stepU >= 1 ? frame.stepU : 1;
    const stepV = frame.stepV >= 1 ? frame.stepV : 1;
    const fullW = xyTable.width;
    const fullH = xyTable.height;
    const xy = xyTable.xy;
    const samples = [];

    if (frame.depthGrid && !frame.u) {
      const grid = frame.depthGrid;
      const vMin = Math.max(0, v0 - r);
      const vMax = Math.min(gridH - 1, v0 + r);
      const uMin = Math.max(0, u0 - r);
      const uMax = Math.min(gridW - 1, u0 + r);
      for (let vi = vMin; vi <= vMax; vi++) {
        const dv = vi - v0;
        const fv = vi * stepV;
        if (fv >= fullH) continue;
        const rowOff = vi * gridW;
        for (let ui = uMin; ui <= uMax; ui++) {
          const du = ui - u0;
          const d2 = du * du + dv * dv;
          if (d2 > r2) continue;
          const zMm = grid[rowOff + ui];
          if (!(zMm > 0)) continue;
          const fu = ui * stepU;
          if (fu >= fullW) continue;
          const o4 = (fv * fullW + fu) * 4;
          if (xy[o4 + 2] < 0.5) continue;
          samples.push({ d2, zMm, rx: xy[o4], ry: xy[o4 + 1] });
        }
      }
    } else if (frame.u && frame.v && frame.depthMm) {
      const { u, v, depthMm, flags } = frame;
      const count = frame.count | 0;
      for (let i = 0; i < count; i++) {
        if (flags && (flags[i] & 1) !== 0) continue;
        const zMm = depthMm[i];
        if (!(zMm > 0)) continue;
        const ui = u[i];
        const vi = v[i];
        const du = ui - u0;
        const dv = vi - v0;
        const d2 = du * du + dv * dv;
        if (d2 > r2) continue;
        const fu = ui * stepU;
        const fv = vi * stepV;
        if (fu >= fullW || fv >= fullH) continue;
        const o4 = (fv * fullW + fu) * 4;
        if (xy[o4 + 2] < 0.5) continue;
        samples.push({ d2, zMm, rx: xy[o4], ry: xy[o4 + 1] });
      }
    }

    const pick = pickMedianSample(samples, (s) => s.zMm);
    if (!pick) return null;
    const zM = pick.zMm * 0.001;
    const gx = pick.rx * zM;
    const gy = pick.ry * zM;
    const gz = zM;
    const m = composeGridToWorld(calib.extrinsic || null, null, null);
    const out = [
      m[0] * gx + m[4] * gy + m[8] * gz + m[12],
      m[1] * gx + m[5] * gy + m[9] * gz + m[13],
      m[2] * gx + m[6] * gy + m[10] * gz + m[14],
    ];
    return Number.isFinite(out[0]) && Number.isFinite(out[1]) && Number.isFinite(out[2]) ? out : null;
  }

  if (frame.kind === 'xyz' && frame.positions && frame.grid && frame.grid.indices) {
    const gridW = frame.grid.width | 0;
    const gridH = frame.grid.height | 0;
    if (!(gridW > 0 && gridH > 0)) return null;
    const u0 = Math.min(gridW - 1, Math.max(0, Math.floor(nu * gridW)));
    const v0 = Math.min(gridH - 1, Math.max(0, Math.floor(nv * gridH)));
    const totalCells = gridW * gridH;
    const { positions } = frame;
    const indices = frame.grid.indices;
    const t = displayRig && displayRig.t ? displayRig.t : [0, 0, 0];
    const samples = [];
    const count = frame.count | 0;
    for (let i = 0; i < count; i++) {
      const gi = indices[i];
      if (gi >= totalCells) continue;
      const ui = gi % gridW;
      const vi = (gi - ui) / gridW;
      const du = ui - u0;
      const dv = vi - v0;
      const d2 = du * du + dv * dv;
      if (d2 > r2) continue;
      const i3 = i * 3;
      const x = positions[i3];
      const y = positions[i3 + 1];
      const z = positions[i3 + 2];
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
      const ox = x - t[0];
      const oy = y - t[1];
      const oz = z - t[2];
      const distSq = ox * ox + oy * oy + oz * oz;
      if (!(distSq > 0)) continue;
      samples.push({ d2, distSq, x, y, z });
    }
    const pick = pickMedianSample(samples, (s) => s.distSq);
    if (!pick) return null;
    if (displayRig && displayRig.R) {
      const R = flattenR9(displayRig.R);
      const px = pick.x - t[0];
      const py = pick.y - t[1];
      const pz = pick.z - t[2];
      return [
        R[0] * px + R[3] * py + R[6] * pz,
        R[1] * px + R[4] * py + R[7] * pz,
        R[2] * px + R[5] * py + R[8] * pz,
      ];
    }
    return [pick.x, pick.y, pick.z];
  }

  return null;
}

/**
 * Export a flat XYZ (+ optional sRGB uint8) point cloud as a PLY `Blob`
 * (ASCII 1.0 by default, or `binary_little_endian 1.0` when `binary: true`).
 * Non-finite vertices are skipped so `element vertex` always matches output.
 */
export function exportPointsToPly(
  positions,
  rgb = null,
  count = null,
  { binary = false, comment = 'crypt-capture pointcloud (meters, Y-up)' } = {}
) {
  const maxAvail = positions ? Math.floor(positions.length / 3) : 0;
  const n =
    count === null || count === undefined
      ? maxAvail
      : Math.max(0, Math.min(Math.trunc(count), maxAvail));
  const hasRgb = Boolean(rgb && rgb.length >= n * 3);

  let validCount = 0;
  for (let i = 0; i < n; i++) {
    const i3 = i * 3;
    if (
      Number.isFinite(positions[i3]) &&
      Number.isFinite(positions[i3 + 1]) &&
      Number.isFinite(positions[i3 + 2])
    ) {
      validCount++;
    }
  }

  const safeComment = String(comment || '').replace(/[\r\n]+/g, ' ').trim();
  const headerLines = [
    'ply',
    binary ? 'format binary_little_endian 1.0' : 'format ascii 1.0',
  ];
  if (safeComment) headerLines.push(`comment ${safeComment}`);
  headerLines.push(
    `element vertex ${validCount}`,
    'property float x',
    'property float y',
    'property float z'
  );
  if (hasRgb) {
    headerLines.push(
      'property uchar red',
      'property uchar green',
      'property uchar blue'
    );
  }
  headerLines.push('end_header', '');
  const header = headerLines.join('\n');

  if (binary) {
    const headerBytes = new TextEncoder().encode(header);
    const stride = hasRgb ? 15 : 12;
    const body = new ArrayBuffer(validCount * stride);
    const dv = new DataView(body);
    let off = 0;
    for (let i = 0; i < n; i++) {
      const i3 = i * 3;
      const x = positions[i3];
      const y = positions[i3 + 1];
      const z = positions[i3 + 2];
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
      dv.setFloat32(off, x, true);
      dv.setFloat32(off + 4, y, true);
      dv.setFloat32(off + 8, z, true);
      if (hasRgb) {
        dv.setUint8(off + 12, clampByte(rgb[i3] | 0));
        dv.setUint8(off + 13, clampByte(rgb[i3 + 1] | 0));
        dv.setUint8(off + 14, clampByte(rgb[i3 + 2] | 0));
      }
      off += stride;
    }
    return new Blob([headerBytes, body], { type: 'application/octet-stream' });
  }

  const lines = new Array(validCount);
  let k = 0;
  for (let i = 0; i < n; i++) {
    const i3 = i * 3;
    const x = positions[i3];
    const y = positions[i3 + 1];
    const z = positions[i3 + 2];
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
    if (hasRgb) {
      const r = clampByte(rgb[i3] | 0);
      const g = clampByte(rgb[i3 + 1] | 0);
      const b = clampByte(rgb[i3 + 2] | 0);
      lines[k++] = `${x.toFixed(6)} ${y.toFixed(6)} ${z.toFixed(6)} ${r} ${g} ${b}`;
    } else {
      lines[k++] = `${x.toFixed(6)} ${y.toFixed(6)} ${z.toFixed(6)}`;
    }
  }
  const bodyText = validCount > 0 ? `${lines.join('\n')}\n` : '';
  return new Blob([header, bodyText], { type: 'text/plain;charset=utf-8' });
}

export class K4aDataset {
  constructor(calibration, decoded, xyTables = null) {
    this._id = _nextDatasetId++;
    this.calibration = calibration;
    this.nCams = decoded.nCams;
    this.nFrames = decoded.nFrames;
    this.fps = calibration.depth_fps ?? 30;
    this.width = decoded.width;
    this.height = decoded.height;

    if (xyTables) {
      this.xyTables = xyTables;
    } else {
      this.xyTables = {
        [MODE_UNBINNED]: calibration.cameras.map((c) => buildXyTable(c.modes[MODE_UNBINNED])),
        [MODE_BINNED]: calibration.cameras.map((c) => buildXyTable(c.modes[MODE_BINNED])),
      };
    }

    this._rawFrames = decoded.frames;
    this._unbinnedFrameCache = new Array(this.nFrames * this.nCams).fill(null);
    this._binnedRawCache = new Array(this.nFrames * this.nCams).fill(null);
    this._binnedFrameCache = new Array(this.nFrames * this.nCams).fill(null);
    this._normalizedCache = new Map();
    this._depthGridLru = new Map();
    this._floorCache = new Map();
    this._feedBgCache = new Map();

    // Lazily allocated reusable scratch buffers (kept small for mobile RAM).
    this._normalScratch = null;
    this._binIdxScratch = null;
    this._feedZBuf = null;
    this._feedPixels = null;
    this._feedImageData = null;
    this._feedOffscreen = null;
    this._feedOffCtx = null;
  }

  _validateMode(mode) {
    if (mode !== MODE_UNBINNED && mode !== MODE_BINNED) {
      throw new Error(`Unsupported depth mode: ${mode}`);
    }
  }

  _normFrameIdx(frameIdx) {
    const n = this.nFrames;
    const fi = Math.trunc(frameIdx);
    return ((fi % n) + n) % n;
  }

  _validateCamIdx(camIdx) {
    if (!Number.isInteger(camIdx) || camIdx < 0 || camIdx >= this.nCams) {
      throw new RangeError(`Invalid camIdx: ${camIdx}`);
    }
  }

  /** Return the precomputed Brown-Conrady `xyTable` for `(mode, camIdx)`. */
  getXyTable(mode, camIdx) {
    this._validateMode(mode);
    this._validateCamIdx(camIdx);
    return this.xyTables[mode][camIdx];
  }

  _getRawFrame(mode, fi, ci) {
    if (mode === MODE_UNBINNED) {
      return this._rawFrames[fi][ci];
    }
    const key = fi * this.nCams + ci;
    let binned = this._binnedRawCache[key];
    if (!binned) {
      if (!this._binIdxScratch) {
        this._binIdxScratch = new Int32Array(this.width * this.height);
        this._binIdxScratch.fill(-1);
      }
      binned = binFrame2x2(
        this._rawFrames[fi][ci],
        this.xyTables[MODE_BINNED][ci],
        this._binIdxScratch
      );
      this._binnedRawCache[key] = binned;
    }
    return binned;
  }

  /**
   * Return decoded (and for NFOV_2X2BINNED, genuinely 2x2-binned) frame data
   * with lazily computed depth-optical (camera-space) unit normals (nz <= 0).
   */
  getFrame(mode, frameIdx, camIdx) {
    this._validateMode(mode);
    this._validateCamIdx(camIdx);
    const fi = this._normFrameIdx(frameIdx);
    const key = fi * this.nCams + camIdx;
    const cache = mode === MODE_UNBINNED ? this._unbinnedFrameCache : this._binnedFrameCache;
    let entry = cache[key];
    if (entry) return entry;

    const raw = this._getRawFrame(mode, fi, camIdx);
    const xyTable = this.xyTables[mode][camIdx];
    if (!this._normalScratch) {
      this._normalScratch = new Uint16Array(this.width * this.height);
    }
    const normals = estimateCameraNormals(raw, xyTable, this._normalScratch);

    entry = {
      mode,
      width: raw.width,
      height: raw.height,
      count: raw.count,
      flyingCount: raw.flyingCount,
      rgbOccCount: raw.rgbOccCount,
      u: raw.u,
      v: raw.v,
      cleanMm: raw.cleanMm,
      noiseDeltaMm: raw.noiseDeltaMm,
      ir16: raw.ir16,
      rgb: raw.rgb,
      flags: raw.flags,
      normals,
    };
    cache[key] = entry;
    return entry;
  }

  /**
   * Return a dense Uint16Array(width * height) of cleanMm (0 = empty), backed
   * by a small 12-entry LRU cache to keep memory low on mobile devices.
   */
  getDepthGrid(mode, frameIdx, camIdx) {
    this._validateMode(mode);
    this._validateCamIdx(camIdx);
    const fi = this._normFrameIdx(frameIdx);
    const key = `${mode}:${fi}:${camIdx}`;
    const existing = this._depthGridLru.get(key);
    if (existing) {
      this._depthGridLru.delete(key);
      this._depthGridLru.set(key, existing);
      return existing;
    }

    const raw = this._getRawFrame(mode, fi, camIdx);
    const W = raw.width;
    const grid = new Uint16Array(W * raw.height);
    const { u, v, cleanMm, count } = raw;
    for (let i = 0; i < count; i++) {
      grid[v[i] * W + u[i]] = cleanMm[i];
    }

    if (this._depthGridLru.size >= DEPTH_GRID_LRU_MAX) {
      const oldestKey = this._depthGridLru.keys().next().value;
      this._depthGridLru.delete(oldestKey);
    }
    this._depthGridLru.set(key, grid);
    return grid;
  }

  /**
   * Return cached NFOV_UNBINNED floor-plane (y = 0) pixel template for a camera.
   * `ir` is normalized [0..1] relative active-IR floor return amplitude.
   */
  getFloorTemplate(camIdx, stride = 4) {
    this._validateCamIdx(camIdx);
    const step = Math.max(1, Math.trunc(stride));
    const key = `${camIdx}:${step}`;
    const cached = this._floorCache.get(key);
    if (cached) return cached;

    const cam = this.calibration.cameras[camIdx];
    const R = cam.extrinsics.depth_to_world_R;
    const t = cam.extrinsics.depth_to_world_t_m;
    const xyTable = this.xyTables[MODE_UNBINNED][camIdx];
    const { width: W, height: H, xy, valid } = xyTable;

    const maxPts = Math.ceil(W / step) * Math.ceil(H / step);
    const uBuf = new Uint16Array(maxPts);
    const vBuf = new Uint16Array(maxPts);
    const zBuf = new Uint16Array(maxPts);
    const irBuf = new Float32Array(maxPts);
    const maxR2 = FLOOR_MAX_RADIUS_M * FLOOR_MAX_RADIUS_M;
    let count = 0;

    for (let v = 0; v < H; v += step) {
      const rowOff = v * W;
      for (let u = 0; u < W; u += step) {
        const pi = rowOff + u;
        if (!valid[pi]) continue;
        const o4 = pi * 4;
        const x = xy[o4];
        const y = xy[o4 + 1];
        const dy = R[3] * x + R[4] * y + R[5];
        if (dy >= -1e-4) continue;
        const z = -t[1] / dy;
        if (z < FLOOR_MIN_Z_M || z > FLOOR_MAX_Z_M) continue;
        const dx = R[0] * x + R[1] * y + R[2];
        const dz = R[6] * x + R[7] * y + R[8];
        const px = t[0] + dx * z;
        const pz = t[2] + dz * z;
        if (px * px + pz * pz > maxR2) continue;
        const rayLen = Math.sqrt(x * x + y * y + 1.0);
        const ndv = -dy / rayLen;
        if (ndv <= FLOOR_MIN_NDV) continue;

        const dist = z * rayLen;
        const irRaw = (46000.0 * 0.22 * ndv) / (dist * dist);
        uBuf[count] = u;
        vBuf[count] = v;
        zBuf[count] = Math.min(3860, Math.max(500, Math.round(z * 1000.0)));
        irBuf[count] = Math.min(1.0, Math.max(0.0, irRaw / FLOOR_IR_NORM_REF));
        count++;
      }
    }

    const result = {
      count,
      u: uBuf.slice(0, count),
      v: vBuf.slice(0, count),
      zMm: zBuf.slice(0, count),
      ir: irBuf.slice(0, count),
    };
    this._floorCache.set(key, result);
    return result;
  }

  /**
   * Compute 3D unprojection + ToF noise error (mm) against the true clean
   * Brown-Conrady 3D point for all currently visible points in a frame.
   */
  computeFrameErrorMm(
    mode,
    frameIdx,
    {
      unprojection = 'brown-conrady',
      noiseScale = 1.0,
      flyingPixels = true,
      activeCams = [true, true, true],
    } = {}
  ) {
    this._validateMode(mode);
    const fi = this._normFrameIdx(frameIdx);
    const usePinhole = unprojection === 'pinhole';
    const perCamCounts = new Array(this.nCams).fill(0);

    let sumSq = 0.0;
    let sumSqSurf = 0.0;
    let maxSq = 0.0;
    let activePoints = 0;
    let surfCount = 0;

    for (let ci = 0; ci < this.nCams; ci++) {
      if (!activeCams || !activeCams[ci]) continue;
      const raw = this._getRawFrame(mode, fi, ci);
      const xyTable = this.xyTables[mode][ci];
      const xy = xyTable.xy;
      const W = xyTable.width;
      const pr = this.calibration.cameras[ci].modes[mode].parameters;
      const cx = pr.cx;
      const cy = pr.cy;
      const invFx = 1.0 / pr.fx;
      const invFy = 1.0 / pr.fy;

      const { count, u, v, cleanMm, noiseDeltaMm, flags } = raw;
      let camCount = 0;

      for (let i = 0; i < count; i++) {
        const isFlying = (flags[i] & 1) !== 0;
        if (isFlying && !flyingPixels) continue;

        const ui = u[i];
        const vi = v[i];
        const o4 = (vi * W + ui) * 4;
        if (xy[o4 + 2] === 0) continue;

        const tx = xy[o4];
        const ty = xy[o4 + 1];
        const zc = cleanMm[i];
        const z = zc + noiseDeltaMm[i] * noiseScale;

        const ux = usePinhole ? (ui - cx) * invFx : tx;
        const uy = usePinhole ? (vi - cy) * invFy : ty;

        // R_d2w is orthonormal, so camera-space and world-space 3D distances match.
        const dx = ux * z - tx * zc;
        const dy = uy * z - ty * zc;
        const dz = z - zc;
        const d2 = dx * dx + dy * dy + dz * dz;

        sumSq += d2;
        if (d2 > maxSq) maxSq = d2;
        camCount++;
        if (!isFlying) {
          sumSqSurf += d2;
          surfCount++;
        }
      }

      perCamCounts[ci] = camCount;
      activePoints += camCount;
    }

    return {
      rmsMm: activePoints > 0 ? Math.sqrt(sumSq / activePoints) : 0,
      rmsSurfaceMm: surfCount > 0 ? Math.sqrt(sumSqSurf / surfCount) : 0,
      maxMm: activePoints > 0 ? Math.sqrt(maxSq) : 0,
      activePoints,
      perCamCounts,
    };
  }

  _getFeedBackground(camIdx, channel) {
    const key = `${camIdx}:${channel}`;
    const cached = this._feedBgCache.get(key);
    if (cached) return cached;

    const cam = this.calibration.cameras[camIdx];
    const R = cam.extrinsics.depth_to_world_R;
    const t = cam.extrinsics.depth_to_world_t_m;
    const xyTable = this.xyTables[MODE_BINNED][camIdx];
    const { xy, valid } = xyTable;
    const bg = new Uint8ClampedArray(FEED_W * FEED_H * 4);

    for (let v = 0; v < FEED_H; v++) {
      const rowOff = v * FEED_W;
      for (let u = 0; u < FEED_W; u++) {
        const pi = rowOff + u;
        const o4 = pi * 4;
        if (!valid[pi]) {
          // Outside NFOV active-IR chamfered mask.
          bg[o4] = 5;
          bg[o4 + 1] = 7;
          bg[o4 + 2] = 10;
          bg[o4 + 3] = 255;
          continue;
        }

        // Subtle dark-slate inside valid NFOV readout.
        let r = 15;
        let g = 20;
        let b = 28;
        if (channel === 'ir') {
          r = 14;
          g = 16;
          b = 20;
        }

        // Raw barrel-distorted y = 0 floor plane.
        const x = xy[o4];
        const y = xy[o4 + 1];
        const dy = R[3] * x + R[4] * y + R[5];
        if (dy < -1e-4) {
          const z = -t[1] / dy;
          if (z >= FLOOR_MIN_Z_M && z <= FLOOR_MAX_Z_M) {
            const rayLen = Math.sqrt(x * x + y * y + 1.0);
            const ndv = -dy / rayLen;
            if (ndv > FLOOR_MIN_NDV) {
              if (channel === 'depth') {
                const ti = depthMmToTurboIndex(z * 1000.0) * 3;
                // Slightly subdued floor (0.78x) so the walking subject pops cleanly.
                r = (TURBO_LUT[ti] * 0.78) | 0;
                g = (TURBO_LUT[ti + 1] * 0.78) | 0;
                b = (TURBO_LUT[ti + 2] * 0.78) | 0;
              } else if (channel === 'ir') {
                const dist = z * rayLen;
                const irf = (46000.0 * 0.22 * ndv) / (dist * dist);
                const lum = ir16ToByte(irf);
                r = lum;
                g = lum;
                b = lum;
              } else {
                // Aligned RGB: dark honed-basalt floor with subtle metric calibration rings
                // and faint 0.5 m studio seams so barrel distortion reads cleanly.
                const dx = R[0] * x + R[1] * y + R[2];
                const dz = R[6] * x + R[7] * y + R[8];
                const px = t[0] + dx * z;
                const pz = t[2] + dz * z;
                const rad = Math.hypot(px, pz);
                const onRing =
                  Math.abs(rad - 0.5) < 0.012 ||
                  Math.abs(rad - 1.0) < 0.014 ||
                  Math.abs(rad - 2.18) < 0.016;
                const gx = Math.abs(px - Math.round(px * 2) * 0.5);
                const gz = Math.abs(pz - Math.round(pz * 2) * 0.5);
                const onSeam = gx < 0.008 || gz < 0.008;
                const fade = Math.max(0.55, Math.min(1.0, 1.15 - (z - 1.5) * 0.18));
                const boost = onRing ? 18 : onSeam ? 7 : 0;
                r = clampByte(Math.round(30 * fade + boost));
                g = clampByte(Math.round(34 * fade + boost));
                b = clampByte(Math.round(41 * fade + boost * 1.1));
              }
            }
          }
        }

        bg[o4] = r;
        bg[o4 + 1] = g;
        bg[o4 + 2] = b;
        bg[o4 + 3] = 255;
      }
    }

    this._feedBgCache.set(key, bg);
    return bg;
  }

  /**
   * Render a live 2D sensor feed ('depth' | 'ir' | 'rgb') into ctx2d using a
   * cached 320x288 buffer, including the NFOV corner mask and raw
   * barrel-distorted y = 0 floor.
   */
  renderSensorFeed2D(
    ctx2d,
    mode,
    frameIdx,
    camIdx,
    channel,
    { noiseScale = 1.0, flyingPixels = true } = {}
  ) {
    this._validateMode(mode);
    this._validateCamIdx(camIdx);
    if (channel !== 'depth' && channel !== 'ir' && channel !== 'rgb') {
      throw new Error(`Unsupported sensor feed channel: ${channel}`);
    }
    const fi = this._normFrameIdx(frameIdx);
    const bg = this._getFeedBackground(camIdx, channel);

    if (!this._feedImageData) {
      this._feedImageData = makeImageData(ctx2d, FEED_W, FEED_H);
      this._feedPixels = this._feedImageData.data;
    }

    const dst = this._feedPixels;
    dst.set(bg);

    const raw = this._getRawFrame(mode, fi, camIdx);
    const { count, u, v, cleanMm, noiseDeltaMm, ir16, rgb, flags } = raw;
    const isUnbinned = mode === MODE_UNBINNED;

    let zBuf = null;
    if (isUnbinned) {
      if (!this._feedZBuf) {
        this._feedZBuf = new Uint16Array(FEED_W * FEED_H);
      }
      zBuf = this._feedZBuf;
      zBuf.fill(0xffff);
    }

    for (let i = 0; i < count; i++) {
      if (!flyingPixels && (flags[i] & 1) !== 0) continue;
      const zc = cleanMm[i];
      if (zc === 0) continue;

      const px = isUnbinned ? u[i] >> 1 : u[i];
      const py = isUnbinned ? v[i] >> 1 : v[i];
      if (px >= FEED_W || py >= FEED_H) continue;
      const pi = py * FEED_W + px;

      if (isUnbinned) {
        if (zc >= zBuf[pi]) continue;
        zBuf[pi] = zc;
      }

      const o4 = pi * 4;
      if (channel === 'depth') {
        const zMm = zc + noiseDeltaMm[i] * noiseScale;
        const ti = depthMmToTurboIndex(zMm) * 3;
        dst[o4] = TURBO_LUT[ti];
        dst[o4 + 1] = TURBO_LUT[ti + 1];
        dst[o4 + 2] = TURBO_LUT[ti + 2];
      } else if (channel === 'ir') {
        const lum = ir16ToByte(ir16[i]);
        dst[o4] = lum;
        dst[o4 + 1] = lum;
        dst[o4 + 2] = lum;
      } else {
        const i3 = i * 3;
        dst[o4] = rgb[i3];
        dst[o4 + 1] = rgb[i3 + 1];
        dst[o4 + 2] = rgb[i3 + 2];
      }
      dst[o4 + 3] = 255;
    }

    const cw = ctx2d.canvas ? ctx2d.canvas.width : FEED_W;
    const ch = ctx2d.canvas ? ctx2d.canvas.height : FEED_H;
    if (cw === FEED_W && ch === FEED_H) {
      ctx2d.putImageData(this._feedImageData, 0, 0);
      return;
    }

    if (!this._feedOffscreen) {
      this._feedOffscreen = createOffscreenCanvas(FEED_W, FEED_H);
      this._feedOffCtx = this._feedOffscreen ? this._feedOffscreen.getContext('2d') : null;
    }
    if (this._feedOffCtx && typeof ctx2d.drawImage === 'function') {
      this._feedOffCtx.putImageData(this._feedImageData, 0, 0);
      const prevSmooth = ctx2d.imageSmoothingEnabled;
      ctx2d.imageSmoothingEnabled = cw < FEED_W || ch < FEED_H;
      ctx2d.drawImage(this._feedOffscreen, 0, 0, cw, ch);
      ctx2d.imageSmoothingEnabled = prevSmooth;
    } else {
      ctx2d.putImageData(this._feedImageData, 0, 0);
    }
  }

  /**
   * Export the fused world-space pointcloud for a frame as a binary
   * little-endian PLY Blob (18 bytes/vertex: float x y z, uchar r g b,
   * uchar camera_id, ushort ir16).
   */
  exportFusedPly(
    mode,
    frameIdx,
    {
      unprojection = 'brown-conrady',
      noiseScale = 1.0,
      flyingPixels = true,
      activeCams = [true, true, true],
      colorMode = 'rgb',
    } = {}
  ) {
    this._validateMode(mode);
    const fi = this._normFrameIdx(frameIdx);
    const usePinhole = unprojection === 'pinhole';

    // First pass: count exact emitted vertices.
    let totalCount = 0;
    const raws = new Array(this.nCams);
    for (let ci = 0; ci < this.nCams; ci++) {
      if (!activeCams || !activeCams[ci]) continue;
      const raw = this._getRawFrame(mode, fi, ci);
      raws[ci] = raw;
      const xy = this.xyTables[mode][ci].xy;
      const W = raw.width;
      const { count, u, v, flags } = raw;
      for (let i = 0; i < count; i++) {
        if (!flyingPixels && (flags[i] & 1) !== 0) continue;
        if (xy[(v[i] * W + u[i]) * 4 + 2] === 0) continue;
        totalCount++;
      }
    }

    const header =
      'ply\n' +
      'format binary_little_endian 1.0\n' +
      'comment Azure Kinect DK synthetic fused pointcloud (meters, Y-up)\n' +
      `comment mode=${mode} frame=${fi} unprojection=${unprojection} noise_scale=${noiseScale}\n` +
      `element vertex ${totalCount}\n` +
      'property float x\n' +
      'property float y\n' +
      'property float z\n' +
      'property uchar red\n' +
      'property uchar green\n' +
      'property uchar blue\n' +
      'property uchar camera_id\n' +
      'property ushort ir16\n' +
      'end_header\n';
    const headerBytes = new TextEncoder().encode(header);

    const stride = 18;
    const body = new ArrayBuffer(totalCount * stride);
    const dv = new DataView(body);
    let off = 0;

    for (let ci = 0; ci < this.nCams; ci++) {
      const raw = raws[ci];
      if (!raw) continue;
      const cam = this.calibration.cameras[ci];
      const R = cam.extrinsics.depth_to_world_R;
      const t = cam.extrinsics.depth_to_world_t_m;
      const camRgb = cam.color_rgb || [1, 1, 1];
      const pr = cam.modes[mode].parameters;
      const cx = pr.cx;
      const cy = pr.cy;
      const invFx = 1.0 / pr.fx;
      const invFy = 1.0 / pr.fy;
      const xy = this.xyTables[mode][ci].xy;
      const W = raw.width;
      const { count, u, v, cleanMm, noiseDeltaMm, ir16, rgb, flags } = raw;

      for (let i = 0; i < count; i++) {
        if (!flyingPixels && (flags[i] & 1) !== 0) continue;
        const ui = u[i];
        const vi = v[i];
        const o4 = (vi * W + ui) * 4;
        if (xy[o4 + 2] === 0) continue;

        const zMm = cleanMm[i] + noiseDeltaMm[i] * noiseScale;
        const zM = zMm * 0.001;
        const ux = usePinhole ? (ui - cx) * invFx : xy[o4];
        const uy = usePinhole ? (vi - cy) * invFy : xy[o4 + 1];
        const px = ux * zM;
        const py = uy * zM;

        const wx = R[0] * px + R[1] * py + R[2] * zM + t[0];
        const wy = R[3] * px + R[4] * py + R[5] * zM + t[1];
        const wz = R[6] * px + R[7] * py + R[8] * zM + t[2];

        const ir = ir16[i];
        let cr, cg, cb;
        if (colorMode === 'sensor') {
          const shade = 0.42 + 0.58 * Math.min(1.0, Math.sqrt(ir / IR_DISPLAY_REF));
          cr = clampByte(Math.round(camRgb[0] * shade * 255));
          cg = clampByte(Math.round(camRgb[1] * shade * 255));
          cb = clampByte(Math.round(camRgb[2] * shade * 255));
        } else if (colorMode === 'hologram') {
          const s = Math.min(1.0, Math.sqrt(ir / IR_DISPLAY_REF));
          cr = clampByte(Math.round((0.20 + 0.58 * s) * 255));
          cg = clampByte(Math.round((0.58 + 0.38 * s) * 255));
          cb = clampByte(Math.round((0.72 + 0.28 * s) * 255));
        } else if (colorMode === 'depth') {
          const ti = depthMmToTurboIndex(zMm) * 3;
          cr = TURBO_LUT[ti];
          cg = TURBO_LUT[ti + 1];
          cb = TURBO_LUT[ti + 2];
        } else if (colorMode === 'ir') {
          const lum = ir16ToByte(ir);
          cr = lum;
          cg = lum;
          cb = lum;
        } else {
          const i3 = i * 3;
          cr = rgb[i3];
          cg = rgb[i3 + 1];
          cb = rgb[i3 + 2];
        }

        dv.setFloat32(off, wx, true);
        dv.setFloat32(off + 4, wy, true);
        dv.setFloat32(off + 8, wz, true);
        dv.setUint8(off + 12, cr);
        dv.setUint8(off + 13, cg);
        dv.setUint8(off + 14, cb);
        dv.setUint8(off + 15, ci);
        dv.setUint16(off + 16, ir, true);
        off += stride;
      }
    }

    return new Blob([headerBytes, body], { type: 'application/octet-stream' });
  }
}

async function readResponseBytes(res, onProgress, startFrac, endFrac) {
  const lenHeader = res.headers ? res.headers.get('content-length') : null;
  const total = lenHeader ? Number.parseInt(lenHeader, 10) : 0;
  if (!res.body || typeof res.body.getReader !== 'function' || !(total > 0)) {
    const ab = await res.arrayBuffer();
    return new Uint8Array(ab);
  }

  const reader = res.body.getReader();
  const chunks = [];
  let received = 0;
  let lastFrac = startFrac;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.byteLength;
    if (onProgress) {
      const ratio = Math.min(1, received / total);
      const frac = startFrac + (endFrac - startFrac) * ratio;
      if (frac - lastFrac >= 0.03) {
        lastFrac = frac;
        onProgress('Downloading depth stream...', frac);
      }
    }
  }

  if (chunks.length === 1) return chunks[0];
  const merged = new Uint8Array(received);
  let pos = 0;
  for (let i = 0; i < chunks.length; i++) {
    merged.set(chunks[i], pos);
    pos += chunks[i].byteLength;
  }
  return merged;
}

/**
 * Fetch calibration.json and the K4AS dataset (auto-detecting gzip via magic
 * bytes 0x1f 0x8b vs uncompressed K4AS), decode frames, and build per-camera
 * Brown-Conrady xy_tables for NFOV_UNBINNED and NFOV_2X2BINNED.
 */
export async function loadK4aDataset({
  calibrationUrl = 'data/calibration.json',
  datasetUrl = null,
  onProgress = null,
  fetchImpl = null,
  decodeWorker = null,
} = {}) {
  const doFetch = fetchImpl || globalThis.fetch;
  const report = (label, frac) => {
    if (typeof onProgress === 'function') onProgress(label, frac);
  };

  report('Loading calibration...', 0.04);
  const calRes = await doFetch(calibrationUrl);
  if (!calRes.ok) {
    throw new Error(`Failed to load calibration (${calRes.status}): ${calibrationUrl}`);
  }
  const calibration = await calRes.json();

  const resolvedDatasetUrl =
    datasetUrl || calibration.dataset_file || 'data/walk_nfov_unbinned.k4as.gz';
  report('Downloading depth stream...', 0.10);
  const dataRes = await doFetch(resolvedDatasetUrl);
  if (!dataRes.ok) {
    throw new Error(`Failed to load dataset (${dataRes.status}): ${resolvedDatasetUrl}`);
  }
  const bytes = await readResponseBytes(dataRes, onProgress, 0.10, 0.55);

  const isGzip = bytes.byteLength >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b;
  const isRawK4as =
    bytes.byteLength >= 4 &&
    bytes[0] === 0x4b &&
    bytes[1] === 0x34 &&
    bytes[2] === 0x41 &&
    bytes[3] === 0x53;
  if (!isGzip && !isRawK4as) {
    const hex = Array.from(bytes.subarray(0, 4), (b) =>
      b.toString(16).padStart(2, '0')
    ).join(' ');
    throw new Error(`Unrecognized dataset format (magic: ${hex})`);
  }

  let decoded;
  if (decodeWorker && typeof decodeWorker.decodeK4asAsync === 'function') {
    report(isGzip ? 'Decompressing & decoding 3-camera frames...' : 'Decoding 3-camera frames...', 0.64);
    decoded = await decodeWorker.decodeK4asAsync(bytes, { compressed: isGzip, transfer: true });
  } else {
    let rawBuffer;
    if (isGzip) {
      report('Decompressing K4AS stream...', 0.60);
      if (typeof DecompressionStream === 'undefined') {
        throw new Error('DecompressionStream is not supported in this browser');
      }
      const ds = new DecompressionStream('gzip');
      const decompressed = new Blob([bytes]).stream().pipeThrough(ds);
      rawBuffer = await new Response(decompressed).arrayBuffer();
    } else {
      rawBuffer = bytes;
    }

    report('Decoding 3-camera frames...', 0.72);
    await yieldToMain();
    decoded = decodeK4as(rawBuffer);
    rawBuffer = null;
  }

  const nCams = calibration.cameras.length;
  if (decoded.nCams !== nCams) {
    throw new Error(
      `Camera count mismatch: calibration has ${nCams}, dataset has ${decoded.nCams}`
    );
  }

  const xyTables = {
    [MODE_UNBINNED]: new Array(nCams),
    [MODE_BINNED]: new Array(nCams),
  };
  if (decodeWorker && typeof decodeWorker.buildXyTableAsync === 'function') {
    report('Building Brown-Conrady LUTs...', 0.80);
    const tasks = [];
    for (let ci = 0; ci < nCams; ci++) {
      const cam = calibration.cameras[ci];
      tasks.push(
        decodeWorker.buildXyTableAsync(cam.modes[MODE_UNBINNED]).then((t) => {
          xyTables[MODE_UNBINNED][ci] = t;
        }),
        decodeWorker.buildXyTableAsync(cam.modes[MODE_BINNED]).then((t) => {
          xyTables[MODE_BINNED][ci] = t;
        })
      );
    }
    await Promise.all(tasks);
  } else {
    for (let ci = 0; ci < nCams; ci++) {
      const cam = calibration.cameras[ci];
      report(`Building ${cam.id} Brown-Conrady LUT...`, 0.78 + (0.18 * ci) / nCams);
      await yieldToMain();
      xyTables[MODE_UNBINNED][ci] = buildXyTable(cam.modes[MODE_UNBINNED]);
      xyTables[MODE_BINNED][ci] = buildXyTable(cam.modes[MODE_BINNED]);
    }
  }

  const dataset = new K4aDataset(calibration, decoded, xyTables);
  report('Ready', 1.0);
  return dataset;
}
